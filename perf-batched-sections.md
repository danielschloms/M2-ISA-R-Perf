# CorePerfDSL extension: batched pipeline sections

Status: **implemented** (frontend, scheduling model, backend `machv_jit`; the
ETISS backends were removed from the fork, so the ETISS parts of §4/§5 were not
done). Sections 1-6 are the original design, section 8 lists what was
implemented and how it differs. Related code:
- `thirdparty/M2-ISA-R-Perf` (grammar `CorePerfDSL.g4`, `SchedulingTransformer`, backend `machv_jit`)
- `processor-models/CV32E40X_Vicuna2.corePerfDsl`, `Vicuna2_*.corePerfDsl` (the port that uses it)
- `~/projects/perf-est-v2/scripts/compact-schedule.py` (the workaround it replaces)

## 1. Problem

A vector instruction passes parts of the vector unit several times, once per
*batch*. In Vicuna2, a batch is one vector register of an LMUL (or EMUL, NF·EMUL, 2·LMUL) register
group. Unpack → functional unit → pack runs per batch, and the batches are pipelined behind each
other. The number of batches is only known at run time, from `vtype` and the instruction.

CorePerfDSL describes one pass per instruction. The scheduling model is therefore generated for a
single batch, and `compact-schedule.py` rewrites the generated C++ with regexes. It wraps the
`V[12]_Unpack … V[12]_Pack` section in a loop and patches the register getters, delays and
back-pressure. The script depends on the exact text the ETISS backend produces, and on the names
of stages, models and groups (`BATCH_COUNT`, `GROUP_BATCH_GETTERS`, …). Neither the language nor
the meta-models can see any of these rewrites.

What the script does, and what this proposal covers:

| `compact-schedule.py` | Batch concept? | Covered by |
|---|---|---|
| Loop over the section `V[12]_Unpack_stg` … `V[12]_Pack_stg` | yes | `[batched: …]` pipeline attribute (§2.1) |
| `BATCH_COUNT` per group (`getLmul()`, `getLoadStoreEmul()`, …) | yes | count trace value, mapped per group (§2.2) |
| `getVs1()` → `getVs1(batch_i)`, widening `batch_i / 2`, indexed `getIndexVs2` | yes | trace values using `$batch` (§2.3) |
| Narrowing: `setVd(batch_i / 2)` on odd batches only | yes | trace values using `$batch` (§2.3) |
| `getDelay(batch_i, n_batches)` of `PER_BATCH_DELAY_MODELS` | yes | `$batch` / `$nbatches` as trace values of the model (§2.3) |
| Batch 0 starts after `V_DISP_stg`, batch *b* after unpack of *b − 1* | yes | constraints B1, B2 (§3) |
| Subpipe back-pressure only for batch 0 (`(batch_i == 0) * (V1_Subpipe + 1)`) | partly | B3, plus remodelling `V1_Subpipe` (§5). The `+ 1` is an offset (§7) |
| Operand ready + unpack delay | no | already expressible: `(Vs1 -> V2_Unpack_Fixed)` |
| `WAW_EXTRA_DELAY`, `claimWritePort`, `add_cross_pipeline_dependencies` | no | follow-ups (§7) |
| Group functions, deduplication | no | `machv_jit` already deduplicates |

## 2. Language addition

### 2.1 Batched pipelines

A pipeline gets the attribute `batched`, which names the trace value holding the number of
batches:

```
TraceValue {nBatches}

Pipeline V1 [batched: nBatches] (V1_Unpack_stg -> V1_LSU -> V1_Pack_stg)
Pipeline V2 [batched: nBatches] (V2_Unpack_stg -> V2_Subpipe -> V2_Pack_stg)
Pipeline Vector_Parallel_Unit_pipeline (V1 | V2)
```

Grammar changes (`CorePerfDSL.g4`):

```antlr
pipeline : name=ID
           ('[' attributes+=pipeline_attr (',' attributes+=pipeline_attr)* ']')?   // was: one attribute
           '(' (sequentialComponentList=pipeline_sequential | parallelComponentList=pipeline_parallel) ')';

pipeline_attr : 'blocks' ':' (blockPipelines+=pipeline_ref | '{' blockPipelines+=pipeline_ref (',' blockPipelines+=pipeline_ref)* '}')
              | 'batched' ':' batchCount=traceValue_ref ;
```

The batched pipeline is the *section*. Restrictions, checked by the frontend:
- The pipeline is sequential, with exactly one first and one last component. Its components can
  themselves be parallel (sub-)pipelines, like `V2_Subpipe`.
- No nesting: a batched pipeline contains no other batched pipeline.
- `blocks` and `batched` can be combined.

### 2.2 Batch count

The count is an ordinary trace value. Its value per instruction comes from `TraceValueMapping`,
so groups that share a pipeline can have different counts. This replaces `BATCH_COUNT`:

```
TraceValueMapping {
  V_ALU_vv          : { nBatches = "lmul_regs($csr{0xC21})" },
  V_ALU_Widening_vv : { nBatches = "2 * lmul_regs($csr{0xC21})" },
  V_Load            : { nBatches = "emul_regs($csr{0xC21}, 8 * $bitfield{...})" },
  V_vmv_s_x         : { nBatches = "1" }
}
```

Helper functions such as `lmul_regs` and `emul_regs` go into a small header that the generated code
includes. They replace `getLmul()` and the other `VectorBatchHandModel` getters. If an instruction
has no mapping, its count is 1. A count of 0 is treated as 1: Vicuna2 also runs one batch for
`vl = 0`.

### 2.3 Batch-dependent trace values

Inside a section, two more placeholders can be used in trace value expressions:

| Placeholder | Value |
|---|---|
| `$batch` | Index of the current batch, `0 … $nbatches − 1` |
| `$nbatches` | Number of batches of the instruction |

An expression that uses them is evaluated per batch. Models used in the section see the value of
the current batch. Register-group mapping and per-batch delays therefore move from the model code
and the script into the description:

```
TraceValue {vs1, vs2, vd, vdWrite, batch, nb}

TraceValueMapping {
  V_ALU_vv : {
    vs1 = "$bitfield{vs1} + $batch", vs2 = "$bitfield{vs2} + $batch", vd = "$bitfield{vd} + $batch"
  },
  V_ALU_Widening_vv : {                 // was _WIDENING_GETTERS
    vs1 = "$bitfield{vs1} + $batch / 2", vs2 = "$bitfield{vs2} + $batch / 2", vd = "$bitfield{vd} + $batch"
  },
  V_ALU_Narrowing_vx : {                // was NARROWING_GROUPS
    vs2 = "$bitfield{vs2} + $batch", vd = "$bitfield{vd} + $batch / 2", vdWrite = "$batch % 2"
  },
  V_Load : { batch = "$batch", nb = "$nbatches" }   // was PER_BATCH_DELAY_MODELS
}
```

The models get simpler as a result:
- `getVs1(t)` returns the time of register `t.vs1`, with no batch logic.
- `setVd(t, time)` returns early if `!t.vdWrite`.
- `VectorLSUnitDelay` reads `t.batch` and `t.nb`.

The indexed case (`getIndexVs2`) becomes two trace values, the first index register and the
number of index registers of the batch. The model returns the maximum over that range.

**Backend note.** In ETISS, trace values are captured by monitors once per instruction. There, a
batch-dependent expression has to be a *derived* trace value, evaluated by the estimator. It may
only refer to captured trace values (`$trace{vs1}`), `$batch` and `$nbatches`. Mach-V evaluates
all expressions in the estimator anyway, so it has no such restriction.

## 3. Timing semantics

This uses the notation of Foik et al., *Flexible Generation of Fast and Accurate Software
Performance Simulators*, TCAD 2024 (equation numbers refer to it). Let *P* be a batched pipeline
with stages *s₁ … sₘ* (first, last), and instruction *i* have *n = max(1, N_i)* batches
*b = 0 … n − 1*. Every node of *P* (resources, stage nodes and connector requests) exists once
per batch. Nodes outside *P* exist once.

- **B1, entry of batch 0.** Unchanged: the resources of *s₁* follow the stage before *P*
  (eq. 8/17).
- **B2, entry of batch b > 0.** The resources of *s₁* follow the previous batch's completion of
  *s₁*:
  ∀ r ∈ R_{i,s₁}: t_r^{i,b} ≥ t_{s₁}^{i,b−1} + d_r^{i,b}.
- **B3, batches behave like instructions inside P.** Every cross-instruction constraint on a stage
  *s ∈ P* refers, for batch *b > 0*, to batch *b − 1* of the same instruction. For *b = 0* it refers
  to the last batch of the previous instruction. This covers back-pressure (eq. 10, 14–16),
  sub-stages (eq. 20) and in-order completion (eq. 22). In the generated code, the timing
  variables of *P* are written at the end of each batch rather than the end of the function.
- **B4, exit.** Stages after *P*, and the end of the instruction, depend on the last batch
  *t_{sₘ}^{i,n−1}*.
- **B5, models.** In-connectors are read, out-connectors written and resource delays evaluated once
  per batch, in batch order, with the batch's trace values. Constraints 12 and 13 hold per batch.
- **B6, back-pressure into P.** The stage before *P* sees *P* through the timing variable of *s₁*,
  i.e. the last batch of the previous instruction (eq. 10).

Batches are independent of the instruction order, so scheduling functions remain
order-independent, which the approach relies on (Section III-A). The only addition is a loop with a
dynamic trip count.

## 4. Implementation plan

1. **Frontend.** Grammar as in §2.1, then regenerate `parser_gen/` with ANTLR **4.9.3** (Java tool
   with the same version as `antlr4-python3-runtime`). In `Extractor`, `Dictionary` and `Builder`,
   resolve `batched` to `Pipeline.batchCount` (a `TraceValue`) and check the restrictions of §2.1.
   Trace values that are only used as a batch count still need a mapping, so include them in
   `Variant.getAllUsedTraceValues()`.
2. **Scheduling model.** Add a `BatchRegion` to `SchedulingFunction`:
   - the pipeline;
   - the count trace value;
   - the region's nodes;
   - the entry resource nodes of *s₁*;
   - the stage nodes of *s₁* and *sₘ*.

   Add a loop-carried in-edge `BatchCarriedEdge(node)`, meaning "value of `node` in the previous
   batch", for B2.
3. **SchedulingTransformer.**
   - In `__createStageNodes`, mark the nodes created while resolving a batched pipeline as members
     of the region.
   - For the resources of *s₁*, add the carried edge to *s₁*'s stage node, with the predecessor
     selected by batch 0 / batch > 0.
   - Writes to timing variables of stages in *P* move to the end of the batch (B3).
   - Recursion on sub-pipelines stays as it is.
4. **Backends.**
   - **ETISS (`estimator_generator`).** Emit `for (uint64_t b = 0; b < n; ++b) { … }` around the
     region, evaluate derived trace values in the loop, and pass `$batch` / `$nbatches`.
     `compact-schedule.py` then only keeps the non-batch rewrites (§7), or none.
   - **Mach-V interpreter (`machv_jit`, `sched_<F>`).** The same loop.
   - **Mach-V JIT (`emit_<F>`).** Two options:
     - (a) **Recommended first.** Emit the region as a call to a generated `extern "C"` function
       `machv_perf_batch_<F>(entry values…) -> exit value`, which runs the loop in C++. Vector
       instructions are already calls into softvector, so the extra call is cheap in comparison.
       The inline libgccjit code for the rest of the instruction stays unchanged.
     - (b) Later, if profiling shows a need: emit the loop as libgccjit blocks. `GCCJIT::prelude()`
       would have to return the loop's exit block. The instruction's entry block must stay the jump
       target in `BlockInfo`, so the switch dispatch on the PC still enters before the performance
       code.
5. **Vicuna2 description.**
   - Add `[batched: nBatches]` to `V1` and `V2`.
   - Map `nBatches` and the batch-dependent register trace values per group, replacing
     `BATCH_COUNT` and `GROUP_BATCH_GETTERS`.
   - Remove the batch logic from `VectorBatchHandModel`, keeping the register times, signals and
     the write port.
   - Port the models to `processor-models/models/Vicuna2/`.

## 5. Validation

1. **Reference.** The current flow (ETISS backend + `compact-schedule.py`) on the Vicuna2
   description, run on the calibration programs (`calib_*`) and the riscv-vector-tests ELFs
   (`etiss-check/run-vector-tests.sh`). Record cycles per program.
2. **ETISS backend with the extension.** Run the same programs and compare cycles per program.
   Remaining differences should all trace back to the non-batch rewrites of §7. Apply those as a
   minimal post-processing step until they get language support, so the comparison isolates the
   batching.
3. **Expected deviation.** Under B3, batch *b > 0* of a V1 instruction waits until batch *b − 1* has
   left the `V1_Subpipe` *stage*. The script removed that constraint, because the stage wraps the
   whole LSU pipeline and would serialize the batches. Model `V1` like `V2` instead:
   `Pipeline V1 [batched: nBatches] (V1_Unpack_stg -> V1_LSU -> V1_Pack_stg)`. Back-pressure then
   comes from the first LSU sub-stage only, as already happens for `V2_ALU_BUF_OP_stg`. Validate
   this against the RTL calibration.
4. **Mach-V.** `perf-model` skill: the JIT and interpreter cycle counts must be identical. Results
   must match the ETISS numbers of step 2.

## 6. Open questions

- Is the count of 1 for `vl = 0` right for every group, e.g. stores?
- Should a batch be able to enter *s₁* before the previous batch has completed *s₁*? That would
  need a capacity on *s₁*. The existing `capacity` attribute should cover it: under B3,
  cross-batch constraints use eq. 14, so batch *b* checks batch *b − k*.
- Is `$batch`-dependent mapping enough for all groups (`vrgather`, slides, `vcompress`)? Or does
  any of them need a per-batch count, i.e. a section within a section? Nesting is excluded for now.

## 7. Follow-ups (not batching, but the remaining workarounds)

- **Offsets on dependencies.** The script adds the following:
  - `+1` / `+2` / `+3` on dispatch;
  - `QUEUE_FREE_BEFORE_DISPATCH = 2` (a negative offset);
  - `WAW_EXTRA_DELAY`.

  These could be an optional offset on a connector or stage reference in a microaction, e.g.
  `(Vd[+2] -> …)`. Alternatively, a `Constraint` section: `V_DISP_stg >= prev(V1_Pack_stg) + 2`.
- **Shared reservation resources.** `claimWritePort` reserves cycles of the single register write
  port across both pipelines. This could be a `Resource WritePort [reservation]`, generated as
  "first free cycle ≥ t" bookkeeping.
- **Cross-pipeline issue.** Vector decode waits until the scalar ID stage has released the
  instruction (`SCALAR_ID_LEAVE`). This is a constraint between parallel pipelines, so it is
  covered by the `Constraint` section above.

## 8. Implementation

Implemented as designed, plus the constructs needed to express every rewrite
of `compact-schedule.py` (so §7 is covered as well, except where noted):

| Construct | Syntax | Semantics |
|---|---|---|
| Batched pipeline | `Pipeline V2 [batched: nBatches] (...)` | §3 B1–B6. Batch *b > 0* enters where batch *b − 1* completed the first stage. |
| Wrapper stages in a section | (rule) | A stage that contains a sub-pipeline (e.g. `V1_Subpipe`) only applies back-pressure to batch 0; later batches pipeline through its sub-stages. |
| Batch placeholders | `$batch`, `$nbatches` in trace expressions | Evaluated per batch inside the section; 0 and the count outside. |
| Early release | `Stage V_DISP_stg [early-release: 2] (...)` | Back-pressure on the previous stage is `t_s − 2` (saturating). |
| Constraints | `Constraint { S >= prev(T) + n, S >= T, S >= C - n when U }` | Extra input of stage node `S`: stage `T` of the previous instruction (`prev`) or of the same instruction, or connector `C`; offsets saturate at 0. Applies only to instructions that use all named stages, including the `when` stages. |
| Start-time dependent resources | resource model `schedule(t, ready)` | Instead of `ready + getDelay(t)`, e.g. the shared vector register write port. No grammar change. |

The two other workarounds need no language support:
- The extra WAW delay of V2 results is model logic (connector `VdV2`).
- "Operand ready + unpack delay" is expressed as `({Vs1, Vs2} -> V2_Unpack_Fixed)`.

**JIT.** Scheduling functions with a batched section (or `$batch`) are called
from translated code (`machv_perf_sched_<F>`), i.e. option (a) of §4.

**Validation.** The Mach-V port of Vicuna2 reproduces the ETISS estimator with
`compact-schedule.py` (calibrated against the RTL) exactly: identical timing
variables of all primary stages after every instruction, for all 58 reference
programs (calibration patterns, vector kernels, embench), in both the
interpreter and the JIT (`scripts/perf-compare.py`). One quirk of the script
had to be reproduced explicitly: it did not apply the X-interface rule
(`V_ID_stg >= ID_stg`) to `vset*`, hence `when V_IQ_stg`.
