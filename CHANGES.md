# Changes of this fork: M2-ISA-R-Perf and CorePerfDSL for Mach-V

This document describes how this fork of M2-ISA-R-Perf (in Mach-V:
`tools/M2-ISA-R-Perf`) differs from upstream (v2.0):
- additions to the CorePerfDSL language;
- changes to the structural and scheduling meta-models;
- the new code generator backend `machv_jit`;
- its integration into the Mach-V simulator.

It assumes familiarity with the approach of Foik et al., *Flexible
Generation of Fast and Accurate Software Performance Simulators From Compact
Processor Descriptions* (IEEE TCAD 43(11), 2024), which this document calls
"the paper". Its equation numbers are used throughout.

It is the reference for what was built. It replaces the former `perf-gen.md`
and `perf-batched-sections.md`: the design rationale of batched sections
(problem, alternatives, open questions) is kept in
[Appendix A](#appendix-a-design-of-batched-sections).

Contents:

1. [Overview](#1-overview)
2. [Language additions](#2-language-additions)
3. [Trace value expressions](#3-trace-value-expressions)
4. [External models](#4-external-models)
5. [Meta-model and transformation changes](#5-meta-model-and-transformation-changes)
6. [The `machv_jit` backend](#6-the-machv_jit-backend)
7. [Integration into Mach-V](#7-integration-into-mach-v)
8. [Processor models and validation](#8-processor-models-and-validation)
9. [Upstream backends and `etiss_new`](#9-upstream-backends-and-etiss_new)
10. [Limitations and open points](#10-limitations-and-open-points)
11. [Appendix A: Design of batched sections](#appendix-a-design-of-batched-sections)

---

## 1. Overview

Upstream M2-ISA-R-Perf targets the performance estimator plugin of ETISS. The
ETISS instruction set simulator writes an instruction trace; for every traced
instruction, the estimator calls a precompiled scheduling function that
updates the timing variables (Fig. 12 of the paper). Trace values (register
indices, operand values, CSRs) arrive through generated monitor/channel code.

The fork targets Mach-V instead, which executes RISC-V code in two ways:
- an interpreter;
- dynamic binary translation (DBT) with libgccjit, which interprets a block
  first and compiles it once it is hot.

The generated performance model plugs directly into both:

```
 .corePerfDsl ──cpp──▶ frontend ──▶ structural model ──SchedulingTransformer──▶ scheduling model
                                                                                    │
                                          backends/machv_jit/MachvJitGenerator.py ◀─┘
                                                                                    │
                                           perf_model.hpp / perf_model.cpp ◀────────┘
                                                    │
               ┌────────────────────────────────────┴───────────────────────────────┐
     interpreter: sched_<F>() is called per        DBT: emit_<F>() emits the same max-plus
     executed instruction (plain C++)              graph as libgccjit code into the block of
                                                   each translated instruction
```

There is no instruction trace and no channel. The model is evaluated where
Mach-V executes the instruction, and reads the trace values directly from the
instruction word and the architectural state.

Summary of the changes:

| Area | Change |
|---|---|
| Language | Batched pipelines, `early-release` stages, a `Constraint` section (§2) |
| Trace values | C++ expressions with `$pc`, `$insn`, `$bitfield{}`, `$reg{}`, `$csr{}`, `$batch`, `$nbatches` (§3) |
| External models | Plain header-only C++ classes, trace values as arguments, optional inline/fold hooks, start-time dependent resources (§4) |
| Meta-models | Constraints, early release, batch regions, signed node delays, first-batch-only edges (§5) |
| Semantics | Topological evaluation order, one getter call per function (per batch), deferred writes (§6.2) |
| Backend | `machv_jit` with interpreter and libgccjit code paths (§6) |
| Backend | `etiss_new`: the `machv_jit` scheduling functions in ETISS/SoftwareEvalLib, identical estimates (§9) |
| Restored | Upstream ETISS backends, viewers, monitor extractor, behind `-c`/`-m`/`-i`; they don't support the additions (§9) |

---

## 2. Language additions

All additions are backwards compatible: existing descriptions parse
unchanged. The grammar is `frontends/corePerfDsl/CorePerfDSL.g4`. The parser
in `parser_gen/` is generated with ANTLR 4.9.3:

```sh
cd tools/M2-ISA-R-Perf/m2isar_perf/frontends/corePerfDsl
../../../venv/bin/antlr4 -v 4.9.3 -o parser_gen -no-listener -visitor -Dlanguage=Python3 CorePerfDSL.g4
```

### 2.1 Batched pipelines

**Problem.** A vector instruction passes some pipeline sections several
times, e.g. once per register of an LMUL register group. The number of passes
is only known at run time, and the passes are pipelined behind each other.
Upstream could only describe one pass per instruction; the Vicuna2 model
therefore relied on a post-processing script (`compact-schedule.py`). The
script rewrote the generated C++ with regular expressions to insert a loop
(details in Appendix A).

**Syntax.** A new pipeline attribute names the trace value with the number
of batches:

```antlr
pipeline : name=ID ('[' attributes+=pipeline_attr (',' attributes+=pipeline_attr)* ']')?
           '(' (sequentialComponentList=pipeline_sequential | parallelComponentList=pipeline_parallel) ')';

pipeline_attr : 'blocks' ':' (...)
              | 'batched' ':' batchCount=traceValue_ref ;
```

A pipeline can now have several attributes; upstream allowed only one.

```
TraceValue {nBatches}

Pipeline V1 [batched: nBatches] (V1_Unpack_stg -> V1_LSU -> V1_Pack_stg)
Pipeline V2 [batched: nBatches] (V2_Unpack_stg -> V2_Subpipe -> V2_Pack_stg)
Pipeline Vector_Parallel_Unit_pipeline (V1 | V2)

TraceValueMapping {
  V_ALU_vv          : { nBatches = "Vicuna2::lmul($csr{0xC21})" },
  V_ALU_Widening_vv : { nBatches = "2 * Vicuna2::lmul($csr{0xC21})" }
}
```

The batched pipeline is called a *section*. The frontend checks these
restrictions:
- the pipeline is sequential (it may contain parallel sub-pipelines);
- batched pipelines are not nested;
- the first stage of a section does not contain sub-pipelines.

**Batch count.** The count trace value is mapped per instruction or group
like any trace value. An unmapped count, and a count of 0, mean one batch.
The count expression must not use `$batch` or `$nbatches`.

**Semantics.** Let *P* have the stages *s₁ … sₘ* and instruction *i* have
*n* batches *b = 0 … n − 1*. Every node of *P* (resources, microaction nodes,
stage nodes) exists once per batch, nodes outside *P* exist once.

| Rule | Constraint |
|---|---|
| B1 Entry of batch 0 | As without batches: the resources of *s₁* follow the stage before *P* (paper eq. 8/17). |
| B2 Entry of batch *b > 0* | The entry nodes of *s₁* start where batch *b − 1* completed *s₁*: `t_r^{i,b} ≥ t_{s₁}^{i,b−1} + d_r^{i,b}`. |
| B3 Batches act like instructions inside *P* | Cross-instruction constraints on a stage of *P* (eq. 10, 14–16, 20, 22) refer to batch *b − 1* of the same instruction, and for *b = 0* to the last batch of the previous instruction. The timing variables of *P* are written at the end of each batch. |
| B4 Exit | Stages after *P* and the end of the instruction follow the last batch. |
| B5 Models | In-connectors are read, out-connectors written and resource delays evaluated once per batch, in batch order, with the trace values of that batch (§3). |
| B6 Back-pressure into *P* | The stage before *P* sees the timing variable of *s₁*, i.e. the last batch of the previous instruction. |

The scheduling functions stay independent of the instruction order. The only
addition is a loop with a trip count that is known when the instruction
executes.

### 2.2 Early release

```antlr
stage_attr : 'capacity' ':' capacity=INT
           | 'output-buffer'
           | 'early-release' ':' release=INT ;
```

`Stage S [early-release: k] (...)` releases its predecessor *k* cycles before
it completes. The back-pressure constraint (eq. 10/14) becomes
`t_{s−}^i ≥ t_S^{j} − k`, saturating at 0. Example: the Vicuna2 dispatcher
frees the slot of its 4-entry queue 2 cycles before the instruction is ready
to unpack:

```
Stage { V_DISP_stg [early-release: 2] (uA_V_DISP_Dispatch, ...) }
```

**Out-of-order completion without a new attribute.** A unit that finishes out
of program order needs no extra language: a stage with sub-pipelines (the
paper's wrapper stage) keeps their stages apart, and a resource's out-connector
is written at the resource node, before the stage's in-order guard (eq. 22).
The Coral NPU RVV ROB (16 micro-op entries, written by the units in any order,
freed in order at retire):

```
Stage { V_RT_stg [capacity: 16] (uA_V_WB, ..., uA_V_RT, uA_V_RT_S) }
Pipeline V_exec (V_units -> V_RT_stg)
Stage V_ROB [capacity: 16, output-buffer] (V_exec)
Pipeline V_uops [batched: nBatches] (V_DP_stg -> V_ROB)
```

`uA_V_WB (V_WB -> Vd)` writes the register at the unit's end + 1 in any order;
`V_RT_stg` retires in order; the capacity of `V_ROB` holds `V_DP_stg` back
until the micro-op 16 before has retired. What the wrapper can't express stays
in a connector model (`VRobHead`): retire width (4 micro-ops per cycle needs a
delay-1 stage after the retire point, which would also delay what follows the
wrapper), and an entry held past the retire (stores, + 2). An earlier version
of the fork had an `out-of-order` stage attribute (no guard) instead; it
applied its capacity in push order, so it couldn't model the ROB itself.

### 2.3 Constraints

Additional constraints on the completion time of a stage, with an optional
offset:

```antlr
constraint_def  : 'Constraint' (constraint | '{' constraint (',' constraint)* '}');
constraint      : target=stage_ref '>=' term=constraint_term
                  ('when' conditions+=stage_ref (',' conditions+=stage_ref)*)? ;
constraint_term : (isPrev='prev' '(' prevStage=stage_ref ')' | ref=ID) (sign=('+'|'-') offset=INT)? ;
```

| Form | Meaning |
|---|---|
| `S >= prev(T) + n` | Stage *S* completes at least *n* cycles after the previous instruction (batch, inside a section) completed stage *T*. |
| `S >= T + n` | ... after stage *T* of the same instruction. *T* must not depend on *S*, otherwise the generator reports a cycle. |
| `S >= C + n` | ... after connector *C*, read from the connector model that drives it. |

Rules:
- **Offsets** can be negative; negative results saturate at 0.
- **Applicability:** a constraint applies to an instruction only if the
  instruction uses every stage the constraint names: *S*, *T* and the `when`
  stages. A stage counts as used if one of its microactions (or one of its
  sub-stages' microactions) is mapped to the instruction.
- **Variants:** a constraint belongs to a variant if its stages are part of
  the variant's pipeline. A connector term requires a connector model of the
  variant.

Example, the Vicuna2 dispatcher and the X-interface offload:

```
Constraint {
  V_DISP_stg >= prev(V_DISP_stg) + 1,      // in-order dispatch, one per cycle
  V_DISP_stg >= prev(V1_Pack_stg) + 2,     // only for V1 instructions (uses V1_Pack_stg)
  V_DISP_stg >= prev(V2_Unpack_stg) + 3,   // only for V2 instructions
  V_ID_stg >= ID_stg when V_IQ_stg,        // offloaded as it leaves scalar ID
  V_ID_stg >= WbFreeSignal - 1 when V_IQ_stg
}
```

The applicability rule selects the right dispatch constraint per pipeline
without listing instructions. `when V_IQ_stg` excludes `vset*`, which uses
`V_ID_stg` but not the vector queue.

### 2.4 Start-time dependent resources (no grammar change)

A resource with a dynamic delay is linked to a resource model. Its model
class can now implement `schedule(t, ready)` instead of `getDelay(t)`
(§4.2). The resource then completes at a time that depends on when it starts,
e.g. a write port shared by two pipelines that can be busy in a given cycle:

```
Resource { V2_Pack (vregWritePort), V1_Pack_Write (vregWritePort) }
ResourceModel vregWritePort ( link: "cv32e40x_vicuna2/external_models/VectorWritePort.hpp" trace: {vdSkip} )
```

### 2.5 What the additions replace

All rewrites of `compact-schedule.py` now have a direct expression in the
description:

| `compact-schedule.py` rewrite | Expressed as |
|---|---|
| Loop over the `V1`/`V2` section, `BATCH_COUNT` per group | `[batched: nBatches]` + mapping of `nBatches` |
| Batch-indexed register getters, widening `batch / 2`, indexed `getIndexVs2` | Trace values with `$batch` (§3) |
| Narrowing: write `vd[batch / 2]` on odd batches | `vd = "... + $batch / 2"`, `vdSkip = "$batch % 2 == 0"` |
| Per-batch delays `getDelay(batch, n)` | Trace values `batch = "$batch"`, `nb = "$nbatches"` |
| First batch after dispatch, batch *b* after unpack of *b − 1* | B1/B2 |
| Subpipe back-pressure only for batch 0 | LSU stages directly in the section (no wrapper stage, A.4) |
| Operand ready + unpack delay | Existing syntax: `({Vs1, Vs2} -> V2_Unpack_Fixed)` |
| Queue slot freed 2 cycles before dispatch | `early-release: 2` |
| `V_ID` after scalar ID, `WbFree − 1`; dispatch `+1`, `+2`, `+3` | `Constraint` |
| Shared register write port (`claimWritePort`) | Resource model with `schedule()` |
| Extra WAW delay of V2 results | Model logic (separate connector `VdV2`) |

---

## 3. Trace value expressions

In ETISS, trace values are captured by monitors with placeholders such as
`$bitfield{rs1}`, `$reg{...}` and `$pc`. In the fork, the description of a
`TraceValueMapping` is a C++ expression, evaluated by the generated code
**before the instruction executes**:

| Placeholder | Value |
|---|---|
| `$pc` | Address of the instruction |
| `$insn` | Raw instruction word |
| `$bitfield{f}` | Decoder field *f*, i.e. Mach-V's `extract_f(insn)`, with riscv-opcodes field names (`rs1`, `vd`, `bimm12hilo`, `jimm20`, `imm12`, `csr`, `simm5`, ...) |
| `$reg{e}` | Integer register *e* |
| `$csr{e}` | CSR *e* |
| `$batch` | Index of the current batch (0 outside a section) |
| `$nbatches` | Number of batches of the instruction (1 without a section) |

Anything else is plain C++. The helper `sext(value, bits)` is available, as are
functions in namespace `perf`, e.g. those of the model headers
(`Vicuna2::lmul(...)`), and the architectural state `cpu`. Examples:

```
brTarget  = "$pc + sext($bitfield{bimm12hilo}, 13)"
rs2_data  = "$reg{$bitfield{rs2}}"
vs1       = "$bitfield{vs1} + $batch / 2"
lsUnaligned = "Vicuna2::ls_unaligned_strided(cpu, $bitfield{rs1}, 2, $reg{$bitfield{rs2}}, 1)"
```

Unmapped trace values are 0. If an instruction gets several mappings for the
same trace value (e.g. from `[ALL]` and from groups), the last one wins.

**Static and dynamic values.** An expression without `$reg`, `$csr`, `$batch`,
`$nbatches` and `cpu` is *static*: it only depends on the instruction word and
its address. Static values are computed at translation time and become
constants in translated code. Dynamic values are evaluated at run time:
- `$reg{$bitfield{f}}` and `$csr{<number>}` as direct register/CSR loads;
- other expressions through a generated function
  `machv_perf_tv_<n>(cpu, insn, pc)`.

Descriptions that use `#include` or `#define` are run through `cpp -E -P -x c`.
`cpp` does not expand macros inside string literals, so expressions built from
macro arguments are stringized, e.g. `#define STR(...) STR_(__VA_ARGS__)`.

---

## 4. External models

### 4.1 Linking

A model's `link` is a header path relative to the model include directory
(Mach-V: `processor-models`, the parent of the description's directory). By
convention, `link: "<ns>/.../<Class>.hpp"` refers to the class
`perf::<ns>::<Class>`, which is default constructed: `<ns>` is the first
directory of the link, i.e. the model directory (`common`, `cv32e40p`,
`cv32e40x_vicuna2`), e.g. `cv32e40p/external_models/DividerModel.hpp` ->
`perf::cv32e40p::DividerModel`. The generated header
includes all model headers and holds one instance of each model in
`perf::State`.

### 4.2 Interface

Models are header-only classes without a base class. In particular they have
no `PerformanceModel*` parent, trace channel pointers or `getInstrIndex()`. Every
method receives the model's trace values (its `trace:` list) as a struct with
one `uint64_t` field per trace value; its type is a template parameter:

```cpp
namespace perf::common {
class StandardRegisterModel {
public:
  // Trace values: rs1, rs2, rd
  template <typename T> auto getXa(T const &t) -> uint64_t;              // in-connector  Xa
  template <typename T> auto setXd(T const &t, uint64_t time) -> void;   // out-connector Xd
};
}
```

| Model kind | Methods |
|---|---|
| Connector model | `get<Con>(t) -> uint64_t` for each `connectorOut`, `set<Con>(t, time)` for each `connectorIn` |
| Resource model | `getDelay(t) -> uint64_t`, **or** `schedule(t, ready) -> uint64_t` (completion time; start time dependent resources) |

Optional members let translated code avoid calls. They are used when all
trace values of the model are static for the instruction:

| Member | Effect |
|---|---|
| `<Con>_addr(t) -> uint64_t *` | `get<Con>` / `set<Con>` become a load/store at that (constant) address. Used by the register model, so register dependencies cost one load. |
| `static constexpr bool pure_delay = true` | `getDelay(t)` is evaluated at translation time and becomes a constant. |

The generator detects these with `requires` expressions, so models only
implement what they need.

### 4.3 Differences to the SoftwareEvalLib models

- Configuration is compile time (`VLEN` of the Mach-V build) instead of
  `getenv("VLEN")`.
- Behaviour that depended on calling order is gone. Example: upstream
  `StaticBranchPredictModel::getPc()` reset its branch flag, and was called
  twice per instruction. The port is side-effect free and resets the flag in
  `setPc_p()`.
- Batch logic moved into the description (§2.1). The Vicuna2 models read
  batch-specific register indices from their trace values instead of taking
  batch arguments.

---

## 5. Meta-model and transformation changes

### 5.1 Structural model (`meta_models/structural_model`)

| Class | Addition |
|---|---|
| `Pipeline` | `batchCount` (TraceValue or `None`), `isBatched()`, `getBatchedPipeline()` (itself or nearest batched ancestor) |
| `Stage` | `earlyRelease`, `getBatchedPipeline()`, `hasSubPipelines()` |
| `Constraint` (new) | `target`, `kind` (`STAGE`, `PREV`, `CONNECTOR`), `ref`, `offset`, `conditions`, `getStages()`, `appliesTo(instr)` |
| `Variant` | `constraints` |

The frontend (`Extractor`, `Dictionary`, `Builder`) extracts the new
attributes and constraints. It resolves a constraint's `ref` as a stage
first, then as a connector. It assigns constraints to the variants whose
pipeline contains their stages, and checks the restrictions of §2.1 and that
connector terms have a model.

### 5.2 Scheduling model (`meta_models/scheduling_model`)

| Class | Addition |
|---|---|
| `BatchRegion` (new) | Nodes of a section within a scheduling function: `pipelineName`, `countTraceValue`, `firstStageNode` |
| `SchedulingFunction` | `getBatchRegion()`, `getAllBatchRegions()` |
| `Node` | `batchRegion`, `batchEntry`; `delay` may be negative (saturating subtraction) |

### 5.3 SchedulingTransformer

`__createStageNodes()` is extended as follows:
- **Region membership.** Nodes created for a stage of a batched pipeline
  (stage, resource and microaction nodes, also of sub-stages) belong to the
  section's `BatchRegion`. The resource/microaction nodes of the first stage
  are marked as batch entry nodes.
- **Back-pressure** is created by `__backPressure()`:
  - With `early-release`, the edge to the stage's timing variable goes
    through an extra node with delay `−k`.
- **Constraints.** After the stage nodes of an instruction exist,
  `__applyConstraints()` adds each applicable constraint as an extra input of
  the target stage node:
  - a node edge (same-instruction stage);
  - a static in-edge (`prev`);
  - a dynamic in-edge (connector).

  Non-zero offsets go through an extra node with the offset as signed delay.
- **Stage nodes** are tracked by name, also when the completion node of a
  sub-pipeline is merged into its parent stage, so constraints can refer to
  any stage.

Everything else, the structural-to-scheduling transformation of the paper,
is unchanged.

---

## 6. The `machv_jit` backend

`backends/machv_jit/MachvJitGenerator.py`, invoked by `run.py`:

```sh
venv/bin/python m2isar_perf/run.py <description.corePerfDsl> -o <out> [--variant <name>] [--instr_dict <instr_dict.json>]
```

`--instr_dict` (riscv-opcodes `instr_dict.json` of the Mach-V decoder) is used
to warn about instruction names the decoder does not know. Instruction names
in descriptions follow riscv-opcodes, e.g. `vlseg2e8_v` instead of ETISS's
`vlsege8_v`.

### 6.1 Generated files

For one variant, `perf_model.hpp` contains:
- `perf::State`:
  - timing variables (`uint64_t`, or `TimingBuffer<N>` for stages with
    capacity *N*);
  - model instances;
  - `cycles()`;
  - the CSV trace header and `trace_row()`.
- One trace struct per model.
- Per scheduling function:
  - `sched_<F>(cpu, insn, pc)`: interpreter path, plain C++;
  - `emit_<F>(emitter, cpu, insn, pc)`: DBT path, emits libgccjit code.
- `function_index(InsnId)` (`consteval`): maps the decoder's instruction ids
  to functions; unmapped instructions get the default (`[?]`) function.
- `perf::on<InsnId>(cpu, jit, insn)`: the hook Mach-V's decoder calls before
  executing an instruction.

`perf_model.cpp` holds the `State` instance and the functions that
translated code calls through constant function pointers (declared in
`perf_model.hpp`, so `emit_<F>()` can take their address; nothing is called
by name or needs to be exported):
- model wrappers `machv_perf_<model>_<method>`;
- dynamic trace values `machv_perf_tv_<n>`;
- `machv_perf_sched_<F>` for functions with a batched section.

Instructions with identical scheduling functions (same graph and trace
expressions) share one function. For Vicuna2, 484 instructions use 86
functions.

### 6.2 Evaluation semantics

The ETISS backend visits nodes breadth first, and reads and writes timing
variables and connectors in that order. `machv_jit` defines the order
explicitly:

1. **Topological order.** Nodes are evaluated in a topological order of the
   scheduling graph, with the nodes of a section kept contiguous: the section
   is contracted to one node, then ordered internally.
2. **One getter call.** Each connector getter is called once per scheduling
   function, or once per batch inside a section, and its value is reused.
3. **Deferred writes.** Writes to timing variables and connector setters
   happen at the end of the function, or of the batch inside a section. Every
   read therefore sees the state the previous instruction (batch) left,
   independent of the node order.
4. **Signed delays.** A node with a negative delay computes
   `max(inputs) − k`, saturating at 0.

On all reference programs, these rules give exactly the results of the ETISS
backend (§8.3).

### 6.3 Interpreter code

Shortened output for `vadd.vv` (Vicuna2), with casts and most nodes left out:

```cpp
inline void sched_V_ALU_vv_65(CPU &cpu, Instruction insn, reg_t pc) {
  uint64_t batch = 0;
  uint64_t const nbatches = std::max<uint64_t>(1, Vicuna2::lmul(cpu.csrs[0xC21]));
  uint64_t tv_vs1 = extract_vs1(insn) + batch;           // batch dependent
  uint64_t const tv_vtype = cpu.csrs[0xC21];
  ...
  uint64_t const n24_V_DISP_stg = std::max<uint64_t>({n20_Dispatcher, ..., state.V_DISP_stg + 1, ...});
  uint64_t n25_V2_Unpack_Fixed = 0;  ...                  // section nodes, live across batches
  for (uint64_t b = 0; b < nbatches; ++b) {
    batch = b;  tv_vs1 = extract_vs1(insn) + batch;  t_vectorRegisterModel = {...};
    uint64_t const c_vectorRegisterModel_Vs1 = state.vectorRegisterModel.getVs1(t_vectorRegisterModel);
    n25_V2_Unpack_Fixed = complete(state.vectorFixedDelayV2, t_vectorFixedDelayV2,
        std::max<uint64_t>({(b == 0 ? n24_V_DISP_stg : n26_V2_Unpack_stg), c_..._Vs1, c_..._Vs2}));
    ...
    // Writes of this batch
    state.V2_Unpack_stg = n26_V2_Unpack_stg;  ...
  }
  // Deferred writes
  state.IF_stg = n8_IF_stg;  ...
}
```

`complete(model, t, ready)` calls `model.schedule(t, ready)` if the model
implements it, else returns `ready + model.getDelay(t)`.

### 6.4 DBT code

Mach-V translates an instruction while it executes it in the interpreter.
`perf::on<id>()` runs `sched_<F>()` for that execution and, while a block is
being recorded, calls `perf::arm_jit(jit, emit_<F>, insn, pc)`. That arms the
JIT's generic instruction hook (`GCCJIT::arm_instruction_hook()`), which
`GCCJIT::prelude()` runs when it creates the instruction's block. The model
code therefore sits at the start of the instruction's block, before its
semantics, and sees the register values before the instruction executes.

The JIT knows nothing about the performance model: it offers the instruction
hook and the state cache (§6.5), and `src/perf/emitter.cpp` uses both.

`emit_<F>()` uses `perf::Emitter` (`include/perf/emitter.hpp`):

| Emitter method | Emits |
|---|---|
| `constant(v)` | A `uint64_t` constant (static trace values, delays) |
| `load(addr)`, `store(addr, v)` | Access to a timing variable or model field at a fixed address, kept in a local of the block function (§6.5) |
| `push(buf, n, v)` | `TimingBuffer<n>::push` |
| `reg(r)`, `csr(c)` | Guest register/CSR value |
| `add(a, b)`, `sat_sub(v, k)`, `max({...})` | Max-plus arithmetic; `max` is branchless (`b ^ ((a ^ b) & -(a > b))`) |
| `local(v)` | Stores a value in a new local, so it is evaluated once and in order |
| `call(&fn, args[, touches])`, `call_void(&fn, ...)` | Call of a simulator function through a constant function pointer. `touches` names the memory the function may access (§6.5) |

Static trace values are constants, and models with `_addr`/`pure_delay`
(§4.2) are inlined. With the register model and the timing variables in
locals (§6.5), a scalar instruction's model is a short sequence of `cmov`s.
Functions with a batched section (or `$batch`) are emitted as one call of
`machv_perf_sched_<F>` (option (a) of Appendix A.3): vector instructions
already call into softvector, so the extra call costs little in comparison.

The interpreter and DBT paths must produce identical timing. This is checked
by running each program both ways (§8.3).

### 6.5 Model state in locals

**Problem.** Every instruction's timing depends on the timing of the
previous one: it reads the timing variables (and register ready times) the
previous instruction wrote. If these values go through memory, every
instruction pays a store-to-load round trip on that dependency chain, and the
host CPU cannot overlap consecutive guest instructions. A block function can
be entered at any of its instructions (a switch on the PC), so every
instruction start is a join point, and GCC cannot keep memory values in
registers across it on its own. Measured on embench `crc32` (Vicuna2, every
block compiled), dropping the stores of the timing variables made the
translated code 6× faster. That experiment computes wrong timing and removes
the dependency chain altogether, so it is an upper bound, but it showed that
the chain through memory, not the arithmetic, dominates.

**Design.** The JIT has a generic state cache, `gccjit::StateCache`
(`include/jit/gccjit/state_cache.hpp`), owned by every `GCCJIT`. It gives
every cached address a function-wide local (`value(addr)`).
`perf::Emitter::load()`/`store()` access these locals instead of memory. The
locals are SSA values for GCC, so they stay in registers across instruction
boundaries.
- **Entry.** The function's entry block (before the switch) loads every
  cached address into its local.
- **Exits.** Every exit (return, and the tail calls of other block functions)
  goes through a block that writes all cached values back.
- **Calls.** A call of a simulator function that may access cached state names
  that memory (`perf::Touches{begin, size}`). The emitter ends the current
  block, jumps to a write-back block for that range
  (`StateCache::store_block()`), emits the call in a block of its own, jumps
  to a reload block (`StateCache::load_block()`), and continues in a new
  block. The generator passes, per call:
  - model wrappers (`machv_perf_<model>_<method>`): the model object
    (`&state.<model>, sizeof(state.<model>)`), which contains the fields that
    `<Con>_addr()` exposes;
  - `machv_perf_sched_<F>` (batched sections): the whole `perf::State`;
  - dynamic trace values (`machv_perf_tv_<n>`): nothing, they read only the
    CPU.

  With `PERF_TRACE`, the trace call after each instruction syncs all of
  `perf::State`.
- **Finalize.** The set of cached addresses is only complete after the last
  instruction of the function was translated (a later instruction may cache
  an address that a call before it changes). The write-back and reload
  blocks are therefore created empty, and `StateCache::finalize()`, called at
  the end of `GCCJIT::finalize()`, adds their statements and terminates them.
  The entry loads are added there as well (`StateCache::load_all()`).
- **Entry block of an instruction.** With these blocks, the model code of an
  instruction spans several blocks. The instruction hook returns the block in
  which the instruction continues; `GCCJIT::prelude()` returns it to the
  translation, and the first block stays the jump target (`head_of()` in
  `postlude_*()`, `BlockInfo::block` vs. `exit_block`). Branch chaining
  terminates `exit_block`.

Without a performance model, nothing is cached: the write-back blocks in
front of the exits are empty jumps.

**Effect.** SIM MIPS with every block compiled (`-s -t 1`), Vicuna2, embench
with 10 runs per program:

| Program | Before | State in locals |
|---|---|---|
| `crc32` | 274–281 | 329–338 |
| `nettle-aes` | 199 | 246–247 |
| `picojpeg` | 179 | 220–234 |

Cycle counts are unchanged: identical to the interpreter on all embench
programs and riscv-tests, and the per-instruction timing traces of the 61
ETISS-linked reference ELFs (embench and the vector patterns) are identical
between JIT and interpreter, with and without `PERF_TRACE`.

The remaining cost is dominated by calls that are left in every scalar
instruction: `StaticBranchPredictModel` (`getPc`, `setPc_p`, `setPc_np`) and
`VectorUnitSignals` (`getWbFreeSignal`, ...) have no inline hook, because
their accessors are not a plain load/store (`getPc` selects between two
values, `setWbFreeSignal` stores `time + 1`). A call clobbers the
caller-saved registers, so the cached values around it are spilled to the
stack. Giving these two models `_addr` hooks that are not exact, to measure
the potential, made the translated code about 1.5× faster again (earlier
measurement, 1 run per program: `crc32` 307 → 469, `picojpeg` 115 → 174
SIM MIPS). A richer inline hook (e.g. an offset on stores, or a select) would
make it exact (§10).

**What did not help.** Rewriting the max-plus expressions at generation time
(expanding each value into `max(atom + offset)` over the state it reads,
dropping dominated terms, balanced `max` trees) keeps the values identical
and makes a standalone loop of the model 3× faster with the state in
registers. In the simulator it was slower: GCC reassociates `MAX_EXPR`
chains linearly, so the flattened expressions became longer chains, also
with `-fno-tree-reassoc`. The generator therefore still emits one value per
node.

---

## 7. Integration into Mach-V

| Part | Location |
|---|---|
| Build | `cmake/perf.cmake`: `cpp` preprocessing, generator run at build time, `MACHV_PERF` define, include directories |
| CMake options | `PERF_MODEL` (description, empty: off), `PERF_VARIANT`, `PERF_TRACE` |
| Build script | `scripts/tvbuild.sh --perf <model> [--perf-variant <v>] [--perf-trace] [--etiss-layout]` builds into `build-perf/` |
| Hook | `include/perf/perf.hpp`: `MACHV_PERF_HOOK(<insn>)` in every handler generated by `scripts/gen-decoder.py`, empty without `MACHV_PERF` |
| Instruction ids | `enum class InsnId` (prefix `i_`) in `include/decoder/instructions.hpp`, generated |
| Emitter | `include/perf/emitter.hpp`, `src/perf/emitter.cpp`: `perf::Emitter`, `perf::arm_jit()` (uses the JIT's instruction hook and `gccjit::StateCache`) |
| Helpers | `include/perf/timing.hpp`: `TimingBuffer`, `sext`, `sat_sub`, `complete` |
| Output | At exit: estimated cycles (`State::cycles()`: maximum of all timing variables) and CPI |
| Timing trace | With `PERF_TRACE`: the CSV file named by `MACHV_PERF_TRACE` gets the primary stages after each instruction, the same format as the ETISS estimator, plus a last column `PC` (decimal) for matching the trace against other simulators. A file name not ending in `.csv` gets a compact binary format instead (`include/perf/trace_format.hpp` in Mach-V: per instruction the PC delta, a mask of the changed stages and their deltas, as LEB128/ZigZag varints; ~9 B/instr for Vicuna2). The generator emits `State::trace_names`/`trace_values()` for it |
| Memory layout | `MEMORY_ROM_BASE`/`MEMORY_RAM_BASE` (`--etiss-layout`: `0x100000`/`0x200000`) to run ETISS-linked ELFs |

The performance model is optional: without `PERF_MODEL`, nothing of it is
compiled in, and the default build and `build/` are unaffected.

Generated scheduling functions are evaluated for every executed instruction.
With the Vicuna2 model on embench `crc32` (10 runs, every block compiled for
the DBT), the interpreter runs at about 230 MIPS (650 without the model) and
translated code at about 330 MIPS (5000 without the model, see §6.5).

---

## 8. Processor models and validation

### 8.1 Mach-V descriptions (`processor-models/`)

One directory per model, with its descriptions and its C++ models in
`external_models/`; models shared by several are in `common/`. In Mach-V,
`processor-models` may be a symlink (the calibration workspace keeps them).

| Description | Contents |
|---|---|
| `cv32e40p/CV32E40P.corePerfDsl` | Port of the CV32E40P description (models: `common/StandardRegisterModel`, `common/StaticBranchPredictModel`, `cv32e40p/external_models/Divider*`) |
| `cv32e40x_vicuna2/CV32E40X_Vicuna2.corePerfDsl` + `Vicuna2_Pipeline.corePerfDsl`, `Vicuna2_uAMapping.corePerfDsl` | Port of the calibrated CV32E40X + Vicuna2 description, VLEN of the Mach-V build (also uses the CV32E40P dividers) |

The ETISS originals are kept in the calibration workspace
(`~/projects/perf-est-v2/etiss-pe/code_gen/descriptions/core_perf_dsl`).

### 8.2 Vicuna2 port

Changes against the ETISS description:
- **Instruction groups.** riscv-opcodes names. Forms that ETISS decodes once
  for all NF are listed per NF (macros `NF_2_8`, `NF_WHOLE`).
- **Batches.** `V1`/`V2` are batched; the batch count and the batch-dependent
  register indices are trace values per group.
- **Operands.** The operands of a batch gate its unpack resource
  (`uA_V2_Unpack_Fixed_Vs12 ({Vs1, Vs2} -> V2_Unpack_Fixed)` etc.) instead of
  separate operand microactions.
- **Dispatcher and offload.** `early-release` and `Constraint` (§2.2, §2.3).
- **Models.**
  - `VectorRegisterModel` (RAW/WAW scoreboard) and `VectorUnitSignals`
    (scalar↔vector signals) replace `VectorBatchHandModel`.
  - The eight WAW connectors (`MaxVdGroupWide`, `...Nf`, `...Seg`, ...) are
    one connector plus the trace value `vdRegs`.
  - `VectorWritePort` implements the shared write port with `schedule()`.
- **Trace values computed by ETISS macros** (unaligned element addresses,
  inactive mask bits) are C++ functions in `cv32e40x_vicuna2/external_models/TraceValues.hpp`.

### 8.3 Validation

`scripts/perf-compare.py` compares Mach-V's timing trace with the trace of
the ETISS estimator (ETISS backend + `compact-schedule.py`, calibrated against
the Vicuna2 RTL). It compares the timing variable of every primary stage
after every instruction. Mach-V runs the unchanged ETISS ELFs
(`--etiss-layout`).

| Check | Result |
|---|---|
| 58 reference programs (calibration patterns, vector kernels, embench), interpreter | 58/58 identical |
| Same, DBT with every block compiled (`MACHV_COMPILE_THRESHOLD=1`) | 58/58 identical |
| 150 riscv-vector-tests, DBT vs. interpreter timing trace | identical |
| CV32E40P on embench, DBT vs. interpreter cycles | identical |

The reference contains one artifact of the script, which the port reproduces
on purpose. The script did not apply the X-interface offload rule to `vset*`,
because its text matching missed those lines. Applying the rule anyway
changes intermediate timing; in `nettle-aes` the next instruction's fetch
moves by 84 cycles. The port keeps the reference behaviour with
`when V_IQ_stg`. Whether `vset*` should be included is a calibration question
for the RTL.

---

## 9. Upstream backends and `etiss_new`

Without a backend flag, `run.py` runs `machv_jit` (as before). The upstream
backends are back, unchanged, behind flags (they need `mako` and `graphviz`):

| Flag | Backend | Upstream purpose |
|---|---|---|
| `-c` | `backends/estimator_generator` (+ `estimator_gen`, `metaMathModel`, `common`) | ETISS performance estimator code |
| `-m` | `backends/monitor_extractor` | Monitor description for ETISS trace channels (input of M2-ISA-R `trace_gen`) |
| `-i` | `backends/schedule_viewer` (+ `structure_viewer`, `graph_printer`) | Documentation/graph output |

They implement none of §2/§3 (no batch loop, no constraint or early-release
nodes, trace values are buffered per block instead of evaluated on the state
before the instruction), so they don't compile for the current descriptions.

`--etiss_new` (`backends/etiss_new`) brings the current semantics to ETISS:

- The scheduling functions are `FunctionGen.gen_sched()` of `machv_jit`, the
  same text as Mach-V's interpreter functions, with the same model headers.
- A SoftwareEvalLib monitor variant inserts a call of
  `etissnew_<V>_on(cpu, fn, insn, pc)` before every instruction of a
  translated block. `fn` is decoded at translation time from the instruction
  word with the `(mask, match)` table of `--instr_dict` (all decoder entries,
  most specific mask first), so ETISS instruction names don't matter.
- An adapter `CPU` exposes the ETISS architecture struct (`--etiss_arch`) as
  `registers`, `csrs` and `v_registers`; models that take the CPU are templates
  on its type. `VLEN` (`--vlen`) is checked against `vlenb` at the start.
- The backend variant is a stub for the factories; `getCycleCount()` prints
  `[Perf] Estimated cycles`. `MACHV_PERF_TRACE` writes the Mach-V timing trace.
- `--etiss_deploy <SoftwareEvalLib>` runs SoftwareEvalLib's deploy scripts
  (which update the factories), then writes the variant CMakeLists (model
  source compiled as C++23 with the Mach-V and model include directories) and
  the model headers.

Validation (workspace `etiss_comparison/compare_machv.sh`): cycles and the
binary timing trace equal Mach-V's for every simple pattern, Embench and
nn-tflm program. Programs whose instruction stream differs on ETISS (functional
errors of the ETISS vector implementation) differ from the first diverging PC
on, with identical records before it.

`CorePerfDSLListener.py` (unused generated listener) stays removed.

---

## 10. Limitations and open points

- **One section per function.** A scheduling function may contain at most one
  batched section, and sections cannot be nested.
- **JIT loops.** Functions with a section are called from translated code, not
  inlined. Emitting the loop as libgccjit blocks is possible if it becomes
  important. The instruction hook already supports model code that spans
  several blocks (§6.5).
- **Models without inline hooks.** Connector models whose accessors are not a
  plain load/store (`StaticBranchPredictModel`, `VectorUnitSignals`) are
  called from translated code for every instruction, which is now the main
  cost of the DBT path (§6.5). An inline hook beyond `<Con>_addr()` (store
  with offset, select on a model field) would remove these calls.
- **Applicability by usage.** Constraints apply by stage usage (`when`). There
  is no way to restrict a constraint to instruction groups directly.
- **Same-instruction constraints and cycles.** A constraint `S >= T` must not
  create a cycle (`T` depending on `S`); the generator reports cycles as
  errors.
- **Out-of-order effects.** As in the paper, effects that are not visible in
  the executed instruction stream are not modelled. Examples: wrong-path
  fetches, and out-of-order completion beyond what capacities and output
  buffers express.
- **Skipped stages in a sequence.** If a pipeline is `A -> B -> C` and an
  instruction uses `A` and `C` but not `B`, the instruction's `C` no longer
  waits for its `A`. On the Coral NPU, a zero-delay compare marker between
  `V_ALU_stg` and `V_ALU2_stg` made every other ALU op skip the ALU latency
  (total ASD 946 → 7653). Workaround: put marker stages in a parallel branch
  (`V_ALU_p | V_CMP_stg | ...`). Fix: chain over unused stages, or reject such
  a mapping.
- **Other models.** Only CV32E40P and CV32E40X + Vicuna2 are ported. CVA6
  needs its cache and branch prediction models ported.

### 10.1 Out-of-order cores: findings of [Sch26]

[Sch26] tried to model an out-of-order core (SoomRV) and a textbook
out-of-order core with CorePerfDSL and the ETISS estimator. Its findings that
apply here:

- **The per-instruction algebraic functions can't see later instructions.**
  An instruction's times depend only on earlier instructions. When a later
  instruction takes a unit first (out-of-order issue from a shared issue
  buffer), the earlier one's times are wrong. Reported limits: no overtaking
  on a single path, no shared resources between microactions, no dynamic
  choice of the unit, no issue buffers.
- **Speculative estimation** (its §5.2) keeps the algebraic functions and
  removes the in-order guard (eq. 22) in the out-of-order section. It defines
  three parts:
  - in-order buffers (what the generator already does);
  - an issue buffer whose exit an external scheduler decides, with a
    min-replace buffer instead of a FIFO;
  - "pass-through" stages that keep no state between instructions.

  Removing the guard without the issue buffer goes wrong, as the thesis
  shows: an older instruction blocked by a
  younger one (two divisions on a blocking divider) gets too early a time,
  which nothing corrects later. External models that track state (register
  model) see the same wrong order.
- **List scheduling** (its §5.3) builds a dependency graph of stages and
  resources per instruction and schedules it cycle by cycle, with priority by
  operand readiness. It handles overtaking but is much slower, and works
  against the DBT path (§6), so it isn't pursued here.
- **Error metric.** Its "average absolute cycle error per instruction" is the
  ASD per instruction of the regression (`scripts/calib/regress.py`).

What this means for the cores modelled here: in the Coral NPU RVV backend,
every reservation station issues in order (FIFOs) and the units only overlap
as parallel pipelines. The per-instruction functions, the 16-entry ROB as a
wrapper stage (§2.2) and connector models for the rest (retire width, store
entries, head-of-ROB gate: `VRobHead`) are enough for it. A core with a shared out-of-order issue buffer
would need the issue buffer of §5.2.2 or list scheduling.

[Sch26]: H. Schnirzer, *Extending a Fast Performance Estimation Approach for
Out-of-order Processors*, diploma thesis, TU Wien, March 2026.

---

## Appendix A: Design of batched sections

This appendix keeps the design rationale of batched sections (formerly
`perf-batched-sections.md`). §2.1 is the reference for the syntax and the
semantics (rules B1–B6), §5.3 and §6 for the implementation.

### A.1 What `compact-schedule.py` did

CorePerfDSL describes one pass per instruction. The scheduling model was
therefore generated for a single batch, and `compact-schedule.py`
(`~/projects/perf-est-v2/scripts/`) rewrote the generated C++ with regular
expressions: it wrapped the `V[12]_Unpack … V[12]_Pack` section in a loop
and patched the register getters, delays and back-pressure. The script
depended on the exact text of the ETISS backend and on the names of stages,
models and groups (`BATCH_COUNT`, `GROUP_BATCH_GETTERS`, …), and neither the
language nor the meta-models could see its rewrites.

| `compact-schedule.py` | Batch concept? | Now |
|---|---|---|
| Loop over the section `V[12]_Unpack_stg` … `V[12]_Pack_stg` | yes | `[batched: …]` pipeline attribute |
| `BATCH_COUNT` per group (`getLmul()`, `getLoadStoreEmul()`, …) | yes | Count trace value, mapped per group |
| `getVs1()` → `getVs1(batch_i)`, widening `batch_i / 2`, indexed `getIndexVs2` | yes | Trace values with `$batch` |
| Narrowing: `setVd(batch_i / 2)` on odd batches only | yes | Trace values with `$batch` |
| `getDelay(batch_i, n_batches)` of `PER_BATCH_DELAY_MODELS` | yes | `$batch` / `$nbatches` as trace values of the model |
| Batch 0 starts after `V_DISP_stg`, batch *b* after unpack of *b − 1* | yes | B1, B2 |
| Subpipe back-pressure only for batch 0 | partly | Not needed (A.4) |
| Operand ready + unpack delay | no | Existing syntax: `(Vs1 -> V2_Unpack_Fixed)` |
| Dispatch offsets, queue freed early, X-interface offload | no | `Constraint`, `early-release` (§2.2, §2.3) |
| `WAW_EXTRA_DELAY`, `claimWritePort` | no | Model logic, resource model with `schedule()` (§2.4) |
| Group functions, deduplication | no | `machv_jit` deduplicates functions |

### A.2 Design choices

- **Count as a trace value.** The batch count is an ordinary trace value, so
  groups that share a pipeline can have different counts. Helper functions
  (`Vicuna2::lmul()` etc.) replace the getters of `VectorBatchHandModel`. A
  count of 0 counts as 1, because Vicuna2 also runs one batch for `vl = 0`.
- **Batch-dependent trace values instead of batch arguments.** Register-group
  mapping and per-batch delays moved from the models and the script into the
  description. The models got simpler: `getVs1(t)` returns the time of
  register `t.vs1`, without batch logic. In ETISS, trace values are captured
  once per instruction by monitors, so there a batch-dependent expression
  would have to be a *derived* trace value evaluated by the estimator. Mach-V
  evaluates all expressions in the estimator, so it has no such restriction.
- **Order independence.** Batches behave like instructions inside the
  section (B3), so scheduling functions stay independent of the instruction
  order, which the approach relies on (Section III-A of the paper). The only
  addition is a loop with a trip count known when the instruction executes.

### A.3 JIT: alternatives

- (a) **Chosen.** Emit a function with a section as a call of the generated
  `machv_perf_sched_<F>`, which runs the loop in C++. Vector instructions are
  already calls into softvector, so the extra call is cheap in comparison.
- (b) Emit the loop as libgccjit blocks, if profiling shows a need. The
  instruction's entry block must stay the jump target of the switch dispatch
  on the PC; the instruction hook supports this (§6.5).

### A.4 Wrapper stages in a section: `V1_Subpipe`

Under B3, batch *b > 0* of a V1 instruction waited until batch *b − 1* had
left the `V1_Subpipe` stage, which wrapped the whole LSU pipeline (capacity 1),
and the batches ran one after another. The script removed that constraint, and
the fork first did the same with a rule B3′ (a wrapper stage holds back only
batch 0). The Vicuna2 description now puts the LSU pipeline directly into the
section (`V1_Unpack_stg -> V1_LSU -> V1_Pack_stg`), with identical results
(regression and nn-tflm), and B3′ is gone. A wrapper stage in a section now
follows B3 like any stage: its capacity counts batches. The Coral NPU uses this
for its 16-entry ROB (§2.2).

### A.5 Open questions

- Is the count of 1 for `vl = 0` right for every group, e.g. stores?
- Should a batch be able to enter the first stage before the previous batch
  has completed it? That would need a capacity on the first stage; under B3,
  cross-batch constraints use eq. 14, so `capacity` should cover it.
- Is `$batch`-dependent mapping enough for all groups (`vrgather`, slides,
  `vcompress`), or does any of them need a per-batch count, i.e. a section
  within a section? Nesting is excluded for now.
