#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Backend for the Mach-V simulator (interpreter + libgccjit DBT).

Generates, for one variant, a header perf_model.hpp and a source perf_model.cpp
containing
  - perf::State: the timing variables and the external models,
  - per scheduling function (deduplicated across instructions):
      sched_<F>(): the max-plus scheduling function for the interpreter,
      emit_<F>():  emits the same function as libgccjit code into the block of
                   a translated instruction (see include/perf/emitter.hpp in
                   Mach-V). Functions with a batched section are emitted as a
                   call of sched_<F>().
  - perf::on<InsnId>(): the per-instruction hook called by the decoder,
  - wrappers of model methods and dynamic trace values, which translated code
    calls through constant function pointers (declared in the header, so the
    emit_<F>() functions can take their address). Translated code keeps the
    model state in locals (Mach-V's gccjit::StateCache), so every call that
    may access it passes the memory it touches: the model object for model
    wrappers, perf::State for sched wrappers.

Semantics, compared to the ETISS estimator backend:
  - Nodes are evaluated in topological order (not breadth first).
  - Each connector getter is called once per scheduling function (per batch
    inside a batched section).
  - All writes (timing variables, connector setters) are deferred to the end
    of the scheduling function (of the batch, inside a batched section), so
    every read sees the state left by the previous instruction (batch).
  - Batched sections (CHANGES.md §2.1): the nodes of a
    batched pipeline are evaluated once per batch, in a loop.
  - Negative node delays (constraint offsets, early-release) subtract,
    saturating at 0.

Trace value expressions (TraceValueMapping) use these placeholders:
  $pc            address of the instruction
  $insn          raw instruction word
  $bitfield{f}   decoder field f (Mach-V extract_<f>(), riscv-opcodes names)
  $reg{e}        integer register e (value before the instruction executes)
  $csr{e}        CSR e
  $batch         index of the current batch (0 outside a batched section)
  $nbatches      number of batches of the instruction (1 without a section)
Plain C++ is allowed in between (sext(value, bits) is provided, and functions
in namespace perf, e.g. of the model headers). An expression without $reg,
$csr, $batch, $nbatches and cpu is static: it is evaluated at translation time
and becomes a constant in translated code.

External models are plain C++ classes (see Mach-V's processor-models). A
model `link` "<ns>/.../<Class>.hpp" (relative to the model include directory)
refers to class perf::<ns>::<Class>, constructed without arguments: <ns> is the
first directory of the link, e.g. "common/StandardRegisterModel.hpp" or
"cv32e40p/external_models/DividerModel.hpp". All methods receive the model's trace values as
a struct (fields named after the trace values, unmapped ones are 0):
  connector model: auto get<Con>(T const &t) -> uint64_t
                   auto set<Con>(T const &t, uint64_t time) -> void
  resource model:  auto getDelay(T const &t) -> uint64_t
               or  auto schedule(T const &t, uint64_t ready) -> uint64_t
                   (completion time, for start time dependent resources)
Optional, for inline translated code when all trace values of the model are
static for an instruction:
  auto <Con>_addr(T const &t) -> uint64_t *   get/set are a load/store there
  static constexpr bool pure_delay = true;    getDelay is evaluated at
                                              translation time
"""

import json
import pathlib
import re
from collections import OrderedDict

from meta_models.scheduling_model.SchedulingModel import DynamicEdge, StaticEdge

DEFAULT_INSTR_NAME = "_def"


# ---------------------------------------------------------------------------
# Trace value expressions
# ---------------------------------------------------------------------------


def _find_brace_end(text: str, start: int) -> int:
    """Index of the '}' matching the '{' at text[start]."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise RuntimeError(f"Unbalanced braces in trace value expression: {text}")


def translate_expr(expr: str) -> str:
    """Translate a trace value expression to C++ (see module doc)."""
    out = []
    i = 0
    while i < len(expr):
        m = re.match(r"\$(pc|insn|batch|nbatches)\b", expr[i:])
        if m:
            name = m.group(1)
            out.append({"pc": "static_cast<uint64_t>(pc)", "insn": "static_cast<uint64_t>(insn)"}.get(name, name))
            i += m.end()
            continue
        m = re.match(r"\$(bitfield|reg|csr)\{", expr[i:])
        if m:
            kind = m.group(1)
            open_idx = i + m.end() - 1
            close_idx = _find_brace_end(expr, open_idx)
            inner = expr[open_idx + 1 : close_idx]
            if kind == "bitfield":
                out.append(f"static_cast<uint64_t>(extract_{inner.strip()}(insn))")
            elif kind == "reg":
                out.append(f"static_cast<uint64_t>(cpu.registers[{translate_expr(inner)}])")
            else:
                out.append(f"static_cast<uint64_t>(cpu.csrs[{translate_expr(inner)}])")
            i = close_idx + 1
            continue
        if expr[i] == "$":
            raise RuntimeError(f"Unknown placeholder in trace value expression: {expr}")
        out.append(expr[i])
        i += 1
    return "".join(out)


def uses_batch(expr) -> bool:
    return expr is not None and re.search(r"\$(batch|nbatches)\b", expr) is not None


def is_static_expr(expr: str) -> bool:
    return not re.search(r"\$reg\{|\$csr\{|\$batch\b|\$nbatches\b|\bcpu\b", expr)


def direct_reg_field(expr: str):
    """Field name if expr is exactly $reg{$bitfield{f}}, else None."""
    m = re.fullmatch(r"\s*\$reg\{\s*\$bitfield\{(\w+)\}\s*\}\s*", expr)
    return m.group(1) if m else None


def direct_csr(expr: str):
    """CSR number if expr is exactly $csr{<int>}, else None."""
    m = re.fullmatch(r"\s*\$csr\{\s*(0x[0-9a-fA-F]+|\d+)\s*\}\s*", expr)
    return int(m.group(1), 0) if m else None


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class Model:
    """External model as seen by the generated code."""

    def __init__(self, ext_model):
        self.name = ext_model.name
        self.link = ext_model.link
        self.trace_values = list(ext_model.getAllTraceValues())
        parts = pathlib.PurePosixPath(self.link)
        # perf::<first directory>::<file name>
        self.cpp_class = f"perf::{parts.parts[0]}::{parts.stem}"
        self.trace_struct = f"{self.name}_Trace"
        # Used methods: name -> "get" | "set" | "complete"
        self.methods = OrderedDict()


class FunctionGen:
    """Generates the interpreter and JIT code of one scheduling function."""

    def __init__(self, gen, sched_func, trace_exprs):
        self.gen = gen
        self.func = sched_func
        # Trace value name -> expression (as written in the description)
        self.trace_exprs = trace_exprs
        self.var_names = {}
        self.used_models = OrderedDict()
        regions = sched_func.getAllBatchRegions()
        if len(regions) > 1:
            raise RuntimeError(
                f"Scheduling function {sched_func.name} uses more than one batched section "
                f"({', '.join(r.pipelineName for r in regions)}), which is not supported"
            )
        self.region = regions[0] if regions else None
        self.order = self.ordered_nodes()
        self.collect_models()

    # --- Graph ---

    def in_region(self, node):
        return self.region is not None and node.batchRegion is self.region

    def ordered_nodes(self):
        """Topological order, with the nodes of the batched section contiguous."""
        nodes = self.func.getAllNodes()

        def kahn(subset, key, preds):
            indeg = {}
            for n in subset:
                indeg[key(n)] = indeg.get(key(n), 0)
            succs = {k: [] for k in indeg}
            for n in subset:
                for p in preds(n):
                    if key(p) != key(n) and key(n) not in succs.get(key(p), [key(n)]):
                        succs[key(p)].append(key(n))
                        indeg[key(n)] += 1
            ready = [k for k in indeg if indeg[k] == 0]
            order = []
            while ready:
                k = ready.pop(0)
                order.append(k)
                for s in succs[k]:
                    indeg[s] -= 1
                    if indeg[s] == 0:
                        ready.append(s)
            if len(order) != len(indeg):
                raise RuntimeError(f"Scheduling function {self.func.name} has a cycle")
            return order

        by_id = {id(n): n for n in nodes}
        region_ids = [id(n) for n in nodes if self.in_region(n)]
        # Contracted graph: the batched section is a single node "R"
        key = lambda n: "R" if self.in_region(n) else id(n)
        outer = kahn(nodes, key, lambda n: n.getAllInNodes())
        inner = kahn(
            [by_id[i] for i in region_ids],
            id,
            lambda n: [p for p in n.getAllInNodes() if self.in_region(p)],
        )
        order = []
        for k in outer:
            if k == "R":
                order.extend(by_id[i] for i in inner)
            else:
                order.append(by_id[k])
        for idx, node in enumerate(order):
            self.var_names[id(node)] = f"n{idx}_{re.sub(r'[^A-Za-z0-9_]', '_', node.name)}"
        return order

    def node_var(self, node):
        return self.var_names[id(node)]

    def model(self, ext_model):
        model = self.gen.models[ext_model.name]
        self.used_models[model.name] = model
        return model

    def collect_models(self):
        for node in self.order:
            if node.hasDynamicDelay():
                self.model(node.getResourceModel()).methods["complete"] = "complete"
            for edge in node.getAllInEdges():
                if isinstance(edge, DynamicEdge):
                    self.model(edge.getConnectorModel()).methods[f"get{edge.name}"] = "get"
            for edge in node.getAllOutEdges():
                if isinstance(edge, DynamicEdge):
                    self.model(edge.getConnectorModel()).methods[f"set{edge.name}"] = "set"

    def used_trace_values(self):
        names = []
        for model in self.used_models.values():
            for tv in model.trace_values:
                if tv not in names:
                    names.append(tv)
        return names

    def trace_expr(self, tv):
        return self.trace_exprs.get(tv)

    def model_all_static(self, model):
        return all(
            self.trace_expr(tv) is None or is_static_expr(self.trace_expr(tv))
            for tv in model.trace_values
        )

    def model_batch_dependent(self, model):
        return any(uses_batch(self.trace_expr(tv)) for tv in model.trace_values)

    def needs_call(self):
        """Translated code calls sched_<F>() instead of emitting it inline."""
        return self.region is not None or any(uses_batch(self.trace_expr(tv)) for tv in self.used_trace_values())

    # --- Interpreter ---

    def gen_sched(self, cpp_name):
        lines = [f"inline void sched_{cpp_name}([[maybe_unused]] CPU &cpu, [[maybe_unused]] Instruction insn, [[maybe_unused]] reg_t pc) {{"]
        uses_batch_values = any(uses_batch(self.trace_expr(tv)) for tv in self.used_trace_values())
        if self.region is not None or uses_batch_values:
            lines.append("  [[maybe_unused]] uint64_t batch = 0;")
            if self.region is not None:
                count = self.trace_expr(self.region.countTraceValue)
                if uses_batch(count):
                    raise RuntimeError(f"Batch count {self.region.countTraceValue} of {self.func.name} must not depend on $batch/$nbatches")
                value = translate_expr(count) if count is not None else "1"
                lines.append(f"  [[maybe_unused]] uint64_t const nbatches = std::max<uint64_t>(1, {value});")
            else:
                lines.append("  [[maybe_unused]] uint64_t const nbatches = 1;")

        batch_tvs = []
        for tv in self.used_trace_values():
            expr = self.trace_expr(tv)
            value = translate_expr(expr) if expr is not None else "0"
            if uses_batch(expr) and self.region is not None:
                batch_tvs.append((tv, value))
                lines.append(f"  uint64_t tv_{tv} = {value};")
            else:
                lines.append(f"  uint64_t const tv_{tv} = {value};")
        batch_models = []
        for model in self.used_models.values():
            fields = ", ".join(f"tv_{tv}" for tv in model.trace_values)
            if self.region is not None and self.model_batch_dependent(model):
                batch_models.append((model, fields))
                lines.append(f"  {model.trace_struct} t_{model.name}{{{fields}}};")
            else:
                lines.append(f"  {model.trace_struct} const t_{model.name}{{{fields}}};")

        getters = {}
        writes = []
        region_writes = []
        region_open = False

        def open_region():
            lines.append(f"  // Batched section {self.region.pipelineName}")
            for node in self.order:
                if self.in_region(node):
                    lines.append(f"  uint64_t {self.node_var(node)} = 0;")
            lines.append("  for (uint64_t b = 0; b < nbatches; ++b) {")
            lines.append("    batch = b;")
            for tv, value in batch_tvs:
                lines.append(f"    tv_{tv} = {value};")
            for model, fields in batch_models:
                lines.append(f"    t_{model.name} = {{{fields}}};")

        def close_region():
            if region_writes:
                lines.append("    // Writes of this batch")
            for edge, var in region_writes:
                lines.append("  " + self.write_line(edge, var))
            lines.append("  }")

        for node in self.order:
            inside = self.in_region(node)
            if inside and not region_open:
                open_region()
                region_open = True
            elif not inside and region_open:
                close_region()
                region_open = False
            indent = "    " if inside else "  "

            inputs = []
            for in_node in node.getAllInNodes():
                var = self.node_var(in_node)
                if inside and node.batchEntry and not self.in_region(in_node):
                    # Batch b > 0 starts where batch b - 1 completed the first stage
                    var = f"(b == 0 ? {var} : {self.node_var(self.region.firstStageNode)})"
                inputs.append(var)
            for edge in node.getAllInEdges():
                if isinstance(edge, StaticEdge):
                    value = self.gen.read_tvar(edge.getTimingVariable(), edge.depth)
                    inputs.append(value)
                else:
                    model = self.gen.models[edge.getConnectorModel().name]
                    key = (model.name, edge.name, inside)
                    if key not in getters:
                        getters[key] = f"c_{model.name}_{edge.name}"
                        lines.append(
                            f"{indent}uint64_t const {getters[key]} = state.{model.name}.get{edge.name}(t_{model.name});"
                        )
                    inputs.append(getters[key])
            if not inputs:
                value = "uint64_t{0}"
            elif len(inputs) == 1:
                value = inputs[0]
            else:
                value = f"std::max<uint64_t>({{{', '.join(inputs)}}})"
            if node.hasDynamicDelay():
                model = node.getResourceModel().name
                value = f"complete(state.{model}, t_{model}, {value})"
            elif node.getDelay() > 0:
                value = f"{value} + {node.getDelay()}"
            elif node.getDelay() < 0:
                value = f"sat_sub({value}, {-node.getDelay()})"
            var = self.node_var(node)
            if inside:
                lines.append(f"{indent}{var} = {value}; // {node.name}")
            else:
                lines.append(f"{indent}uint64_t const {var} = {value}; // {node.name}")
            for edge in node.getAllOutEdges():
                (region_writes if inside else writes).append((edge, var))
        if region_open:
            close_region()

        if writes:
            lines.append("  // Deferred writes")
        for edge, var in writes:
            lines.append(self.write_line(edge, var))
        lines.append("}")
        return "\n".join(lines)

    def write_line(self, edge, var):
        if isinstance(edge, StaticEdge):
            return f"  {self.gen.write_tvar(edge.getTimingVariable(), var)};"
        model = edge.getConnectorModel().name
        return f"  state.{model}.set{edge.name}(t_{model}, {var});"

    # --- JIT ---

    def gen_emit(self, cpp_name):
        # A template, so the requires-expressions on the models are dependent
        # (discarded if constexpr branches are not checked)
        lines = [
            "template <typename S = State>",
            f"inline void emit_{cpp_name}([[maybe_unused]] Emitter &e, [[maybe_unused]] CPU &cpu, [[maybe_unused]] Instruction insn, [[maybe_unused]] reg_t pc) {{",
            "  [[maybe_unused]] S &st = state;",
        ]
        if self.needs_call():
            lines.append(
                f'  e.call_void(&{self.gen.sched_wrapper_name(cpp_name)}, {{e.ptr(&cpu), e.constant(insn), e.constant(pc)}}, {{&st, sizeof(st)}});'
            )
            lines.append("}")
            return "\n".join(lines)

        for tv in self.used_trace_values():
            expr = self.trace_expr(tv)
            if expr is None:
                lines.append(f"  uint64_t const tv_{tv} = 0;")
                lines.append(f"  auto *const r_{tv} = e.constant(0);")
            elif is_static_expr(expr):
                lines.append(f"  uint64_t const tv_{tv} = {translate_expr(expr)};")
                lines.append(f"  auto *const r_{tv} = e.constant(tv_{tv});")
            else:
                # Only used for inline accesses, which require static values
                lines.append(f"  uint64_t const tv_{tv} = 0;")
                field = direct_reg_field(expr)
                csr = direct_csr(expr)
                if field is not None:
                    rv = f"e.reg(extract_{field}(insn))"
                elif csr is not None:
                    rv = f"e.csr({csr})"
                else:
                    fn = self.gen.dynamic_trace_fn(expr)
                    rv = f'e.call(&{fn}, {{e.ptr(&cpu), e.constant(insn), e.constant(pc)}})'
                lines.append(f"  auto *const r_{tv} = e.local({rv});")
        for model in self.used_models.values():
            fields = ", ".join(f"tv_{tv}" for tv in model.trace_values)
            lines.append(f"  [[maybe_unused]] {model.trace_struct} const t_{model.name}{{{fields}}};")

        def args(model, extra=None):
            items = ([extra] if extra else []) + [f"r_{tv}" for tv in model.trace_values]
            return "{" + ", ".join(items) + "}"

        def touches(model):
            # The wrapper may access the model, whose fields with <Con>_addr()
            # translated code keeps in locals (perf::Touches)
            return f"{{&state.{model.name}, sizeof(state.{model.name})}}"

        getters = {}
        writes = []
        for node in self.order:
            inputs = []
            for in_node in node.getAllInNodes():
                inputs.append(self.node_var(in_node))
            for edge in node.getAllInEdges():
                if isinstance(edge, StaticEdge):
                    inputs.append(f"e.load(&{self.gen.read_tvar(edge.getTimingVariable(), edge.depth)})")
                else:
                    model = self.gen.models[edge.getConnectorModel().name]
                    key = (model.name, edge.name)
                    if key not in getters:
                        var = f"c_{model.name}_{edge.name}"
                        getters[key] = var
                        call = f'e.call(&{self.gen.wrapper_name(model, "get" + edge.name)}, {args(model)}, {touches(model)})'
                        if self.model_all_static(model):
                            lines.append(
                                f"  gcc_jit_rvalue *{var} = nullptr;\n"
                                f"  if constexpr (requires {{ state.{model.name}.{edge.name}_addr(t_{model.name}); }}) {{\n"
                                f"    {var} = e.local(e.load(state.{model.name}.{edge.name}_addr(t_{model.name})));\n"
                                f"  }} else {{\n"
                                f"    {var} = {call};\n"
                                f"  }}"
                            )
                        else:
                            lines.append(f"  auto *const {var} = {call};")
                    inputs.append(getters[key])
            if not inputs:
                value = "e.constant(0)"
            elif len(inputs) == 1:
                value = inputs[0]
            else:
                value = f"e.max({{{', '.join(inputs)}}})"
            if node.hasDynamicDelay():
                model = self.gen.models[node.getResourceModel().name]
                call = f'e.call(&{self.gen.wrapper_name(model, "complete")}, {args(model, value)}, {touches(model)})'
                if self.model_all_static(model):
                    value = (
                        f"[&]() -> gcc_jit_rvalue * {{ if constexpr (requires {{ requires decltype(state.{model.name})::pure_delay; }}) {{"
                        f" return e.add({value}, e.constant(state.{model.name}.getDelay(t_{model.name}))); }} else {{ return {call}; }} }}()"
                    )
                else:
                    value = call
            elif node.getDelay() > 0:
                value = f"e.add({value}, e.constant({node.getDelay()}))"
            elif node.getDelay() < 0:
                value = f"e.sat_sub({value}, {-node.getDelay()})"
            var = self.node_var(node)
            lines.append(f"  auto *const {var} = e.local({value}); // {node.name}")
            for edge in node.getAllOutEdges():
                writes.append((edge, var))

        for edge, var in writes:
            if isinstance(edge, StaticEdge):
                tvar = edge.getTimingVariable()
                if tvar.hasMultiElements():
                    lines.append(f"  e.push(state.{tvar.name}.v.data(), {tvar.getNumElements()}, {var});")
                else:
                    lines.append(f"  e.store(&state.{tvar.name}, {var});")
            else:
                model = self.gen.models[edge.getConnectorModel().name]
                call = f'e.call_void(&{self.gen.wrapper_name(model, "set" + edge.name)}, {args(model, var)}, {touches(model)});'
                if self.model_all_static(model):
                    lines.append(
                        f"  if constexpr (requires {{ state.{model.name}.{edge.name}_addr(t_{model.name}); }}) {{\n"
                        f"    e.store(state.{model.name}.{edge.name}_addr(t_{model.name}), {var});\n"
                        f"  }} else {{\n"
                        f"    {call}\n"
                        f"  }}"
                    )
                else:
                    lines.append(f"  {call}")
        lines.append("}")
        return "\n".join(lines).replace("state.", "st.")


class MachvJitGenerator:
    def __init__(self, instr_dict_path=None, variant_name=None):
        self.instr_names = None
        if instr_dict_path is not None:
            with open(instr_dict_path, "r", encoding="utf-8") as f:
                self.instr_names = set(json.load(f).keys())
        self.variant_name = variant_name

    def execute(self, sched_model, struct_model, out_dir):
        print()
        print("-- BACKEND: MACHV_JIT --")

        sched_variants = {v.name: v for v in sched_model.getAllVariants()}
        struct_variants = {v.name: v for v in struct_model.getAllVariants()}
        names = list(sched_variants)
        if self.variant_name is not None:
            if self.variant_name not in sched_variants:
                raise RuntimeError(f"Variant {self.variant_name} not found (available: {', '.join(names)})")
            names = [self.variant_name]
        for name in names:
            # A single variant is generated directly into out_dir
            variant_dir = pathlib.Path(out_dir) if len(names) == 1 else pathlib.Path(out_dir) / name
            variant_dir.mkdir(parents=True, exist_ok=True)
            print(f" > Generating Mach-V performance model for {name} in {variant_dir}")
            self.generate_variant(sched_variants[name], struct_variants[name], variant_dir)

    # --- Helpers used by FunctionGen ---

    def read_tvar(self, tvar, depth):
        if tvar.hasMultiElements():
            return f"state.{tvar.name}.v[{depth - 1}]"
        return f"state.{tvar.name}"

    def write_tvar(self, tvar, value):
        if tvar.hasMultiElements():
            return f"state.{tvar.name}.push({value})"
        return f"state.{tvar.name} = {value}"

    def wrapper_name(self, model, method):
        return f"machv_perf_{model.name}_{method}"

    def sched_wrapper_name(self, cpp_name):
        return f"machv_perf_sched_{cpp_name}"

    def dynamic_trace_fn(self, expr):
        cpp = translate_expr(expr)
        if cpp not in self.dynamic_exprs:
            self.dynamic_exprs[cpp] = f"machv_perf_tv_{len(self.dynamic_exprs)}"
        return self.dynamic_exprs[cpp]

    # --- Variant ---

    def generate_variant(self, sched_variant, struct_variant, out_dir):
        self.models = OrderedDict((m.name, Model(m)) for m in sched_variant.getAllExternalModels())
        self.dynamic_exprs = OrderedDict()

        instructions = {i.name: i for i in struct_variant.getAllInstructions()}

        # Deduplicate scheduling functions with identical code
        functions = OrderedDict()  # sched code -> (cpp_name, emit code, [instr names], needs call)
        for func in sched_variant.getAllSchedulingFunctions():
            instr = instructions[func.name]
            trace_exprs = {}
            for assign in instr.getTraceValueAssignments():
                trace_exprs[assign.getTraceValue().name] = assign.getDescription().strip('"')
            fgen = FunctionGen(self, func, trace_exprs)
            sched = fgen.gen_sched("@NAME@")
            if sched not in functions:
                cpp_name = self.function_name(instr, len(functions))
                functions[sched] = (cpp_name, fgen.gen_emit(cpp_name), [], fgen.needs_call())
            functions[sched][2].append(func.name)

        traced = [t for t in sched_variant.getAllTimingVariables() if t.isTraced()]
        header = self.gen_header(sched_variant, functions, traced)
        source = self.gen_source(sched_variant, functions)
        (pathlib.Path(out_dir) / "perf_model.hpp").write_text(header, encoding="utf-8")
        (pathlib.Path(out_dir) / "perf_model.cpp").write_text(source, encoding="utf-8")
        n_called = sum(1 for f in functions.values() if f[3])
        print(
            f" > {len(sched_variant.getAllSchedulingFunctions())} instructions, {len(functions)} scheduling functions"
            f" ({n_called} called from translated code)"
        )

    def function_name(self, instr, index):
        if instr.name == DEFAULT_INSTR_NAME:
            return "default_"
        base = instr.group[-1] if instr.group else instr.name
        return f"{re.sub(r'[^A-Za-z0-9_]', '_', base)}_{index}"

    def gen_header(self, variant, functions, traced):
        out = [
            "// AUTO-GENERATED by M2-ISA-R-Perf (backend machv_jit), do not edit.",
            f"// Variant: {variant.name}",
            "",
            "#pragma once",
            "",
            "#include <algorithm>",
            "#include <cstdint>",
            "#include <cstdio>",
            "#include <cpu/cpu.hpp>",
            "#include <decoder/decoder_util.hpp>",
            "#include <decoder/instructions.hpp>",
            "#include <perf/timing.hpp>",
            "#include <print>",
            "#ifdef MACHV_PERF_TRACE",
            "#include <array>",
            "#include <perf/trace_format.hpp>",
            "#endif",
        ]
        for model in self.models.values():
            out.append(f"#include <{model.link}>")
        out += [
            "#ifndef INTERPRETED",
            "#include <jit/gccjit/gccjit.hpp>",
            "#include <perf/emitter.hpp>",
            "#endif",
            "",
            "namespace perf {",
            "",
            f'inline constexpr char const *variant_name = "{variant.name}";',
            "",
        ]
        out += self.gen_state(variant, traced)
        out += [
            "};",
            "",
            "extern State state;",
            "",
            "#ifdef MACHV_PERF_TRACE",
            "// Timing trace output (include/perf/perf.hpp), nullptr: off",
            "inline std::FILE *trace_file = nullptr;",
            "// Binary format (perf/trace_format.hpp) instead of CSV",
            "inline bool trace_binary = false;",
            "inline trace::Writer<State::trace_count> trace_writer;",
            "inline auto trace_instruction(uint64_t const pc) -> void {",
            "  if (trace_file == nullptr) {",
            "    return;",
            "  }",
            "  if (trace_binary) {",
            "    trace_writer.record(trace_file, pc, state.trace_values());",
            "  } else {",
            "    state.trace_row(trace_file, pc);",
            "  }",
            "}",
            "#endif",
            "",
        ]

        out.append("// --- Scheduling functions (interpreter) ---")
        out.append("")
        for sched, (cpp_name, _, instrs, _) in functions.items():
            out.append(f"// {', '.join(instrs)}")
            out.append(sched.replace("@NAME@", cpp_name))
            out.append("")

        out.append("// Called by translated code through constant function pointers")
        for signature, _ in self.wrappers(functions):
            out.append(f"{signature};")
        out += ["", "#ifndef INTERPRETED", "", "// --- Scheduling functions (JIT) ---", ""]
        for _, (cpp_name, emit, _, _) in functions.items():
            out.append(emit)
            out.append("")
        out += ["#endif", ""]

        # Instruction -> scheduling function
        default_index = None
        fn_names = []
        cases = OrderedDict()
        for idx, (_, (cpp_name, _, instrs, _)) in enumerate(functions.items()):
            fn_names.append(cpp_name)
            for name in instrs:
                if name == DEFAULT_INSTR_NAME:
                    default_index = idx
                    continue
                if self.instr_names is not None and name not in self.instr_names:
                    print(f"WARNING: instruction {name} is unknown to the Mach-V decoder and ignored")
                    continue
                cases.setdefault(idx, []).append(name)
        if default_index is None:
            raise RuntimeError("No default scheduling function ([?] instruction group) found")

        out.append("consteval auto function_index(InsnId const id) -> unsigned {")
        out.append("  switch (id) {")
        for idx, names in cases.items():
            for name in names:
                out.append(f"  case InsnId::i_{name}:")
            out.append(f"    return {idx};")
        out.append("  default:")
        out.append(f"    return {default_index};")
        out.append("  }")
        out.append("}")
        out.append("")
        out.append("using SchedFn = void (*)(CPU &, Instruction, reg_t);")
        out.append(f"inline constexpr SchedFn sched_fns[] = {{{', '.join('&sched_' + n for n in fn_names)}}};")
        out += [
            "",
            "#ifndef INTERPRETED",
            f"inline constexpr EmitFn emit_fns[] = {{{', '.join('&emit_' + n + '<State>' for n in fn_names)}}};",
            "#endif",
            "",
            "// Called by the decoder before an instruction is executed",
            "template <InsnId id>",
            "[[gnu::always_inline]] inline auto on(CPU &cpu, [[maybe_unused]] gccjit::GCCJIT &jit,",
            "                                      Instruction const insn) -> void {",
            "  constexpr auto index = function_index(id);",
            "  sched_fns[index](cpu, insn, cpu.pc);",
            "#ifdef MACHV_PERF_TRACE",
            "  trace_instruction(cpu.pc);",
            "#endif",
            "#ifndef INTERPRETED",
            "  if (jit.enabled) {",
            "    arm_jit(jit, emit_fns[index], insn, cpu.pc);",
            "  }",
            "#endif",
            "}",
            "",
            "} // namespace perf",
            "",
        ]
        return "\n".join(out)

    def gen_state(self, variant, traced):
        """Lines of the trace structs and struct State (without the closing "};")."""
        out = []
        for model in self.models.values():
            fields = " ".join(f"uint64_t {tv};" for tv in model.trace_values)
            out.append(f"struct {model.trace_struct} {{ {fields} }};")
        out += ["", "struct State {"]
        for tvar in variant.getAllTimingVariables():
            if tvar.hasMultiElements():
                out.append(f"  TimingBuffer<{tvar.getNumElements()}> {tvar.name};")
            else:
                out.append(f"  uint64_t {tvar.name} = 0;")
        for model in self.models.values():
            out.append(f"  {model.cpp_class} {model.name};")
        out.append("")

        def current(tvar):
            return f"{tvar.name}.v[0]" if tvar.hasMultiElements() else tvar.name

        reads = [current(t) for t in variant.getAllTimingVariables()]
        out.append("  // Completion time of the last stage that finished")
        out.append(f"  [[nodiscard]] auto cycles() const -> uint64_t {{ return std::max<uint64_t>({{{', '.join(reads)}}}); }}")
        out.append("")
        out.append("  // Timing trace: the primary stages after each instruction and its PC")
        out.append("  // (decimal, so that every field parses as an integer) (CSV)")
        out.append(f'  static constexpr char const *trace_header = "{",".join([t.name for t in traced] + ["PC"])}";')
        out.append("  auto trace_row(std::FILE *file, uint64_t pc) const -> void {")
        out.append(f'    std::println(file, "{",".join("{}" for _ in range(len(traced) + 1))}", {", ".join([current(t) for t in traced] + ["pc"])});')
        out.append("  }")
        out.append("#ifdef MACHV_PERF_TRACE")
        out.append("  // Binary timing trace (perf/trace_format.hpp): the same stages")
        out.append(f"  static constexpr size_t trace_count = {len(traced)};")
        out.append(f'  static constexpr std::array<char const *, trace_count> trace_names{{{", ".join(f'"{t.name}"' for t in traced)}}};')
        out.append("  [[nodiscard]] auto trace_values() const -> std::array<uint64_t, trace_count> {")
        out.append(f"    return {{{', '.join(current(t) for t in traced)}}};")
        out.append("  }")
        out.append("#endif")
        return out

    def wrappers(self, functions):
        """(signature, body) of every function translated code calls."""
        result = []
        for model in self.models.values():
            params = ", ".join(f"uint64_t {tv}" for tv in model.trace_values)
            trace = f"perf::{model.trace_struct}{{{', '.join(model.trace_values)}}}"
            for method, kind in model.methods.items():
                name = self.wrapper_name(model, method)
                if kind == "set":
                    all_params = ", ".join(p for p in ("uint64_t time", params) if p)
                    result.append((f"void {name}({all_params})", f"perf::state.{model.name}.{method}({trace}, time);"))
                elif kind == "complete":
                    all_params = ", ".join(p for p in ("uint64_t ready", params) if p)
                    result.append((f"uint64_t {name}({all_params})", f"return perf::complete(perf::state.{model.name}, {trace}, ready);"))
                else:
                    result.append((f"uint64_t {name}({params})", f"return perf::state.{model.name}.{method}({trace});"))
        for cpp, name in self.dynamic_exprs.items():
            result.append((
                f"uint64_t {name}(CPU *cpu_, uint64_t insn_, uint64_t pc_)",
                "[[maybe_unused]] CPU &cpu = *cpu_;"
                " [[maybe_unused]] auto const insn = static_cast<Instruction>(insn_);"
                " [[maybe_unused]] auto const pc = static_cast<reg_t>(pc_);"
                f" return {cpp};",
            ))
        for _, (cpp_name, _, _, needs_call) in functions.items():
            if needs_call:
                result.append((
                    f"void {self.sched_wrapper_name(cpp_name)}(CPU *cpu, uint64_t insn, uint64_t pc)",
                    f"sched_{cpp_name}(*cpu, static_cast<Instruction>(insn), static_cast<reg_t>(pc));",
                ))
        return result

    def gen_source(self, variant, functions):
        out = [
            "// AUTO-GENERATED by M2-ISA-R-Perf (backend machv_jit), do not edit.",
            f"// Variant: {variant.name}",
            "",
            "#include <perf_model.hpp>",
            "",
            "// NOLINTBEGIN",
            "namespace perf {",
            "",
            "State state{};",
            "",
            "// Called by translated code through constant function pointers",
        ]
        for signature, body in self.wrappers(functions):
            out.append(f"{signature} {{ {body} }}")
        out += [
            "",
            "} // namespace perf",
            "// NOLINTEND",
            "",
        ]
        return "\n".join(out)
