# M2-ISA-R-Perf (Mach-V)

Generates the performance model of the Mach-V simulator from a CorePerfDSL
description (fork of [M2-ISA-R-Perf](https://github.com/tum-ei-eda/M2-ISA-R-Perf),
reduced to the `machv_jit` backend).

    description (.corePerfDsl) -> frontends/corePerfDsl -> structural model
      -> SchedulingTransformer -> scheduling model -> backends/machv_jit
      -> perf_model.hpp / perf_model.cpp

The generated code contains the max-plus scheduling functions as C++ (Mach-V
interpreter) and as libgccjit emitters (Mach-V DBT). The trace value syntax and
the interface of external models are described in
`m2isar_perf/backends/machv_jit/MachvJitGenerator.py`. All changes against
upstream, including the language extensions (batched pipelines,
`early-release`, `Constraint`), are described in [CHANGES.md](CHANGES.md).

## Setup

    python3 -m venv venv
    venv/bin/pip install -r requirements.txt

## Usage

Mach-V runs the generator during its build (CMake option `PERF_MODEL`). By hand:

    venv/bin/python m2isar_perf/run.py <description.corePerfDsl> -o <out dir> [--variant <name>] [--instr_dict <instr_dict.json>]

Descriptions that use `#include`/`#define` have to be run through the C
preprocessor first (`cpp -E -P -x c`).
