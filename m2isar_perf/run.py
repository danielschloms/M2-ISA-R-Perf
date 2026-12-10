#!/usr/bin/env python3

# 
# Copyright 2022 Chair of EDA, Technical University of Munich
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

import argparse
import sys

from common import common as cf

from frontends.corePerfDsl import api as Frontend

from meta_models.scheduling_model.SchedulingTransformer import SchedulingTransformer

from backends.machv_jit.MachvJitGenerator import MachvJitGenerator

# Read command line arguments. Without -c/-m/-i, the Mach-V backend (machv_jit) runs.
argParser = argparse.ArgumentParser(description="Generate the performance model of a CorePerfDSL description (Mach-V by default; ETISS with -c/-m)")
argParser.add_argument("description", help="File containing the description of the performance model (.corePerfDsl)")
argParser.add_argument("-o", "--output_dir", help="Directory to store generated files")
argParser.add_argument("-d", "--dump_dir", help="Directory to dump the intermediate structural model")
argParser.add_argument("--variant", help="Only generate this variant (CorePerfModel), directly into the output directory")
argParser.add_argument("--instr_dict", help="riscv-opcodes instr_dict.json of the Mach-V decoder, to check instruction names")
argParser.add_argument("-c", "--code_gen", action="store_true", help="ETISS: generate the estimator code (SoftwareEvalLib backend)")
argParser.add_argument("-m", "--monitor_description", action="store_true", help="ETISS: generate the monitor description (input of M2-ISA-R trace_gen)")
argParser.add_argument("--etiss_new", action="store_true", help="ETISS with the semantics of machv_jit: generate SoftwareEvalLib backend + monitor variants (backends/etiss_new)")
argParser.add_argument("--etiss_arch", default="RV32IMACFDV_zvl128b", help="etiss_new: ETISS architecture (ArchImpl/<arch>)")
argParser.add_argument("--machv_include", help="etiss_new: include directory of Mach-V (perf/timing.hpp, decoder/decoder_util.hpp)")
argParser.add_argument("--model_include", help="etiss_new: include directory of the external models (processor-models)")
argParser.add_argument("--vlen", type=int, default=128, help="etiss_new: VLEN of the models (Mach-V: -DVLEN)")
argParser.add_argument("--etiss_deploy", help="etiss_new: SoftwareEvalLib directory to deploy the variants into")
argParser.add_argument("-i", "--info_print", action="store_true", help="Generate info/debug/doc prints (scheduling model viewer)")
args = argParser.parse_args()
etiss = args.code_gen or args.monitor_description or args.info_print or args.etiss_new

if not args.description.endswith('.corePerfDsl'):
    sys.exit("FATAL: Description format is not supported. Currently only supporting files of type .corePerfDsl")

outDir = cf.resolveOutDir(args.output_dir, __file__, 1)

# Frontend (structural model), transformation (scheduling model), backend
structModel = Frontend.execute(args.description, args.dump_dir)
if not etiss or args.code_gen or args.info_print or args.etiss_new:
    schedModel = SchedulingTransformer().transform(structModel)

if not etiss:
    MachvJitGenerator(args.instr_dict, args.variant).execute(schedModel, structModel, outDir)
if args.etiss_new:
    from backends.etiss_new.EtissNewGenerator import EtissNewGenerator
    if args.instr_dict is None or args.machv_include is None or args.model_include is None:
        sys.exit("FATAL: --etiss_new needs --instr_dict, --machv_include and --model_include")
    EtissNewGenerator(args.instr_dict, args.variant, args.etiss_arch, args.machv_include,
                      args.model_include, args.etiss_deploy, args.vlen).execute(schedModel, structModel, outDir)
if args.monitor_description:
    from backends.monitor_extractor import api as backend_monitor_extractor
    backend_monitor_extractor.execute(structModel, outDir)
if args.code_gen:
    from backends.estimator_generator.EstimatorGenerator import EstimatorGenerator
    EstimatorGenerator().execute(schedModel, outDir)
if args.info_print:
    from backends.schedule_viewer.SchedulingModelViewer import SchedulingModelViewer
    SchedulingModelViewer().execute(schedModel, outDir)
