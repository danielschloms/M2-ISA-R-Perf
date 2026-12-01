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

# Read command line arguments
argParser = argparse.ArgumentParser(description="Generate the performance model of a CorePerfDSL description for the Mach-V simulator")
argParser.add_argument("description", help="File containing the description of the performance model (.corePerfDsl)")
argParser.add_argument("-o", "--output_dir", help="Directory to store generated files")
argParser.add_argument("-d", "--dump_dir", help="Directory to dump the intermediate structural model")
argParser.add_argument("--variant", help="Only generate this variant (CorePerfModel), directly into the output directory")
argParser.add_argument("--instr_dict", help="riscv-opcodes instr_dict.json of the Mach-V decoder, to check instruction names")
args = argParser.parse_args()

if not args.description.endswith('.corePerfDsl'):
    sys.exit("FATAL: Description format is not supported. Currently only supporting files of type .corePerfDsl")

outDir = cf.resolveOutDir(args.output_dir, __file__, 1)

# Frontend (structural model), transformation (scheduling model), backend
structModel = Frontend.execute(args.description, args.dump_dir)
schedModel = SchedulingTransformer().transform(structModel)
MachvJitGenerator(args.instr_dict, args.variant).execute(schedModel, structModel, outDir)
