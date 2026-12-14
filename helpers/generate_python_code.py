import json
from datetime import datetime

from helpers.custom_model_paths import (
    mace_model_resolution_code, is_custom_mace_model,
    mace_cueq_preamble, mace_cueq_arg,
    sevennet_cueq_preamble, sevennet_cueq_arg,
    nequip_accel_preamble, nequip_accel_apply_code,
)
from helpers.mace_mdp import (
    MDP_CALC_TYPE, is_mdp_model, generate_mdp_calculator_code,
    generate_mdp_calculation_code,
)
from helpers.quantum_espresso import (
    is_qe_model, generate_qe_calculator_code, get_active_qe_settings,
)
from helpers.dpa_models import (
    DPA_FAMILY_NAME, DPA_MODELS, DPA_ENV_SETUP,
    is_dpa_model, generate_dpa_calculator_code,
)
from helpers.alignn_models import (
    is_alignn_model, generate_alignn_calculator_code,
)
from helpers.prophet_models import (
    is_prophet_model, generate_prophet_calculator_code,
)
from helpers.hyff_models import is_hyff_model, generate_hyff_calculator_code
from helpers.nep_models import (
    is_nep_model, generate_nep_calculator_code,
    nep_native_relax_supported, generate_gpumd_relax_script,
)


def _nep_native_relax(calc_type, selected_model_key, model_size, optimization_params,
                      supercell_info):
    """True when a NEP geometry optimization can run in GPUMD's own minimizer."""
    if calc_type != "Geometry Optimization" or not is_nep_model(selected_model_key, model_size):
        return False
    if supercell_info and supercell_info.get('enabled'):
        return False
    return nep_native_relax_supported(optimization_params)[0]
from helpers.umof_models import (
    is_umof_model, generate_umof_calculator_code,
)
from helpers.uma_models import (
    is_uma_model, generate_uma_calculator_code, get_active_uma_settings,
    uma_checkpoint_name,
)
from helpers.sevennet_dispersion import sevennet_d3_code
from helpers.script_pruning import prune_unused_definitions
from helpers.grace_gpu_memory import grace_gpu_memory_growth


# Per MLIP family: (label, module to probe, install hint). The calculator blocks
# import the classes they use themselves, so the probe only checks that the
# package imports and binds no names of its own.
_MLIP_PACKAGES = {
    "mace": ("MACE", "mace.calculators", "pip install mace-torch"),
    "upet": ("UPET", "upet.calculator", "pip install upet"),
    "chgnet": ("CHGNet", "chgnet.model.dynamics", "pip install chgnet"),
    "sevennet": ("SevenNet", "sevenn.calculator", "pip install sevenn"),
    "mattersim": ("MatterSim", "mattersim.forcefield", "pip install mattersim"),
    "orb": ("ORB", "orb_models.forcefield", "pip install orb-models"),
    "nequix": ("Nequix", "nequix.calculator", "pip install nequix"),
    "allegro": ("Allegro / NequIP", "nequip.integrations.ase", "pip install nequip-allegro"),
    "petmad": ("PET-MAD", "pet_mad.calculator", "pip install pet-mad"),
    "grace": ("GRACE", "tensorpotential.calculator.foundation_models", "pip install tensorpotential"),
    "uma": ("UMA", "fairchem.core", "pip install fairchem-core"),
    "dpa": ("DPA", "deepmd.calculator",
            "pip install deepmd-kit  (needs its own env, see requirements/requirements-dpa.txt)"),
    "alignn": ("ALIGNN-FF", "alignn.ff.ff",
               "pip install alignn  (see requirements/requirements-alignn.txt)"),
    "prophet": ("Prophet (Kairos)", "prophet",
                "pip install 'prophet-mlip @ git+https://github.com/kairosmaterial/prophet.git'"
                "  (see requirements/requirements-prophet.txt)"),
    "hyff": ("HyFF (Tencent Hunyuan)", "hyff.calculator",
             "pip install 'hyff[ase] @ git+https://github.com/Tencent-Hunyuan/Hyra-results.git"
             "#subdirectory=AI4Science/hyff'  (see requirements/requirements-hyff.txt)"),
}

# Run before the probe. SevenNet checkpoints need slice allow-listed on torch 2.6.
_MLIP_PROBE_PREAMBLE = {
    "sevennet": "torch.serialization.add_safe_globals([slice])  # Required for torch 2.6\n",
}

# A deepmd-kit built against a different torch raises RuntimeError, not
# ImportError, on import.
_MLIP_PROBE_ERRORS = {"dpa": "Exception"}


def _mlip_family(selected_model_key=None, model_size=None, custom_mace_path=None):
    """Which MLIP family a selection belongs to, or None when nothing is selected.

    Mirrors the detection order in _generate_calculator_setup_code, so the
    import probe always matches the calculator block that gets generated.
    """
    if selected_model_key is None and model_size is None and not custom_mace_path:
        return None
    if is_qe_model(selected_model_key, model_size):
        return "qe"
    if is_uma_model(selected_model_key, model_size):
        return "uma"
    if is_dpa_model(selected_model_key, model_size):
        return "dpa"
    if is_alignn_model(selected_model_key, model_size):
        return "alignn"
    if is_prophet_model(selected_model_key, model_size):
        return "prophet"
    if is_hyff_model(selected_model_key, model_size):
        return "hyff"
    if is_nep_model(selected_model_key, model_size):
        return "nep"
    key = selected_model_key or ""
    if "POLAR" in key.upper() or is_custom_mace_model(
            model_size=model_size, selected_model_key=selected_model_key,
            custom_mace_path=custom_mace_path):
        return "mace"
    if key.startswith(("Allegro", "NequIP")):
        return "allegro"
    if "Nequix" in key:
        return "nequix"
    if "GRACE" in key:
        return "grace"
    if "UPET" in key:
        return "upet"
    if "PET-MAD" in key:
        return "petmad"
    if "ORB" in key.upper() or (isinstance(model_size, str) and model_size.lower().startswith("orbmol")):
        return "orb"
    if "MatterSim" in key:
        return "mattersim"
    if "SevenNet" in key:
        return "sevennet"
    if "CHGNet" in key:
        return "chgnet"
    return "mace"


def _generate_mlip_imports(selected_model_key=None, model_size=None, custom_mace_path=None):
    """Check that the selected model's package is installed.

    With no selection at all it checks every supported family and needs one.
    """
    family = _mlip_family(selected_model_key, model_size, custom_mace_path)

    if family == "qe":
        return "# Quantum ESPRESSO runs as an external binary; no MLIP package is imported."

    if family == "nep":
        return ("# NEP models run in GPUMD, an external binary; no MLIP package is imported.\n"
                "# The calculator setup below checks that the gpumd executable is available.")

    if family is not None:
        label, module, hint = _MLIP_PACKAGES[family]
        return f"""# {label}: check the package is installed (the calculator setup imports what it uses)
import importlib
{_MLIP_PROBE_PREAMBLE.get(family, "")}try:
    importlib.import_module("{module}")
except {_MLIP_PROBE_ERRORS.get(family, "ImportError")}:
    print("❌ {label} is not available!")
    print("Please install it: {hint}")
    exit(1)
print("✅ MLIP package available: {label}")"""

    checks = "\n".join(
        f"""{_MLIP_PROBE_PREAMBLE.get(fam, "")}try:
    importlib.import_module("{module}")
    available_models.append("{label}")
except {_MLIP_PROBE_ERRORS.get(fam, "ImportError")}:
    pass"""
        for fam, (label, module, _) in _MLIP_PACKAGES.items())
    hints = "\n".join(f'    print("  - {label}: {hint}")'
                      for label, _, hint in _MLIP_PACKAGES.values())
    return f"""# Check which MLIP packages are installed
import importlib
available_models = []
{checks}

if not available_models:
    print("❌ No MLIP calculators available!")
    print("Please install at least one:")
{hints}
    exit(1)
print(f"✅ Available MLIP models: {{', '.join(available_models)}}")"""


@grace_gpu_memory_growth
def generate_python_script(structures, calc_type, model_size, device, dtype, optimization_params,
                           phonon_params, elastic_params, calc_formation_energy, selected_model_key=None,
                           substitutions=None, ga_params=None, supercell_info=None, thread_count=4,
                           mace_head=None, mace_dispersion=False, mace_dispersion_xc="pbe",
                           custom_mace_path=None, custom_upet_path=None, polar_settings=None,
                           custom_sevennet_path=None, custom_grace_path=None,
                           mace_enable_cueq=False, sevennet_enable_cueq=False,
                           nequip_accel=None):
    # NEP: relaxations GPUMD's minimizer supports run natively in GPUMD.
    if _nep_native_relax(calc_type, selected_model_key, model_size, optimization_params,
                         supercell_info):
        return generate_gpumd_relax_script(optimization_params, model_size,
                                           structures=structures)
    is_mace_polar = selected_model_key is not None and "POLAR" in selected_model_key.upper()
    is_orbmol = (selected_model_key is not None and "ORBMOL" in selected_model_key.upper()) or \
                (isinstance(model_size, str) and model_size.lower().startswith("orbmol"))
    # Quantum ESPRESSO energies are logged with a wider field (see E_DEC).
    _e_dec = 10 if is_qe_model(selected_model_key, model_size) else 6
    structure_creation_code = _generate_structure_creation_code(structures)
    calculator_setup_code = _generate_calculator_setup_code(
        model_size, device, selected_model_key, dtype, mace_head=mace_head,
        mace_dispersion=mace_dispersion,
        mace_dispersion_xc=mace_dispersion_xc,
        custom_mace_path=custom_mace_path,
        custom_upet_path=custom_upet_path,
        polar_settings=polar_settings,
        custom_sevennet_path=custom_sevennet_path,
        custom_grace_path=custom_grace_path,
        mace_enable_cueq=mace_enable_cueq,
        sevennet_enable_cueq=sevennet_enable_cueq,
        nequip_accel=nequip_accel,
    )

    if is_mdp_model(selected_model_key, model_size):
        # MACE-MDP predicts no energies: whatever calc_type says, the only thing
        # it can compute is the dipole/polarizability of each structure.
        calc_type = MDP_CALC_TYPE
        calculator_setup_code = generate_mdp_calculator_code(
            device=device, dtype=dtype, enable_cueq=mace_enable_cueq, indent="    ")
        calculation_code = generate_mdp_calculation_code()
    elif calc_type == "Energy Only":
        calculation_code = _generate_energy_only_code(
            calc_formation_energy, is_mace_polar=is_mace_polar, polar_settings=polar_settings,
            is_orbmol=is_orbmol)
    elif calc_type == "Geometry Optimization":
        calculation_code = _generate_optimization_code(
            optimization_params, calc_formation_energy,
            preserve_atom_order=optimization_params.get('preserve_atom_order', False),
            is_mace_polar=is_mace_polar, polar_settings=polar_settings,
            is_orbmol=is_orbmol)
    elif calc_type == "Phonon Calculation":
        calculation_code = _generate_phonon_code(
            phonon_params, optimization_params, calc_formation_energy,
            resume_cache=(is_qe_model(selected_model_key, model_size)
                          and phonon_params.get('resume_from_cache', True)))
    elif calc_type == "Elastic Properties":
        calculation_code = _generate_elastic_code(
            elastic_params, optimization_params, calc_formation_energy)
    elif calc_type == "GA Structure Optimization":
        calculation_code = _generate_ga_code(
            substitutions, ga_params, calc_formation_energy, supercell_info)
    else:
        calculation_code = _generate_energy_only_code(
            calc_formation_energy, is_mace_polar=is_mace_polar, polar_settings=polar_settings,
            is_orbmol=is_orbmol)
    config_info = ""
    if mace_head:
        config_info += f"\nMACE Head: {mace_head}"
    optimizer_info = ""
    if calc_type == "Geometry Optimization" and optimization_params:
        optimizer_info = f"\nOptimizer: {optimization_params.get('optimizer', 'BFGS')}"
    if mace_dispersion:
        config_info += f"\nDispersion: D3-{mace_dispersion_xc}"
    if is_mace_polar:
        _ps = polar_settings or {}
        config_info += (
            f"\nMACE-POLAR-1: charge={_ps.get('charge', 0)}, "
            f"spin={_ps.get('spin', 1)}, "
            f"E_field={_ps.get('external_field', [0.0, 0.0, 0.0])} V/Å"
        )
    if is_orbmol:
        _ps = polar_settings or {}
        config_info += (
            f"\nOrbMol: charge={_ps.get('charge', 0)}, "
            f"spin={_ps.get('spin', 1)} (2S+1)"
        )
    script = f"""#!/usr/bin/env python3
\"\"\"
MACE Calculation Script
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Calculation Type: {calc_type}{optimizer_info}
Model: {selected_model_key or model_size}
Device: {device}
Precision: {dtype}{config_info}
\"\"\"

import os
import time
import numpy as np
import json
import pandas as pd
from datetime import datetime
from pathlib import Path
import random
from copy import deepcopy
import threading
import queue
import zipfile
import io

# Set threading before other imports
os.environ['OMP_NUM_THREADS'] = '{thread_count}'

import torch
torch.set_num_threads({thread_count})

# How many decimals the energies are printed with. Six is plenty for an MLIP,
# but a DFT run converged to 1e-8 Ry moves only in digits six decimals cannot
# show, so the Quantum ESPRESSO scripts print a wider field.
E_DEC = {_e_dec}

# ASE imports
from ase import Atoms
from ase.io import read, write
from ase.optimize import (
    BFGS, LBFGS, FIRE, FIRE2,
    BFGSLineSearch, LBFGSLineSearch,
    GoodOldQuasiNewton, MDMin, GPMin
)
from ase.optimize.sciopt import SciPyFminBFGS, SciPyFminCG
from ase.constraints import FixAtoms
from ase.filters import FrechetCellFilter, UnitCellFilter

# PyMatGen imports
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

{_generate_mlip_imports(selected_model_key, model_size, custom_mace_path)}

{_generate_utility_functions()}

{_generate_ga_classes() if calc_type == "GA Structure Optimization" else ""}

def main():
    start_time = time.time()
    print("🚀 Starting MACE calculation script...")
    print(f"📅 Timestamp: {{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}}")
    print(f"🔬 Calculation type: {calc_type}")
    print(f"🤖 Model: {selected_model_key or model_size}")
    print(f"💻 Device: {device}")
    print(f"🧵 CPU threads: {{os.environ.get('OMP_NUM_THREADS', 'default')}}")

    # Create output directories
    Path("optimized_structures").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    {'Path("polar_results").mkdir(exist_ok=True)' if is_mace_polar else ''}
    {'Path("orbmol_charges").mkdir(exist_ok=True)' if is_orbmol else ''}
    {'Path("ga_results").mkdir(exist_ok=True)' if calc_type == "GA Structure Optimization" else ''}

    # Create structure files
    print("\\n📁 Creating structure files...")
{structure_creation_code}

    # Setup calculator
    print("\\n🔧 Setting up MLIP calculator...")
{calculator_setup_code}

    # Run calculations
    print("\\n⚡ Starting calculations...")
    calc_start_time = time.time()
{calculation_code}

    total_time = time.time() - start_time
    calc_time = time.time() - calc_start_time
    print(f"\\n✅ All calculations completed!")
    print(f"⏱️ Total time: {{total_time/60:.1f}} minutes")
    print(f"⏱️ Calculation time: {{calc_time/60:.1f}} minutes")

if __name__ == "__main__":
    main()
"""

    return prune_unused_definitions(script)


@grace_gpu_memory_growth
def generate_python_script_local_files(calc_type, model_size, device, dtype, optimization_params,
                                       phonon_params, elastic_params, calc_formation_energy, selected_model_key=None,
                                       substitutions=None, ga_params=None, supercell_info=None, thread_count=4,
                                       mace_head=None, mace_dispersion=False, mace_dispersion_xc="pbe",
                                       custom_mace_path=None,custom_upet_path=None, polar_settings=None,
                                       custom_sevennet_path=None, custom_grace_path=None,
                                       mace_enable_cueq=False, sevennet_enable_cueq=False,
                                       nequip_accel=None):
    """
    Generate a complete Python script for MACE calculations that reads POSCAR files from the local directory.
    """
    # NEP: relaxations GPUMD's minimizer supports run natively in GPUMD.
    if _nep_native_relax(calc_type, selected_model_key, model_size, optimization_params,
                         supercell_info):
        return generate_gpumd_relax_script(optimization_params, model_size)

    is_mace_polar = selected_model_key is not None and "POLAR" in selected_model_key.upper()
    is_orbmol = (selected_model_key is not None and "ORBMOL" in selected_model_key.upper()) or \
                (isinstance(model_size, str) and model_size.lower().startswith("orbmol"))
    # Quantum ESPRESSO energies are logged with a wider field (see E_DEC).
    _e_dec = 10 if is_qe_model(selected_model_key, model_size) else 6
    calculator_setup_code = _generate_calculator_setup_code(
        model_size, device, selected_model_key, dtype, mace_head=mace_head,
        mace_dispersion=mace_dispersion,
        mace_dispersion_xc=mace_dispersion_xc,
        custom_mace_path=custom_mace_path,
        custom_upet_path=custom_upet_path,
        polar_settings=polar_settings,
        custom_sevennet_path=custom_sevennet_path,
        custom_grace_path=custom_grace_path,
        mace_enable_cueq=mace_enable_cueq,
        sevennet_enable_cueq=sevennet_enable_cueq,
        nequip_accel=nequip_accel,
    )

    if is_mdp_model(selected_model_key, model_size):
        # MACE-MDP predicts no energies: whatever calc_type says, the only thing
        # it can compute is the dipole/polarizability of each structure.
        calc_type = MDP_CALC_TYPE
        calculator_setup_code = generate_mdp_calculator_code(
            device=device, dtype=dtype, enable_cueq=mace_enable_cueq, indent="    ")
        calculation_code = generate_mdp_calculation_code()
    elif calc_type == "Energy Only":
        calculation_code = _generate_energy_only_code(
            calc_formation_energy, is_mace_polar=is_mace_polar, polar_settings=polar_settings,
            is_orbmol=is_orbmol)
    elif calc_type == "Geometry Optimization":
        calculation_code = _generate_optimization_code(
            optimization_params, calc_formation_energy,
            preserve_atom_order=optimization_params.get('preserve_atom_order', False),
            is_mace_polar=is_mace_polar, polar_settings=polar_settings,
            is_orbmol=is_orbmol)
    elif calc_type == "Phonon Calculation":
        calculation_code = _generate_phonon_code(
            phonon_params, optimization_params, calc_formation_energy,
            resume_cache=(is_qe_model(selected_model_key, model_size)
                          and phonon_params.get('resume_from_cache', True)))
    elif calc_type == "Elastic Properties":
        calculation_code = _generate_elastic_code(
            elastic_params, optimization_params, calc_formation_energy)
    elif calc_type == "GA Structure Optimization":
        calculation_code = _generate_ga_code(
            substitutions, ga_params, calc_formation_energy, supercell_info)
    else:
        calculation_code = _generate_energy_only_code(
            calc_formation_energy, is_mace_polar=is_mace_polar, polar_settings=polar_settings,
            is_orbmol=is_orbmol)
    config_info = ""
    if mace_head:
        config_info += f"\nMACE Head: {mace_head}"
    optimizer_info = ""
    if calc_type == "Geometry Optimization" and optimization_params:
        optimizer_info = f"\nOptimizer: {optimization_params.get('optimizer', 'BFGS')}"
    if mace_dispersion:
        config_info += f"\nDispersion: D3-{mace_dispersion_xc}"
    if is_mace_polar:
        _ps = polar_settings or {}
        config_info += (
            f"\nMACE-POLAR-1: charge={_ps.get('charge', 0)}, "
            f"spin={_ps.get('spin', 1)}, "
            f"E_field={_ps.get('external_field', [0.0, 0.0, 0.0])} V/Å"
        )
    if is_orbmol:
        _ps = polar_settings or {}
        config_info += (
            f"\nOrbMol: charge={_ps.get('charge', 0)}, "
            f"spin={_ps.get('spin', 1)} (2S+1)"
        )
    script = f"""#!/usr/bin/env python3
\"\"\"
MACE Calculation Script (Local POSCAR Files)
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Calculation Type: {calc_type}{optimizer_info}
Model: {selected_model_key or model_size}
Device: {device}
Precision: {dtype}{config_info}

This script reads POSCAR files from the current directory.
Place your POSCAR files in the same directory as this script before running.
\"\"\"

import os
import time
import numpy as np
import json
import pandas as pd
from datetime import datetime
from pathlib import Path
import random
from copy import deepcopy
import threading
import queue
import zipfile
import io

# Set threading before other imports
os.environ['OMP_NUM_THREADS'] = '{thread_count}'

import torch
torch.set_num_threads({thread_count})

# How many decimals the energies are printed with. Six is plenty for an MLIP,
# but a DFT run converged to 1e-8 Ry moves only in digits six decimals cannot
# show, so the Quantum ESPRESSO scripts print a wider field.
E_DEC = {_e_dec}

# ASE imports
from ase import Atoms
from ase.io import read, write
from ase.optimize import (
    BFGS, LBFGS, FIRE, FIRE2,
    BFGSLineSearch, LBFGSLineSearch,
    GoodOldQuasiNewton, MDMin, GPMin
)
from ase.optimize.sciopt import SciPyFminBFGS, SciPyFminCG
from ase.constraints import FixAtoms
from ase.filters import FrechetCellFilter, UnitCellFilter

# PyMatGen imports
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

{_generate_mlip_imports(selected_model_key, model_size, custom_mace_path)}

{_generate_utility_functions()}

{_generate_ga_classes() if calc_type == "GA Structure Optimization" else ""}

def main():
    start_time = time.time()
    print("🚀 Starting MACE calculation script...")
    print(f"📅 Timestamp: {{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}}")
    print(f"🔬 Calculation type: {calc_type}")
    print(f"🤖 Model: {selected_model_key or model_size}")
    print(f"💻 Device: {device}")
    print(f"🧵 CPU threads: {{os.environ.get('OMP_NUM_THREADS', 'default')}}")

    # Create output directories
    Path("optimized_structures").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    {'Path("polar_results").mkdir(exist_ok=True)' if is_mace_polar else ''}
    {'Path("orbmol_charges").mkdir(exist_ok=True)' if is_orbmol else ''}
    {'Path("ga_results").mkdir(exist_ok=True)' if calc_type == "GA Structure Optimization" else ''}

    # Find and validate POSCAR files in current directory
    print("\\n📁 Looking for POSCAR files in current directory...")
    structure_files = sorted([f for f in os.listdir(".") if f.startswith("POSCAR") or f.endswith(".vasp") or f.endswith(".poscar") or f.endswith(".cif") or f.endswith(".xyz") or f.endswith(".extxyz")])

    if not structure_files:
        print("❌ No POSCAR files found in current directory!")
        print("Please place files starting with 'POSCAR' or ending with '.vasp', '.cif', '.xyz' or '.extxyz' in the same directory as this script.")
        return

    print(f"✅ Found {{len(structure_files)}} structure files:")
    for i, filename in enumerate(structure_files, 1):
        try:
            atoms = read(filename)
            composition = "".join([f"{{symbol}}{{list(atoms.get_chemical_symbols()).count(symbol)}}" 
                                 for symbol in sorted(set(atoms.get_chemical_symbols()))])
            print(f"  {{i}}. {{filename}} - {{composition}} ({{len(atoms)}} atoms)")
        except Exception as e:
            print(f"  {{i}}. {{filename}} - ❌ Error: {{str(e)}}")

    # Setup calculator
    print("\\n🔧 Setting up MLIP calculator...")
{calculator_setup_code}

    # Run calculations
    print("\\n⚡ Starting calculations...")
    calc_start_time = time.time()
{calculation_code}

    total_time = time.time() - start_time
    calc_time = time.time() - calc_start_time
    print(f"\\n✅ All calculations completed!")
    print(f"⏱️ Total time: {{total_time/60:.1f}} minutes")
    print(f"⏱️ Calculation time: {{calc_time/60:.1f}} minutes")
    print("📊 Check the {'mdp_results' if calc_type == MDP_CALC_TYPE else 'results'}/ directory for output files")

if __name__ == "__main__":
    main()
"""

    return prune_unused_definitions(script)


def _generate_ga_classes():
    return '''
class GeneticAlgorithmOptimizer:
    def __init__(self, base_structure, calculator, substitutions, ga_params, run_id=0):
        self.base_structure = base_structure
        self.calculator = calculator
        self.substitutions = substitutions
        self.ga_params = ga_params
        self.run_id = run_id

        self.population = []
        self.fitness_history = []
        self.detailed_history = []
        self.best_individual = None
        self.best_energy = float('inf')
        self.final_population = []
        self.final_fitness = []

        # Set random seeds
        random.seed(run_id * 12345)
        np.random.seed(run_id * 12345)

        self.create_site_id_mapping()
        self.setup_substitution_sites()
        self.setup_fixed_substitution_counts()

    def create_site_id_mapping(self):
        self.site_ids = {}
        self.id_to_site = {}

        for i, site in enumerate(self.base_structure):
            site_id = f"{site.specie.symbol}_{i}"
            self.site_ids[i] = site_id
            self.id_to_site[site_id] = {
                'original_index': i,
                'element': site.specie.symbol,
                'coords': site.coords.copy(),
                'frac_coords': site.frac_coords.copy()
            }

        print(f"  🗺️ Created site ID mapping for {len(self.site_ids)} sites")

    def setup_substitution_sites(self):
        self.substitutable_sites = {}

        for i, site in enumerate(self.base_structure):
            element = site.specie.symbol
            if element in self.substitutions:
                if element not in self.substitutable_sites:
                    self.substitutable_sites[element] = []
                self.substitutable_sites[element].append(i)

        print(f"  🎯 Found substitutable sites: {self.substitutable_sites}")

    def setup_fixed_substitution_counts(self):
        self.fixed_substitution_counts = {}

        for original_element, sub_info in self.substitutions.items():
            if original_element in self.substitutable_sites:
                total_sites = len(self.substitutable_sites[original_element])
                n_substitute = int(total_sites * sub_info['concentration'])

                self.fixed_substitution_counts[original_element] = {
                    'n_substitute': n_substitute,
                    'new_element': sub_info['new_element'],
                    'total_sites': total_sites
                }

                if sub_info['new_element'] == 'VACANCY':
                    print(f"  🕳️ Fixed vacancy creation: {n_substitute}/{total_sites} {original_element} → VACANCY")
                else:
                    print(f"  🔄 Fixed substitution: {n_substitute}/{total_sites} {original_element} → {sub_info['new_element']}")

    def create_individual_from_pattern(self, substitution_pattern):
        structure = Structure(
            lattice=self.base_structure.lattice,
            species=[],
            coords=[],
            coords_are_cartesian=True
        )

        for original_idx in range(len(self.base_structure)):
            site_id = self.site_ids[original_idx]
            original_site_info = self.id_to_site[site_id]
            original_element = original_site_info['element']

            is_vacancy = False
            new_element = original_element

            for element, pattern_info in substitution_pattern.items():
                if element == original_element and original_idx in pattern_info['substituted_sites']:
                    if pattern_info['new_element'] == 'VACANCY':
                        is_vacancy = True
                        break
                    else:
                        new_element = pattern_info['new_element']
                        break

            if not is_vacancy:
                structure.append(
                    species=new_element,
                    coords=original_site_info['coords'],
                    coords_are_cartesian=True
                )

        return structure

    def create_random_individual(self):
        substitution_pattern = {}

        for original_element, sub_info in self.fixed_substitution_counts.items():
            sites = self.substitutable_sites[original_element]
            n_substitute = sub_info['n_substitute']
            new_element = sub_info['new_element']

            substitute_indices = random.sample(sites, n_substitute)

            substitution_pattern[original_element] = {
                'substituted_sites': substitute_indices,
                'new_element': new_element,
                'n_substitute': n_substitute
            }

        structure = self.create_individual_from_pattern(substitution_pattern)

        if self.ga_params.get('perturb_positions', True):
            structure = self.apply_position_perturbations(structure)

        return structure

    def apply_position_perturbations(self, structure):
        if not self.ga_params.get('perturb_positions', True):
            return structure

        max_displacement = self.ga_params.get('max_displacement', 0.1)
        perturbed_structure = structure.copy()

        for i in range(len(perturbed_structure)):
            displacement = np.random.uniform(-max_displacement, max_displacement, 3)
            cart_displacement = structure.lattice.get_cartesian_coords(
                displacement / np.linalg.norm(structure.lattice.matrix, axis=1))

            old_coords = perturbed_structure[i].coords
            new_coords = old_coords + cart_displacement
            perturbed_structure.replace(i, perturbed_structure[i].specie, new_coords, coords_are_cartesian=True)

        return perturbed_structure

    def get_substitution_pattern(self, structure):
        pattern = {}
        current_site_mapping = self.map_current_to_original_sites(structure)

        for original_element in self.substitutions:
            if original_element not in self.substitutable_sites:
                continue

            sites = self.substitutable_sites[original_element]
            new_element = self.fixed_substitution_counts[original_element]['new_element']
            substituted_sites = []

            for original_site_idx in sites:
                if original_site_idx in current_site_mapping:
                    current_idx = current_site_mapping[original_site_idx]
                    current_element = structure[current_idx].specie.symbol

                    if current_element != original_element:
                        substituted_sites.append(original_site_idx)
                else:
                    if new_element == 'VACANCY':
                        substituted_sites.append(original_site_idx)

            pattern[original_element] = {
                'substituted_sites': substituted_sites,
                'new_element': new_element,
                'n_substitute': len(substituted_sites)
            }

        return pattern

    def map_current_to_original_sites(self, structure):
        mapping = {}
        used_original_sites = set()

        for current_idx, site in enumerate(structure):
            min_distance = float('inf')
            best_original_idx = None

            for original_idx in range(len(self.base_structure)):
                if original_idx in used_original_sites:
                    continue

                original_site_info = self.id_to_site[self.site_ids[original_idx]]

                if site.specie.symbol != original_site_info['element']:
                    original_element = original_site_info['element']
                    if (original_element in self.substitutions and
                            self.substitutions[original_element]['new_element'] == site.specie.symbol):
                        pass
                    else:
                        continue

                distance = np.linalg.norm(site.coords - original_site_info['coords'])

                if distance < min_distance:
                    min_distance = distance
                    best_original_idx = original_idx

            if best_original_idx is not None:
                mapping[best_original_idx] = current_idx
                used_original_sites.add(best_original_idx)

        return mapping

    def crossover(self, parent1, parent2):
        pattern1 = self.get_substitution_pattern(parent1)
        pattern2 = self.get_substitution_pattern(parent2)

        child_pattern = {}

        for original_element in self.substitutions:
            if (original_element not in pattern1 or
                    original_element not in pattern2 or
                    original_element not in self.substitutable_sites):
                continue

            sites1 = set(pattern1[original_element]['substituted_sites'])
            sites2 = set(pattern2[original_element]['substituted_sites'])
            n_substitute = self.fixed_substitution_counts[original_element]['n_substitute']
            new_element = self.fixed_substitution_counts[original_element]['new_element']
            available_sites = self.substitutable_sites[original_element]

            all_substituted_sites = sites1.union(sites2)

            if len(all_substituted_sites) < n_substitute:
                remaining_sites = set(available_sites) - all_substituted_sites
                if remaining_sites:
                    additional_needed = n_substitute - len(all_substituted_sites)
                    additional_sites = random.sample(list(remaining_sites),
                                                     min(additional_needed, len(remaining_sites)))
                    all_substituted_sites.update(additional_sites)

            if len(all_substituted_sites) >= n_substitute:
                child_substituted_sites = random.sample(list(all_substituted_sites), n_substitute)
            else:
                child_substituted_sites = list(all_substituted_sites)

            child_pattern[original_element] = {
                'substituted_sites': child_substituted_sites,
                'new_element': new_element,
                'n_substitute': len(child_substituted_sites)
            }

        child = self.create_individual_from_pattern(child_pattern)

        if self.ga_params.get('perturb_positions', True):
            child = self.mix_positions_from_parents(child, parent1, parent2)

        return child

    def mix_positions_from_parents(self, child, parent1, parent2):
        child_mapping = self.map_current_to_original_sites(child)
        parent1_mapping = self.map_current_to_original_sites(parent1)
        parent2_mapping = self.map_current_to_original_sites(parent2)

        mixed_child = child.copy()

        for original_idx, child_idx in child_mapping.items():
            source_parent = parent2 if random.random() < 0.5 else parent1
            source_mapping = parent2_mapping if source_parent == parent2 else parent1_mapping

            if original_idx in source_mapping:
                source_idx = source_mapping[original_idx]
                source_coords = source_parent[source_idx].coords
                mixed_child.replace(child_idx, mixed_child[child_idx].specie, source_coords, coords_are_cartesian=True)

        return mixed_child

    def mutate(self, structure):
        pattern = self.get_substitution_pattern(structure)
        mutation_rate = self.ga_params.get('mutation_rate', 0.1)

        for original_element in self.substitutions:
            if (original_element not in pattern or
                    original_element not in self.substitutable_sites):
                continue

            sites = self.substitutable_sites[original_element]
            substituted_sites = set(pattern[original_element]['substituted_sites'])
            non_substituted_sites = set(sites) - substituted_sites

            sites_to_mutate = []
            for substituted_site in substituted_sites:
                if random.random() < mutation_rate:
                    sites_to_mutate.append(substituted_site)

            for site_to_swap in sites_to_mutate:
                if non_substituted_sites:
                    new_site = random.choice(list(non_substituted_sites))

                    substituted_sites.remove(site_to_swap)
                    substituted_sites.add(new_site)
                    non_substituted_sites.remove(new_site)
                    non_substituted_sites.add(site_to_swap)

            pattern[original_element]['substituted_sites'] = list(substituted_sites)

        mutated = self.create_individual_from_pattern(pattern)

        if self.ga_params.get('perturb_positions', True):
            mutated = self.mutate_positions(mutated)

        return mutated

    def mutate_positions(self, structure):
        mutation_rate = self.ga_params.get('mutation_rate', 0.1)
        max_displacement = self.ga_params.get('max_displacement', 0.1)

        mutated = structure.copy()

        for i in range(len(mutated)):
            if random.random() < mutation_rate:
                displacement = np.random.uniform(-max_displacement / 2, max_displacement / 2, 3)
                cart_displacement = structure.lattice.get_cartesian_coords(
                    displacement / np.linalg.norm(structure.lattice.matrix, axis=1))

                old_coords = mutated[i].coords
                new_coords = old_coords + cart_displacement
                mutated.replace(i, mutated[i].specie, new_coords, coords_are_cartesian=True)

        return mutated

    def validate_individual(self, structure):
        pattern = self.get_substitution_pattern(structure)

        for original_element, expected_info in self.fixed_substitution_counts.items():
            expected_count = expected_info['n_substitute']

            if original_element not in pattern:
                if expected_count > 0:
                    print(f"    ❌ Validation failed: Expected {expected_count} substitutions for {original_element}, got 0")
                    return False
                continue

            actual_count = pattern[original_element]['n_substitute']

            if actual_count != expected_count:
                print(f"    ❌ Validation failed: Expected {expected_count} substitutions for {original_element}, got {actual_count}")
                return False

        return True

    def calculate_fitness(self, structure):
        try:
            if not self.validate_individual(structure):
                return float('inf')

            adaptor = AseAtomsAdaptor()
            atoms = adaptor.get_atoms(structure)
            atoms.calc = self.calculator

            if self.ga_params.get('perturb_positions', True):
                optimizer_name = self.ga_params.get('optimizer', 'BFGS')
                fmax = self.ga_params.get('fmax', 0.05)
                max_steps = self.ga_params.get('max_steps', 100)
                maxstep = self.ga_params.get('maxstep', 0.2)

                if optimizer_name == 'LBFGS':
                    optimizer = LBFGS(atoms, maxstep=maxstep, logfile=None)
                else:
                    optimizer = BFGS(atoms, maxstep=maxstep, logfile=None)

                optimizer.run(fmax=fmax, steps=max_steps)

            energy = atoms.get_potential_energy()
            return energy
        except Exception as e:
            print(f"    ❌ Error calculating energy: {str(e)}")
            return float('inf')

    def tournament_selection(self, population, fitness_scores, tournament_size=3):
        selected = []

        for _ in range(2):
            tournament_indices = random.sample(range(len(population)), min(tournament_size, len(population)))
            tournament_fitness = [fitness_scores[i] for i in tournament_indices]
            winner_idx = tournament_indices[np.argmin(tournament_fitness)]
            selected.append(population[winner_idx])

        return selected

    def optimize(self):
        import time

        population_size = self.ga_params.get('population_size', 50)
        max_generations = self.ga_params.get('max_generations', 100)
        elitism_ratio = self.ga_params.get('elitism_ratio', 0.1)

        print(f"  🧬 Starting GA run {self.run_id + 1}: {population_size} individuals, {max_generations} generations")

        # Track timing for estimates
        total_start_time = time.time()
        generation_times = []

        print(f"  🔄 Creating initial population...")
        self.population = []
        fitness_scores = []

        # Time the initial population creation
        init_start_time = time.time()

        for i in range(population_size):
            individual = self.create_random_individual()
            fitness = self.calculate_fitness(individual)

            self.population.append(individual)
            fitness_scores.append(fitness)

            if fitness < self.best_energy:
                self.best_energy = fitness
                self.best_individual = individual.copy()

            if (i + 1) % 10 == 0:
                print(f"    Generated {i + 1}/{population_size} individuals")

        init_time = time.time() - init_start_time
        print(f"  ✅ Initial population created in {init_time:.1f}s. Best energy: {self.best_energy:.6f} eV")

        # Print header for generation table
        print("")
        print("=" * 120)
        print(f"{'Gen':>4} | {'Best Energy (eV)':>15} | {'Avg Energy (eV)':>14} | {'Worst Energy (eV)':>15} | {'Range (meV)':>12} | {'Improvement (meV)':>12} | {'Est. Remaining':>15}")
        print("=" * 120)

        # Evolution loop
        for generation in range(max_generations):
            generation_start_time = time.time()

            new_population = []
            new_fitness = []

            # Elitism: keep best individuals
            n_elite = int(population_size * elitism_ratio)
            if n_elite > 0:
                elite_indices = np.argsort(fitness_scores)[:n_elite]
                for idx in elite_indices:
                    new_population.append(self.population[idx].copy())
                    new_fitness.append(fitness_scores[idx])

            # Generate offspring
            while len(new_population) < population_size:
                parents = self.tournament_selection(self.population, fitness_scores)

                if random.random() < self.ga_params.get('crossover_rate', 0.8):
                    child = self.crossover(parents[0], parents[1])
                else:
                    child = random.choice(parents).copy()

                child = self.mutate(child)
                child_fitness = self.calculate_fitness(child)

                new_population.append(child)
                new_fitness.append(child_fitness)

                if child_fitness < self.best_energy:
                    self.best_energy = child_fitness
                    self.best_individual = child.copy()

            self.population = new_population
            fitness_scores = new_fitness

            # Calculate generation statistics
            best_fitness = np.min(fitness_scores)
            avg_fitness = np.mean(fitness_scores)
            worst_fitness = np.max(fitness_scores)
            energy_range = (worst_fitness - best_fitness) * 1000  # Convert to meV

            # Calculate improvement from first generation
            if hasattr(self, 'first_generation_best'):
                improvement = (self.first_generation_best - best_fitness) * 1000  # meV
            else:
                self.first_generation_best = best_fitness
                improvement = 0.0

            # Time tracking and estimation
            generation_end_time = time.time()
            generation_duration = generation_end_time - generation_start_time
            generation_times.append(generation_duration)

            # Keep only recent generation times for better estimation (last 10 generations)
            if len(generation_times) > 10:
                generation_times = generation_times[-10:]

            # Calculate time estimates
            if len(generation_times) >= 2:
                avg_generation_time = np.mean(generation_times)
                remaining_generations = max_generations - generation - 1
                estimated_remaining_time = remaining_generations * avg_generation_time

                # Format remaining time
                if estimated_remaining_time < 60:
                    time_str = f"{estimated_remaining_time:.0f}s"
                elif estimated_remaining_time < 3600:
                    time_str = f"{estimated_remaining_time/60:.1f}m"
                else:
                    time_str = f"{estimated_remaining_time/3600:.1f}h"
            else:
                time_str = "Calculating..."

            # Store detailed history
            self.detailed_history.append({
                'generation': generation,
                'best': best_fitness,
                'average': avg_fitness,
                'worst': worst_fitness,
                'run_id': self.run_id,
                'generation_time': generation_duration,
                'improvement_meV': improvement
            })

            self.fitness_history.append({'generation': generation, 'best': best_fitness, 'average': avg_fitness})

            # Print generation information in table format
            print(f"{generation:>4} | {best_fitness:>15.6f} | {avg_fitness:>14.6f} | {worst_fitness:>15.6f} | {energy_range:>10.1f} | {improvement:>10.1f} | {time_str:>15}")

            # Check for convergence
            if generation > 20:
                recent_best = [f['best'] for f in self.fitness_history[-10:]]
                convergence_threshold = self.ga_params.get('convergence_threshold', 1e-6)
                if max(recent_best) - min(recent_best) < convergence_threshold:
                    print("=" * 120)
                    print(f"  ✅ Converged at generation {generation}")
                    break

        self.final_population = self.population.copy()
        self.final_fitness = fitness_scores.copy()

        # Final summary
        total_time = time.time() - total_start_time
        print("=" * 120)
        print(f"  ✅ GA run {self.run_id + 1} completed in {total_time:.1f}s")
        print(f"  Final best energy: {self.best_energy:.6f} eV")

        if hasattr(self, 'first_generation_best'):
            total_improvement = (self.first_generation_best - self.best_energy) * 1000
            print(f"  Total improvement: {total_improvement:.1f} meV")

        if generation_times:
            avg_gen_time = np.mean(generation_times)
            print(f"  Average generation time: {avg_gen_time:.1f}s")

        print("")

        return {
            'run_id': self.run_id,
            'best_structure': self.best_individual,
            'best_energy': self.best_energy,
            'fitness_history': self.fitness_history,
            'detailed_history': self.detailed_history,
            'final_population': self.final_population,
            'final_fitness': self.final_fitness,
            'substitutions': self.substitutions,
            'ga_params': self.ga_params,
            'total_time': total_time,
            'generation_times': generation_times
        }
'''


def _generate_ga_code(substitutions, ga_params, calc_formation_energy, supercell_info=None):
    """Generate code for GA structure optimization with supercell support, final generation saving, and concentration sweep support."""

    # Convert parameters to proper Python format instead of JSON
    def format_python_dict(d, indent=4):
        """Convert dictionary to properly formatted Python code."""
        if not isinstance(d, dict):
            if isinstance(d, bool):
                return str(d)  # Python True/False
            elif isinstance(d, str):
                return f'"{d}"'
            elif isinstance(d, (int, float)):
                return str(d)
            elif isinstance(d, list):
                items = [format_python_dict(item, 0) for item in d]
                return f"[{', '.join(items)}]"
            else:
                return str(d)

        lines = ["{"]
        for key, value in d.items():
            formatted_value = format_python_dict(value, 0)
            lines.append(f"{'    ' * (indent // 4 + 1)}'{key}': {formatted_value},")
        lines.append(f"{'    ' * (indent // 4)}}}")
        return '\n'.join(lines)

    substitutions_str = format_python_dict(substitutions, 8)
    ga_params_str = format_python_dict(ga_params, 8)
    calc_formation_energy_str = str(calc_formation_energy)

    # Generate supercell creation code
    supercell_code = ""
    if supercell_info and supercell_info.get('enabled', False):
        supercell_multipliers = supercell_info.get('multipliers', [1, 1, 1])
        supercell_code = f'''
    # Create supercell as specified
    supercell_multipliers = {supercell_multipliers}
    print(f"🔬 Creating supercell: {{supercell_multipliers[0]}}x{{supercell_multipliers[1]}}x{{supercell_multipliers[2]}}")
    print(f"📊 Original structure: {{base_structure.composition.reduced_formula}} ({{len(base_structure)}} atoms)")

    # Apply supercell transformation
    base_structure.make_supercell(supercell_multipliers)
    print(f"📊 Supercell structure: {{base_structure.composition.reduced_formula}} ({{len(base_structure)}} atoms)")

    # Update lattice information
    lattice = base_structure.lattice
    print(f"📏 Supercell lattice: a={{lattice.a:.3f}} Å, b={{lattice.b:.3f}} Å, c={{lattice.c:.3f}} Å")
    print(f"📦 Supercell volume: {{lattice.volume:.2f}} Å³")
    print(f"📈 Volume ratio: {{lattice.volume / (lattice.volume / np.prod(supercell_multipliers)):.1f}}x")
'''
    else:
        supercell_code = '''
    # Using original structure (no supercell)
    print(f"📊 Using original structure: {base_structure.composition.reduced_formula} ({len(base_structure)} atoms)")
'''

    # Main GA code with concentration sweep support
    code = f'''    structure_files = [f for f in os.listdir(".") if f.startswith("POSCAR") or f.endswith(".vasp") or f.endswith(".poscar") or f.endswith(".cif") or f.endswith(".xyz") or f.endswith(".extxyz")]

    if len(structure_files) == 0:
        print("❌ No structure files found!")
        return

    # Use the first structure file as base structure
    base_structure_file = structure_files[0]
    print(f"🧬 Using base structure file: {{base_structure_file}}")

    # Load base structure
    base_atoms = read(base_structure_file)

    # Convert to pymatgen structure
    from pymatgen.io.ase import AseAtomsAdaptor
    adaptor = AseAtomsAdaptor()
    base_structure = adaptor.get_structure(base_atoms)

    print(f"📊 Loaded original structure: {{base_structure.composition.reduced_formula}} ({{len(base_structure)}} atoms)")
{supercell_code}
    # GA configuration
    substitutions = {substitutions_str}

    ga_params = {ga_params_str}

    # Formation energy calculation flag
    calc_formation_energy = {calc_formation_energy_str}

    print(f"🎯 Substitutions configured: {{len(substitutions)}} element types")
    print(f"🧬 GA parameters: {{ga_params['population_size']}} individuals, {{ga_params['max_generations']}} generations, {{ga_params['num_runs']}} runs")

    # Generate concentration combinations for analysis
    concentration_combinations = generate_concentration_combinations(substitutions)
    concentration_combinations = sort_concentration_combinations(concentration_combinations)

    runs_per_concentration = ga_params.get('num_runs', 1)

    if len(concentration_combinations) > 1:
        print(f"🧬 Starting GA concentration sweep: {{len(concentration_combinations)}} combinations × {{runs_per_concentration}} runs each")
    else:
        print(f"🧬 Starting {{runs_per_concentration}} GA runs")

    # Validate substitutions against the final structure (after supercell creation)
    for element, sub_info in substitutions.items():
        element_sites = [i for i, site in enumerate(base_structure) if site.specie.symbol == element]
        if len(element_sites) == 0:
            print(f"❌ Element {{element}} not found in structure!")
            continue

        if 'concentration_list' in sub_info:
            conc_range = f"{{min(sub_info['concentration_list']) * 100:.1f}}-{{max(sub_info['concentration_list']) * 100:.1f}}%"
            print(f"  🔄 {{element}}: {{len(element_sites)}} sites → {{sub_info['new_element']}} ({{conc_range}})")
        else:
            expected_substitutions = int(len(element_sites) * sub_info['concentration'])
            print(f"  🔄 {{element}}: {{len(element_sites)}} sites → {{sub_info['new_element']}} ({{sub_info['concentration']*100:.1f}}% = {{expected_substitutions}} atoms)")

    # Calculate reference energies if needed
    reference_energies = {{}}'''

    if calc_formation_energy:
        code += '''
    print("🔬 Calculating atomic reference energies...")
    all_elements = set()
    for site in base_structure:
        all_elements.add(site.specie.symbol)

    # Add substitution elements
    for sub_info in substitutions.values():
        if sub_info['new_element'] != 'VACANCY':
            all_elements.add(sub_info['new_element'])

    print(f"🧪 Found elements: {', '.join(sorted(all_elements))}")

    for i, element in enumerate(sorted(all_elements)):
        print(f"  📍 Calculating reference for {element} ({i+1}/{len(all_elements)})...")
        atom = Atoms(element, positions=[(0, 0, 0)], cell=[20, 20, 20], pbc=True)
        atom.calc = calculator
        reference_energies[element] = atom.get_potential_energy()
        print(f"  ✅ {element}: {reference_energies[element]:.6f} eV")'''

    code += '''

    # Run GA optimization with concentration sweep support
    all_results = []
    combination_results = {}

    for combo_idx, combo_substitutions in enumerate(concentration_combinations):
        if len(concentration_combinations) > 1:
            combo_name = create_combination_name(combo_substitutions)
            print(f"\\n🔄 Starting combination {combo_idx + 1}/{len(concentration_combinations)}: {combo_name}")
            print("="*80)
        else:
            combo_name = "single_combination"

        combo_results = []

        for run_id in range(runs_per_concentration):
            if len(concentration_combinations) > 1:
                print(f"\\n🔄 Starting GA run {run_id + 1}/{runs_per_concentration} for {combo_name}")
                print(f"   └─ Combination {combo_idx + 1}/{len(concentration_combinations)} | Overall progress: {((combo_idx * runs_per_concentration + run_id) / (len(concentration_combinations) * runs_per_concentration)) * 100:.1f}%")
            else:
                print(f"\\n" + "="*80)
                print(f"🔄 Starting GA run {run_id + 1}/{runs_per_concentration}")
                print("="*80)

            try:
                optimizer = GeneticAlgorithmOptimizer(
                    base_structure, calculator, combo_substitutions, ga_params, run_id
                )

                results = optimizer.optimize()

                if results:
                    # Add combination info if multiple combinations
                    if len(concentration_combinations) > 1:
                        results['concentration_combination'] = combo_substitutions
                        results['combination_name'] = combo_name
                        results['combination_idx'] = combo_idx
                        results['run_within_combination'] = run_id + 1

                    combo_results.append(results)
                    all_results.append(results)

                    if len(concentration_combinations) > 1:
                        print(f"\\n✅ GA run {run_id + 1}/{runs_per_concentration} for {combo_name} completed: Best energy = {results['best_energy']:.6f} eV")
                    else:
                        print(f"\\n✅ GA run {run_id + 1}/{runs_per_concentration} completed: Best energy = {results['best_energy']:.6f} eV")

                    # Save individual run results
                    run_result = {
                        "run_id": run_id,
                        "combination_idx": combo_idx if len(concentration_combinations) > 1 else 0,
                        "combination_name": combo_name,
                        "best_energy_eV": results['best_energy'],
                        "final_generation": len(results['fitness_history']),
                        "converged": len(results['fitness_history']) < ga_params['max_generations'],
                        "final_population_size": len(results['final_population']),
                        "total_time_seconds": results.get('total_time', 0),
                        "calculation_type": "ga_structure_optimization"
                    }

                    # Save best structure for this run
                    best_structure = results['best_structure']
                    if best_structure:
                        # Convert to ASE and save
                        best_atoms = AseAtomsAdaptor().get_atoms(best_structure)

                        # Create combination-specific directory
                        if len(concentration_combinations) > 1:
                            combo_dir = f"ga_results/{combo_name}"
                            os.makedirs(combo_dir, exist_ok=True)
                            output_filename = f"{combo_dir}/best_structure_run_{run_id + 1:02d}.vasp"
                        else:
                            output_filename = f"ga_results/best_structure_run_{run_id + 1:02d}.vasp"

                        # Save as POSCAR
                        write(output_filename, best_atoms, format='vasp', direct=True, sort=True)
                        print(f"  💾 Saved best structure: {output_filename}")

                        run_result["output_structure"] = output_filename
                        run_result["best_formula"] = best_structure.composition.reduced_formula
                        run_result["best_num_atoms"] = len(best_structure)

                        # Calculate formation energy if needed
                        if calc_formation_energy:
                            formation_energy = calculate_formation_energy(
                                results['best_energy'], best_atoms, reference_energies
                            )
                            if formation_energy is not None:
                                run_result["formation_energy_eV_per_atom"] = formation_energy
                                print(f"  ✅ Formation energy: {formation_energy:.{E_DEC}f} eV/atom")

                    # Save fitness history
                    if len(concentration_combinations) > 1:
                        fitness_file = f"ga_results/{combo_name}/fitness_history_run_{run_id + 1:02d}.csv"
                    else:
                        fitness_file = f"ga_results/fitness_history_run_{run_id + 1:02d}.csv"

                    fitness_df = pd.DataFrame(results['fitness_history'])
                    fitness_df.to_csv(fitness_file, index=False)

                    # Save detailed history if available
                    if 'detailed_history' in results:
                        if len(concentration_combinations) > 1:
                            detailed_file = f"ga_results/{combo_name}/detailed_history_run_{run_id + 1:02d}.csv"
                        else:
                            detailed_file = f"ga_results/detailed_history_run_{run_id + 1:02d}.csv"

                        detailed_df = pd.DataFrame(results['detailed_history'])
                        detailed_df.to_csv(detailed_file, index=False)

                    # Save top 20% of final generation structures
                    if results['final_population'] and results['final_fitness']:
                        final_population = results['final_population']
                        final_fitness = results['final_fitness']

                        # Sort by fitness (energy) and get top 20%
                        sorted_indices = np.argsort(final_fitness)
                        top_20_percent = max(1, int(len(sorted_indices) * 0.2))
                        best_indices = sorted_indices[:top_20_percent]

                        print(f"  💾 Saving top {top_20_percent} structures ({len(best_indices)}) from final generation")

                        # Create directory for this run's final generation
                        if len(concentration_combinations) > 1:
                            final_gen_dir = f"ga_results/{combo_name}/run_{run_id + 1:02d}_final_generation_top20"
                        else:
                            final_gen_dir = f"ga_results/run_{run_id + 1:02d}_final_generation_top20"

                        os.makedirs(final_gen_dir, exist_ok=True)

                        for rank, idx in enumerate(best_indices):
                            structure = final_population[idx]
                            energy = final_fitness[idx]

                            # Convert to ASE and save as POSCAR
                            best_atoms = AseAtomsAdaptor().get_atoms(structure)

                            # Generate filename with rank and energy
                            poscar_filename = f"final_gen_rank_{rank+1:02d}_energy_{energy:.6f}eV.vasp"
                            poscar_path = os.path.join(final_gen_dir, poscar_filename)

                            write(poscar_path, best_atoms, format='vasp', direct=True, sort=True)

                        print(f"  ✅ Saved {len(best_indices)} final generation structures to {final_gen_dir}")

                else:
                    if len(concentration_combinations) > 1:
                        print(f"❌ GA run {run_id + 1}/{runs_per_concentration} for {combo_name} failed")
                    else:
                        print(f"❌ GA run {run_id + 1}/{runs_per_concentration} failed")

            except Exception as run_error:
                if len(concentration_combinations) > 1:
                    print(f"❌ GA run {run_id + 1}/{runs_per_concentration} for {combo_name} failed with error: {str(run_error)}")
                else:
                    print(f"❌ GA run {run_id + 1}/{runs_per_concentration} failed with error: {str(run_error)}")
                import traceback
                print(f"Traceback: {traceback.format_exc()}")
                continue

        if combo_results:
            combination_results[combo_name] = combo_results
            if len(concentration_combinations) > 1:
                best_for_combination = min(combo_results, key=lambda x: x['best_energy'])
                print(f"\\n✅ Combination {combo_name} completed. Best energy: {best_for_combination['best_energy']:.6f} eV from {len(combo_results)} runs")
                print(f"   └─ Combination {combo_idx + 1}/{len(concentration_combinations)} finished")

    # Process overall results
    if all_results:
        best_overall = min(all_results, key=lambda x: x['best_energy'])

        if len(concentration_combinations) > 1:
            print(f"\\n🏆 Overall best energy from {len(all_results)} total runs: {best_overall['best_energy']:.6f} eV")
            print(f"🏆 Best combination: {best_overall.get('combination_name', 'Unknown')}")
        else:
            print(f"\\n" + "="*80)
            print(f"★ FINAL RESULTS - Best energy from {len(all_results)} runs: {best_overall['best_energy']:.6f} eV")
            print("="*80)

        # Save overall best structure
        overall_best_structure = best_overall['best_structure']
        if overall_best_structure:
            best_atoms = AseAtomsAdaptor().get_atoms(overall_best_structure)

            # Save as multiple formats
            base_name = "overall_best_structure"
            if len(concentration_combinations) > 1:
                base_name += f"_{best_overall.get('combination_name', 'unknown')}"

            # POSCAR format
            write(f"ga_results/{base_name}.vasp", best_atoms, format='vasp', direct=True, sort=True)
            print(f"💾 Saved overall best structure: ga_results/{base_name}.vasp")

            # CIF format
            try:
                from pymatgen.io.cif import CifWriter
                cif_writer = CifWriter(overall_best_structure)
                with open(f"ga_results/{base_name}.cif", 'w') as f:
                    f.write(str(cif_writer))
                print(f"💾 Saved overall best structure: ga_results/{base_name}.cif")
            except Exception as cif_error:
                print(f"⚠️ Could not save CIF: {cif_error}")

        # Create comparison dataframe
        comparison_data = []
        for result in all_results:
            row = {
                'Run_ID': result['run_id'] + 1,
                'Best_Energy_eV': result['best_energy'],
                'Generations': len(result['fitness_history']),
                'Converged': len(result['fitness_history']) < ga_params['max_generations'],
                'Final_Population_Size': len(result['final_population']),
                'Total_Time_s': result.get('total_time', 0)
            }

            # Add combination info if available
            if len(concentration_combinations) > 1:
                row['Combination_Name'] = result.get('combination_name', 'Unknown')
                row['Combination_Idx'] = result.get('combination_idx', 0)
                row['Run_Within_Combination'] = result.get('run_within_combination', 1)

            if result['best_structure']:
                row['Best_Formula'] = result['best_structure'].composition.reduced_formula
                row['Best_Num_Atoms'] = len(result['best_structure'])

                # Calculate formation energy if available
                if calc_formation_energy and reference_energies:
                    best_atoms = AseAtomsAdaptor().get_atoms(result['best_structure'])
                    formation_energy = calculate_formation_energy(
                        result['best_energy'], best_atoms, reference_energies
                    )
                    if formation_energy is not None:
                        row['Formation_Energy_eV_per_atom'] = formation_energy

            comparison_data.append(row)

        # Save comparison results
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison.to_csv("ga_results/ga_runs_comparison.csv", index=False)
        print(f"💾 Saved comparison: ga_results/ga_runs_comparison.csv")

        # Save concentration sweep summary if multiple combinations
        if len(concentration_combinations) > 1:
            sweep_data = []
            for combo_name, combo_runs in combination_results.items():
                best_run = min(combo_runs, key=lambda x: x['best_energy'])
                sweep_data.append({
                    'Combination_Name': combo_name,
                    'Best_Energy_eV': best_run['best_energy'],
                    'Runs_Completed': len(combo_runs),
                    'Avg_Generations': np.mean([len(run['fitness_history']) for run in combo_runs]),
                    'Energy_Range_meV': (max(run['best_energy'] for run in combo_runs) - min(run['best_energy'] for run in combo_runs)) * 1000,
                    'Best_Formula': best_run['best_structure'].composition.reduced_formula if best_run['best_structure'] else 'Unknown'
                })

            df_sweep = pd.DataFrame(sweep_data)
            df_sweep.to_csv("ga_results/concentration_sweep_summary.csv", index=False)
            print(f"💾 Saved concentration sweep summary: ga_results/concentration_sweep_summary.csv")

        # Generate plots if matplotlib is available
        try:
            import matplotlib.pyplot as plt

            # Set global font sizes
            plt.rcParams.update({
                'font.size': 18,
                'axes.titlesize': 24,
                'axes.labelsize': 20,
                'xtick.labelsize': 18,
                'ytick.labelsize': 18,
                'legend.fontsize': 18,
                'figure.titlesize': 26
            })

            # 1. Best energy comparison across runs
            plt.figure(figsize=(16, 10))
            run_ids = [r['run_id'] + 1 for r in all_results]
            best_energies = [r['best_energy'] for r in all_results]

            # Color by combination if multiple combinations
            if len(concentration_combinations) > 1:
                colors = []
                color_map = plt.cm.tab10
                for r in all_results:
                    combo_idx = r.get('combination_idx', 0)
                    colors.append(color_map(combo_idx % 10))
            else:
                colors = ['green' if e == min(best_energies) else 'steelblue' for e in best_energies]

            bars = plt.bar(run_ids, best_energies, color=colors, alpha=0.7)

            plt.xlabel('GA Run', fontsize=22, fontweight='bold')
            plt.ylabel('Best Energy (eV)', fontsize=22, fontweight='bold')

            if len(concentration_combinations) > 1:
                plt.title('Best Energy Comparison Across GA Runs (Concentration Sweep)', fontsize=26, fontweight='bold', pad=20)
            else:
                plt.title('Best Energy Comparison Across GA Runs', fontsize=26, fontweight='bold', pad=20)

            plt.xticks(run_ids, fontsize=18, fontweight='bold')
            plt.yticks(fontsize=18, fontweight='bold')

            # Add value labels
            for bar, energy in zip(bars, best_energies):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (max(best_energies)-min(best_energies))*0.01,
                        f'{energy:.4f}', ha='center', va='bottom', fontsize=16, fontweight='bold')

            plt.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            plt.savefig('ga_results/ga_best_energies_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("✅ Saved energy comparison plot: ga_results/ga_best_energies_comparison.png")

            # 2. Concentration sweep plot if multiple combinations
            if len(concentration_combinations) > 1 and combination_results:
                plt.figure(figsize=(16, 10))

                combinations = list(combination_results.keys())
                combo_best_energies = []
                for combo_name in combinations:
                    combo_runs = combination_results[combo_name]
                    best_energy = min(run['best_energy'] for run in combo_runs)
                    combo_best_energies.append(best_energy)

                # Find the best energy combination
                best_idx = combo_best_energies.index(min(combo_best_energies))
                colors = ['#28A745' if i == best_idx else '#667eea' for i in range(len(combo_best_energies))]

                bars = plt.bar(range(len(combinations)), combo_best_energies, color=colors, alpha=0.7)

                plt.xlabel('Concentration Combination', fontsize=22, fontweight='bold')
                plt.ylabel('Best Energy (eV)', fontsize=22, fontweight='bold')
                plt.title('Energy vs Concentration Combination', fontsize=26, fontweight='bold', pad=20)

                # Clean up combination names for display
                clean_names = [name.replace('_', ' ').replace('pct', '%') for name in combinations]
                plt.xticks(range(len(combinations)), clean_names, rotation=45, ha='right', fontsize=16, fontweight='bold')
                plt.yticks(fontsize=18, fontweight='bold')

                # Add value labels
                for bar, energy in zip(bars, combo_best_energies):
                    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (max(combo_best_energies)-min(combo_best_energies))*0.01,
                            f'{energy:.4f}', ha='center', va='bottom', fontsize=16, fontweight='bold')

                plt.grid(True, alpha=0.3, axis='y')
                plt.tight_layout()
                plt.savefig('ga_results/concentration_sweep_energies.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("✅ Saved concentration sweep plot: ga_results/concentration_sweep_energies.png")'''

    if calc_formation_energy:
        code += '''

            # 3. Formation energy comparison if available
            formation_energies = []
            valid_runs = []
            for i, result in enumerate(all_results):
                if result['best_structure'] and reference_energies:
                    best_atoms = AseAtomsAdaptor().get_atoms(result['best_structure'])
                    formation_energy = calculate_formation_energy(
                        result['best_energy'], best_atoms, reference_energies
                    )
                    if formation_energy is not None:
                        formation_energies.append(formation_energy)
                        valid_runs.append(i + 1)

            if formation_energies:
                plt.figure(figsize=(16, 10))
                colors = ['green' if fe == min(formation_energies) else 'orange' for fe in formation_energies]
                bars = plt.bar(valid_runs, formation_energies, color=colors, alpha=0.7)

                plt.xlabel('GA Run', fontsize=22, fontweight='bold')
                plt.ylabel('Formation Energy (eV/atom)', fontsize=22, fontweight='bold')
                plt.title('Formation Energy Comparison Across GA Runs', fontsize=26, fontweight='bold', pad=20)
                plt.xticks(valid_runs, fontsize=18, fontweight='bold')
                plt.yticks(fontsize=18, fontweight='bold')

                # Add value labels
                for bar, fe in zip(bars, formation_energies):
                    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (max(formation_energies)-min(formation_energies))*0.02,
                            f'{fe:.4f}', ha='center', va='bottom', fontsize=16, fontweight='bold')

                plt.axhline(y=0, color='red', linestyle='--', alpha=0.7, linewidth=2, label='Stability Line')
                plt.legend(fontsize=18)
                plt.grid(True, alpha=0.3, axis='y')
                plt.tight_layout()
                plt.savefig('ga_results/ga_formation_energies_comparison.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("✅ Saved formation energy plot: ga_results/ga_formation_energies_comparison.png")'''

    code += '''

            # 4. Multi-Run Convergence Plot
            if len(all_results) > 1:
                plt.figure(figsize=(16, 10))

                # Color palette for different runs/combinations
                if len(concentration_combinations) > 1:
                    # Use different colors for different combinations
                    color_map = plt.cm.tab10
                    for i, result in enumerate(all_results):
                        if result['fitness_history']:
                            generations = [f['generation'] for f in result['fitness_history']]
                            best_energies = [f['best'] for f in result['fitness_history']]

                            combo_idx = result.get('combination_idx', 0)
                            combo_name = result.get('combination_name', 'Unknown')
                            color = color_map(combo_idx % 10)

                            plt.plot(generations, best_energies, 
                                    marker='o', markersize=4, linewidth=2.5, 
                                    color=color, alpha=0.8,
                                    label=f'{combo_name.replace("_", " ").replace("pct", "%")} - Run {result["run_id"] + 1}')
                else:
                    # Original single-combination coloring
                    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                             '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

                    for i, result in enumerate(all_results):
                        if result['fitness_history']:
                            generations = [f['generation'] for f in result['fitness_history']]
                            best_energies = [f['best'] for f in result['fitness_history']]

                            color = colors[i % len(colors)]

                            plt.plot(generations, best_energies, 
                                    marker='o', markersize=4, linewidth=2.5, 
                                    color=color, alpha=0.8,
                                    label=f'Run {result["run_id"] + 1} (Final: {result["best_energy"]:.6f} eV)')

                # Find and highlight the overall best
                best_run = min(all_results, key=lambda x: x['best_energy'])
                if best_run['fitness_history']:
                    generations = [f['generation'] for f in best_run['fitness_history']]
                    best_energies = [f['best'] for f in best_run['fitness_history']]

                    plt.plot(generations, best_energies, 
                            marker='s', markersize=6, linewidth=4, 
                            color='red', alpha=0.9,
                            label=f'★ BEST Run {best_run["run_id"] + 1}', zorder=10)

                plt.xlabel('Generation', fontsize=22, fontweight='bold')
                plt.ylabel('Best Energy (eV)', fontsize=22, fontweight='bold')

                if len(concentration_combinations) > 1:
                    plt.title('GA Convergence Comparison - Concentration Sweep', fontsize=26, fontweight='bold', pad=20)
                else:
                    plt.title('GA Convergence Comparison - All Runs', fontsize=26, fontweight='bold', pad=20)

                plt.legend(fontsize=16, loc='upper right')
                plt.grid(True, alpha=0.3)
                plt.xticks(fontsize=18, fontweight='bold')
                plt.yticks(fontsize=18, fontweight='bold')

                # Add statistics box
                best_energy = min(r['best_energy'] for r in all_results)
                worst_energy = max(r['best_energy'] for r in all_results)
                energy_range = (worst_energy - best_energy) * 1000  # Convert to meV
                avg_generations = np.mean([len(r['fitness_history']) for r in all_results])

                stats_text = f'Runs: {len(all_results)}\\n'
                stats_text += f'Best: {best_energy:.6f} eV\\n'
                stats_text += f'Range: {energy_range:.1f} meV\\n'
                stats_text += f'Avg Gen: {avg_generations:.0f}'

                if len(concentration_combinations) > 1:
                    stats_text += f'\\nCombinations: {len(concentration_combinations)}'

                plt.text(0.02, 0.02, stats_text, transform=plt.gca().transAxes,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
                        fontsize=14, fontweight='bold', verticalalignment='bottom')

                plt.tight_layout()
                plt.savefig('ga_results/multi_run_convergence_comparison.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("✅ Saved multi-run convergence plot: ga_results/multi_run_convergence_comparison.png")

                # Reset matplotlib settings
                plt.rcParams.update(plt.rcParamsDefault)

        except ImportError:
            print("⚠️ Matplotlib not available. Install with: pip install matplotlib")
        except Exception as plot_error:
            print(f"⚠️ Error generating plots: {plot_error}")

        # Create comprehensive summary
        with open("ga_results/ga_optimization_summary.txt", "w") as f:
            f.write("MACE Genetic Algorithm Optimization Results\\n")
            f.write("=" * 50 + "\\n\\n")
            f.write(f"Total GA runs: {len(all_results)}\\n")
            f.write(f"Overall best energy: {best_overall['best_energy']:.6f} eV\\n")
            f.write(f"Best run ID: {best_overall['run_id'] + 1}\\n")

            if len(concentration_combinations) > 1:
                f.write(f"Total concentration combinations: {len(concentration_combinations)}\\n")
                f.write(f"Best combination: {best_overall.get('combination_name', 'Unknown')}\\n")

            if 'total_time' in best_overall:
                f.write(f"Best run time: {best_overall['total_time']:.1f} seconds\\n")

            total_time_all_runs = sum(r.get('total_time', 0) for r in all_results)
            f.write(f"Total computation time: {total_time_all_runs:.1f} seconds ({total_time_all_runs/60:.1f} minutes)\\n\\n")

            if best_overall['best_structure']:
                f.write(f"Best structure formula: {best_overall['best_structure'].composition.reduced_formula}\\n")
                f.write(f"Best structure atoms: {len(best_overall['best_structure'])}\\n\\n")

            f.write("Substitution Configuration:\\n")
            if len(concentration_combinations) > 1:
                best_combo = best_overall.get('concentration_combination', {})
                for element, sub_info in best_combo.items():
                    f.write(f"  {element} → {sub_info['new_element']} ({sub_info['concentration']*100:.1f}%)\\n")
            else:
                for element, sub_info in substitutions.items():
                    if 'concentration_list' in sub_info:
                        conc_str = f"{sub_info['concentration_list'][0]*100:.1f}%"
                    else:
                        conc_str = f"{sub_info['concentration']*100:.1f}%"
                    f.write(f"  {element} → {sub_info['new_element']} ({conc_str})\\n")
            f.write("\\n")

            f.write("GA Parameters:\\n")
            for param, value in ga_params.items():
                f.write(f"  {param}: {value}\\n")
            f.write("\\n")

            if len(concentration_combinations) > 1:
                f.write("Concentration Sweep Results:\\n")
                for combo_name, combo_runs in combination_results.items():
                    best_combo_run = min(combo_runs, key=lambda x: x['best_energy'])
                    f.write(f"  {combo_name}: {best_combo_run['best_energy']:.6f} eV ({len(combo_runs)} runs)\\n")
                f.write("\\n")

            f.write("Run-by-run Results:\\n")
            for result in all_results:
                runtime = result.get('total_time', 0)
                combo_info = ""
                if len(concentration_combinations) > 1:
                    combo_info = f" ({result.get('combination_name', 'Unknown')})"
                f.write(f"Run {result['run_id'] + 1}{combo_info}: {result['best_energy']:.6f} eV ({len(result['fitness_history'])} generations, {runtime:.1f}s)\\n")

                # Calculate formation energy if possible
                if calc_formation_energy and result['best_structure'] and reference_energies:
                    best_atoms = AseAtomsAdaptor().get_atoms(result['best_structure'])
                    formation_energy = calculate_formation_energy(
                        result['best_energy'], best_atoms, reference_energies
                    )
                    if formation_energy is not None:
                        f.write(f"  Formation Energy: {formation_energy:.6f} eV/atom\\n")

        print(f"💾 Saved comprehensive summary: ga_results/ga_optimization_summary.txt")

        # Save best structures from all runs in a ZIP file if multiple runs
        if len(all_results) > 1:
            zip_buffer = io.BytesIO()
            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                for i, result in enumerate(all_results):
                    if result['best_structure']:
                        best_atoms = AseAtomsAdaptor().get_atoms(result['best_structure'])

                        # Save as POSCAR in memory
                        from io import StringIO
                        poscar_buffer = StringIO()
                        write(poscar_buffer, best_atoms, format='vasp', direct=True, sort=True)
                        poscar_content = poscar_buffer.getvalue()

                        combo_suffix = ""
                        if len(concentration_combinations) > 1:
                            combo_name = result.get('combination_name', 'unknown')
                            combo_suffix = f"_{combo_name}"

                        filename = f"best_structure_run_{i+1:02d}{combo_suffix}_energy_{result['best_energy']:.6f}eV.vasp"
                        zip_file.writestr(filename, poscar_content)

                # Add summary to ZIP
                with open("ga_results/ga_optimization_summary.txt", 'r') as summary_file:
                    zip_file.writestr("GA_OPTIMIZATION_SUMMARY.txt", summary_file.read())

            # Save ZIP file
            with open("ga_results/all_best_structures.zip", 'wb') as zip_out:
                zip_out.write(zip_buffer.getvalue())

            print(f"💾 Saved all best structures: ga_results/all_best_structures.zip")

        # Save top 20% final generation structures from all runs in a separate ZIP file
        final_gen_zip_buffer = io.BytesIO()
        with zipfile.ZipFile(final_gen_zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            total_final_gen_structures = 0

            for result in all_results:
                run_id = result['run_id']
                combo_name = result.get('combination_name', 'single')

                if result['final_population'] and result['final_fitness']:
                    final_population = result['final_population']
                    final_fitness = result['final_fitness']

                    # Sort by fitness and get top 20%
                    sorted_indices = np.argsort(final_fitness)
                    top_20_percent = max(1, int(len(sorted_indices) * 0.2))
                    best_indices = sorted_indices[:top_20_percent]
                    total_final_gen_structures += len(best_indices)

                    for rank, idx in enumerate(best_indices):
                        structure = final_population[idx]
                        energy = final_fitness[idx]

                        # Convert to ASE and save as POSCAR in memory
                        best_atoms = AseAtomsAdaptor().get_atoms(structure)

                        from io import StringIO
                        poscar_buffer = StringIO()
                        write(poscar_buffer, best_atoms, format='vasp', direct=True, sort=True)
                        poscar_content = poscar_buffer.getvalue()

                        if len(concentration_combinations) > 1:
                            filename = f"{combo_name}/run_{run_id+1:02d}/final_generation_rank_{rank+1:02d}_energy_{energy:.6f}eV.vasp"
                        else:
                            filename = f"run_{run_id+1:02d}/final_generation_rank_{rank+1:02d}_energy_{energy:.6f}eV.vasp"

                        zip_file.writestr(filename, poscar_content)

            # Add summary for final generation structures
            final_gen_summary = f"Top 20% Final Generation Structures from {len(all_results)} GA Runs\\n"
            final_gen_summary += f"Total structures included: {total_final_gen_structures}\\n"
            final_gen_summary += f"Selection criteria: Top 20% by energy from final generation\\n"
            final_gen_summary += f"Format: VASP POSCAR files\\n\\n"

            if len(concentration_combinations) > 1:
                final_gen_summary += f"Concentration combinations tested: {len(concentration_combinations)}\\n"
                final_gen_summary += "\\nCombination breakdown:\\n"
                for combo_name, combo_runs in combination_results.items():
                    combo_structures = 0
                    for result in combo_runs:
                        if result['final_population']:
                            final_population_size = len(result['final_population'])
                            top_20_count = max(1, int(final_population_size * 0.2))
                            combo_structures += top_20_count
                    final_gen_summary += f"  {combo_name}: {combo_structures} structures from {len(combo_runs)} runs\\n"
            else:
                final_gen_summary += "\\nRun-by-run breakdown:\\n"
                for result in all_results:
                    if result['final_population'] and result['final_fitness']:
                        final_population_size = len(result['final_population'])
                        top_20_count = max(1, int(final_population_size * 0.2))
                        final_gen_summary += f"Run {result['run_id'] + 1}: {top_20_count} structures from {final_population_size} final population\\n"

            zip_file.writestr("FINAL_GENERATION_README.txt", final_gen_summary)

        # Save final generation ZIP file
        with open("ga_results/final_generation_top20_all_runs.zip", 'wb') as zip_out:
            zip_out.write(final_gen_zip_buffer.getvalue())

        print(f"💾 Saved final generation top 20% structures: ga_results/final_generation_top20_all_runs.zip")
        print(f"📊 Total final generation structures saved: {total_final_gen_structures}")

    else:
        print("❌ No successful GA runs completed")

    print(f"\\n🏁 GA optimization completed!")
    print(f"📁 Results saved in ga_results/ directory")
    '''
    return code


def _generate_structure_creation_code(structures):
    """Generate code to create POSCAR files from structures."""
    code_lines = []

    for name, structure_data in structures.items():
        # Always use .vasp extension for consistency (without using os.path)
        if '.' in name:
            # Remove extension by splitting on last dot
            base_name = name.rsplit('.', 1)[0]
        else:
            base_name = name
        vasp_filename = f"{base_name}.vasp"

        # Check if structure_data is already a pymatgen Structure
        if hasattr(structure_data, 'to'):
            # Already a pymatgen Structure object
            poscar_content = structure_data.to(fmt="poscar")
            poscar_content_escaped = repr(poscar_content)

            code_lines.append(f"""    with open("{vasp_filename}", "w") as f:
        f.write({poscar_content_escaped})
    print(f"✅ Created {{'{vasp_filename}'}}")""")
        else:
            # Assume it's a file path or needs to be converted
            code_lines.append(f"""    try:
        # Try to read the structure file
        from pathlib import Path
        if Path("{structure_data}").exists():
            # Read from file using ASE, then convert to pymatgen
            from ase.io import read
            from pymatgen.io.ase import AseAtomsAdaptor

            ase_atoms = read("{structure_data}")
            adaptor = AseAtomsAdaptor()
            pmg_structure = adaptor.get_structure(ase_atoms)
            poscar_content = pmg_structure.to(fmt="poscar")
        else:
            # Assume it's already POSCAR content
            poscar_content = "{structure_data}"

        with open("{vasp_filename}", "w") as f:
            f.write(poscar_content)
        print(f"✅ Created {{'{vasp_filename}'}}")
    except Exception as e:
        print(f"❌ Failed to create {{'{vasp_filename}'}}: {{e}}")""")

    return "\n".join(code_lines)


def _generate_calculator_setup_code_base(model_size, device, selected_model_key=None, dtype="float64",
                                    mace_head=None, mace_dispersion=False, mace_dispersion_xc="pbe",
                                    custom_mace_path=None, custom_upet_path=None,
                                    polar_settings=None, custom_sevennet_path=None, custom_grace_path=None,
                                    mace_enable_cueq=False, sevennet_enable_cueq=False,
                                    nequip_accel=None
                                    ):
    """Generate calculator setup code with support for all MLIP models."""
    # cuEquivariance (MACE + CUDA only); '' / None when it does not apply.
    _cueq_pre_i4 = mace_cueq_preamble(mace_enable_cueq, device, indent="    ")
    _cueq_arg = mace_cueq_arg(mace_enable_cueq, device)
    _cueq_off_arg = f", {_cueq_arg}" if _cueq_arg else ""

    # SevenNet tensor product accelerator (SevenNet + CUDA only).
    _7net_pre_i4 = sevennet_cueq_preamble(sevennet_enable_cueq, device, indent="    ")
    _7net_arg = sevennet_cueq_arg(sevennet_enable_cueq, device)
    _7net_kw = f", {_7net_arg}" if _7net_arg else ""

    # NequIP / Allegro kernel modifier (CUDA only). This builder emits its
    # calculator block indented into main(), so both pieces get 8 spaces.
    _nq_pre_i8 = nequip_accel_preamble(nequip_accel, device, indent="        ")
    _nq_apply_i8 = nequip_accel_apply_code(nequip_accel, device, model_var="_model",
                                           indent="        ")

    # Quantum ESPRESSO is an external DFT binary rather than an MLIP, so it
    # short-circuits the whole model-detection chain below.
    if is_qe_model(selected_model_key, model_size):
        return generate_qe_calculator_code(get_active_qe_settings(), indent="    ")

    # UMA comes from fairchem, which has its own loader (a predict unit plus a
    # task name) and nothing in common with the keyword-based MLIPs below.
    if is_uma_model(selected_model_key, model_size):
        _uma = get_active_uma_settings()
        _uma["model_id"] = uma_checkpoint_name(model_size)
        _uma["device"] = device
        return generate_uma_calculator_code(_uma, indent="    ")

    # DPA checkpoints come from Hugging Face and are driven by
    # deepmd.calculator.DP, which shares nothing with the keyword-based MLIPs.
    if is_dpa_model(selected_model_key, model_size):
        return generate_dpa_calculator_code(model_size, device=device, indent="    ")

    # ALIGNN-FF: a Figshare checkpoint folder handed to its own ASE calculator.
    if is_alignn_model(selected_model_key, model_size):
        return generate_alignn_calculator_code(model_size, device=device, indent="    ")

    # Prophet: a Hugging Face checkpoint; the spin model also takes magnetic moments.
    if is_prophet_model(selected_model_key, model_size):
        return generate_prophet_calculator_code(model_size, device=device, indent="    ")

    # HyFF: its own ASE calculator, eager engine (many distinct structures per run).
    if is_hyff_model(selected_model_key, model_size):
        return generate_hyff_calculator_code(model_size, device=device, indent="    ")

    # NEP: GPUMD evaluates the model; one GPUMD single point per call.
    if is_nep_model(selected_model_key, model_size):
        return generate_nep_calculator_code(model_size, indent="    ")

    # uMOF: MACE fine-tuned for MOFs, unpacked from a Figshare zip.
    if is_umof_model(selected_model_key, model_size):
        return generate_umof_calculator_code(model_size, device=device, dtype=dtype,
                                             indent="    ", enable_cueq=mace_enable_cueq)

    is_mace_polar = selected_model_key is not None and "POLAR" in selected_model_key.upper()
    if is_mace_polar:
        _ps = polar_settings or {}
        _charge = _ps.get('charge', 0)
        _spin = _ps.get('spin', 1)
        _efield = _ps.get('external_field', [0.0, 0.0, 0.0])

        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing MACE-POLAR-1 calculator on {{device}}...")
    print(f"🎯 Model: {model_size}")
    print(f"⚡ Charge:          {_charge}")
    print(f"⚡ Spin (2S+1):     {_spin}")
    print(f"⚡ External field:  {_efield} V/Å")
    print(f"⚙️  Dtype:          {dtype}")
    try:
        from mace.calculators import mace_polar

        calculator = mace_polar(
            model="{model_size}",
            device=device,
            default_dtype="{dtype}",
        )
        print(f"✅ MACE-POLAR-1 ({model_size}) initialized successfully on {{device}}")

    except ImportError:
        print("❌ mace_polar not available — pip install --upgrade mace-torch")
        raise
    except Exception as e:
        print(f"❌ MACE-POLAR-1 initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            try:
                calculator = mace_polar(
                    model="{model_size}",
                    device="cpu",
                    default_dtype="{dtype}",
                )
                print("✅ MACE-POLAR-1 initialized successfully on CPU (fallback)")
            except Exception as cpu_error:
                print(f"❌ CPU fallback also failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''
        return calc_code

    if is_custom_mace_model(model_size=model_size, selected_model_key=selected_model_key,
                            custom_mace_path=custom_mace_path):
        # Custom MACE model: explicit path, or a *.model file auto-discovered next
        # to the generated script.
        mace_args = []
        mace_args.append(f'model=_mace_model_path')

        if mace_head:
            mace_args.append(f'head="{mace_head}"')

        if mace_dispersion:
            mace_args.append(f'dispersion=True')
            mace_args.append(f'dispersion_xc="{mace_dispersion_xc}"')

        mace_args.append(f'default_dtype="{dtype}"')
        mace_args.append(f'device=device')

        if _cueq_arg:
            mace_args.append(_cueq_arg)
        mace_args_str = ',\n        '.join(mace_args)
        mace_args_cpu_str = ',\n        '.join(
            a for a in mace_args if not a.startswith("enable_cueq")
        ).replace('device=device', 'device="cpu"')

        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing MACE calculator with custom model...")
{_cueq_pre_i4}
{mace_model_resolution_code(custom_mace_path, indent="    ")}
    try:
        from mace.calculators import mace_mp

        print(f"⚙️  Device: {{device}}")
        print(f"⚙️  Dtype: {dtype}")'''

        if mace_head:
            calc_code += f'''
        print(f"🎯 Head: {mace_head}")'''

        if mace_dispersion:
            calc_code += f'''
        print(f"🔬 Dispersion: D3-{mace_dispersion_xc}")'''

        calc_code += f'''

        calculator = mace_mp(
            {mace_args_str}
        )
        print(f"✅ Custom MACE model initialized successfully on {{device}}")

    except Exception as e:
        print(f"❌ Custom MACE initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            try:
                calculator = mace_mp(
                    {mace_args_cpu_str}
                )
                print("✅ Custom MACE initialized successfully on CPU (fallback)")
            except Exception as cpu_error:
                print(f"❌ CPU fallback also failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''

        return calc_code
    # Determine model type from selected model key
    #is_petmad = selected_model_key is not None and selected_model_key.startswith("PET-MAD")
    #is_chgnet = selected_model_key is not None and selected_model_key.startswith("CHGNet")
    #is_sevennet = selected_model_key is not None and selected_model_key.startswith("SevenNet")
    #is_nequix = selected_model_key is not None and selected_model_key.startswith("Nequix")
    #is_mattersim = selected_model_key is not None and selected_model_key.startswith("MatterSim")
    #is_orb = selected_model_key is not None and selected_model_key.startswith("ORB")
    #is_mace_off = selected_model_key is not None and "OFF" in selected_model_key
    #is_url_model = isinstance(model_size, str) and (
    #        model_size.startswith("http://") or model_size.startswith("https://"))
    #is_upet = selected_model_key is not None and selected_model_key.startswith("UPET")

    is_petmad = selected_model_key is not None and "PET-MAD" in selected_model_key
    is_chgnet = selected_model_key is not None and "CHGNet" in selected_model_key
    is_sevennet = selected_model_key is not None and "SevenNet" in selected_model_key
    is_custom_sevennet = is_sevennet and (model_size == "7net:custom" or bool(custom_sevennet_path))
    is_nequix = selected_model_key is not None and "Nequix" in selected_model_key
    is_mattersim = selected_model_key is not None and "MatterSim" in selected_model_key
    is_orbmol = (selected_model_key is not None and "ORBMOL" in selected_model_key.upper()) or \
                (isinstance(model_size, str) and model_size.lower().startswith("orbmol"))
    is_orb = (selected_model_key is not None and "ORB" in selected_model_key.upper()) or is_orbmol
    is_mace_off = selected_model_key is not None and "OFF" in selected_model_key
    is_url_model = isinstance(model_size, str) and (
            "http://" in model_size or "https://" in model_size)
    is_upet = selected_model_key is not None and "UPET" in selected_model_key
    is_grace = selected_model_key is not None and "GRACE" in selected_model_key
    is_custom_grace = is_grace and (model_size == "grace:custom" or bool(custom_grace_path))
    is_allegro = selected_model_key is not None and selected_model_key.startswith(("Allegro", "NequIP"))

    if is_allegro:
        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing Allegro / NequIP calculator...")
    try:
        from nequip.model.saved_models.load_utils import load_saved_model
        from nequip.integrations.ase import NequIPCalculator
        from nequip.integrations.utils import basic_transforms, handle_chemical_species_map

{_nq_pre_i8}
        print(f"🎯 Using model: {model_size}")
        print("   First use downloads from nequip.net, then it is cached.")

        _model = load_saved_model("{model_size}")
{_nq_apply_i8}        _model.eval()
        _md = _model.metadata
        _type_names = _md["type_names"]
        if isinstance(_type_names, str):
            _type_names = _type_names.split()
        calculator = NequIPCalculator(
            model=_model,
            device=device,
            transforms=basic_transforms(
                _md,
                float(_md["r_max"]),
                _type_names,
                handle_chemical_species_map(True, _type_names),
                neighborlist_backend="matscipy",
            ),
        )
        print(f"✅ {selected_model_key} initialized successfully")

    except Exception as e:
        print(f"❌ Allegro / NequIP initialization failed: {{e}}")
        raise e'''
    elif is_nequix:

        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing Nequix calculator...")
    try:
        from nequix.calculator import NequixCalculator

        print(f"🎯 Using Nequix model: {model_size}")

        try:
            calculator = NequixCalculator("{model_size}", use_kernel=True)
        except ImportError:
            # OpenEquivariance kernels are an optional extra; fall back to pure JAX.
            calculator = NequixCalculator("{model_size}", use_kernel=False)
            print("ℹ️ OpenEquivariance kernels unavailable, using pure-JAX path")
        print(f"✅ Nequix {model_size} initialized successfully")

    except Exception as e:
        print(f"❌ Nequix initialization failed: {{e}}")
        raise e'''
    elif is_custom_grace:
        # Local / fine-tuned GRACE saved-model directory (contains saved_model.pb).
        #  * explicit path, or
        #  * a saved-model auto-discovered next to the generated script.
        _cgp = custom_grace_path or ""
        calc_code = f'''    import glob
    print(f"🔧 Initializing custom GRACE calculator...")
    from tensorpotential.calculator import TPCalculator

    def _is_complete_grace_model(d):
        # A GRACE/TF saved-model is a FOLDER: saved_model.pb + variables/ (+ assets/).
        return (os.path.exists(os.path.join(d, "saved_model.pb"))
                and os.path.isdir(os.path.join(d, "variables")))

    model_dir = r"{_cgp}".strip()
    if not model_dir:
        # No explicit path: find a COMPLETE GRACE saved-model next to this script.
        _here = os.path.dirname(os.path.abspath(__file__))
        _dirs = sorted({{os.path.dirname(p) for p in
                        glob.glob(os.path.join(_here, "**", "saved_model.pb"), recursive=True)}})
        _dirs = [d for d in _dirs if _is_complete_grace_model(d)]
        if not _dirs:
            raise FileNotFoundError(
                "No complete GRACE saved-model found next to this script "
                f"({{_here}}). A GRACE model is a FOLDER containing 'saved_model.pb' "
                "AND a 'variables/' sub-folder (plus 'assets/') — copy the whole "
                "model directory (e.g. '.../final_model'), not just saved_model.pb."
            )
        model_dir = _dirs[0]
        print(f"📁 Auto-discovered GRACE model: {{model_dir}}")
    else:
        print(f"📁 Using GRACE model: {{model_dir}}")

    if not _is_complete_grace_model(model_dir):
        raise FileNotFoundError(
            f"'{{model_dir}}' is not a complete GRACE saved-model. It must be the "
            "FOLDER that contains both 'saved_model.pb' and a 'variables/' sub-folder "
            "(plus 'assets/'). Copy the entire model directory, not just saved_model.pb."
        )

    calculator = TPCalculator(model=model_dir)
    print("✅ Custom GRACE model initialized successfully")'''

    elif is_grace:
        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing GRACE calculator...")
    print(f"🎯 Model: {model_size}")
    print("   Note: GRACE uses TensorFlow and auto-detects GPU.")

    try:
        from tensorpotential.calculator.foundation_models import grace_fm

        calculator = grace_fm("{model_size}")
        print(f"✅ GRACE {model_size} initialized successfully")

    except ImportError:
        print("❌ GRACE (tensorpotential) not available!")
        print("   Install with: pip install grace-tensorpotential")
        raise
    except Exception as e:
        print(f"❌ GRACE initialization failed: {{e}}")
        print("   Check model name is correct. Run: grace_models list")
        raise e'''
    elif is_upet:
        is_custom_upet_local = (model_size == "upet:custom")
        if is_custom_upet_local:
            upet_local_path = custom_upet_path or "/path/to/your/model.ckpt"

            d3_block_gpu = ""
            d3_block_cpu = ""
            if mace_dispersion:
                d3_block_gpu = f'''
        try:
            from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
            from ase.calculators.mixing import SumCalculator
            print("  Adding D3-BJ dispersion ({mace_dispersion_xc})...")
            dft_d3 = TorchDFTD3Calculator(device=device, xc="{mace_dispersion_xc}", damping="bj")
            calculator = SumCalculator([calculator, dft_d3])
            print(f"  ✅ D3-BJ/{mace_dispersion_xc} dispersion applied on {{device}}")
        except ImportError:
            print("  ⚠️ torch-dftd not installed — skipping dispersion. Run: pip install torch-dftd")
        except Exception as d3_err:
            print(f"  ⚠️ D3 dispersion failed ({{d3_err}}) — continuing without it")'''

                d3_block_cpu = f'''
                try:
                    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
                    from ase.calculators.mixing import SumCalculator
                    print("  Adding D3-BJ dispersion ({mace_dispersion_xc}) on CPU...")
                    dft_d3 = TorchDFTD3Calculator(device="cpu", xc="{mace_dispersion_xc}", damping="bj")
                    calculator = SumCalculator([calculator, dft_d3])
                    print("  ✅ D3-BJ/{mace_dispersion_xc} dispersion applied on CPU")
                except ImportError:
                    print("  ⚠️ torch-dftd not installed — skipping dispersion.")
                except Exception as d3_err:
                    print(f"  ⚠️ D3 dispersion failed ({{d3_err}}) — continuing without it")'''

            calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing custom UPET calculator from local .ckpt file...")
    print(f"📁 Model path: {upet_local_path}")

    if not os.path.exists("{upet_local_path}"):
        print(f"❌ Custom UPET .ckpt file not found: {upet_local_path}")
        raise FileNotFoundError(f"Model file not found: {upet_local_path}")

    try:
        from upet.calculator import UPETCalculator

        calculator = UPETCalculator(
            checkpoint_path="{upet_local_path}",
            device=device,
        )
        print(f"✅ Custom UPET model initialized successfully on {{device}}")
        {d3_block_gpu}
    except Exception as e:
        print(f"❌ Custom UPET initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ Falling back to CPU...")
            try:
                calculator = UPETCalculator(
                    checkpoint_path="{upet_local_path}",
                    device="cpu",
                )
                print("✅ Custom UPET initialized on CPU (fallback)")
                {d3_block_cpu}
            except Exception as cpu_error:
                print(f"❌ CPU fallback failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''

        else:
            upet_raw = model_size
            if upet_raw.startswith("upet:"):
                upet_raw = upet_raw[len("upet:"):]
            if "::" in upet_raw:
                upet_model_name, upet_version = upet_raw.split("::", 1)
            elif ":" in upet_raw:
                upet_model_name, upet_version = upet_raw.split(":", 1)
            else:
                upet_model_name = upet_raw
                upet_version = "latest"

            d3_block_gpu = ""
            d3_block_cpu = ""
            if mace_dispersion:
                d3_block_gpu = f'''
        try:
            from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
            from ase.calculators.mixing import SumCalculator
            print("  Adding D3-BJ dispersion ({mace_dispersion_xc})...")
            dft_d3 = TorchDFTD3Calculator(device=device, xc="{mace_dispersion_xc}", damping="bj")
            calculator = SumCalculator([calculator, dft_d3])
            print(f"  ✅ D3-BJ/{mace_dispersion_xc} dispersion applied on {{device}}")
        except ImportError:
            print("  ⚠️ torch-dftd not installed — skipping dispersion. Run: pip install torch-dftd")
        except Exception as d3_err:
            print(f"  ⚠️ D3 dispersion failed ({{d3_err}}) — continuing without it")'''
                d3_block_cpu = f'''
                try:
                    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
                    from ase.calculators.mixing import SumCalculator
                    print("  Adding D3-BJ dispersion ({mace_dispersion_xc}) on CPU...")
                    dft_d3 = TorchDFTD3Calculator(device="cpu", xc="{mace_dispersion_xc}", damping="bj")
                    calculator = SumCalculator([calculator, dft_d3])
                    print("  ✅ D3-BJ/{mace_dispersion_xc} dispersion applied on CPU")
                except ImportError:
                    print("  ⚠️ torch-dftd not installed — skipping dispersion.")
                except Exception as d3_err:
                    print(f"  ⚠️ D3 dispersion failed ({{d3_err}}) — continuing without it")'''

            calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing UPET calculator on {{device}}...")
    try:
        from upet.calculator import UPETCalculator
    
        upet_model_name = "{upet_model_name}"
        upet_version = "{upet_version}"
    
        print(f"🎯 Model: {{upet_model_name}}, Version: {{upet_version}}")
        print(f"⚙️  Device: {{device}}")
        print(f"⚙️  Dtype: {dtype}")
    
        calculator = UPETCalculator(
            model=upet_model_name,
            version=upet_version,
            device=device,
        )
        print(f"✅ UPET {{upet_model_name}} v{{upet_version}} initialized successfully on {{device}}")
        {d3_block_gpu}
    except Exception as e:
        print(f"❌ UPET initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            try:
                calculator = UPETCalculator(
                    model=upet_model_name,
                    version=upet_version,
                    device="cpu",
                )
                print("✅ UPET initialized successfully on CPU (fallback)")
        {d3_block_cpu}
            except Exception as cpu_error:
                print(f"❌ CPU fallback also failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''
    elif is_petmad:
        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing PET-MAD calculator...")
    try:
        from pet_mad.calculator import PETMADCalculator

        print(f"🎯 Using PET-MAD v1.0.2 (universal)")

        calculator = PETMADCalculator(
            version="v1.0.2",
            device=device
        )
        print(f"✅ PET-MAD v1.0.2 initialized successfully on {{device}}")
        print("   Trained on MAD dataset (95,595 structures)")

    except Exception as e:
        print(f"❌ PET-MAD initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            try:
                calculator = PETMADCalculator(
                    version="v1.0.2",
                    device="cpu"
                )
                print("✅ PET-MAD initialized successfully on CPU (fallback)")
            except Exception as cpu_error:
                print(f"❌ CPU fallback also failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''
    elif is_orb:
        # ORB setup
        _orbmol_v2_flag = (model_size == "orbmol_v2")
        _is_orbmol_flag = (isinstance(model_size, str) and model_size.lower().startswith("orbmol")) \
            or (selected_model_key is not None and "ORBMOL" in selected_model_key.upper())
        _orbmol_charge_default = (polar_settings or {}).get("charge", 0)
        _orbmol_spin_default = (polar_settings or {}).get("spin", 1)
        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing ORB calculator on {{device}}...")
    try:
        from orb_models.forcefield import pretrained
        try:
            from orb_models.forcefield.inference.calculator import ORBCalculator
        except ImportError:
            from orb_models.forcefield.calculator import ORBCalculator

        # Convert dtype to ORB precision format
        if "{dtype}" == "float32":
            precision = "float32-high"  # Recommended for GPU acceleration
        else:
            precision = "float32-highest"  # Higher precision option

        print(f"🎯 Using precision: {{precision}}")

        # Get the pretrained model function by name
        model_function = getattr(pretrained, "{model_size}")
        _orb_result = model_function(
            device=device,
            precision=precision
        )
        # orb-models v0.7.0+ returns (model, atoms_adapter); older returns model only
        if isinstance(_orb_result, tuple):
            orbff, _atoms_adapter = _orb_result
        else:
            orbff, _atoms_adapter = _orb_result, None
        if {_orbmol_v2_flag}:
            try:
                orbff.enable_stress()
                print("⚡ OrbMol-v2 stress prediction enabled")
            except Exception as _se:
                print(f"⚠️ OrbMol-v2 enable_stress() failed: {{_se}}")
        if _atoms_adapter is not None:
            calculator = ORBCalculator(orbff, _atoms_adapter, device=device)
        else:
            calculator = ORBCalculator(orbff, device=device)
        if {_is_orbmol_flag}:
            from ase.calculators.calculator import all_changes as _ac
            _orig_calc = calculator.calculate
            _ORBMOL_CHARGE = {_orbmol_charge_default}
            _ORBMOL_SPIN = {_orbmol_spin_default}
            # Install forward hook on LatentChargeHead (OrbMol-v2 only) to capture per-atom charges
            _orbmol_charge_slot = {{}}
            try:
                for _nm, _sub in orbff.named_modules():
                    if type(_sub).__name__ == "LatentChargeHead":
                        def _orbmol_hook(_m, _i, _o, _s=_orbmol_charge_slot):
                            try:
                                _s["v"] = _o.detach().cpu().numpy()
                            except Exception:
                                pass
                        _sub.register_forward_hook(_orbmol_hook)
                        print("⚡ OrbMol latent-charge capture hook installed")
                        break
            except Exception as _he:
                print(f"⚠️ Could not install OrbMol charge hook: {{_he}}")
            def _patched_calculate(atoms=None, properties=None, system_changes=_ac,
                                   _o=_orig_calc, _c=_ORBMOL_CHARGE, _s=_ORBMOL_SPIN,
                                   _slot=_orbmol_charge_slot, _calc=calculator):
                if atoms is not None:
                    atoms.info["charge"] = _c
                    atoms.info["spin"] = _s
                _slot.pop("v", None)
                _ret = _o(atoms=atoms, properties=properties, system_changes=system_changes)
                if _slot.get("v") is not None:
                    _calc.results["latent_charges"] = _slot["v"]
                return _ret
            calculator.calculate = _patched_calculate
            print(f"⚡ OrbMol charge/spin auto-injection enabled (charge={{_ORBMOL_CHARGE}}, spin={{_ORBMOL_SPIN}})")
        print(f"✅ ORB {model_size} initialized successfully on {{device}}")

    except Exception as e:
        print(f"❌ ORB initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            try:
                model_function = getattr(pretrained, "{model_size}")
                _orb_result = model_function(
                    device="cpu",
                    precision=precision
                )
                if isinstance(_orb_result, tuple):
                    orbff, _atoms_adapter = _orb_result
                else:
                    orbff, _atoms_adapter = _orb_result, None
                if {_orbmol_v2_flag}:
                    try:
                        orbff.enable_stress()
                        print("⚡ OrbMol-v2 stress prediction enabled")
                    except Exception as _se:
                        print(f"⚠️ OrbMol-v2 enable_stress() failed: {{_se}}")
                if _atoms_adapter is not None:
                    calculator = ORBCalculator(orbff, _atoms_adapter, device="cpu")
                else:
                    calculator = ORBCalculator(orbff, device="cpu")
                if {_is_orbmol_flag}:
                    from ase.calculators.calculator import all_changes as _ac
                    _orig_calc = calculator.calculate
                    _ORBMOL_CHARGE = {_orbmol_charge_default}
                    _ORBMOL_SPIN = {_orbmol_spin_default}
                    _orbmol_charge_slot = {{}}
                    try:
                        for _nm, _sub in orbff.named_modules():
                            if type(_sub).__name__ == "LatentChargeHead":
                                def _orbmol_hook(_m, _i, _o, _s=_orbmol_charge_slot):
                                    try:
                                        _s["v"] = _o.detach().cpu().numpy()
                                    except Exception:
                                        pass
                                _sub.register_forward_hook(_orbmol_hook)
                                break
                    except Exception:
                        pass
                    def _patched_calculate(atoms=None, properties=None, system_changes=_ac,
                                           _o=_orig_calc, _c=_ORBMOL_CHARGE, _s=_ORBMOL_SPIN,
                                           _slot=_orbmol_charge_slot, _calc=calculator):
                        if atoms is not None:
                            atoms.info["charge"] = _c
                            atoms.info["spin"] = _s
                        _slot.pop("v", None)
                        _ret = _o(atoms=atoms, properties=properties, system_changes=system_changes)
                        if _slot.get("v") is not None:
                            _calc.results["latent_charges"] = _slot["v"]
                        return _ret
                    calculator.calculate = _patched_calculate
                print("✅ ORB initialized successfully on CPU (fallback)")
            except Exception as cpu_error:
                print(f"❌ CPU fallback also failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''

    elif is_mattersim:
        # MatterSim setup
        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing MatterSim calculator on {{device}}...")
    try:
        from mattersim.forcefield import MatterSimCalculator

        # Determine model path based on model_size
        if "{model_size}" == "mattersim-1m":
            model_path = "MatterSim-v1.0.0-1M.pth"
        elif "{model_size}" == "mattersim-5m":
            model_path = "MatterSim-v1.0.0-5M.pth"
        else:
            model_path = "{model_size}"

        print(f"📁 Model path: {{model_path}}")

        calculator = MatterSimCalculator(
            load_path=model_path,
            device=device
        )
        print(f"✅ MatterSim {{model_path}} initialized successfully on {{device}}")

    except Exception as e:
        print(f"❌ MatterSim initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            try:
                calculator = MatterSimCalculator(
                    load_path=model_path,
                    device="cpu"
                )
                print("✅ MatterSim initialized successfully on CPU (fallback)")
            except Exception as cpu_error:
                print(f"❌ CPU fallback also failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''

    elif is_custom_sevennet:
        # Custom / fine-tuned SevenNet checkpoint (.pth).
        #  * If an explicit path was provided in the app, it is used directly.
        #  * Otherwise the script auto-discovers a single *.pth file sitting in
        #    the SAME folder as the generated script.
        _csp = custom_sevennet_path or ""
        calc_code = f'''    import glob
    device = "{device}"
    print(f"🔧 Initializing custom SevenNet calculator on {{device}}...")
    from sevenn.calculator import SevenNetCalculator
{_7net_pre_i4}

    _explicit_path = r"{_csp}".strip()
    if _explicit_path:
        model_path = _explicit_path
        print(f"📁 Using explicit SevenNet checkpoint path: {{model_path}}")
    else:
        # No explicit path: look for a *.pth checkpoint next to this script.
        script_dir = os.path.dirname(os.path.abspath(__file__))
        pth_files = sorted(glob.glob(os.path.join(script_dir, "*.pth")))
        if not pth_files:
            raise FileNotFoundError(
                "No SevenNet '.pth' checkpoint found next to this script "
                f"({{script_dir}}). Place your fine-tuned checkpoint here, or set "
                "an explicit path in the app."
            )
        if len(pth_files) > 1:
            print(f"⚠️ Multiple .pth files found in {{script_dir}}; using the first:")
            for _p in pth_files:
                print(f"     - {{os.path.basename(_p)}}")
        model_path = pth_files[0]
        print(f"📁 Auto-discovered SevenNet checkpoint: {{model_path}}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"SevenNet checkpoint not found: {{model_path}}")

    try:
        calculator = SevenNetCalculator(model=model_path, device=device{_7net_kw})
        print(f"✅ Custom SevenNet initialized successfully on {{device}}")
    except Exception as e:
        print(f"❌ Custom SevenNet initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            calculator = SevenNetCalculator(model=model_path, device="cpu")
            print("✅ Custom SevenNet initialized successfully on CPU (fallback)")
        else:
            raise e'''
        calc_code += sevennet_d3_code(device, indent="    ")

    elif is_sevennet:
        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing SevenNet calculator on {{device}}...")
{_7net_pre_i4}
    try:
        from sevenn.calculator import SevenNetCalculator

        print(f"🎯 Selected model: {selected_model_key}")
        print(f"🎯 Model function: {model_size}")

        if "{model_size}" == "7net-mf-ompa-mpa":
            calculator = SevenNetCalculator(model='7net-mf-ompa', modal='mpa', device=device{_7net_kw})
            print("✅ SevenNet 7net-mf-ompa (MPA modal) initialized successfully")
        elif "{model_size}" == "7net-mf-ompa-omat24":
            calculator = SevenNetCalculator(model='7net-mf-ompa', modal='omat24', device=device{_7net_kw})
            print("✅ SevenNet 7net-mf-ompa (OMat24 modal) initialized successfully")
        elif "{model_size}".startswith("7net-omni-"):
            modal = "{model_size}".split("7net-omni-")[1]
            calculator = SevenNetCalculator(model='7net-omni', modal=modal, device=device{_7net_kw})
            print(f"✅ SevenNet-Omni ({{modal}}) initialized successfully on {{device}}")
        else:
            calculator = SevenNetCalculator(model="{model_size}", device=device{_7net_kw})
            print(f"✅ SevenNet {model_size} initialized successfully on {{device}}")

    except Exception as e:
        print(f"❌ SevenNet initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            try:
                if "{model_size}" == "7net-mf-ompa-mpa":
                    calculator = SevenNetCalculator(model='7net-mf-ompa', modal='mpa', device="cpu")
                elif "{model_size}" == "7net-mf-ompa-omat24":
                    calculator = SevenNetCalculator(model='7net-mf-ompa', modal='omat24', device="cpu")
                elif "{model_size}".startswith("7net-omni-"):
                    modal = "{model_size}".split("7net-omni-")[1]
                    calculator = SevenNetCalculator(model='7net-omni', modal=modal, device="cpu")
                else:
                    calculator = SevenNetCalculator(model="{model_size}", device="cpu")
                print("✅ SevenNet initialized successfully on CPU (fallback)")
            except Exception as cpu_error:
                print(f"❌ CPU fallback also failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''
        # Sum the D3 term on afterwards: one path for the keyword, modal and
        # custom-checkpoint branches alike. This block sits inside main(), so
        # it takes the same 4-space indent as calc_code above.
        calc_code += sevennet_d3_code(device, indent="    ")

    elif is_chgnet:
        # CHGNet setup
        chgnet_version = model_size.split("-")[1] if "-" in model_size else "0.3.0"

        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing CHGNet calculator on {{device}}...")
    try:
        from chgnet.model.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator

        chgnet = CHGNet.load(model_name="{chgnet_version}", use_device=device, verbose=False)
        calculator = CHGNetCalculator(model=chgnet, use_device=device)
        print(f"✅ CHGNet {chgnet_version} initialized successfully on {{device}}")

    except Exception as e:
        print(f"❌ CHGNet initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            try:
                chgnet = CHGNet.load(model_name="{chgnet_version}", use_device="cpu", verbose=False)
                calculator = CHGNetCalculator(model=chgnet, use_device="cpu")
                print("✅ CHGNet initialized successfully on CPU (fallback)")
            except Exception as cpu_error:
                print(f"❌ CPU fallback also failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''

    elif is_mace_off:
        # MACE-OFF setup
        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing MACE-OFF calculator on {{device}}...")
{_cueq_pre_i4}    try:
        from mace.calculators import mace_off

        calculator = mace_off(
            model="{model_size}", default_dtype="{dtype}", device=device{_cueq_off_arg})
        print(f"✅ MACE-OFF calculator initialized successfully on {{device}}")

    except Exception as e:
        print(f"❌ MACE-OFF initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            try:
                calculator = mace_off(
                    model="{model_size}", default_dtype="{dtype}", device="cpu")
                print("✅ MACE-OFF calculator initialized successfully on CPU (fallback)")
            except Exception as cpu_error:
                print(f"❌ CPU fallback also failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''

    elif is_url_model:
        # NEW: URL-based foundation models (e.g., MACE-MH-0, MACE-MH-1, MACE-MATPES)
        model_filename = model_size.split("/")[-1]

        # Build the mace_mp arguments
        mace_args = []
        mace_args.append(f'model=local_model_path')
        mace_args.append(f'device=device')
        mace_args.append(f'default_dtype="{dtype}"')

        if mace_head:
            mace_args.append(f'head="{mace_head}"')

        if mace_dispersion:
            mace_args.append(f'dispersion=True')
            mace_args.append(f'dispersion_xc="{mace_dispersion_xc}"')

        if _cueq_arg:
            mace_args.append(_cueq_arg)
        mace_args_str = ',\n        '.join(mace_args)
        mace_args_cpu_str = ',\n        '.join(
            a for a in mace_args if not a.startswith("enable_cueq")
        ).replace('device=device', 'device="cpu"')

        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing MACE foundation model from URL...")

    def download_mace_model(model_url):
        """Download MACE model from URL and cache it."""
        from pathlib import Path
        import urllib.request

        model_filename = model_url.split("/")[-1]
        cache_dir = Path.home() / ".cache" / "mace_foundation_models"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / model_filename

        if model_path.exists():
            print(f"✅ Using cached model: {{model_filename}}")
            return str(model_path)

        print(f"📥 Downloading {{model_filename}}... (this may take a few minutes)")
        try:
            urllib.request.urlretrieve(model_url, str(model_path))
            print(f"✅ Model downloaded and cached")
            return str(model_path)
        except Exception as e:
            print(f"❌ Download failed: {{e}}")
            if model_path.exists():
                model_path.unlink()
            raise

{_cueq_pre_i4}    try:
        from mace.calculators import mace_mp

        model_url = "{model_size}"
        local_model_path = download_mace_model(model_url)
        print(f"📁 Model path: {{local_model_path}}")

        print(f"⚙️  Device: {{device}}")
        print(f"⚙️  Dtype: {dtype}")'''

        if mace_head:
            calc_code += f'''
        print(f"🎯 Head: {mace_head}")'''

        if mace_dispersion:
            calc_code += f'''
        print(f"🔬 Dispersion: D3-{mace_dispersion_xc}")'''

        calc_code += f'''

        calculator = mace_mp(
            {mace_args_str}
        )
        print(f"✅ MACE foundation model initialized successfully on {{device}}")

    except Exception as e:
        print(f"❌ MACE initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            try:
                calculator = mace_mp(
                    {mace_args_cpu_str}
                )
                print("✅ MACE initialized successfully on CPU (fallback)")
            except Exception as cpu_error:
                print(f"❌ CPU fallback also failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''

    else:
        # MACE-MP setup (default) - now with optional dispersion
        mace_args = []
        mace_args.append(f'model="{model_size}"')

        if mace_dispersion:
            mace_args.append(f'dispersion=True')
            mace_args.append(f'dispersion_xc="{mace_dispersion_xc}"')
        else:
            mace_args.append(f'dispersion=False')

        mace_args.append(f'default_dtype="{dtype}"')
        mace_args.append(f'device=device')

        if _cueq_arg:
            mace_args.append(_cueq_arg)
        mace_args_str = ', '.join(mace_args)
        mace_args_cpu_str = ', '.join(
            a for a in mace_args if not a.startswith("enable_cueq")
        ).replace('device=device', 'device="cpu"')

        calc_code = f'''    device = "{device}"
    print(f"🔧 Initializing MACE-MP calculator on {{device}}...")
{_cueq_pre_i4}'''

        if mace_dispersion:
            calc_code += f'''
    print(f"🔬 Dispersion correction: D3-{mace_dispersion_xc}")'''

        calc_code += f'''
    try:
        from mace.calculators import mace_mp

        calculator = mace_mp({mace_args_str})
        print(f"✅ MACE-MP calculator initialized successfully on {{device}}")

    except Exception as e:
        print(f"❌ MACE-MP initialization failed on {{device}}: {{e}}")
        if device == "cuda":
            print("⚠️ GPU initialization failed, falling back to CPU...")
            try:
                calculator = mace_mp({mace_args_cpu_str})
                print("✅ MACE-MP calculator initialized successfully on CPU (fallback)")
            except Exception as cpu_error:
                print(f"❌ CPU fallback also failed: {{cpu_error}}")
                raise cpu_error
        else:
            raise e'''

    return calc_code


def _generate_energy_only_code(calc_formation_energy, is_mace_polar=False, polar_settings=None,
                               is_orbmol=False):
    """Generate code for energy-only calculations."""
    polar_charge = (polar_settings or {}).get("charge", 0)
    polar_spin = (polar_settings or {}).get("spin", 1)
    polar_efield = (polar_settings or {}).get("external_field", [0.0, 0.0, 0.0])

    code = f'''    structure_files = expand_structure_files(sorted([f for f in os.listdir(".") if f.startswith("POSCAR") or f.endswith(".vasp") or f.endswith(".poscar") or f.endswith(".cif") or f.endswith(".xyz") or f.endswith(".extxyz")]))
    results, finished_structures = load_finished_results("results/energy_results.csv", structure_files)
    is_mace_polar = {is_mace_polar}
    is_orbmol = {is_orbmol}
    polar_settings = {{"charge": {polar_charge}, "spin": {polar_spin}, "external_field": {list(polar_efield)}}}
    polar_results_all = []
    print(f"📊 Found {{len(structure_files)}} structure files")

    reference_energies = {{}}'''

    if calc_formation_energy:
        code += '''
    print("🔬 Calculating atomic reference energies...")
    all_elements = set()
    for filename in structure_files:
        atoms = read(filename)
        for symbol in atoms.get_chemical_symbols():
            all_elements.add(symbol)

    print(f"🧪 Found elements: {', '.join(sorted(all_elements))}")

    for i, element in enumerate(sorted(all_elements)):
        print(f"  📍 Calculating reference for {element} ({i+1}/{len(all_elements)})...")
        atom = Atoms(element, positions=[(0, 0, 0)], cell=[20, 20, 20], pbc=True)
        atom.calc = calculator
        reference_energies[element] = atom.get_potential_energy()
        print(f"  ✅ {element}: {reference_energies[element]:.6f} eV")
        iso_xyz_filename = f"optimized_structures/IsolatedAtom_{element}.xyz"
        forces = atom.get_forces()
        with open(iso_xyz_filename, "w") as f:
            f.write("1\\n")
            lattice_string = "20.0 0.0 0.0 0.0 20.0 0.0 0.0 0.0 20.0"
            f.write(
                f'Lattice="{lattice_string}" '
                'Properties=species:S:1:pos:R:3:forces:R:3 '
                f'config_type=IsolatedAtom Energy={reference_energies[element]:.6f} pbc="F F F"\\n'
            )
            f.write(
                f"{element}  {0.0:12.6f} {0.0:12.6f} {0.0:12.6f} "
                f"{forces[0][0]:12.6f} {forces[0][1]:12.6f} {forces[0][2]:12.6f}\\n"
            )
        print(f"  💾 Saved isolated atom XYZ: {iso_xyz_filename}")'''

    code += '''

    for i, filename in enumerate(structure_files):
        if filename in finished_structures:
            print(f"\\n⏭️ Structure {i+1}/{len(structure_files)}: {filename} finished in an earlier run, skipped")
            continue
        print(f"\\n📊 Processing structure {i+1}/{len(structure_files)}: {filename}")
        structure_start_time = time.time()
        # Quantum ESPRESSO only: lets this structure's own spin/+U file be found.
        try:
            qe_set_structure_name(filename)
        except NameError:
            pass
        try:
            atoms = read(filename)
            atoms.calc = calculator

            if is_mace_polar:
                apply_polar_metadata(atoms, polar_settings)
                print(f"  ⚡ Polar metadata set — charge={atoms.info['charge']}, "
                      f"spin={atoms.info['spin']}, "
                      f"E_field={atoms.info['external_field']} V/Å")

            if is_orbmol:
                atoms.info["charge"] = int(polar_settings.get("charge", 0))
                atoms.info["spin"] = int(polar_settings.get("spin", 1))
                print(f"  ⚡ OrbMol metadata set — charge={atoms.info['charge']}, "
                      f"spin={atoms.info['spin']}")
                Path("orbmol_charges").mkdir(exist_ok=True)

            print(f"  🔬 Calculating energy for {len(atoms)} atoms...")
            energy = atoms.get_potential_energy()

            # Calculate forces
            print(f"  🔬 Calculating forces...")
            forces = atoms.get_forces()
            max_force = np.max(np.linalg.norm(forces, axis=1))

            # Get lattice parameters
            lattice = get_lattice_parameters(atoms)

            # Save XYZ file with lattice and force information.
            # Use os.path.splitext to strip any extension (.cif, .vasp, .poscar, …)
            # so output filenames don't end up like "mystructure.cif.xyz".
            base_name = os.path.splitext(filename)[0]
            base_name = base_name.replace('POSCAR_', '').replace('POSCAR', '')
            if not base_name:
                base_name = f"structure_{i+1}"

            #xyz_filename = f"results/{base_name}_energy.xyz"
            xyz_filename = f"optimized_structures/{i+1}_{base_name}.xyz"
            print(f"  💾 Saving XYZ file: {xyz_filename}")

            with open(xyz_filename, 'w') as xyz_file:
                num_atoms = len(atoms)
                cell_matrix = atoms.get_cell()
                lattice_string = " ".join([f"{x:.6f}" for row in cell_matrix for x in row])

                # Write number of atoms
                xyz_file.write(f"{num_atoms}\\n")

                # Write comment line with all information
                comment = (f'Energy={energy:.6f} Max_Force={max_force:.6f} '
                          f'a={lattice["a"]:.6f} b={lattice["b"]:.6f} c={lattice["c"]:.6f} '
                          f'alpha={lattice["alpha"]:.3f} beta={lattice["beta"]:.3f} gamma={lattice["gamma"]:.3f} '
                          f'Volume={lattice["volume"]:.6f} '
                          f'Lattice="{lattice_string}" '
                          f'Properties=species:S:1:pos:R:3:forces:R:3')
                xyz_file.write(f"{comment}\\n")

                # Write atomic positions and forces
                symbols = atoms.get_chemical_symbols()
                positions = atoms.get_positions()
                for j, (symbol, pos, force) in enumerate(zip(symbols, positions, forces)):
                    xyz_file.write(f"{symbol} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f} "
                                 f"{force[0]:12.6f} {force[1]:12.6f} {force[2]:12.6f}\\n")

            result = {
                "structure": filename,
                "energy_eV": energy,
                "max_force_eV_per_A": max_force,
                "calculation_type": "energy_only",
                "num_atoms": len(atoms),
                "xyz_file": xyz_filename
            }'''

    if calc_formation_energy:
        code += '''

            formation_energy = calculate_formation_energy(energy, atoms, reference_energies)
            result["formation_energy_eV_per_atom"] = formation_energy

            print(f"  ✅ Energy: {energy:.{E_DEC}f} eV")
            if formation_energy is not None:
                print(f"  ✅ Formation energy: {formation_energy:.{E_DEC}f} eV/atom")
            else:
                print(f"  ⚠️ Could not calculate formation energy")'''
    else:
        code += '''
            print(f"  ✅ Energy: {energy:.{E_DEC}f} eV")'''

    code += '''
            if is_orbmol:
                print(f"  ⚡ Extracting OrbMol latent charges for {filename}...")
                _base_name_orbmol = filename.replace('.vasp', '').replace('.poscar', '').replace('.extxyz', '').replace('.xyz', '').replace('POSCAR_', '').replace('POSCAR', '')
                if not _base_name_orbmol:
                    _base_name_orbmol = f"structure_{i+1}"
                orbmol_data = extract_orbmol_charges(atoms, filename)
                if orbmol_data.get("success"):
                    save_orbmol_charges(orbmol_data, atoms, _base_name_orbmol, output_dir="orbmol_charges")
                    result["orbmol_charge_min_e"] = orbmol_data["charge_min"]
                    result["orbmol_charge_max_e"] = orbmol_data["charge_max"]
                    result["orbmol_charge_sum_e"] = orbmol_data["charge_sum"]
                    result["orbmol_json"] = f"orbmol_charges/orbmol_{_base_name_orbmol}.json"
                else:
                    print(f"  ⚠️ OrbMol charges unavailable: {orbmol_data.get('error')}")

            if is_mace_polar:
                print(f"  ⚡ Extracting MACE-POLAR-1 outputs for {filename}...")
                base_name_for_polar = filename.replace('.vasp', '').replace('.poscar', '').replace('.extxyz', '').replace('.xyz', '').replace('POSCAR_', '').replace('POSCAR', '')
                if not base_name_for_polar:
                    base_name_for_polar = f"structure_{i+1}"
                polar_data = extract_polar_results(atoms, filename)
                save_polar_results(polar_data, atoms, base_name_for_polar, output_dir="polar_results")
                polar_results_all.append(polar_data)
                if polar_data.get("success"):
                    if polar_data.get("dipole_norm_eA") is not None:
                        result["dipole_norm_eA"] = polar_data["dipole_norm_eA"]
                        result["dipole_norm_Debye"] = polar_data.get("dipole_norm_Debye")
                    if polar_data.get("charges_sum_e") is not None:
                        result["charges_sum_e"] = polar_data["charges_sum_e"]
                        result["charges_min_e"] = polar_data["charges_min_e"]
                        result["charges_max_e"] = polar_data["charges_max_e"]
                    result["polar_json"] = f"polar_results/polar_{base_name_for_polar}.json"

            structure_time = time.time() - structure_start_time
            print(f"  ⏱️ Structure time: {structure_time:.1f}s")


            results.append(result)

            # Save results after each structure completes
            df_results = pd.DataFrame(results)
            df_results.to_csv("results/energy_results.csv", index=False)
            print(f"  💾 Results updated and saved")

        except Exception as e:
            print(f"  ❌ Failed: {e}")
            results.append({"structure": filename, "error": str(e)})

            # Save results even for failed structures
            df_results = pd.DataFrame(results)
            df_results.to_csv("results/energy_results.csv", index=False)
            print(f"  💾 Results updated and saved (with error)")

    # Final summary save
    df_results = pd.DataFrame(results)
    df_results.to_csv("results/energy_results.csv", index=False)

    print(f"\\n💾 Saved results to results/energy_results.csv")

    with open("results/energy_summary.txt", "w") as f:
        f.write("MACE Energy Calculation Results\\n")
        f.write("=" * 40 + "\\n\\n")
        for result in results:
            if "error" not in result:
                f.write(f"Structure: {result['structure']}\\n")
                f.write(f"Energy: {result['energy_eV']:.6f} eV\\n")
                f.write(f"Atoms: {result['num_atoms']}\\n")'''

    if calc_formation_energy:
        code += '''
                if "formation_energy_eV_per_atom" in result and result["formation_energy_eV_per_atom"] is not None:
                    f.write(f"Formation Energy: {result['formation_energy_eV_per_atom']:.6f} eV/atom\\n")'''

    code += '''
                f.write("\\n")
            else:
                f.write(f"Structure: {result['structure']} - ERROR: {result['error']}\\n\\n")

    print(f"💾 Saved summary to results/energy_summary.txt")
'''

    # Add plotting functionality
    code += '''
    # Generate energy plots
    print("\\n📊 Generating energy plots...")
    successful_results = [r for r in results if "error" not in r]

    if len(successful_results) > 0:
        try:
            import matplotlib.pyplot as plt

            # Set global font sizes
            plt.rcParams.update({
                'font.size': 18,
                'axes.titlesize': 24,
                'axes.labelsize': 20,
                'xtick.labelsize': 18,
                'ytick.labelsize': 18,
                'legend.fontsize': 18,
                'figure.titlesize': 26
            })

            # Prepare data
            structure_names = [r["structure"] for r in successful_results]
            energies = [r["energy_eV"] for r in successful_results]

            # 1. Total Energy Plot
            plt.figure(figsize=(16, 12))
            bars = plt.bar(range(len(structure_names)), energies, color='steelblue', alpha=0.7)
            plt.xlabel('Structure', fontsize=22, fontweight='bold')
            plt.ylabel('Total Energy (eV)', fontsize=22, fontweight='bold')
            plt.title('Total Energy Comparison', fontsize=26, fontweight='bold', pad=20)
            plt.xticks(range(len(structure_names)), [name.replace('.vasp', '').replace('POSCAR_', '') for name in structure_names], 
                      rotation=45, ha='right', fontsize=18, fontweight='bold')
            plt.yticks(fontsize=18, fontweight='bold')

            # Extend y-axis to accommodate labels above bars
            y_min, y_max = plt.ylim()
            y_range = y_max - y_min
            plt.ylim(y_min, y_max + y_range * 0.15)

            # Add vertical value labels above bars
            for i, (bar, energy) in enumerate(zip(bars, energies)):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + y_range * 0.02, 
                        f'{energy:.3f}', ha='center', va='bottom', fontsize=16, fontweight='bold', 
                        rotation=90, color='black')

            plt.tight_layout()
            plt.savefig('results/total_energy_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("  ✅ Saved total energy plot: results/total_energy_comparison.png")'''

    if calc_formation_energy:
        code += '''

            # 2. Formation Energy Plot
            formation_energies = [r.get("formation_energy_eV_per_atom") for r in successful_results]
            valid_formation = [(name, fe) for name, fe in zip(structure_names, formation_energies) if fe is not None]

            if valid_formation:
                valid_names, valid_fe = zip(*valid_formation)

                plt.figure(figsize=(16, 12))
                colors = ['green' if fe == min(valid_fe) else 'orange' for fe in valid_fe]
                bars = plt.bar(range(len(valid_names)), valid_fe, color=colors, alpha=0.7)
                plt.xlabel('Structure', fontsize=22, fontweight='bold')
                plt.ylabel('Formation Energy (eV/atom)', fontsize=22, fontweight='bold')
                plt.title('Formation Energy per Atom Comparison', fontsize=26, fontweight='bold', pad=20)
                plt.xticks(range(len(valid_names)), [name.replace('.vasp', '').replace('POSCAR_', '') for name in valid_names], 
                          rotation=45, ha='right', fontsize=18, fontweight='bold')
                plt.yticks(fontsize=18, fontweight='bold')

                # Extend y-axis to accommodate labels (handle positive and negative values)
                y_min, y_max = plt.ylim()
                y_range = y_max - y_min

                # Check if we have negative values
                has_negative = any(fe < 0 for fe in valid_fe)
                has_positive = any(fe > 0 for fe in valid_fe)

                if has_negative and has_positive:
                    plt.ylim(y_min - y_range * 0.15, y_max + y_range * 0.15)
                elif has_negative and not has_positive:
                    plt.ylim(y_min - y_range * 0.15, y_max + y_range * 0.05)
                else:
                    plt.ylim(y_min - y_range * 0.05, y_max + y_range * 0.15)

                # Add vertical value labels outside bars
                for i, (bar, fe) in enumerate(zip(bars, valid_fe)):
                    if fe >= 0:
                        y_pos = bar.get_height() + y_range * 0.02
                        va_align = 'bottom'
                    else:
                        y_pos = bar.get_height() - y_range * 0.02
                        va_align = 'top'
                    plt.text(bar.get_x() + bar.get_width()/2, y_pos, 
                            f'{fe:.4f}', ha='center', va=va_align, fontsize=16, fontweight='bold', 
                            rotation=90, color='black')

                plt.tight_layout()
                plt.savefig('results/formation_energy_comparison.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("  ✅ Saved formation energy plot: results/formation_energy_comparison.png")'''

    code += '''

            # 3. Relative Energy Plot
            if len(energies) > 1:
                min_energy = min(energies)
                relative_energies = [(e - min_energy) * 1000 for e in energies]  # Convert to meV

                plt.figure(figsize=(16, 12))
                colors = ['green' if re == 0 else 'orange' for re in relative_energies]
                bars = plt.bar(range(len(structure_names)), relative_energies, color=colors, alpha=0.7)
                plt.xlabel('Structure', fontsize=22, fontweight='bold')
                plt.ylabel('Relative Energy (meV)', fontsize=22, fontweight='bold')
                plt.title('Relative Energy Comparison (vs. Lowest Energy)', fontsize=26, fontweight='bold', pad=20)
                plt.xticks(range(len(structure_names)), [name.replace('.vasp', '').replace('POSCAR_', '') for name in structure_names], 
                          rotation=45, ha='right', fontsize=18, fontweight='bold')
                plt.yticks(fontsize=18, fontweight='bold')

                # Extend y-axis to accommodate labels above bars
                y_min, y_max = plt.ylim()
                y_range = max(relative_energies) if max(relative_energies) > 0 else 1
                plt.ylim(-y_range * 0.1, max(relative_energies) + y_range * 0.15)

                # Add vertical value labels above bars
                for i, (bar, re) in enumerate(zip(bars, relative_energies)):
                    if re > 0:
                        y_pos = bar.get_height() + y_range * 0.02
                        va_align = 'bottom'
                    else:
                        y_pos = y_range * 0.05  # Position above zero line for zero values
                        va_align = 'bottom'
                    plt.text(bar.get_x() + bar.get_width()/2, y_pos, 
                            f'{re:.1f}', ha='center', va=va_align, fontsize=16, fontweight='bold', 
                            rotation=90, color='black')

                plt.tight_layout()
                plt.savefig('results/relative_energy_comparison.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("  ✅ Saved relative energy plot: results/relative_energy_comparison.png")

            # Reset matplotlib settings
            plt.rcParams.update(plt.rcParamsDefault)

        except ImportError:
            print("  ⚠️ Matplotlib not available. Install with: pip install matplotlib")
        except Exception as e:
            print(f"  ⚠️ Error generating plots: {e}")

    else:
        print("  ℹ️ No successful calculations to plot")
'''
    return code

def _generate_elastic_code(elastic_params, optimization_params, calc_formation_energy):
    strain_magnitude = elastic_params.get('strain_magnitude', 0.01)
    use_multi_strain = elastic_params.get('use_multi_strain', True)
    ionic_relax = elastic_params.get('ionic_relax_after_strain', True)
    ionic_fmax = elastic_params.get('ionic_relax_fmax', 0.01)
    ionic_steps = elastic_params.get('ionic_relax_steps', 50)
    ionic_opt = elastic_params.get('ionic_relax_optimizer', 'LBFGS')
    ionic_log_interval = elastic_params.get('ionic_relax_log_interval', 1)
    pre_optimize = elastic_params.get('pre_optimize', True)
    pre_opt_steps = elastic_params.get('pre_opt_steps', 400)
    pre_opt_fmax = elastic_params.get('pre_opt_fmax', 0.01)
    pre_opt_optimizer = elastic_params.get('pre_opt_optimizer', 'LBFGS')
    pre_opt_lattice = elastic_params.get('pre_opt_lattice_mode', 'none')

    if use_multi_strain:
        strain_magnitudes_list = [-strain_magnitude, -strain_magnitude / 2, 0.0, strain_magnitude / 2, strain_magnitude]
    else:
        strain_magnitudes_list = [-strain_magnitude, strain_magnitude]

    strain_magnitudes_str = str(strain_magnitudes_list)

    code = f'''    structure_files = expand_structure_files(sorted([f for f in os.listdir(".") if f.startswith("POSCAR") or f.endswith(".vasp") or f.endswith(".poscar") or f.endswith(".cif") or f.endswith(".xyz") or f.endswith(".extxyz")]))
    results, finished_structures = load_finished_results("results/elastic_results.csv", structure_files)
    print(f"🔧 Found {{len(structure_files)}} structure files for elastic calculations")

    eV_to_GPa = 160.21766208
    strain_magnitudes = {strain_magnitudes_str}
    use_multi_strain = {use_multi_strain}
    ionic_relax = {ionic_relax}
    ionic_fmax = {ionic_fmax}
    ionic_steps = {ionic_steps}
    ionic_opt = "{ionic_opt}"
    ionic_log_interval = {ionic_log_interval}
    pre_optimize = {pre_optimize}
    pre_opt_steps = {pre_opt_steps}
    pre_opt_fmax = {pre_opt_fmax}
    pre_opt_optimizer = "{pre_opt_optimizer}"
    pre_opt_lattice = "{pre_opt_lattice}"   # 'none' | 'lengths' | 'full'

    print(f"⚙️ Strain magnitudes: {{strain_magnitudes}}")
    print(f"⚙️ Method: {{'linear fit' if use_multi_strain else 'central difference'}}")
    print(f"⚙️ Ionic relaxation after strain: {{ionic_relax}}")
    if ionic_relax:
        print(f"⚙️   fmax={{ionic_fmax}} eV/Å, max {{ionic_steps}} steps, {{ionic_opt}}")

    def voigt_strain_tensor(voigt_idx, delta):
        e = np.zeros((3, 3))
        if voigt_idx == 0:    e[0, 0] = delta
        elif voigt_idx == 1:  e[1, 1] = delta
        elif voigt_idx == 2:  e[2, 2] = delta
        elif voigt_idx == 3:  e[1, 2] = e[2, 1] = delta / 2
        elif voigt_idx == 4:  e[0, 2] = e[2, 0] = delta / 2
        elif voigt_idx == 5:  e[0, 1] = e[1, 0] = delta / 2
        return e

    def apply_strain(atoms, original_cell, original_positions, voigt_idx, delta):
        e = voigt_strain_tensor(voigt_idx, delta)
        T = np.eye(3) + e
        new_cell = np.dot(T, original_cell.T).T
        atoms.set_cell(new_cell, scale_atoms=False)
        atoms.set_positions(np.dot(T, original_positions.T).T)

    def restore_structure(atoms, original_cell, original_positions, calculator):
        atoms.set_cell(original_cell, scale_atoms=False)
        atoms.set_positions(original_positions)
        atoms.calc = calculator

    def relax_ions_after_strain(atoms, fmax, max_steps, opt_name, log_interval, label=""):
        if opt_name == "FIRE":
            opt = FIRE(atoms, logfile=None)
        elif opt_name == "FIRE2":
            opt = FIRE2(atoms, logfile=None)
        elif opt_name == "BFGS":
            opt = BFGS(atoms, logfile=None)
        else:
            opt = LBFGS(atoms, logfile=None)

        step_counter = [0]

        def observer():
            step_counter[0] += 1
            if step_counter[0] % log_interval == 0:
                current_fmax = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
                print(f"        {{label}}ionic step {{step_counter[0]:3d}}: fmax = {{current_fmax:.6f}} eV/Å"
                      + (" ✅" if current_fmax <= fmax else ""))

        opt.attach(observer, interval=1)
        opt.run(fmax=fmax, steps=max_steps)

        final_fmax = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
        converged = final_fmax <= fmax
        return opt.nsteps, final_fmax, converged

    def _xyz_frame(atoms, voigt_name, delta, frame_type):
        cell = atoms.get_cell()
        lattice_str = " ".join([f"{{x:.6f}}" for row in cell for x in row])
        symbols = atoms.get_chemical_symbols()
        positions = atoms.get_positions()
        forces = atoms.get_forces()
        energy = atoms.get_potential_energy()
        fmax = float(np.max(np.linalg.norm(forces, axis=1)))
        lines = []
        lines.append(str(len(atoms)))
        lines.append(
            f'Lattice="{{lattice_str}}" '
            f'Properties=species:S:1:pos:R:3:forces:R:3 '
            f'strain_component="{{voigt_name}}" '
            f'strain_magnitude={{delta:+.6f}} '
            f'frame_type="{{frame_type}}" '
            f'energy={{energy:.6f}} '
            f'max_force={{fmax:.6f}} '
            f'pbc="T T T"'
        )
        for sym, pos, force in zip(symbols, positions, forces):
            lines.append(
                f"{{sym}} {{pos[0]:12.6f}} {{pos[1]:12.6f}} {{pos[2]:12.6f}} "
                f"{{force[0]:12.6f}} {{force[1]:12.6f}} {{force[2]:12.6f}}"
            )
        return lines

    reference_energies = {{}}'''

    if calc_formation_energy:
        code += '''
    print("🔬 Calculating atomic reference energies...")
    all_elements = set()
    for filename in structure_files:
        atoms = read(filename)
        for symbol in atoms.get_chemical_symbols():
            all_elements.add(symbol)
    print(f"🧪 Found elements: {', '.join(sorted(all_elements))}")
    for i, element in enumerate(sorted(all_elements)):
        print(f"  📍 Calculating reference for {element} ({i+1}/{len(all_elements)})...")
        atom = Atoms(element, positions=[(0, 0, 0)], cell=[20, 20, 20], pbc=True)
        atom.calc = calculator
        reference_energies[element] = atom.get_potential_energy()
        print(f"  ✅ {element}: {reference_energies[element]:.6f} eV")'''

    code += '''

    voigt_names = ['xx', 'yy', 'zz', 'yz', 'xz', 'xy']

    for i, filename in enumerate(structure_files):
        if filename in finished_structures:
            print(f"\\n⏭️ Structure {i+1}/{len(structure_files)}: {filename} finished in an earlier run, skipped")
            continue
        print(f"\\n🔧 Processing structure {i+1}/{len(structure_files)}: {filename}")
        structure_start_time = time.time()
        # Quantum ESPRESSO only: lets this structure's own spin/+U file be found.
        try:
            qe_set_structure_name(filename)
        except NameError:
            pass
        try:
            atoms = read(filename)
            atoms.calc = calculator
            print(f"  📊 Structure has {len(atoms)} atoms")

            forces_init = atoms.get_forces()
            max_force_init = np.max(np.linalg.norm(forces_init, axis=1))
            if max_force_init > 0.05:
                print(f"  ⚠️ Warning: max force = {max_force_init:.4f} eV/Å — structure may not be well relaxed")

            base_name = filename.rsplit('.', 1)[0] if '.' in filename else filename

            if pre_optimize and pre_opt_steps > 0:
                print(f"  🔧 Running pre-elastic {pre_opt_optimizer} optimization "
                      f"(fmax={pre_opt_fmax} eV/Å, max {pre_opt_steps} steps)...")
                if pre_opt_lattice == "lengths":
                    pre_opt_target = FixAnglesCellFilter(
                        atoms, axis_mask=(True, True, True))
                    print("  Relaxing atoms + lattice lengths (a, b, c; angles fixed)")
                elif pre_opt_lattice == "full":
                    pre_opt_target = FrechetCellFilter(atoms)
                    print("  Relaxing atoms + full lattice (lengths + angles)")
                else:
                    pre_opt_target = atoms
                if pre_opt_optimizer == "FIRE":
                    pre_opt = FIRE(pre_opt_target, logfile=None)
                elif pre_opt_optimizer == "FIRE2":
                    pre_opt = FIRE2(pre_opt_target, logfile=None)
                elif pre_opt_optimizer == "BFGS":
                    pre_opt = BFGS(pre_opt_target, logfile=None)
                elif pre_opt_optimizer == "BFGSLineSearch (QuasiNewton)":
                    pre_opt = BFGSLineSearch(pre_opt_target, logfile=None)
                elif pre_opt_optimizer == "LBFGSLineSearch":
                    pre_opt = LBFGSLineSearch(pre_opt_target, logfile=None)
                elif pre_opt_optimizer == "MDMin":
                    pre_opt = MDMin(pre_opt_target, logfile=None)
                elif pre_opt_optimizer == "SciPyFminBFGS":
                    pre_opt = SciPyFminBFGS(pre_opt_target, logfile=None)
                elif pre_opt_optimizer == "SciPyFminCG":
                    pre_opt = SciPyFminCG(pre_opt_target, logfile=None)
                else:
                    pre_opt = LBFGS(pre_opt_target, logfile=None)

                step_counter_pre = [0]
                prev_energy_pre = [None]

                def pre_opt_observer():
                    step_counter_pre[0] += 1
                    f = atoms.get_forces()
                    fmax_now = float(np.max(np.linalg.norm(f, axis=1)))
                    e = atoms.get_potential_energy()
                    de = abs(e - prev_energy_pre[0]) if prev_energy_pre[0] is not None else float('inf')
                    prev_energy_pre[0] = e
                    print(f"    Pre-opt step {step_counter_pre[0]}: E={e:.6f} eV, "
                          f"fmax={fmax_now:.4f} eV/Å, ΔE={de:.2e} eV")

                pre_opt.attach(pre_opt_observer, interval=1)
                pre_opt.run(fmax=pre_opt_fmax, steps=pre_opt_steps)

                final_fmax_pre = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
                converged_pre = final_fmax_pre <= pre_opt_fmax
                print(f"  {'✅' if converged_pre else '⚠️'} Pre-optimization done: "
                      f"{pre_opt.nsteps} steps, fmax={final_fmax_pre:.4f} eV/Å "
                      f"{'(converged)' if converged_pre else '(not converged)'}")

                pre_opt_filename = f"optimized_structures/pre_optimized_{base_name}.vasp"
                write(pre_opt_filename, atoms, format='vasp', direct=True, sort=True)
                print(f"  💾 Saved pre-optimized structure: {pre_opt_filename}")
            else:
                print("  ⏭️ Skipping pre-optimization (disabled or 0 steps)")

            E0 = atoms.get_potential_energy()
            volume = atoms.get_volume()
            print(f"  Equilibrium energy: {E0:.6f} eV, Volume: {volume:.4f} Å³")

            original_cell = atoms.get_cell().copy()
            original_positions = atoms.get_positions().copy()
            n_atoms = len(atoms)
            n_total = 6 * len(strain_magnitudes)

            print(f"  Computing elastic tensor: 6 components × {len(strain_magnitudes)} magnitudes = {n_total} deformed structures...")
            if ionic_relax and n_atoms > 1:
                print(f"  Ionic relaxation ON (fmax={ionic_fmax} eV/Å, max {ionic_steps} steps, {ionic_opt})")
            elif n_atoms > 1:
                print(f"  ⚠️ Ionic relaxation OFF — clamped-ion elastic constants")

            C = np.zeros((6, 6))
            calc_idx = 0
            frames_before_relax = []
            frames_after_relax = []

            for j in range(6):
                stresses_j = []
                deltas_j = []

                for delta in strain_magnitudes:
                    calc_idx += 1
                    print(f"    [{calc_idx}/{n_total}] ε_{voigt_names[j]} = {delta:+.4f}")

                    apply_strain(atoms, original_cell, original_positions, j, delta)
                    atoms.calc = calculator

                    frames_before_relax.extend(
                        _xyz_frame(atoms, voigt_names[j], delta, "before_ionic_relax")
                    )

                    if ionic_relax and n_atoms > 1:
                        label = f"ε_{voigt_names[j]}={delta:+.4f} "
                        steps_taken, fmax_after, converged = relax_ions_after_strain(
                            atoms, ionic_fmax, ionic_steps, ionic_opt, ionic_log_interval, label
                        )
                        atoms.calc = calculator

                        frames_after_relax.extend(
                            _xyz_frame(atoms, voigt_names[j], delta, "after_ionic_relax")
                        )

                    sigma = atoms.get_stress(voigt=True)
                    stresses_j.append(sigma)
                    deltas_j.append(delta)

                    restore_structure(atoms, original_cell, original_positions, calculator)

                stresses_array = np.array(stresses_j)
                deltas_array = np.array(deltas_j)

                if len(deltas_j) >= 3:
                    for ii in range(6):
                        slope, _ = np.polyfit(deltas_array, stresses_array[:, ii], 1)
                        C[ii, j] = slope * eV_to_GPa

                    residuals = []
                    for ii in range(6):
                        fitted = np.polyval(
                            np.polyfit(deltas_array, stresses_array[:, ii], 1),
                            deltas_array
                        )
                        residuals.append(np.max(np.abs(stresses_array[:, ii] - fitted)))
                    max_residual_GPa = max(residuals) * eV_to_GPa
                    if max_residual_GPa > 1.0:
                        print(f"    ⚠️ Non-linear stress response for ε_{voigt_names[j]}: "
                              f"max residual = {max_residual_GPa:.2f} GPa")
                else:
                    for ii in range(6):
                        C[ii, j] = (
                            (stresses_j[1][ii] - stresses_j[0][ii])
                            / (deltas_j[1] - deltas_j[0])
                            * eV_to_GPa
                        )

            traj_before_filename = f"optimized_structures/elastic_deformations_before_relax_{base_name}.xyz"
            with open(traj_before_filename, 'w') as traj_f:
                traj_f.write("\\n".join(frames_before_relax) + "\\n")
            print(f"  💾 Saved deformation trajectory (before ionic relax): {traj_before_filename}")
            print(f"      {n_total} frames — one per deformed structure, raw affine positions")

            if ionic_relax and n_atoms > 1 and frames_after_relax:
                traj_after_filename = f"optimized_structures/elastic_deformations_after_relax_{base_name}.xyz"
                with open(traj_after_filename, 'w') as traj_f:
                    traj_f.write("\\n".join(frames_after_relax) + "\\n")
                print(f"  💾 Saved deformation trajectory (after ionic relax):  {traj_after_filename}")
                print(f"      {n_total} frames — one per deformed structure, ionically relaxed positions")
            else:
                print(f"  ℹ️ No after-relax trajectory saved "
                      f"({'ionic relax OFF' if not ionic_relax else 'single-atom cell — nothing to relax'})")

            asymmetry = float(np.max(np.abs(C - C.T)))
            C_GPa = (C + C.T) / 2.0
            #print(f"  Max asymmetry |C_ij - C_ji|: {asymmetry:.3f} GPa")
            K_voigt = (C_GPa[0,0] + C_GPa[1,1] + C_GPa[2,2]
                       + 2*(C_GPa[0,1] + C_GPa[0,2] + C_GPa[1,2])) / 9.0
            G_voigt = (C_GPa[0,0] + C_GPa[1,1] + C_GPa[2,2]
                       - C_GPa[0,1] - C_GPa[0,2] - C_GPa[1,2]
                       + 3*(C_GPa[3,3] + C_GPa[4,4] + C_GPa[5,5])) / 15.0

            try:
                S_GPa = np.linalg.inv(C_GPa)
                K_reuss = 1.0 / (S_GPa[0,0] + S_GPa[1,1] + S_GPa[2,2]
                                  + 2*(S_GPa[0,1] + S_GPa[0,2] + S_GPa[1,2]))
                G_reuss = 15.0 / (4*(S_GPa[0,0] + S_GPa[1,1] + S_GPa[2,2])
                                   - 4*(S_GPa[0,1] + S_GPa[0,2] + S_GPa[1,2])
                                   + 3*(S_GPa[3,3] + S_GPa[4,4] + S_GPa[5,5]))
                K_hill = (K_voigt + K_reuss) / 2.0
                G_hill = (G_voigt + G_reuss) / 2.0
                reuss_available = True
            except np.linalg.LinAlgError:
                print("  ⚠️ Elastic tensor is singular — using Voigt averages only")
                K_reuss = G_reuss = K_hill = G_hill = None
                S_GPa = None
                reuss_available = False

            K = K_hill if K_hill is not None else K_voigt
            G = G_hill if G_hill is not None else G_voigt
            E = (9*K*G) / (3*K + G)
            nu = (3*K - 2*G) / (2*(3*K + G))

            total_mass_amu = np.sum(atoms.get_masses())
            density = (total_mass_amu * 1.66053906660) / volume
            density_kg_m3 = density * 1000.0
            v_l = np.sqrt((K + 4*G/3) * 1e9 / density_kg_m3)
            v_t = np.sqrt(G * 1e9 / density_kg_m3)
            v_avg = ((1/v_l**3 + 2/v_t**3) / 3) ** (-1/3)

            h = 6.626e-34
            kB = 1.381e-23
            total_mass_kg = total_mass_amu * 1.66054e-27
            theta_D = (h/kB) * v_avg * (3 * n_atoms * density_kg_m3 / (4*np.pi*total_mass_kg))**(1/3)

            eigenvals = np.linalg.eigvals(C_GPa)
            mechanically_stable = bool(np.all(eigenvals > 0) and np.linalg.det(C_GPa) > 0)

            final_filename = f"optimized_structures/elastic_relaxed_{base_name}.vasp"
            write(final_filename, atoms, format='vasp', direct=True, sort=True)
            print(f"  💾 Saved structure used for elastic constants: {final_filename}")

            result = {
                "structure":                filename,
                "output_structure":         final_filename,
                "traj_before_relax":        traj_before_filename,
                "energy_eV":                float(E0),
                "calculation_type":         "elastic_properties",
                "method":                   "linear_fit_4_strains" if use_multi_strain else "central_difference",
                "ionic_relax_used":         ionic_relax,
                "asymmetry_GPa":            asymmetry,
                "elastic_tensor_GPa":       C_GPa.tolist(),
                "bulk_modulus_voigt_GPa":   float(K_voigt),
                "bulk_modulus_reuss_GPa":   float(K_reuss) if reuss_available else None,
                "bulk_modulus_hill_GPa":    float(K_hill)  if reuss_available else None,
                "shear_modulus_voigt_GPa":  float(G_voigt),
                "shear_modulus_reuss_GPa":  float(G_reuss) if reuss_available else None,
                "shear_modulus_hill_GPa":   float(G_hill)  if reuss_available else None,
                "youngs_modulus_GPa":       float(E),
                "poisson_ratio":            float(nu),
                "density_g_cm3":            float(density),
                "longitudinal_velocity_ms": float(v_l),
                "transverse_velocity_ms":   float(v_t),
                "average_velocity_ms":      float(v_avg),
                "debye_temperature_K":      float(theta_D),
                "mechanically_stable":      bool(mechanically_stable),
                "strain_magnitudes":        strain_magnitudes,
                "num_atoms":                int(n_atoms),
            }
            if ionic_relax and n_atoms > 1:
                result["traj_after_relax"] = traj_after_filename'''

    if calc_formation_energy:
        code += '''

            formation_energy = calculate_formation_energy(E0, atoms, reference_energies)
            result["formation_energy_eV_per_atom"] = formation_energy'''

    code += '''

            save_elastic_constants_to_csv(filename, C_GPa)

            elastic_data_dict = {
                "structure_name":             [filename],
                "output_structure":           [final_filename],
                "energy_eV":                  [float(E0)],
                "method":                     ["linear_fit_4_strains" if use_multi_strain else "central_difference"],
                "ionic_relax_used":           [ionic_relax],
                "asymmetry_GPa":              [asymmetry],
                "C11_GPa": [float(C_GPa[0,0])], "C22_GPa": [float(C_GPa[1,1])],
                "C33_GPa": [float(C_GPa[2,2])], "C44_GPa": [float(C_GPa[3,3])],
                "C55_GPa": [float(C_GPa[4,4])], "C66_GPa": [float(C_GPa[5,5])],
                "C12_GPa": [float(C_GPa[0,1])], "C13_GPa": [float(C_GPa[0,2])],
                "C23_GPa": [float(C_GPa[1,2])], "C14_GPa": [float(C_GPa[0,3])],
                "C15_GPa": [float(C_GPa[0,4])], "C16_GPa": [float(C_GPa[0,5])],
                "C24_GPa": [float(C_GPa[1,3])], "C25_GPa": [float(C_GPa[1,4])],
                "C26_GPa": [float(C_GPa[1,5])], "C34_GPa": [float(C_GPa[2,3])],
                "C35_GPa": [float(C_GPa[2,4])], "C36_GPa": [float(C_GPa[2,5])],
                "C45_GPa": [float(C_GPa[3,4])], "C46_GPa": [float(C_GPa[3,5])],
                "C56_GPa": [float(C_GPa[4,5])],
                "bulk_modulus_voigt_GPa":     [float(K_voigt)],
                "bulk_modulus_reuss_GPa":     [float(K_reuss) if reuss_available else None],
                "bulk_modulus_hill_GPa":      [float(K_hill)  if reuss_available else None],
                "shear_modulus_voigt_GPa":    [float(G_voigt)],
                "shear_modulus_reuss_GPa":    [float(G_reuss) if reuss_available else None],
                "shear_modulus_hill_GPa":     [float(G_hill)  if reuss_available else None],
                "youngs_modulus_GPa":         [float(E)],
                "poisson_ratio":              [float(nu)],
                "density_g_cm3":              [float(density)],
                "longitudinal_velocity_ms":   [float(v_l)],
                "transverse_velocity_ms":     [float(v_t)],
                "average_velocity_ms":        [float(v_avg)],
                "debye_temperature_K":        [float(theta_D)],
                "mechanically_stable":        [bool(mechanically_stable)],
                "num_atoms":                  [int(n_atoms)],
            }'''

    if calc_formation_energy:
        code += '''
            if formation_energy is not None:
                elastic_data_dict["formation_energy_eV_per_atom"] = [formation_energy]'''

    code += '''

            pd.DataFrame(elastic_data_dict).to_csv(
                f"results/elastic_data_{filename.replace('.', '_')}.csv", index=False)
            pd.DataFrame(C_GPa,
                         columns=['C_1','C_2','C_3','C_4','C_5','C_6'],
                         index=['C_1','C_2','C_3','C_4','C_5','C_6']
            ).to_csv(f"results/elastic_tensor_{filename.replace('.', '_')}.csv")

            structure_time = time.time() - structure_start_time
            print(f"  ✅ Elastic calculation completed in {structure_time:.1f}s")
            print(f"  ✅ Bulk modulus  (Hill): {K:.1f} GPa")
            print(f"  ✅ Shear modulus (Hill): {G:.1f} GPa")
            print(f"  ✅ Young's modulus:      {E:.1f} GPa")
            print(f"  ✅ Poisson's ratio:      {nu:.3f}")
            print(f"  ✅ Density:              {density:.3f} g/cm³")
            print(f"  ✅ Debye temperature:    {theta_D:.1f} K")
            print(f"  ✅ Mechanically stable:  {mechanically_stable}")
            print(f"  ✅ Max asymmetry:        {asymmetry:.3f} GPa")'''

    if calc_formation_energy:
        code += '''
            if formation_energy is not None:
                print(f"  ✅ Formation energy: {formation_energy:.{E_DEC}f} eV/atom")'''

    code += '''

            results.append(result)
            pd.DataFrame(results).to_csv("results/elastic_results.csv", index=False)
            print(f"  💾 Results updated and saved")

        except Exception as e:
            import traceback
            print(f"  ❌ Elastic calculation failed: {e}")
            print(traceback.format_exc())
            results.append({"structure": filename, "error": str(e)})
            pd.DataFrame(results).to_csv("results/elastic_results.csv", index=False)

    pd.DataFrame(results).to_csv("results/elastic_results.csv", index=False)
    print(f"\\n💾 Saved results to results/elastic_results.csv")

    with open("results/elastic_summary.txt", "w") as f:
        f.write("Elastic Properties Results\\n")
        f.write("=" * 50 + "\\n\\n")
        for result in results:
            if "error" not in result:
                f.write(f"Structure: {result['structure']}\\n")
                f.write(f"Output structure: {result.get('output_structure', 'N/A')}\\n")
                f.write(f"Trajectory (before relax): {result.get('traj_before_relax', 'N/A')}\\n")
                if "traj_after_relax" in result:
                    f.write(f"Trajectory (after relax):  {result['traj_after_relax']}\\n")
                f.write(f"Method: {result['method']}\\n")
                f.write(f"Ionic relaxation used: {result['ionic_relax_used']}\\n")
                f.write(f"Asymmetry: {result['asymmetry_GPa']:.3f} GPa\\n")
                f.write(f"Energy: {result['energy_eV']:.6f} eV\\n")
                K_out = result.get('bulk_modulus_hill_GPa') or result.get('bulk_modulus_voigt_GPa')
                G_out = result.get('shear_modulus_hill_GPa') or result.get('shear_modulus_voigt_GPa')
                f.write(f"Bulk Modulus (Hill): {K_out:.1f} GPa\\n")
                f.write(f"Shear Modulus (Hill): {G_out:.1f} GPa\\n")
                f.write(f"Young's Modulus: {result['youngs_modulus_GPa']:.1f} GPa\\n")
                f.write(f"Poisson's Ratio: {result['poisson_ratio']:.3f}\\n")
                f.write(f"Density: {result['density_g_cm3']:.3f} g/cm³\\n")
                f.write(f"Debye Temperature: {result['debye_temperature_K']:.1f} K\\n")
                f.write(f"Mechanically Stable: {result['mechanically_stable']}\\n")
                f.write(f"Atoms: {result['num_atoms']}\\n")'''

    if calc_formation_energy:
        code += '''
                if "formation_energy_eV_per_atom" in result and result["formation_energy_eV_per_atom"] is not None:
                    f.write(f"Formation Energy: {result['formation_energy_eV_per_atom']:.6f} eV/atom\\n")'''

    code += '''
                f.write("\\n")
            else:
                f.write(f"Structure: {result['structure']} - ERROR: {result['error']}\\n\\n")

    print(f"💾 Saved summary to results/elastic_summary.txt")

    print("\\n📊 Generating elastic properties plots...")
    successful_results = [r for r in results if "error" not in r]

    if len(successful_results) > 0:
        try:
            import matplotlib.pyplot as plt

            plt.rcParams.update({
                'font.size': 18, 'axes.titlesize': 24, 'axes.labelsize': 20,
                'xtick.labelsize': 18, 'ytick.labelsize': 18,
                'legend.fontsize': 18, 'figure.titlesize': 26
            })

            structure_names = [r["structure"] for r in successful_results]
            energies = [r["energy_eV"] for r in successful_results]

            plt.figure(figsize=(16, 10))
            bars = plt.bar(range(len(structure_names)), energies, color='steelblue', alpha=0.7)
            plt.xlabel('Structure', fontsize=22, fontweight='bold')
            plt.ylabel('Total Energy (eV)', fontsize=22, fontweight='bold')
            plt.title('Total Energy (Elastic Properties Calculation)', fontsize=26, fontweight='bold', pad=20)
            plt.xticks(range(len(structure_names)),
                       [name.replace('.vasp', '').replace('POSCAR_', '') for name in structure_names],
                       rotation=45, ha='right', fontsize=18, fontweight='bold')
            plt.yticks(fontsize=18, fontweight='bold')
            for i, (bar, energy, result) in enumerate(zip(bars, energies, successful_results)):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(energies)*0.01,
                        f'{energy:.3f}', ha='center', va='bottom', fontsize=16, fontweight='bold')
                stable = result.get("mechanically_stable", False)
                plt.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() - abs(max(energies)-min(energies))*0.05,
                        '✓' if stable else '✗', ha='center', va='center',
                        fontsize=20, color='green' if stable else 'red', fontweight='bold')
            plt.tight_layout()
            plt.savefig('results/elastic_total_energy_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("  ✅ Saved: results/elastic_total_energy_comparison.png")'''

    if calc_formation_energy:
        code += '''

            formation_energies = [r.get("formation_energy_eV_per_atom") for r in successful_results]
            valid_formation = [(name, fe, result) for name, fe, result
                               in zip(structure_names, formation_energies, successful_results)
                               if fe is not None]
            if valid_formation:
                valid_names, valid_fe, valid_results = zip(*valid_formation)
                plt.figure(figsize=(16, 10))
                colors = ['green' if fe == min(valid_fe) else 'orange' for fe in valid_fe]
                bars = plt.bar(range(len(valid_names)), valid_fe, color=colors, alpha=0.7)
                plt.xlabel('Structure', fontsize=22, fontweight='bold')
                plt.ylabel('Formation Energy (eV/atom)', fontsize=22, fontweight='bold')
                plt.title('Formation Energy per Atom (Elastic Properties)', fontsize=26, fontweight='bold', pad=20)
                plt.xticks(range(len(valid_names)),
                           [name.replace('.vasp', '').replace('POSCAR_', '') for name in valid_names],
                           rotation=45, ha='right', fontsize=18, fontweight='bold')
                plt.yticks(fontsize=18, fontweight='bold')
                for i, (bar, fe, result) in enumerate(zip(bars, valid_fe, valid_results)):
                    plt.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + (max(valid_fe)-min(valid_fe))*0.02,
                            f'{fe:.4f}', ha='center', va='bottom', fontsize=16, fontweight='bold')
                    stable = result.get("mechanically_stable", False)
                    plt.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() - abs(max(valid_fe)-min(valid_fe))*0.08,
                            '✓' if stable else '✗', ha='center', va='center',
                            fontsize=20, color='green' if stable else 'red', fontweight='bold')
                plt.axhline(y=0, color='red', linestyle='--', alpha=0.7, linewidth=2)
                plt.tight_layout()
                plt.savefig('results/elastic_formation_energy_comparison.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("  ✅ Saved: results/elastic_formation_energy_comparison.png")'''

    code += '''

            if len(energies) > 1:
                min_energy = min(energies)
                relative_energies = [(e - min_energy) * 1000 for e in energies]
                plt.figure(figsize=(16, 10))
                colors = ['green' if re == 0 else 'orange' for re in relative_energies]
                bars = plt.bar(range(len(structure_names)), relative_energies, color=colors, alpha=0.7)
                plt.xlabel('Structure', fontsize=22, fontweight='bold')
                plt.ylabel('Relative Energy (meV)', fontsize=22, fontweight='bold')
                plt.title('Relative Energy Comparison (Elastic Properties, vs. Lowest Energy)',
                          fontsize=26, fontweight='bold', pad=20)
                plt.xticks(range(len(structure_names)),
                           [name.replace('.vasp', '').replace('POSCAR_', '') for name in structure_names],
                           rotation=45, ha='right', fontsize=18, fontweight='bold')
                plt.yticks(fontsize=18, fontweight='bold')
                y_range = max(relative_energies) if max(relative_energies) > 0 else 1
                plt.ylim(-y_range * 0.1, max(relative_energies) + y_range * 0.15)
                for i, (bar, re) in enumerate(zip(bars, relative_energies)):
                    y_pos = bar.get_height() + y_range * 0.02 if re > 0 else y_range * 0.05
                    plt.text(bar.get_x() + bar.get_width()/2, y_pos,
                            f'{re:.1f}', ha='center', va='bottom', fontsize=16, fontweight='bold',
                            rotation=90)
                plt.tight_layout()
                plt.savefig('results/elastic_relative_energy_comparison.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("  ✅ Saved: results/elastic_relative_energy_comparison.png")

            bulk_moduli = []
            for result in successful_results:
                bulk_hill  = result.get("bulk_modulus_hill_GPa")
                bulk_voigt = result.get("bulk_modulus_voigt_GPa")
                bulk_moduli.append(bulk_hill if bulk_hill is not None else bulk_voigt)

            plt.figure(figsize=(16, 10))
            colors = ['green' if result.get("mechanically_stable", False) else 'red'
                      for result in successful_results]
            bars = plt.bar(range(len(structure_names)), bulk_moduli, color=colors, alpha=0.7)
            plt.xlabel('Structure', fontsize=22, fontweight='bold')
            plt.ylabel('Bulk Modulus (GPa)', fontsize=22, fontweight='bold')
            plt.title('Bulk Modulus Comparison', fontsize=26, fontweight='bold', pad=20)
            plt.xticks(range(len(structure_names)),
                       [name.replace('.vasp', '').replace('POSCAR_', '') for name in structure_names],
                       rotation=45, ha='right', fontsize=18, fontweight='bold')
            plt.yticks(fontsize=18, fontweight='bold')
            for i, (bar, bulk, result) in enumerate(zip(bars, bulk_moduli, successful_results)):
                plt.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + max(bulk_moduli)*0.01,
                        f'{bulk:.1f}', ha='center', va='bottom', fontsize=16, fontweight='bold')
                shear_hill  = result.get("shear_modulus_hill_GPa")
                shear_voigt = result.get("shear_modulus_voigt_GPa")
                shear_value = shear_hill if shear_hill is not None else shear_voigt
                youngs_value = result.get("youngs_modulus_GPa")
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height()*0.5,
                        f'G: {shear_value:.0f}\\nE: {youngs_value:.0f}',
                        ha='center', va='center', fontsize=14, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
            import matplotlib.patches as mpatches
            stable_patch   = mpatches.Patch(color='green', alpha=0.7, label='Mechanically Stable')
            unstable_patch = mpatches.Patch(color='red',   alpha=0.7, label='Mechanically Unstable')
            plt.legend(handles=[stable_patch, unstable_patch], loc='upper right', fontsize=18)
            plt.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            plt.savefig('results/bulk_modulus_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("  ✅ Saved: results/bulk_modulus_comparison.png")

            if len(successful_results) > 1:
                shear_moduli  = []
                youngs_moduli = []
                poisson_ratios = []
                debye_temps   = []
                for result in successful_results:
                    shear_hill  = result.get("shear_modulus_hill_GPa")
                    shear_voigt = result.get("shear_modulus_voigt_GPa")
                    shear_moduli.append(shear_hill if shear_hill is not None else shear_voigt)
                    youngs_moduli.append(result.get("youngs_modulus_GPa", 0))
                    poisson_ratios.append(result.get("poisson_ratio", 0))
                    debye_temps.append(result.get("debye_temperature_K", 0))

                fig, axes = plt.subplots(2, 2, figsize=(20, 16))
                fig.suptitle('Elastic Properties Comparison', fontsize=28, fontweight='bold')
                short_names = [name.replace('.vasp', '').replace('POSCAR_', '')
                               for name in structure_names]

                axes[0, 0].bar(range(len(short_names)), shear_moduli, color='orange', alpha=0.7)
                axes[0, 0].set_title('Shear Modulus (Hill)', fontsize=22, fontweight='bold')
                axes[0, 0].set_ylabel('G (GPa)', fontsize=20, fontweight='bold')
                axes[0, 0].set_xticks(range(len(short_names)))
                axes[0, 0].set_xticklabels(short_names, rotation=45, ha='right', fontsize=16)
                for i, val in enumerate(shear_moduli):
                    axes[0, 0].text(i, val + max(shear_moduli)*0.01, f'{val:.1f}',
                                   ha='center', va='bottom', fontsize=14, fontweight='bold')

                axes[0, 1].bar(range(len(short_names)), youngs_moduli, color='purple', alpha=0.7)
                axes[0, 1].set_title("Young's Modulus", fontsize=22, fontweight='bold')
                axes[0, 1].set_ylabel('E (GPa)', fontsize=20, fontweight='bold')
                axes[0, 1].set_xticks(range(len(short_names)))
                axes[0, 1].set_xticklabels(short_names, rotation=45, ha='right', fontsize=16)
                for i, val in enumerate(youngs_moduli):
                    axes[0, 1].text(i, val + max(youngs_moduli)*0.01, f'{val:.1f}',
                                   ha='center', va='bottom', fontsize=14, fontweight='bold')

                axes[1, 0].bar(range(len(short_names)), poisson_ratios, color='teal', alpha=0.7)
                axes[1, 0].set_title("Poisson's Ratio", fontsize=22, fontweight='bold')
                axes[1, 0].set_ylabel('ν', fontsize=20, fontweight='bold')
                axes[1, 0].set_xticks(range(len(short_names)))
                axes[1, 0].set_xticklabels(short_names, rotation=45, ha='right', fontsize=16)
                axes[1, 0].axhline(y=0.25, color='red', linestyle='--', alpha=0.5,
                                   linewidth=2, label='ν = 0.25')
                axes[1, 0].legend(fontsize=16)
                for i, val in enumerate(poisson_ratios):
                    axes[1, 0].text(i, val + max(poisson_ratios)*0.01, f'{val:.3f}',
                                   ha='center', va='bottom', fontsize=14, fontweight='bold')

                axes[1, 1].bar(range(len(short_names)), debye_temps, color='brown', alpha=0.7)
                axes[1, 1].set_title('Debye Temperature', fontsize=22, fontweight='bold')
                axes[1, 1].set_ylabel('θ_D (K)', fontsize=20, fontweight='bold')
                axes[1, 1].set_xticks(range(len(short_names)))
                axes[1, 1].set_xticklabels(short_names, rotation=45, ha='right', fontsize=16)
                for i, val in enumerate(debye_temps):
                    axes[1, 1].text(i, val + max(debye_temps)*0.01, f'{val:.0f}',
                                   ha='center', va='bottom', fontsize=14, fontweight='bold')

                for ax in axes.flat:
                    ax.tick_params(axis='both', labelsize=16)
                    ax.grid(True, alpha=0.3, axis='y')

                plt.tight_layout()
                plt.savefig('results/elastic_properties_overview.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("  ✅ Saved: results/elastic_properties_overview.png")

                fig, ax = plt.subplots(figsize=(10, 8))
                scatter_colors = ['green' if result.get("mechanically_stable", False) else 'red'
                                  for result in successful_results]
                ax.scatter(bulk_moduli, shear_moduli, c=scatter_colors,
                           s=200, alpha=0.8, edgecolors='black', linewidth=1.5, zorder=5)
                for i, name in enumerate(short_names):
                    ax.annotate(name, (bulk_moduli[i], shear_moduli[i]),
                               textcoords="offset points", xytext=(8, 8),
                               fontsize=14, fontweight='bold')
                ax.set_xlabel('Bulk Modulus K (GPa)', fontsize=20, fontweight='bold')
                ax.set_ylabel('Shear Modulus G (GPa)', fontsize=20, fontweight='bold')
                ax.set_title('Pugh Diagram: K vs G', fontsize=24, fontweight='bold', pad=15)
                ax.tick_params(axis='both', labelsize=16)
                ax.grid(True, alpha=0.3)
                stable_p   = mpatches.Patch(color='green', alpha=0.8, label='Mechanically Stable')
                unstable_p = mpatches.Patch(color='red',   alpha=0.8, label='Mechanically Unstable')
                ax.legend(handles=[stable_p, unstable_p], fontsize=16)
                plt.tight_layout()
                plt.savefig('results/pugh_diagram_K_vs_G.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("  ✅ Saved: results/pugh_diagram_K_vs_G.png")

                pugh_ratios = [K_val/G_val if G_val != 0 else 0
                               for K_val, G_val in zip(bulk_moduli, shear_moduli)]
                colors_pugh = ['red' if ratio > 1.75 else 'green' for ratio in pugh_ratios]
                fig, ax = plt.subplots(figsize=(10, 8))
                bars = ax.bar(range(len(short_names)), pugh_ratios, color=colors_pugh, alpha=0.7)
                ax.axhline(y=1.75, color='black', linestyle='--', linewidth=2,
                          label='Pugh criterion (K/G = 1.75)')
                ax.set_xlabel('Structure', fontsize=20, fontweight='bold')
                ax.set_ylabel('K/G ratio', fontsize=20, fontweight='bold')
                ax.set_title('Pugh Ratio (K/G): Ductile vs Brittle', fontsize=24, fontweight='bold', pad=15)
                ax.set_xticks(range(len(short_names)))
                ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=16)
                ax.tick_params(axis='both', labelsize=16)
                ax.grid(True, alpha=0.3, axis='y')
                for i, (bar, ratio) in enumerate(zip(bars, pugh_ratios)):
                    behavior = 'Ductile' if ratio > 1.75 else 'Brittle'
                    ax.text(bar.get_x() + bar.get_width()/2,
                           bar.get_height() + max(pugh_ratios)*0.02,
                           f'{ratio:.2f}\\n({behavior})',
                           ha='center', va='bottom', fontsize=13, fontweight='bold')
                ductile_p = mpatches.Patch(color='red',   alpha=0.7, label='Ductile (K/G > 1.75)')
                brittle_p = mpatches.Patch(color='green', alpha=0.7, label='Brittle (K/G < 1.75)')
                ax.legend(handles=[ductile_p, brittle_p], fontsize=16)
                plt.tight_layout()
                plt.savefig('results/pugh_ratio_ductile_brittle.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("  ✅ Saved: results/pugh_ratio_ductile_brittle.png")

            plt.rcParams.update(plt.rcParamsDefault)

        except ImportError:
            print("  ⚠️ Matplotlib not available. Install with: pip install matplotlib")
        except Exception as e:
            print(f"  ⚠️ Error generating plots: {e}")
            import traceback
            print(traceback.format_exc())
    else:
        print("  ℹ️ No successful calculations to plot")
'''
    return code


def _generate_utility_functions():
    """Generate utility functions needed by the script."""
    return '''

# Multi-frame .xyz / .extxyz input: every frame is calculated as its own
# structure, named <file>_frame0001.extxyz, <file>_frame0002.extxyz, ...
# A frame whose comment line carries a name (name=..., structure_name=...,
# config_name=..., label=..., config_type=...) gets it appended: <file>_frame0001_<name>.extxyz.
# The frames are kept in memory; read() below serves them by that name.
_STRUCTURE_FRAMES = {}
_FRAME_NAME_KEYS = ("name", "structure_name", "config_name", "label", "system_name", "config_type")
_ase_read = read


def _frame_name(frame):
    for key in _FRAME_NAME_KEYS:
        value = frame.info.get(key)
        if value is not None and str(value).strip():
            safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(value).strip())
            return safe.strip("._")[:80]
    return ""


def expand_structure_files(files):
    expanded = []
    for f in files:
        if f.lower().endswith((".xyz", ".extxyz")):
            try:
                frames = _ase_read(f, index=":")
            except Exception as e:
                print(f"  ⚠️ Could not read the frames of {f}: {e}")
                frames = None
            if frames and len(frames) > 1:
                base = os.path.splitext(f)[0]
                width = max(4, len(str(len(frames))))
                for k, frame in enumerate(frames, 1):
                    name = _frame_name(frame)
                    label = f"{base}_frame{k:0{width}d}" + (f"_{name}" if name else "") + ".extxyz"
                    _STRUCTURE_FRAMES[label] = frame
                    expanded.append(label)
                print(f"🎞️ {f}: {len(frames)} frames, each calculated as a separate structure")
                continue
        expanded.append(f)
    return expanded


def read(filename, *args, **kwargs):
    if isinstance(filename, str) and filename in _STRUCTURE_FRAMES and not args and not kwargs:
        return _STRUCTURE_FRAMES[filename].copy()
    return _ase_read(filename, *args, **kwargs)


# Restart in the same folder: structures that an earlier run of this same
# script finished without an error are skipped and their result rows kept.
# The script's own text is the fingerprint, so a run with other settings or
# another model starts over. Set RESUME_FINISHED = False to recalculate all.
RESUME_FINISHED = True


def _script_fingerprint():
    import hashlib
    try:
        with open(os.path.abspath(__file__), encoding="utf-8") as fh:
            lines = [l for l in fh if not l.startswith("Generated on:")]
    except Exception:
        return None
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def load_finished_results(csv_path, structure_files):
    """(result rows to keep, names of finished structures) for a restart."""
    rows, finished = [], set()
    fingerprint = _script_fingerprint()
    stamp_path = os.path.join(os.path.dirname(csv_path),
                              "." + os.path.basename(csv_path) + ".script_sha256")
    if RESUME_FINISHED and fingerprint and os.path.exists(csv_path):
        previous = None
        if os.path.exists(stamp_path):
            with open(stamp_path) as fh:
                previous = fh.read().strip()
        if previous != fingerprint:
            print(f"♻️ {csv_path} comes from another script or other settings: "
                  f"all structures are calculated again")
        else:
            try:
                records = pd.read_csv(csv_path).to_dict("records")
            except Exception as e:
                print(f"♻️ Could not read {csv_path} ({e}): all structures are calculated again")
                records = []
            for rec in records:
                rec = {k: v for k, v in rec.items() if not (isinstance(v, float) and v != v)}
                name = rec.get("structure")
                if "error" in rec or name not in structure_files or name in finished:
                    continue
                rows.append(rec)
                finished.add(name)
            if finished:
                print(f"♻️ Restart: {len(finished)} of {len(structure_files)} structures already "
                      f"finished in {csv_path}, only the remaining ones are calculated "
                      f"(set RESUME_FINISHED = False to recalculate all)")
    if fingerprint:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        with open(stamp_path, "w") as fh:
            fh.write(fingerprint)
    return rows, finished


def extract_polar_results(atoms, structure_name):
    """Extract MACE-POLAR-1 outputs (dipole, charges, density coefficients,
    spin charge density) from the calculator results."""
    try:
        res = atoms.calc.results if (hasattr(atoms, "calc") and atoms.calc is not None) else {}

        dipole   = res.get("dipole")
        charges  = res.get("charges")
        rho      = res.get("density_coefficients")
        rho_spin = res.get("spin_charge_density")

        out = {
            "structure":            structure_name,
            "success":              True,
            "dipole":               np.array(dipole).tolist()   if dipole   is not None else None,
            "charges":              np.array(charges).tolist()  if charges  is not None else None,
            "density_coefficients": np.array(rho).tolist()      if rho      is not None else None,
            "spin_charge_density":  np.array(rho_spin).tolist() if rho_spin is not None else None,
        }

        if dipole is not None:
            mu = np.asarray(dipole, dtype=float)
            mu_norm = float(np.linalg.norm(mu))
            mu_D = mu_norm * 4.803  # eÅ → Debye
            print(f"    ⚡ Dipole: ({mu[0]:.4f}, {mu[1]:.4f}, {mu[2]:.4f}) eÅ  |μ|={mu_norm:.4f} eÅ = {mu_D:.4f} D")
            out["dipole_norm_eA"] = mu_norm
            out["dipole_norm_Debye"] = mu_D
        else:
            print("    ⚠️ No dipole in results — check model version")

        if charges is not None:
            q = np.asarray(charges, dtype=float)
            print(f"    ⚡ Charges: min={q.min():.4f} e, max={q.max():.4f} e, sum={q.sum():.4f} e")
            out["charges_min_e"]  = float(q.min())
            out["charges_max_e"]  = float(q.max())
            out["charges_sum_e"]  = float(q.sum())
        else:
            print("    ⚠️ No per-atom charges in results")

        if rho_spin is not None:
            print(f"    ⚡ Spin density coefficients shape: {np.array(rho_spin).shape}")
        else:
            print("    ℹ️ No spin density (spin=1, non-polarised run)")

        return out
    except Exception as e:
        import traceback
        print(f"    ⚠️ Polar output extraction failed: {e}")
        traceback.print_exc()
        return {"structure": structure_name, "success": False, "error": str(e)}


def save_polar_results(polar_data, atoms, base_name, output_dir="polar_results"):
    """Save MACE-POLAR-1 outputs to JSON + per-atom CSV files."""
    if not polar_data or not polar_data.get("success"):
        return

    Path(output_dir).mkdir(exist_ok=True)

    json_path = os.path.join(output_dir, f"polar_{base_name}.json")
    with open(json_path, "w") as f:
        json.dump(polar_data, f, indent=2)
    print(f"    💾 Saved polar JSON: {json_path}")

    if polar_data.get("charges") is not None:
        symbols = atoms.get_chemical_symbols()
        positions = atoms.get_positions()
        charges = polar_data["charges"]
        n = min(len(symbols), len(charges))
        rows = []
        for i in range(n):
            rows.append({
                "atom_index": i,
                "element": symbols[i],
                "x_A": float(positions[i][0]),
                "y_A": float(positions[i][1]),
                "z_A": float(positions[i][2]),
                "charge_e": float(charges[i]),
            })
        csv_path = os.path.join(output_dir, f"charges_{base_name}.csv")
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"    💾 Saved per-atom charges CSV: {csv_path}")

    if polar_data.get("dipole") is not None:
        mu = np.asarray(polar_data["dipole"], dtype=float)
        dipole_csv = os.path.join(output_dir, "dipoles.csv")
        row = {
            "structure": base_name,
            "mu_x_eA": float(mu[0]),
            "mu_y_eA": float(mu[1]),
            "mu_z_eA": float(mu[2]),
            "mu_norm_eA": float(np.linalg.norm(mu)),
            "mu_norm_Debye": float(np.linalg.norm(mu) * 4.803),
        }
        if os.path.exists(dipole_csv):
            df = pd.read_csv(dipole_csv)
            df = df[df["structure"] != base_name]
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        else:
            df = pd.DataFrame([row])
        df.to_csv(dipole_csv, index=False)
        print(f"    💾 Updated dipole summary: {dipole_csv}")


def apply_polar_metadata(atoms, polar_settings):
    """Stamp MACE-POLAR-1 charge/spin/external-field metadata onto an Atoms object."""
    if not polar_settings:
        return
    atoms.info["charge"] = int(polar_settings.get("charge", 0))
    atoms.info["spin"] = int(polar_settings.get("spin", 1))
    atoms.info["external_field"] = list(polar_settings.get("external_field", [0.0, 0.0, 0.0]))


def extract_orbmol_charges(atoms, structure_name=None):
    \"\"\"Extract OrbMol-v2 per-atom latent charges from calculator.results.

    Returns a dict {success, charges, charge_min, charge_max, charge_sum} or
    {success: False, error} when the model has no LatentChargeHead.
    \"\"\"
    try:
        res = atoms.calc.results if (hasattr(atoms, 'calc') and atoms.calc is not None) else {}
        charges = res.get("latent_charges")
        if charges is None:
            return {"success": False, "error": "latent_charges not captured (not an OrbMol-v2 model?)"}
        charges = np.asarray(charges, dtype=float).reshape(-1)
        return {
            "success": True,
            "charges": charges.tolist(),
            "charge_min": float(charges.min()),
            "charge_max": float(charges.max()),
            "charge_sum": float(charges.sum()),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def save_orbmol_charges(orbmol_data, atoms, base_name, output_dir="orbmol_charges"):
    \"\"\"Save OrbMol-v2 per-atom latent charges to JSON + CSV.\"\"\"
    if not orbmol_data or not orbmol_data.get("success"):
        return
    os.makedirs(output_dir, exist_ok=True)
    symbols = atoms.get_chemical_symbols()
    charges = orbmol_data["charges"]

    json_path = os.path.join(output_dir, f"orbmol_{base_name}.json")
    payload = {
        "structure": base_name,
        "num_atoms": len(charges),
        "symbols": symbols,
        "charges_e": charges,
        "charge_min_e": orbmol_data["charge_min"],
        "charge_max_e": orbmol_data["charge_max"],
        "charge_sum_e": orbmol_data["charge_sum"],
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"    💾 Saved OrbMol charges JSON: {json_path}")

    csv_path = os.path.join(output_dir, f"orbmol_{base_name}_charges.csv")
    rows = [
        {"atom_index": i, "element": symbols[i], "charge_e": charges[i]}
        for i in range(len(charges))
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"    💾 Saved per-atom CSV: {csv_path}")


def wrap_positions_in_cell(atoms):
    wrapped_atoms = atoms.copy()
    fractional_coords = wrapped_atoms.get_scaled_positions()
    wrapped_fractional = fractional_coords % 1.0
    wrapped_atoms.set_scaled_positions(wrapped_fractional)
    return wrapped_atoms


def get_lattice_parameters(atoms):
    cell = atoms.get_cell()
    a, b, c = np.linalg.norm(cell, axis=1)

    def angle_between_vectors(v1, v2):
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return np.degrees(np.arccos(cos_angle))

    alpha = angle_between_vectors(cell[1], cell[2])
    beta = angle_between_vectors(cell[0], cell[2])
    gamma = angle_between_vectors(cell[0], cell[1])

    volume = np.abs(np.linalg.det(cell))

    return {
        'a': a, 'b': b, 'c': c,
        'alpha': alpha, 'beta': beta, 'gamma': gamma,
        'volume': volume
    }


def get_atomic_composition(atoms):
    symbols = atoms.get_chemical_symbols()
    total_atoms = len(symbols)

    composition = {}
    for symbol in symbols:
        composition[symbol] = composition.get(symbol, 0) + 1

    concentrations = {}
    for element, count in composition.items():
        concentrations[element] = (count / total_atoms) * 100

    return composition, concentrations



def save_elastic_constants_to_csv(structure_name, elastic_tensor, csv_filename="results/elastic_constants_cij.csv"):


    elastic_data = {
        'structure_name': structure_name,
        'C11_GPa': float(elastic_tensor[0, 0]),
        'C12_GPa': float(elastic_tensor[0, 1]),
        'C13_GPa': float(elastic_tensor[0, 2]),
        'C14_GPa': float(elastic_tensor[0, 3]),
        'C15_GPa': float(elastic_tensor[0, 4]),
        'C16_GPa': float(elastic_tensor[0, 5]),
        'C21_GPa': float(elastic_tensor[1, 0]),
        'C22_GPa': float(elastic_tensor[1, 1]),
        'C23_GPa': float(elastic_tensor[1, 2]),
        'C24_GPa': float(elastic_tensor[1, 3]),
        'C25_GPa': float(elastic_tensor[1, 4]),
        'C26_GPa': float(elastic_tensor[1, 5]),
        'C31_GPa': float(elastic_tensor[2, 0]),
        'C32_GPa': float(elastic_tensor[2, 1]),
        'C33_GPa': float(elastic_tensor[2, 2]),
        'C34_GPa': float(elastic_tensor[2, 3]),
        'C35_GPa': float(elastic_tensor[2, 4]),
        'C36_GPa': float(elastic_tensor[2, 5]),
        'C41_GPa': float(elastic_tensor[3, 0]),
        'C42_GPa': float(elastic_tensor[3, 1]),
        'C43_GPa': float(elastic_tensor[3, 2]),
        'C44_GPa': float(elastic_tensor[3, 3]),
        'C45_GPa': float(elastic_tensor[3, 4]),
        'C46_GPa': float(elastic_tensor[3, 5]),
        'C51_GPa': float(elastic_tensor[4, 0]),
        'C52_GPa': float(elastic_tensor[4, 1]),
        'C53_GPa': float(elastic_tensor[4, 2]),
        'C54_GPa': float(elastic_tensor[4, 3]),
        'C55_GPa': float(elastic_tensor[4, 4]),
        'C56_GPa': float(elastic_tensor[4, 5]),
        'C61_GPa': float(elastic_tensor[5, 0]),
        'C62_GPa': float(elastic_tensor[5, 1]),
        'C63_GPa': float(elastic_tensor[5, 2]),
        'C64_GPa': float(elastic_tensor[5, 3]),
        'C65_GPa': float(elastic_tensor[5, 4]),
        'C66_GPa': float(elastic_tensor[5, 5])
    }

    if os.path.exists(csv_filename):
        df_existing = pd.read_csv(csv_filename)

        if structure_name in df_existing['structure_name'].values:
            df_existing.loc[df_existing['structure_name'] == structure_name, list(elastic_data.keys())] = list(elastic_data.values())
        else:
            df_new_row = pd.DataFrame([elastic_data])
            df_existing = pd.concat([df_existing, df_new_row], ignore_index=True)

        df_existing.to_csv(csv_filename, index=False)
    else:
        df_new = pd.DataFrame([elastic_data])
        df_new.to_csv(csv_filename, index=False)

    print(f"  💾 Elastic constants saved to {csv_filename}")


def append_optimization_summary(filename, structure_name, initial_atoms, final_atoms, 
                               initial_energy, final_energy, convergence_status, steps, selective_dynamics=None):

    initial_lattice = get_lattice_parameters(initial_atoms)
    final_lattice = get_lattice_parameters(final_atoms)
    composition, concentrations = get_atomic_composition(final_atoms)

    energy_change = final_energy - initial_energy
    volume_change = ((final_lattice['volume'] - initial_lattice['volume']) / initial_lattice['volume']) * 100

    a_change = ((final_lattice['a'] - initial_lattice['a']) / initial_lattice['a']) * 100
    b_change = ((final_lattice['b'] - initial_lattice['b']) / initial_lattice['b']) * 100
    c_change = ((final_lattice['c'] - initial_lattice['c']) / initial_lattice['c']) * 100

    alpha_change = final_lattice['alpha'] - initial_lattice['alpha']
    beta_change = final_lattice['beta'] - initial_lattice['beta']
    gamma_change = final_lattice['gamma'] - initial_lattice['gamma']

    comp_formula = "".join([f"{element}{composition[element]}" for element in sorted(composition.keys())])

    elements = sorted(composition.keys())
    conc_values = [concentrations[element] for element in elements]
    conc_string = " ".join([f"{element}:{conc:.1f}" for element, conc in zip(elements, conc_values)])

    constraint_info = "None"
    if selective_dynamics is not None:
        total_atoms = len(selective_dynamics)
        completely_fixed = sum(1 for flags in selective_dynamics if not any(flags))
        partially_fixed = sum(1 for flags in selective_dynamics if not all(flags) and any(flags))
        free_atoms = sum(1 for flags in selective_dynamics if all(flags))

        constraint_parts = []
        if completely_fixed > 0:
            constraint_parts.append(f"{completely_fixed}complete")
        if partially_fixed > 0:
            constraint_parts.append(f"{partially_fixed}partial")
        if free_atoms > 0:
            constraint_parts.append(f"{free_atoms}free")

        constraint_info = ",".join(constraint_parts)

    file_exists = os.path.exists(filename)

    with open(filename, 'a') as f:
        if not file_exists:
            header = "Structure,Formula,Atoms,Composition,Steps,Convergence,E_initial_eV,E_final_eV,E_change_eV,E_per_atom_eV,a_init_A,b_init_A,c_init_A,alpha_init_deg,beta_init_deg,gamma_init_deg,V_init_A3,a_final_A,b_final_A,c_final_A,alpha_final_deg,beta_final_deg,gamma_final_deg,V_final_A3,a_change_percent,b_change_percent,c_change_percent,alpha_change_deg,beta_change_deg,gamma_change_deg,V_change_percent"
            f.write(header + "\\n")

        line = f"{structure_name},{comp_formula},{len(final_atoms)},{conc_string},{steps},{convergence_status},{initial_energy:.6f},{final_energy:.6f},{energy_change:.6f},{final_energy/len(final_atoms):.6f},{initial_lattice['a']:.6f},{initial_lattice['b']:.6f},{initial_lattice['c']:.6f},{initial_lattice['alpha']:.3f},{initial_lattice['beta']:.3f},{initial_lattice['gamma']:.3f},{initial_lattice['volume']:.6f},{final_lattice['a']:.6f},{final_lattice['b']:.6f},{final_lattice['c']:.6f},{final_lattice['alpha']:.3f},{final_lattice['beta']:.3f},{final_lattice['gamma']:.3f},{final_lattice['volume']:.6f},{a_change:.3f},{b_change:.3f},{c_change:.3f},{alpha_change:.3f},{beta_change:.3f},{gamma_change:.3f},{volume_change:.3f}"
        f.write(line + "\\n")


def read_poscar_with_selective_dynamics(filename):
    atoms = read(filename)
    if filename in _STRUCTURE_FRAMES:
        return atoms, None

    with open(filename, 'r') as f:
        lines = f.readlines()

    selective_dynamics = None
    if len(lines) > 7:
        line_7 = lines[7].strip().upper()
        if line_7.startswith('S'):
            selective_dynamics = []
            coord_start = 9

            for i in range(coord_start, len(lines)):
                line = lines[i].strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                if len(parts) >= 6:
                    try:
                        flags = [parts[j].upper() == 'T' for j in [3, 4, 5]]
                        selective_dynamics.append(flags)
                    except (IndexError, ValueError):
                        break
                elif len(parts) == 3:
                    break

    return atoms, selective_dynamics


def write_poscar_with_selective_dynamics(atoms, filename, selective_dynamics=None, comment="Optimized structure",preserve_order=False):
    if selective_dynamics is not None and len(selective_dynamics) == len(atoms):
        with open(filename, 'w') as f:
            f.write(f"{comment}\\n")
            f.write("1.0\\n")

            cell = atoms.get_cell()
            for i in range(3):
                f.write(f"  {cell[i][0]:16.12f}  {cell[i][1]:16.12f}  {cell[i][2]:16.12f}\\n")

            symbols = atoms.get_chemical_symbols()
            unique_symbols = []
            symbol_counts = []
            for symbol in symbols:
                if symbol not in unique_symbols:
                    unique_symbols.append(symbol)
                    symbol_counts.append(symbols.count(symbol))

            f.write("  " + "  ".join(unique_symbols) + "\\n")
            f.write("  " + "  ".join(map(str, symbol_counts)) + "\\n")

            f.write("Selective dynamics\\n")
            f.write("Direct\\n")

            scaled_positions = atoms.get_scaled_positions()
            for symbol in unique_symbols:
                for i, atom_symbol in enumerate(symbols):
                    if atom_symbol == symbol:
                        pos = scaled_positions[i]
                        flags = selective_dynamics[i]
                        flag_str = "  ".join(["T" if flag else "F" for flag in flags])
                        f.write(f"  {pos[0]:16.12f}  {pos[1]:16.12f}  {pos[2]:16.12f}   {flag_str}\\n")
    else:
        write(filename, atoms, format='vasp', direct=True, sort=(not preserve_order))
        with open(filename, 'r') as f:
            lines = f.readlines()
        with open(filename, 'w') as f:
            f.write(f"{comment}\\n")
            for line in lines[1:]:
                f.write(line)

def cif_safe_site_properties(pmg_struct):
    """Make the site properties writable by pymatgen's CifWriter.

    CifWriter formats every site property with "{:.8f}", so anything that is not
    a number raises "unsupported format string passed to list.__format__" - a
    selective_dynamics flag triple, or any per-atom vector the calculator left
    on the atoms. Scalars are kept as they are, short numeric vectors become one
    column per component, and the rest is dropped rather than losing the file.
    """
    struct = pmg_struct.copy()
    dropped = []
    for name, values in list(struct.site_properties.items()):
        sample = values[0]
        if isinstance(sample, (bool, np.bool_)):
            struct.add_site_property(name, [int(v) for v in values])
        elif isinstance(sample, (int, float, np.integer, np.floating)):
            continue
        elif isinstance(sample, (list, tuple, np.ndarray)) and 2 <= len(sample) <= 6:
            try:
                columns = [[float(v[i]) for v in values] for i in range(len(sample))]
            except (TypeError, ValueError):
                struct.remove_site_property(name)
                dropped.append(name)
                continue
            struct.remove_site_property(name)
            labels = "xyz" if len(sample) == 3 else None
            for i, column in enumerate(columns):
                suffix = labels[i] if labels else str(i + 1)
                struct.add_site_property(f"{name}_{suffix}", column)
        else:
            struct.remove_site_property(name)
            dropped.append(name)
    return struct, dropped


def save_structure_as_cif(atoms, filename, preserve_order=False):
    """Save ASE atoms as a P1 CIF with every site listed explicitly.

    symprec=None forces pymatgen's CifWriter to skip space-group analysis and
    write the structure as P1, so every atomic position is recorded as-is
    (no collapsing onto symmetry-equivalent sites, no reordering).
    """
    try:
        from pymatgen.io.ase import AseAtomsAdaptor
        from pymatgen.io.cif import CifWriter

        pmg_struct = AseAtomsAdaptor().get_structure(atoms)
        pmg_struct, dropped = cif_safe_site_properties(pmg_struct)
        cif_content = str(CifWriter(pmg_struct, symprec=None,
                                    write_site_properties=True))
        with open(filename, 'w') as f:
            f.write(cif_content)
        if dropped:
            print(f"  ℹ️ CIF: site properties not writable as numbers were left "
                  f"out ({', '.join(dropped)})")
        return True
    except Exception as e:
        print(f"  ⚠️ CIF save failed ({e})")
        return False

def apply_selective_dynamics_constraints(atoms, selective_dynamics):
    """Apply selective dynamics as ASE constraints with support for partial fixing."""
    if selective_dynamics is None or len(selective_dynamics) != len(atoms):
        return atoms

    # Check if we have any constraints to apply
    has_constraints = False
    for flags in selective_dynamics:
        if not all(flags):  # If any direction is False (fixed)
            has_constraints = True
            break

    if not has_constraints:
        print(f"  🔄 Selective dynamics found but all atoms are completely free")
        return atoms

    # Apply constraints
    try:
        from ase.constraints import FixCartesian, FixAtoms

        constraints = []
        constraint_summary = []

        # Group atoms by constraint type
        completely_fixed_indices = []
        partial_constraints = []

        for i, flags in enumerate(selective_dynamics):
            if not any(flags):  # All directions fixed (F F F)
                completely_fixed_indices.append(i)
            elif not all(flags):  # Some directions fixed (partial)
                # ASE FixCartesian uses True for FIXED directions (opposite of VASP)
                # VASP: T=free, F=fixed
                # ASE:  T=fixed, F=free
                mask = [not flag for flag in flags]  # Invert the flags
                partial_constraints.append((i, mask))

        # Apply complete fixing
        if completely_fixed_indices:
            constraints.append(FixAtoms(indices=completely_fixed_indices))
            constraint_summary.append(f"{len(completely_fixed_indices)} atoms completely fixed")

        # Apply partial constraints - create individual FixCartesian for each atom
        if partial_constraints:
            partial_groups = {}
            for atom_idx, mask in partial_constraints:
                mask_key = tuple(mask)
                if mask_key not in partial_groups:
                    partial_groups[mask_key] = []
                partial_groups[mask_key].append(atom_idx)

            for mask, atom_indices in partial_groups.items():
                # Create individual FixCartesian constraints for each atom
                for atom_idx in atom_indices:
                    constraints.append(FixCartesian(atom_idx, mask))

                fixed_dirs = [dir_name for dir_name, is_fixed in zip(['x', 'y', 'z'], mask) if is_fixed]
                constraint_summary.append(f"{len(atom_indices)} atoms fixed in {','.join(fixed_dirs)} directions")

        # Apply all constraints
        if constraints:
            atoms.set_constraint(constraints)

            total_constrained = len(completely_fixed_indices) + len(partial_constraints)
            print(f"  📌 Applied selective dynamics to {total_constrained}/{len(atoms)} atoms:")
            for summary in constraint_summary:
                print(f"    - {summary}")

    except ImportError:
        # Fallback: only handle completely fixed atoms
        print(f"  ⚠️ FixCartesian not available, only applying complete atom fixing")
        fixed_indices = []
        for i, flags in enumerate(selective_dynamics):
            if not any(flags):  # All directions False (completely fixed)
                fixed_indices.append(i)

        if fixed_indices:
            from ase.constraints import FixAtoms
            constraint = FixAtoms(indices=fixed_indices)
            atoms.set_constraint(constraint)
            print(f"  📌 Applied complete fixing to {len(fixed_indices)}/{len(atoms)} atoms")
        else:
            print(f"  ⚠️ No completely fixed atoms found, partial constraints not supported")

    except Exception as e:
        # If FixCartesian fails for any reason, fall back to complete fixing only
        print(f"  ⚠️ FixCartesian failed ({str(e)}), falling back to complete atom fixing only")
        fixed_indices = []
        for i, flags in enumerate(selective_dynamics):
            if not any(flags):  # All directions False (completely fixed)
                fixed_indices.append(i)

        if fixed_indices:
            from ase.constraints import FixAtoms
            constraint = FixAtoms(indices=fixed_indices)
            atoms.set_constraint(constraint)
            print(f"  📌 Applied complete fixing to {len(fixed_indices)}/{len(atoms)} atoms (fallback)")
        else:
            print(f"  ⚠️ No completely fixed atoms found")

    return atoms



def generate_concentration_combinations(substitutions):
    """Generate all possible combinations of concentrations."""
    import itertools

    # Check if any element has multiple concentrations
    has_multiple = any('concentration_list' in sub_info and len(sub_info['concentration_list']) > 1
                       for sub_info in substitutions.values())

    if not has_multiple:
        # Convert single concentrations to the original format
        single_combo = {}
        for element, sub_info in substitutions.items():
            if 'concentration_list' in sub_info:
                concentration = sub_info['concentration_list'][0]
            else:
                concentration = sub_info.get('concentration', 0.5)

            element_count = sub_info.get('element_count', 0)
            n_substitute = int(element_count * concentration)

            single_combo[element] = {
                'new_element': sub_info['new_element'],
                'concentration': concentration,
                'n_substitute': n_substitute,
                'n_remaining': element_count - n_substitute
            }
        return [single_combo]

    # Generate all combinations for multiple concentrations
    elements = []
    concentration_lists = []

    for element, sub_info in substitutions.items():
        elements.append(element)
        if 'concentration_list' in sub_info:
            concentration_lists.append(sub_info['concentration_list'])
        else:
            concentration_lists.append([sub_info.get('concentration', 0.5)])

    combinations = []
    for conc_combo in itertools.product(*concentration_lists):
        combo_substitutions = {}
        for i, element in enumerate(elements):
            concentration = conc_combo[i]
            element_count = substitutions[element].get('element_count', 0)
            n_substitute = int(element_count * concentration)

            combo_substitutions[element] = {
                'new_element': substitutions[element]['new_element'],
                'concentration': concentration,
                'n_substitute': n_substitute,
                'n_remaining': element_count - n_substitute
            }

        combinations.append(combo_substitutions)

    return combinations

def create_combination_name(combo_substitutions):
    """Create a descriptive name for a concentration combination."""
    name_parts = []

    for original_element, sub_info in combo_substitutions.items():
        new_element = sub_info['new_element']
        concentration = sub_info['concentration']
        remaining_concentration = 1 - concentration

        if concentration == 0:
            # No substitution, pure original element
            name_parts.append(f"{original_element}100pct")
        elif concentration == 1:
            # Complete substitution
            if new_element == 'VACANCY':
                name_parts.append(f"{original_element}0pct_100pct_vacant")
            else:
                name_parts.append(f"{new_element}100pct")
        else:
            # Partial substitution
            remaining_pct = int(remaining_concentration * 100)
            substitute_pct = int(concentration * 100)

            if new_element == 'VACANCY':
                name_parts.append(f"{original_element}{remaining_pct}pct_{substitute_pct}pct_vacant")
            else:
                name_parts.append(f"{original_element}{remaining_pct}pct_{new_element}{substitute_pct}pct")

    return "_".join(name_parts)

def sort_concentration_combinations(concentration_combinations):
    """Sort concentration combinations for consistent ordering."""
    def get_sort_key(combo_substitutions):
        sort_values = []
        for element in sorted(combo_substitutions.keys()):
            concentration = combo_substitutions[element]['concentration']
            sort_values.append(concentration)
        return tuple(sort_values)

    return sorted(concentration_combinations, key=get_sort_key)

def calculate_formation_energy(structure_energy, atoms, reference_energies):
    if structure_energy is None:
        return None

    element_counts = {}
    for symbol in atoms.get_chemical_symbols():
        element_counts[symbol] = element_counts.get(symbol, 0) + 1

    total_reference_energy = 0
    for element, count in element_counts.items():
        if element not in reference_energies or reference_energies[element] is None:
            return None
        total_reference_energy += count * reference_energies[element]

    total_atoms = sum(element_counts.values())
    formation_energy_per_atom = (structure_energy - total_reference_energy) / total_atoms
    return formation_energy_per_atom


class FixAnglesCellFilter(UnitCellFilter):
    """Relax atoms + lattice-vector lengths while keeping all cell angles fixed.

    Each lattice vector's length is scaled independently with its direction
    frozen, so the cell angles are preserved exactly for any cell. A Cartesian
    shear mask ([1,1,1,0,0,0]) only preserves angles for orthogonal cells.
    """

    def __init__(self, atoms, axis_mask=(True, True, True),
                 scalar_pressure=0.0, cell_factor=None):
        UnitCellFilter.__init__(self, atoms, scalar_pressure=scalar_pressure,
                                cell_factor=cell_factor)
        self.axis_mask = np.array([bool(x) for x in axis_mask])
        self.orig_lens = np.linalg.norm(self.orig_cell, axis=1)

    def _scales(self):
        return np.linalg.norm(self.atoms.cell, axis=1) / self.orig_lens

    def _deform(self, s):
        C0 = np.array(self.orig_cell)
        return np.linalg.solve(C0, np.diag(s) @ C0)

    def get_positions(self):
        s = self._scales()
        G = self._deform(s)
        natoms = len(self.atoms)
        pos = np.zeros((natoms + 3, 3))
        pos[:natoms] = np.linalg.solve(G.T, self.atoms.positions.T).T
        np.fill_diagonal(pos[natoms:], self.cell_factor * s)
        return pos

    def set_positions(self, new, **kwargs):
        natoms = len(self.atoms)
        s = np.diag(new[natoms:]) / self.cell_factor
        s = np.where(self.axis_mask, s, self._scales())
        newcell = np.diag(s) @ np.array(self.orig_cell)
        G = self._deform(s)
        self.atoms.set_cell(newcell, scale_atoms=False)
        self.atoms.set_positions(new[:natoms] @ G, **kwargs)

    def get_forces(self, **kwargs):
        from ase.stress import voigt_6_to_full_3x3_stress
        s = self._scales()
        G = self._deform(s)
        atoms_forces = self.atoms.get_forces(**kwargs) @ G.T
        stress = voigt_6_to_full_3x3_stress(self.atoms.get_stress(**kwargs))
        C = np.array(self.atoms.cell)
        volume = self.atoms.get_volume()
        CsCinv = C @ stress @ np.linalg.inv(C)
        g = -(volume / s) * (np.diag(CsCinv) + self.scalar_pressure)
        g *= self.axis_mask
        natoms = len(self.atoms)
        forces = np.zeros((natoms + 3, 3))
        forces[:natoms] = atoms_forces
        np.fill_diagonal(forces[natoms:], g / self.cell_factor)
        return forces

    def get_stress(self):
        from ase.calculators.calculator import PropertyNotImplementedError
        raise PropertyNotImplementedError


def create_cell_filter(atoms, pressure, cell_constraint, optimize_lattice, hydrostatic_strain):
    pressure_eV_A3 = pressure * 0.00624150913

    if cell_constraint == "Full cell (lattice + angles)":
        if hydrostatic_strain:
            return FrechetCellFilter(atoms, scalar_pressure=pressure_eV_A3, hydrostatic_strain=True)
        else:
            return FrechetCellFilter(atoms, scalar_pressure=pressure_eV_A3)
    elif cell_constraint == "Tetragonal (a=b, optimize a and c)":
        from ase.constraints import FixSymmetry
        existing_constraints = atoms.constraints if hasattr(atoms, 'constraints') and atoms.constraints else []
        symmetry_constraint = FixSymmetry(atoms)
        atoms.set_constraint(existing_constraints + [symmetry_constraint])
        return FrechetCellFilter(atoms, scalar_pressure=pressure_eV_A3)
    else:  # "Lattice parameters only (fix angles)"
        if hydrostatic_strain:
            return UnitCellFilter(atoms, scalar_pressure=pressure_eV_A3, hydrostatic_strain=True)
        else:
            # Scale a, b, c lengths independently with directions frozen so the
            # cell angles stay fixed for non-orthogonal cells too.
            axis_mask = (optimize_lattice['a'], optimize_lattice['b'], optimize_lattice['c'])
            return FixAnglesCellFilter(atoms, axis_mask=axis_mask, scalar_pressure=pressure_eV_A3)


class OptimizationLogger:
    def __init__(self, filename, max_steps, output_dir="optimized_structures", save_trajectory=True,
                 print_interval=1):
        self.filename = filename
        # Console output only: every step is still recorded for the trajectory,
        # the convergence CSV and the plots.
        self.print_interval = max(1, int(print_interval))
        self.last_printed_step = 0
        self.step_count = 0
        self.max_steps = max_steps
        self.step_times = []
        self.step_start_time = time.time()
        self.output_dir = output_dir
        self.save_trajectory = save_trajectory
        self.trajectory = [] if save_trajectory else None
        # Per-step convergence record. Kept separate from `trajectory` so the
        # convergence CSV/plot are written even when trajectories are disabled.
        self.history = []

    def __call__(self, optimizer=None):
        current_time = time.time()

        if self.step_count > 0:
            step_time = current_time - self.step_start_time
            self.step_times.append(step_time)

        self.step_count += 1
        self.step_start_time = current_time

        if optimizer is not None and hasattr(optimizer, 'atoms'):
            if hasattr(optimizer.atoms, 'atoms'):
                atoms = optimizer.atoms.atoms
            else:
                atoms = optimizer.atoms

            forces = atoms.get_forces()
            max_force = np.max(np.linalg.norm(forces, axis=1))
            energy = atoms.get_potential_energy()

            # Calculate energy per atom
            energy_per_atom = energy / len(atoms)

            # Calculate energy change
            if hasattr(self, 'previous_energy') and self.previous_energy is not None:
                energy_change = abs(energy - self.previous_energy)
                energy_change_per_atom = energy_change / len(atoms)
            else:
                energy_change = float('inf')
                energy_change_per_atom = float('inf')
            self.previous_energy = energy

            try:
                stress = atoms.get_stress(voigt=True)
                max_stress = np.max(np.abs(stress))
            except:
                max_stress = 0.0

            lattice = get_lattice_parameters(atoms)

            self.history.append({
                'step': self.step_count,
                'energy_eV': energy,
                'energy_per_atom_eV': energy_per_atom,
                'max_force_eV_per_A': max_force,
                'max_stress_GPa': max_stress,
                # inf on the first step, where there is no previous energy yet
                'energy_change_eV': None if energy_change == float('inf') else energy_change,
                'energy_change_per_atom_eV': None if energy_change_per_atom == float('inf') else energy_change_per_atom,
            })

            if self.save_trajectory:
                self.trajectory.append({
                    'step': self.step_count,
                    'energy': energy,
                    'max_force': max_force,
                    'positions': atoms.positions.copy(),
                    'cell': atoms.cell.array.copy(),
                    'lattice': lattice.copy(),
                    'forces': forces.copy()
                })

            # First step, then every Nth. The final step is printed afterwards by
            # print_final_step(), since which step is the last is only known then.
            if self.step_count == 1 or self.step_count % self.print_interval == 0:
                self._print_step(-1)

    def _print_step(self, index):
        """Print one recorded step; ``index`` indexes into self.history."""
        rec = self.history[index]
        step = rec['step']
        energy = rec['energy_eV']
        energy_per_atom = rec['energy_per_atom_eV']
        max_force = rec['max_force_eV_per_A']
        max_stress = rec['max_stress_GPa']
        energy_change = float('inf') if rec['energy_change_eV'] is None else rec['energy_change_eV']
        energy_change_per_atom = (float('inf') if rec['energy_change_per_atom_eV'] is None
                                  else rec['energy_change_per_atom_eV'])
        self.last_printed_step = step

        if len(self.step_times) > 0:
            avg_time = np.mean(self.step_times)
            remaining_steps = max(0, self.max_steps - step)
            estimated_remaining_time = avg_time * remaining_steps

            if estimated_remaining_time < 60:
                remaining_time_str = f"{estimated_remaining_time:.1f}s"
            elif estimated_remaining_time < 3600:
                remaining_time_str = f"{estimated_remaining_time/60:.1f}m"
            else:
                remaining_time_str = f"{estimated_remaining_time/3600:.1f}h"

            print(f"    Step {step}: E={energy:.{E_DEC}f} eV ({energy_per_atom:.{E_DEC}f} eV/atom), "
                  f"F_max={max_force:.4f} eV/Å, Max_Stress={max_stress:.4f} GPa, "
                  f"ΔE={energy_change:.2e} eV ({energy_change_per_atom:.2e} eV/atom) | "
                  f"Max. time: {remaining_time_str} ({remaining_steps} steps)")
        else:
            print(f"    Step {step}: E={energy:.{E_DEC}f} eV ({energy_per_atom:.{E_DEC}f} eV/atom), "
                  f"F_max={max_force:.4f} eV/Å, Max_Stress={max_stress:.4f} GPa, "
                  f"ΔE={energy_change:.2e} eV ({energy_change_per_atom:.2e} eV/atom)")

    def print_final_step(self):
        """Print the last recorded step unless the interval already printed it."""
        if self.history and self.history[-1]['step'] != self.last_printed_step:
            self._print_step(-1)


def save_optimization_convergence(history, base_name, fmax=None, output_dir="results", plot=True):
    """Save the per-step convergence history as a CSV and (if plot) an energy/force plot.

    Returns (csv_path, png_path); either may be None if it could not be written.
    """
    if not history:
        print("  ⚠️ No convergence history recorded, skipping convergence outputs")
        return None, None

    os.makedirs(output_dir, exist_ok=True)

    csv_path = f"{output_dir}/convergence_{base_name}.csv"
    df = pd.DataFrame(history)
    df.to_csv(csv_path, index=False)
    print(f"  📊 Saved convergence data to {csv_path}")

    png_path = None
    if not plot:
        return csv_path, png_path
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        steps = df["step"].to_numpy()
        forces = df["max_force_eV_per_A"].to_numpy()
        # |E_i - E_(i-1)|. The first step has no previous energy (NaN), and a step
        # with an exactly zero change cannot be drawn on a log axis, so both are
        # masked out rather than plotted at a made-up floor value.
        energy_change = pd.to_numeric(df["energy_change_eV"], errors="coerce").to_numpy(dtype=float)
        de_ok = np.isfinite(energy_change) & (energy_change > 0)

        fig, (ax_e, ax_f) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

        if np.any(de_ok):
            ax_e.plot(steps[de_ok], energy_change[de_ok], "o-", color="#2f5fd0",
                      linewidth=1.8, markersize=4)
            ax_e.set_yscale("log")
        else:
            ax_e.text(0.5, 0.5, "No energy-change data (single step)",
                      transform=ax_e.transAxes, ha="center", va="center", fontsize=12)
        ax_e.set_ylabel("|ΔE| vs previous step (eV)", fontsize=13, fontweight="bold")
        ax_e.set_title(f"Optimization convergence: {base_name}", fontsize=15, fontweight="bold")
        ax_e.grid(True, alpha=0.3, which="both")

        ax_f.plot(steps, forces, "o-", color="#c0392b", linewidth=1.8, markersize=4)
        ax_f.set_ylabel("Max force (eV/Å)", fontsize=13, fontweight="bold")
        ax_f.set_xlabel("Optimization step", fontsize=13, fontweight="bold")
        ax_f.grid(True, alpha=0.3)
        # Forces drop by orders of magnitude, so a log axis keeps the tail readable.
        if len(forces) > 0 and np.all(forces > 0):
            ax_f.set_yscale("log")
        if fmax is not None:
            ax_f.axhline(fmax, color="#27ae60", linestyle="--", linewidth=1.5,
                         label=f"fmax = {fmax} eV/Å")
            ax_f.legend(fontsize=11)

        fig.tight_layout()
        png_path = f"{output_dir}/convergence_{base_name}.png"
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  🖼️ Saved convergence plot to {png_path}")
    except ImportError:
        print("  ⚠️ matplotlib not available, skipping convergence plot (CSV was still saved)")
    except Exception as e:
        print(f"  ⚠️ Could not create convergence plot: {e}")

    return csv_path, png_path
'''


def _generate_optimization_code(optimization_params, calc_formation_energy,preserve_atom_order=False,
                                is_mace_polar=False, polar_settings=None, is_orbmol=False):
    optimizer = optimization_params.get('optimizer', 'BFGS')
    fmax = optimization_params.get('fmax', 0.05)
    max_steps = optimization_params.get('max_steps', 200)
    save_trajectory = optimization_params.get('save_trajectory', True)
    save_plots = optimization_params.get('save_plots', True)
    opt_type = optimization_params.get(
        'optimization_type', 'Both atoms and cell')
    cell_constraint = optimization_params.get(
        'cell_constraint', 'Lattice parameters only (fix angles)')
    pressure = optimization_params.get('pressure', 0.0)
    hydrostatic_strain = optimization_params.get('hydrostatic_strain', False)
    optimize_lattice = optimization_params.get(
        'optimize_lattice', {'a': True, 'b': True, 'c': True})
    fix_symmetry = optimization_params.get('fix_symmetry', False)
    force_divergence_threshold = optimization_params.get('force_divergence_threshold', 10000)
    preserve_atom_order = optimization_params.get('preserve_atom_order', False)
    print_interval = max(1, int(optimization_params.get('print_interval', 1)))
    polar_charge = (polar_settings or {}).get("charge", 0)
    polar_spin = (polar_settings or {}).get("spin", 1)
    polar_efield = (polar_settings or {}).get("external_field", [0.0, 0.0, 0.0])

    # Check if tetragonal mode is enabled
    is_tetragonal = (cell_constraint == "Tetragonal (a=b, optimize a and c)")

    code = f'''    structure_files = expand_structure_files(sorted([f for f in os.listdir(".") if f.startswith("POSCAR") or f.endswith(".vasp") or f.endswith(".poscar") or f.endswith(".cif") or f.endswith(".xyz") or f.endswith(".extxyz")]))
    results, finished_structures = load_finished_results("results/optimization_results.csv", structure_files)
    print(f"🔧 Found {{len(structure_files)}} structure files for optimization")

    optimizer_type = "{optimizer}"
    fmax = {fmax}
    max_steps = {max_steps}
    save_trajectory = {save_trajectory}
    save_plots = {save_plots}
    optimization_type = "{opt_type}"
    cell_constraint = "{cell_constraint}"
    pressure = {pressure}
    hydrostatic_strain = {hydrostatic_strain}
    optimize_lattice = {optimize_lattice}
    is_tetragonal = {is_tetragonal}
    fix_symmetry = {fix_symmetry}
    force_divergence_threshold = {force_divergence_threshold}
    preserve_atom_order = {preserve_atom_order}
    # Console output only; every step still goes into the trajectory, the
    # convergence CSV and the plots.
    print_interval = {print_interval}
    is_mace_polar = {is_mace_polar}
    is_orbmol = {is_orbmol}
    polar_settings = {{"charge": {polar_charge}, "spin": {polar_spin}, "external_field": {list(polar_efield)}}}
    polar_results_all = []

    print(f"⚙️ Optimization settings:")
    print(f"  - Optimizer: {{optimizer_type}}")
    print(f"  - Force threshold: {{fmax}} eV/Å")
    print(f"  - Max steps: {{max_steps}}")
    print(f"  - Type: {{optimization_type}}")
    print(f"  - Force divergence threshold: {{force_divergence_threshold}} eV/Å")
    if print_interval > 1:
        print(f"  - Console output: every {{print_interval}} steps (first/last always; "
              f"trajectory and convergence data keep every step)")
    if fix_symmetry:
        print(f"  - 🔷 FixSymmetry: space group will be preserved")
    if pressure > 0:
        print(f"  - Pressure: {{pressure}} GPa")
    if is_tetragonal:
        print(f"  - 🔷 Tetragonal constraint: a=b will be enforced")

    reference_energies = {{}}'''

    if calc_formation_energy:
        code += '''
    print("🔬 Calculating atomic reference energies...")
    all_elements = set()
    for filename in structure_files:
        atoms, _ = read_poscar_with_selective_dynamics(filename)
        for symbol in atoms.get_chemical_symbols():
            all_elements.add(symbol)

    print(f"🧪 Found elements: {', '.join(sorted(all_elements))}")

    for i, element in enumerate(sorted(all_elements)):
        print(f"  📍 Calculating reference for {element} ({i+1}/{len(all_elements)})...")
        atom = Atoms(element, positions=[(0, 0, 0)], cell=[20, 20, 20], pbc=True)
        atom.calc = calculator
        reference_energies[element] = atom.get_potential_energy()
        print(f"  ✅ {element}: {reference_energies[element]:.6f} eV")'''

    code += '''

    for i, filename in enumerate(structure_files):
        if filename in finished_structures:
            print(f"\\n⏭️ Structure {i+1}/{len(structure_files)}: {filename} finished in an earlier run, skipped")
            continue
        print(f"\\n🔧 Processing structure {i+1}/{len(structure_files)}: {filename}")
        structure_start_time = time.time()
        # Quantum ESPRESSO only: lets this structure's own spin/+U file be found.
        try:
            qe_set_structure_name(filename)
        except NameError:
            pass
        try:
            # Read structure with selective dynamics information
            atoms, selective_dynamics = read_poscar_with_selective_dynamics(filename)
            atoms.calc = calculator

            if is_mace_polar:
                apply_polar_metadata(atoms, polar_settings)
                print(f"  ⚡ Polar metadata set — charge={atoms.info['charge']}, "
                      f"spin={atoms.info['spin']}, "
                      f"E_field={atoms.info['external_field']} V/Å")

            if is_orbmol:
                atoms.info["charge"] = int(polar_settings.get("charge", 0))
                atoms.info["spin"] = int(polar_settings.get("spin", 1))
                print(f"  ⚡ OrbMol metadata set — charge={atoms.info['charge']}, "
                      f"spin={atoms.info['spin']}")
                Path("orbmol_charges").mkdir(exist_ok=True)

            print(f"  📊 Structure has {len(atoms)} atoms")
            if fix_symmetry:
                try:
                    from ase.constraints import FixSymmetry
                    from ase.spacegroup.symmetrize import check_symmetry
                    spg_info = check_symmetry(atoms, symprec=1e-2, verbose=False)
                    spg_symbol = spg_info.get("international", "unknown")
                    spg_number = spg_info.get("number", "?")
                    existing = list(atoms.constraints) if atoms.constraints else []
                    atoms.set_constraint(existing + [FixSymmetry(atoms)])
                    print(f"  🔷 FixSymmetry applied — preserving space group {spg_symbol} (#{spg_number})")
                except ImportError:
                    print(f"  ⚠️ FixSymmetry not available")
                except Exception as _sym_err:
                    print(f"  ⚠️ FixSymmetry failed ({_sym_err}), continuing without it")
            initial_atoms_copy = atoms.copy()
            # Apply selective dynamics constraints if present
            if selective_dynamics is not None:
                atoms = apply_selective_dynamics_constraints(atoms, selective_dynamics)
            else:
                print(f"  🔄 No selective dynamics found - all atoms free to move")

            initial_energy = atoms.get_potential_energy()
            initial_forces = atoms.get_forces()
            initial_max_force = np.max(np.linalg.norm(initial_forces, axis=1))
            print(f"  📊 Initial energy: {initial_energy:.{E_DEC}f} eV")
            print(f"  📊 Initial max force: {initial_max_force:.4f} eV/Å")

            # Setup optimization object based on type
            if optimization_type == "Atoms only (fixed cell)":
                optimization_object = atoms
                opt_mode = "atoms_only"
                print(f"  🔒 Optimizing atoms only (fixed cell)")
                tetragonal_callback = None
            elif optimization_type == "Cell only (fixed atoms)":
                existing_constraints = atoms.constraints if hasattr(atoms, 'constraints') and atoms.constraints else []
                all_fixed_constraint = FixAtoms(mask=[True] * len(atoms))
                atoms.set_constraint([all_fixed_constraint] + existing_constraints)

                if is_tetragonal:
                    # For tetragonal cell-only optimization
                    mask = [True, True, True, False, False, False]  # a, b, c can change; angles fixed
                    pressure_eV_A3 = pressure * 0.00624150913
                    optimization_object = UnitCellFilter(atoms, mask=mask, scalar_pressure=pressure_eV_A3)

                    # Define tetragonal enforcement callback
                    def enforce_tetragonal():
                        cell = atoms.get_cell()
                        cellpar = cell.cellpar()
                        avg_ab = (cellpar[0] + cellpar[1]) / 2.0
                        old_a = cellpar[0]
                        old_b = cellpar[1]
                        cellpar[0] = avg_ab
                        cellpar[1] = avg_ab
                        # cellpar[3:] = 90.0  # Ensure angles stay at 90

                        atoms.set_cell(cellpar, scale_atoms=True)
                        return old_a, old_b, avg_ab

                    tetragonal_callback = enforce_tetragonal
                    print(f"  🔒 Optimizing cell only (fixed atoms)")
                    print(f"  📐 Using tetragonal constraint (a=b)")
                else:
                    optimization_object = create_cell_filter(atoms, pressure, cell_constraint, optimize_lattice, hydrostatic_strain)
                    tetragonal_callback = None
                    print(f"  🔒 Optimizing cell only (fixed atoms)")

                opt_mode = "cell_only"
            else:  # Both atoms and cell
                if is_tetragonal:
                    # For tetragonal both optimization
                    mask = [True, True, True, False, False, False]  # a, b, c can change; angles fixed
                    pressure_eV_A3 = pressure * 0.00624150913
                    optimization_object = UnitCellFilter(atoms, mask=mask, scalar_pressure=pressure_eV_A3)

                    # Define tetragonal enforcement callback
                    def enforce_tetragonal():
                        cell = atoms.get_cell().array.copy()
                        a_len = np.linalg.norm(cell[0])
                        b_len = np.linalg.norm(cell[1])
                        old_a = a_len
                        old_b = b_len
                        avg_ab = (a_len + b_len) / 2.0
                        cell[0] = cell[0] / a_len * avg_ab
                        cell[1] = cell[1] / b_len * avg_ab
                        atoms.set_cell(cell, scale_atoms=True)
                        return old_a, old_b, avg_ab

                    tetragonal_callback = enforce_tetragonal
                    print(f"  🔄 Optimizing both atoms and cell")
                    print(f"  📐 Using tetragonal constraint (a=b)")
                else:
                    optimization_object = create_cell_filter(atoms, pressure, cell_constraint, optimize_lattice, hydrostatic_strain)
                    tetragonal_callback = None
                    print(f"  🔄 Optimizing both atoms and cell")

                opt_mode = "both"

            logger = OptimizationLogger(filename, max_steps, "optimized_structures", save_trajectory,
                                        print_interval=print_interval)

            if optimizer_type == "LBFGS":
                optimizer = LBFGS(optimization_object, logfile=f"results/{filename}_opt.log")
            elif optimizer_type == "FIRE":
                optimizer = FIRE(optimization_object, logfile=f"results/{filename}_opt.log")
            elif optimizer_type == "FIRE2":
                optimizer = FIRE2(optimization_object, logfile=f"results/{filename}_opt.log")
            elif optimizer_type == "BFGSLineSearch (QuasiNewton)":
                optimizer = BFGSLineSearch(optimization_object, logfile=f"results/{filename}_opt.log")
            elif optimizer_type == "LBFGSLineSearch":
                optimizer = LBFGSLineSearch(optimization_object, logfile=f"results/{filename}_opt.log")
            elif optimizer_type == "GoodOldQuasiNewton":
                optimizer = GoodOldQuasiNewton(optimization_object, logfile=f"results/{filename}_opt.log")
            elif optimizer_type == "MDMin":
                optimizer = MDMin(optimization_object, logfile=f"results/{filename}_opt.log")
            elif optimizer_type == "GPMin":
                optimizer = GPMin(optimization_object, logfile=f"results/{filename}_opt.log", update_hyperparams=True)
            elif optimizer_type == "SciPyFminBFGS":
                optimizer = SciPyFminBFGS(optimization_object, logfile=f"results/{filename}_opt.log")
            elif optimizer_type == "SciPyFminCG":
                optimizer = SciPyFminCG(optimization_object, logfile=f"results/{filename}_opt.log")
            else:
                optimizer = BFGS(optimization_object, logfile=f"results/{filename}_opt.log")

            optimizer.attach(lambda: logger(optimizer), interval=1)

            print(f"  🏃 Running {optimizer_type} optimization...")
            
            _diverged = False
            # Tetragonal mode uses manual convergence loop
            if is_tetragonal and tetragonal_callback is not None:
                print(f"  🔷 Using manual convergence loop for tetragonal constraint")

                fmax_criterion = fmax if opt_mode != "cell_only" else 0.1
                stress_threshold = 0.1
                ediff = 1e-4

                for step in range(max_steps):
                    # Single optimization step
                    optimizer.run(fmax=fmax_criterion, steps=1)

                    # Apply tetragonal constraint
                    old_a, old_b, new_ab = tetragonal_callback()
                    if abs(old_a - old_b) > 1e-6:
                        print(f"    🔷 Enforced a=b: {old_a:.6f}, {old_b:.6f} → {new_ab:.6f} Å")

                    # Get current atoms
                    if hasattr(optimization_object, 'atoms'):
                        current_atoms = optimization_object.atoms
                    else:
                        current_atoms = optimization_object

                    # Check convergence
                    forces = current_atoms.get_forces()
                    max_force = np.max(np.linalg.norm(forces, axis=1))
                    energy = current_atoms.get_potential_energy()
                    
                    forces = current_atoms.get_forces()
                    max_force = np.max(np.linalg.norm(forces, axis=1))
                    energy = current_atoms.get_potential_energy()

                    if max_force > force_divergence_threshold:
                        print(f"  ⛔ Force divergence at step {step+1}: "
                              f"F_max={max_force:.2f} eV/Å > {force_divergence_threshold} eV/Å — stopping")
                        _diverged = True
                        break
                        
                    # Check stress for cell optimization
                    try:
                        stress_voigt = current_atoms.get_stress(voigt=True)
                        max_stress = np.max(np.abs(stress_voigt))
                    except:
                        max_stress = 0.0

                    # Convergence — force (and stress for cell modes) only, matching
                    # standard ASE optimizer behavior. Energy change is logged for reference
                    # but is NOT required for convergence.
                    energy_change = None
                    if logger.trajectory and len(logger.trajectory) > 1:
                        energy_change = abs(logger.trajectory[-1]['energy'] - logger.trajectory[-2]['energy'])

                    # Determine convergence
                    if opt_mode == "atoms_only":
                        force_converged = max_force < fmax
                        stress_converged = True
                        converged = force_converged
                    elif opt_mode == "cell_only":
                        force_converged = True
                        stress_converged = max_stress < stress_threshold
                        converged = stress_converged
                    else:  # Both
                        force_converged = max_force < fmax
                        stress_converged = max_stress < stress_threshold
                        converged = force_converged and stress_converged

                    if converged:
                        print(f"  ✅ Tetragonal optimization converged at step {step + 1}!")
                        if opt_mode != "atoms_only":
                            print(f"     Stress: {max_stress:.4f} < {stress_threshold} GPa ✓")
                        if opt_mode != "cell_only":
                            print(f"     Force: {max_force:.4f} < {fmax} eV/Å ✓")
                        if energy_change is not None:
                            print(f"     Energy change: {energy_change:.2e} eV (informational)")
                        break

                    if step >= max_steps - 1:
                        print(f"  ⚠️ Reached maximum steps ({max_steps})")
                        break
            else:
                # Standard optimization (non-tetragonal)
                _fmax_run = 0.1 if opt_mode == "cell_only" else fmax
                _diverged = False
                for _converged in optimizer.irun(fmax=_fmax_run, steps=max_steps):
                    _forces = atoms.get_forces()
                    _max_f  = np.max(np.linalg.norm(_forces, axis=1))
                    if _max_f > force_divergence_threshold:
                        print(f"  ⛔ Force divergence at step {optimizer.nsteps}: "
                              f"F_max={_max_f:.2f} eV/Å > {force_divergence_threshold} eV/Å — stopping")
                        _diverged = True
                        break

            # The interval may have skipped the step the optimizer stopped on.
            logger.print_final_step()

            if hasattr(optimization_object, 'atoms'):
                final_atoms = optimization_object.atoms
            else:
                final_atoms = optimization_object

            final_energy = final_atoms.get_potential_energy()
            final_forces = final_atoms.get_forces()
            max_final_force = np.max(np.linalg.norm(final_forces, axis=1))

            force_converged = max_final_force < fmax
            if opt_mode in ["cell_only", "both"]:
                try:
                    final_stress = final_atoms.get_stress(voigt=True)
                    max_final_stress = np.max(np.abs(final_stress))
                    stress_converged = max_final_stress < 0.1
                except:
                    stress_converged = True
                    max_final_stress = 0.0
            else:
                stress_converged = True
                max_final_stress = 0.0

            if _diverged:
                convergence_status = "FORCE_DIVERGED"
            elif opt_mode == "atoms_only":
                convergence_status = "CONVERGED" if force_converged else "MAX_STEPS_REACHED"
            elif opt_mode == "cell_only":
                convergence_status = "CONVERGED" if stress_converged else "MAX_STEPS_REACHED"
            else:
                convergence_status = "CONVERGED" if (force_converged and stress_converged) else "MAX_STEPS_REACHED"

            # Save optimized structure with selective dynamics preserved.
            # Use os.path.splitext to strip any extension (.cif, .vasp, .poscar, …)
            # so output filenames don't end up like "optimized-mystructure.cif.vasp".
            base_name = os.path.splitext(filename)[0]
            base_name = base_name.replace('POSCAR_', '').replace('POSCAR', '')
            if not base_name:
                base_name = f"structure_{i+1}"

            output_filename = f"optimized_structures/optimized-{base_name}.vasp"

            print(f"  💾 Saving optimized structure to {output_filename}")
            write_poscar_with_selective_dynamics(
                final_atoms, 
                output_filename, 
                selective_dynamics, 
                f"Optimized - {convergence_status}",
                preserve_order=preserve_atom_order
            )
            cif_output_filename = f"optimized_structures/optimized-{base_name}.cif"
            cif_saved = save_structure_as_cif(
                final_atoms,
                cif_output_filename,
                preserve_order=preserve_atom_order
            )
            if cif_saved:
                print(f"  💾 Saved CIF to {cif_output_filename} (P1, all atoms explicit)")

            convergence_csv, convergence_plot = save_optimization_convergence(
                logger.history, base_name, fmax=fmax, plot=save_plots
            )

            detailed_summary_file = "results/optimization_detailed_summary.csv"
            print(f"  📊 Appending detailed summary to {detailed_summary_file}")
            append_optimization_summary(
                detailed_summary_file, 
                filename, 
                initial_atoms_copy, 
                final_atoms,      
                initial_energy, 
                final_energy, 
                convergence_status, 
                optimizer.nsteps,
                selective_dynamics
            )



            result = {
                "structure": filename,
                "optimized_structure_filename": f"optimized-{base_name}.vasp",
                "initial_energy_eV": initial_energy,
                "final_energy_eV": final_energy,
                "energy_change_eV": final_energy - initial_energy,
                "initial_max_force_eV_per_A": initial_max_force,
                "final_max_force_eV_per_A": max_final_force,
                "max_stress_GPa": max_final_stress,
                "convergence_status": convergence_status,
                "optimization_steps": optimizer.nsteps,
                "calculation_type": "geometry_optimization",
                "num_atoms": len(atoms),
                "opt_mode": opt_mode,
                "optimizer_type": optimizer_type,
                "fmax": fmax,
                "max_steps": max_steps,
                "optimization_type": optimization_type,
                "cell_constraint": cell_constraint,
                "pressure": pressure,
                "hydrostatic_strain": hydrostatic_strain,
                "has_selective_dynamics": selective_dynamics is not None,
                "num_fixed_atoms": len([flags for flags in (selective_dynamics or []) if not any(flags)]),
                "output_structure": output_filename,
                "output_cif": cif_output_filename if cif_saved else None,
                "convergence_csv": convergence_csv,
                "convergence_plot": convergence_plot,
                # Convert dict to individual fields for CSV compatibility
                "optimize_lattice_a": optimize_lattice.get('a', True) if isinstance(optimize_lattice, dict) else True,
                "optimize_lattice_b": optimize_lattice.get('b', True) if isinstance(optimize_lattice, dict) else True,
                "optimize_lattice_c": optimize_lattice.get('c', True) if isinstance(optimize_lattice, dict) else True
            }
            if save_trajectory and logger.trajectory is not None:
                trajectory_filename = f"optimized_structures/trajectory_{base_name}.xyz"
                print(f"  📈 Saving optimization trajectory to {trajectory_filename}")

                with open(trajectory_filename, 'w') as traj_file:
                    symbols = final_atoms.get_chemical_symbols()
                    for step_data in logger.trajectory:
                        num_atoms = len(step_data['positions'])
                        energy = step_data['energy']
                        max_force = step_data['max_force']
                        lattice = step_data['lattice']
                        step = step_data['step']
                        forces = step_data.get('forces', np.zeros_like(step_data['positions']))
                        cell_matrix = step_data['cell'] 

                        lattice_string = " ".join([f"{x:.6f}" for row in cell_matrix for x in row]) 

                        traj_file.write(f"{num_atoms}\\n") 

                        comment = (f'Step={step} Energy={energy:.6f} Max_Force={max_force:.6f} '
                                  f'a={lattice["a"]:.6f} b={lattice["b"]:.6f} c={lattice["c"]:.6f} '
                                  f'alpha={lattice["alpha"]:.3f} beta={lattice["beta"]:.3f} gamma={lattice["gamma"]:.3f} '
                                  f'Volume={lattice["volume"]:.6f} '
                                  f'Lattice="{lattice_string}" '
                                  f'Properties=species:S:1:pos:R:3:forces:R:3:total_force:R:1')
                        traj_file.write(f"{comment}\\n") 

                        for j, (pos, force) in enumerate(zip(step_data['positions'], forces)):
                            symbol = symbols[j] if j < len(symbols) else 'X'
                            total_force = np.linalg.norm(force)
                            traj_file.write(f"{symbol} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f} "
                                          f"{force[0]:12.6f} {force[1]:12.6f} {force[2]:12.6f} "
                                          f"{total_force:12.6f}\\n")

                result["trajectory_file"] = trajectory_filename
                print(f"  💾 Trajectory saved: {trajectory_filename}")
            else:
                if not save_trajectory:
                    print(f"  ⏭️ Trajectory saving disabled by user")
                else:
                    print(f"  ⏭️ No trajectory data available")
                result["trajectory_file"] = None
            '''

    if calc_formation_energy:
        code += '''

            formation_energy = calculate_formation_energy(final_energy, final_atoms, reference_energies)
            result["formation_energy_eV_per_atom"] = formation_energy'''

    code += '''

            if is_orbmol:
                print(f"  ⚡ Extracting OrbMol latent charges for {filename}...")
                _base_name_orbmol = filename.replace('.vasp', '').replace('.poscar', '').replace('.extxyz', '').replace('.xyz', '').replace('POSCAR_', '').replace('POSCAR', '')
                if not _base_name_orbmol:
                    _base_name_orbmol = f"structure_{i+1}"
                # Re-stamp OrbMol metadata on final_atoms and trigger a fresh singlepoint
                # so the LatentChargeHead hook fires for the final geometry.
                if not hasattr(final_atoms, "calc") or final_atoms.calc is None:
                    final_atoms.calc = calculator
                final_atoms.info["charge"] = int(polar_settings.get("charge", 0))
                final_atoms.info["spin"] = int(polar_settings.get("spin", 1))
                try:
                    _ = final_atoms.get_potential_energy()
                except Exception as _orb_sp_err:
                    print(f"    ⚠️ OrbMol singlepoint on final geometry failed: {_orb_sp_err}")
                orbmol_data = extract_orbmol_charges(final_atoms, filename)
                if orbmol_data.get("success"):
                    save_orbmol_charges(orbmol_data, final_atoms, _base_name_orbmol, output_dir="orbmol_charges")
                    result["orbmol_charge_min_e"] = orbmol_data["charge_min"]
                    result["orbmol_charge_max_e"] = orbmol_data["charge_max"]
                    result["orbmol_charge_sum_e"] = orbmol_data["charge_sum"]
                    result["orbmol_json"] = f"orbmol_charges/orbmol_{_base_name_orbmol}.json"
                else:
                    print(f"  ⚠️ OrbMol charges unavailable: {orbmol_data.get('error')}")

            if is_mace_polar:
                print(f"  ⚡ Extracting MACE-POLAR-1 outputs for {filename}...")
                base_name_for_polar = filename.replace('.vasp', '').replace('.poscar', '').replace('.extxyz', '').replace('.xyz', '').replace('POSCAR_', '').replace('POSCAR', '')
                if not base_name_for_polar:
                    base_name_for_polar = f"structure_{i+1}"
                # Re-stamp polar metadata on final_atoms (filters return atoms without info), then
                # trigger a fresh singlepoint so calculator.results is populated for the final geometry.
                if not hasattr(final_atoms, "calc") or final_atoms.calc is None:
                    final_atoms.calc = calculator
                apply_polar_metadata(final_atoms, polar_settings)
                try:
                    _ = final_atoms.get_potential_energy()
                except Exception as _polar_sp_err:
                    print(f"    ⚠️ Polar singlepoint on final geometry failed: {_polar_sp_err}")
                polar_data = extract_polar_results(final_atoms, filename)
                save_polar_results(polar_data, final_atoms, base_name_for_polar, output_dir="polar_results")
                polar_results_all.append(polar_data)
                if polar_data.get("success"):
                    if polar_data.get("dipole_norm_eA") is not None:
                        result["dipole_norm_eA"] = polar_data["dipole_norm_eA"]
                        result["dipole_norm_Debye"] = polar_data.get("dipole_norm_Debye")
                    if polar_data.get("charges_sum_e") is not None:
                        result["charges_sum_e"] = polar_data["charges_sum_e"]
                        result["charges_min_e"] = polar_data["charges_min_e"]
                        result["charges_max_e"] = polar_data["charges_max_e"]
                    result["polar_json"] = f"polar_results/polar_{base_name_for_polar}.json"

            structure_time = time.time() - structure_start_time
            print(f"  ✅ Optimization completed: {convergence_status}")
            print(f"  ✅ Final energy: {final_energy:.{E_DEC}f} eV (Δ={final_energy - initial_energy:.{E_DEC}f} eV)")
            print(f"  ✅ Final max force: {max_final_force:.4f} eV/Å")
            if opt_mode in ["cell_only", "both"]:
                print(f"  ✅ Final max stress: {max_final_stress:.4f} GPa")
            print(f"  ✅ Steps: {optimizer.nsteps}")
            print(f"  ⏱️ Structure time: {structure_time:.1f}s")
            print(f"  💾 Saved to: {output_filename}")'''

    if calc_formation_energy:
        code += '''
            if formation_energy is not None:
                print(f"  ✅ Formation energy: {formation_energy:.{E_DEC}f} eV/atom")'''

    code += '''
            results.append(result)

            # Save results after each structure
            df_results = pd.DataFrame(results)
            df_results.to_csv("results/optimization_results.csv", index=False)
            print(f"  💾 Results updated and saved")

        except Exception as e:
            print(f"  ❌ Optimization failed: {e}")
            import traceback
            traceback.print_exc()
            results.append({"structure": filename, "error": str(e)})

            df_results = pd.DataFrame(results)
            df_results.to_csv("results/optimization_results.csv", index=False)
            print(f"  💾 Results updated and saved (with error)")

    # Final summary save
    df_results = pd.DataFrame(results)
    df_results.to_csv("results/optimization_results.csv", index=False)

    print(f"\\n💾 Saved all results to results/optimization_results.csv")
    print(f"📁 Optimized structures saved in optimized_structures/ directory")

    with open("results/optimization_summary.txt", "w") as f:
        f.write("MACE Geometry Optimization Results\\n")
        f.write("=" * 50 + "\\n\\n")
        for result in results:
            if "error" not in result:
                f.write(f"Structure: {result['structure']}\\n")
                f.write(f"Initial Energy: {result['initial_energy_eV']:.6f} eV\\n")
                f.write(f"Final Energy: {result['final_energy_eV']:.6f} eV\\n")
                f.write(f"Energy Change: {result['energy_change_eV']:.6f} eV\\n")
                f.write(f"Final Max Force: {result['final_max_force_eV_per_A']:.4f} eV/Å\\n")
                f.write(f"Max Stress: {result['max_stress_GPa']:.4f} GPa\\n")
                f.write(f"Convergence: {result['convergence_status']}\\n")
                f.write(f"Steps: {result['optimization_steps']}\\n")
                f.write(f"Atoms: {result['num_atoms']}\\n")
                f.write(f"Selective Dynamics: {result['has_selective_dynamics']}\\n")
                if result['has_selective_dynamics']:
                    f.write(f"Fixed Atoms: {result['num_fixed_atoms']}/{result['num_atoms']}\\n")
                f.write(f"Output File: {result['output_structure']}\\n")'''

    if calc_formation_energy:
        code += '''
                if "formation_energy_eV_per_atom" in result and result["formation_energy_eV_per_atom"] is not None:
                    f.write(f"Formation Energy: {result['formation_energy_eV_per_atom']:.6f} eV/atom\\n")'''

    code += '''
                f.write("\\n")
            else:
                f.write(f"Structure: {result['structure']} - ERROR: {result['error']}\\n\\n")

    print(f"💾 Saved summary to results/optimization_summary.txt")'''

    code += '''
    # Calculate and save statistics
    successful_results = [r for r in results if "error" not in r]
    if len(successful_results) > 0:
        final_energies = [r["final_energy_eV"] for r in successful_results]
        optimization_steps = [r["optimization_steps"] for r in successful_results]
        stats = {
            "total_energy_mean_eV": [np.mean(final_energies)],
            "total_energy_std_eV": [np.std(final_energies, ddof=1) if len(final_energies) > 1 else 0.0],
            "optimization_steps_mean": [np.mean(optimization_steps)],
            "optimization_steps_std": [np.std(optimization_steps, ddof=1) if len(optimization_steps) > 1 else 0.0]
        }
    '''

    if calc_formation_energy:
        code += '''
    formation_energies = [r["formation_energy_eV_per_atom"] for r in successful_results if "formation_energy_eV_per_atom" in r and r["formation_energy_eV_per_atom"] is not None]
    if formation_energies:
        stats["formation_energy_mean_eV_per_atom"] = [np.mean(formation_energies)]
        stats["formation_energy_std_eV_per_atom"] = [np.std(formation_energies, ddof=1) if len(formation_energies) > 1 else 0.0]
    '''

    code += '''
    pd.DataFrame(stats).to_csv("results/optimization_statistics.csv", index=False)
    print(f"💾 Saved statistics to results/optimization_statistics.csv")
    '''

    code += '''
    # Generate optimization plots
    successful_results = [r for r in results if "error" not in r]
    if not save_plots:
        print("\\n📊 Supporting plots switched off (save_plots = False)")
    else:
        print("\\n📊 Generating optimization plots...")

    if save_plots and len(successful_results) > 0:
        try:
            import matplotlib.pyplot as plt

            # Set global font sizes
            plt.rcParams.update({
                'font.size': 18,
                'axes.titlesize': 24,
                'axes.labelsize': 20,
                'xtick.labelsize': 18,
                'ytick.labelsize': 18,
                'legend.fontsize': 18,
                'figure.titlesize': 26
            })

            # Prepare data
            structure_names = [r["structure"] for r in successful_results]
            final_energies = [r["final_energy_eV"] for r in successful_results]

            # 1. Total Energy Plot
            plt.figure(figsize=(16, 12))
            bars = plt.bar(range(len(structure_names)), final_energies, color='steelblue', alpha=0.7)
            plt.xlabel('Structure', fontsize=22, fontweight='bold')
            plt.ylabel('Final Energy (eV)', fontsize=22, fontweight='bold')
            plt.title('Final Energy After Optimization', fontsize=26, fontweight='bold', pad=20)
            plt.xticks(range(len(structure_names)), [name.replace('.vasp', '').replace('POSCAR_', '') for name in structure_names], 
                      rotation=45, ha='right', fontsize=18, fontweight='bold')
            plt.yticks(fontsize=18, fontweight='bold')

            # Extend y-axis to accommodate labels above bars
            y_min, y_max = plt.ylim()
            y_range = y_max - y_min
            plt.ylim(y_min, y_max + y_range * 0.15)

            # Add vertical value labels above bars
            for i, (bar, energy) in enumerate(zip(bars, final_energies)):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + y_range * 0.02, 
                        f'{energy:.3f}', ha='center', va='bottom', fontsize=16, fontweight='bold', 
                        rotation=90, color='black')

            plt.tight_layout()
            plt.savefig('results/optimization_final_energy_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("  ✅ Saved final energy plot: results/optimization_final_energy_comparison.png")'''

    if calc_formation_energy:
        code += '''

            # 2. Formation Energy Plot
            formation_energies = [r.get("formation_energy_eV_per_atom") for r in successful_results]
            valid_formation = [(name, fe, result) for name, fe, result in zip(structure_names, formation_energies, successful_results) if fe is not None]

            if valid_formation:
                valid_names, valid_fe, valid_results = zip(*valid_formation)

                plt.figure(figsize=(16, 12))
                colors = ['green' if fe == min(valid_fe) else 'orange' for fe in valid_fe]
                bars = plt.bar(range(len(valid_names)), valid_fe, color=colors, alpha=0.7)
                plt.xlabel('Structure', fontsize=22, fontweight='bold')
                plt.ylabel('Formation Energy (eV/atom)', fontsize=22, fontweight='bold')
                plt.title('Formation Energy per Atom After Optimization', fontsize=26, fontweight='bold', pad=20)
                plt.xticks(range(len(valid_names)), [name.replace('.vasp', '').replace('POSCAR_', '') for name in valid_names], 
                          rotation=45, ha='right', fontsize=18, fontweight='bold')
                plt.yticks(fontsize=18, fontweight='bold')

                # Extend y-axis to accommodate labels (handle positive and negative values)
                y_min, y_max = plt.ylim()
                y_range = y_max - y_min

                # Check if we have negative values
                has_negative = any(fe < 0 for fe in valid_fe)
                has_positive = any(fe > 0 for fe in valid_fe)

                if has_negative and has_positive:
                    plt.ylim(y_min - y_range * 0.15, y_max + y_range * 0.15)
                elif has_negative and not has_positive:
                    plt.ylim(y_min - y_range * 0.15, y_max + y_range * 0.05)
                else:
                    plt.ylim(y_min - y_range * 0.05, y_max + y_range * 0.15)

                # Add vertical value labels outside bars
                for i, (bar, fe) in enumerate(zip(bars, valid_fe)):
                    if fe >= 0:
                        y_pos = bar.get_height() + y_range * 0.02
                        va_align = 'bottom'
                    else:
                        y_pos = bar.get_height() - y_range * 0.02
                        va_align = 'top'
                    plt.text(bar.get_x() + bar.get_width()/2, y_pos, 
                            f'{fe:.4f}', ha='center', va=va_align, fontsize=16, fontweight='bold', 
                            rotation=90, color='black')

                plt.tight_layout()
                plt.savefig('results/optimization_formation_energy_comparison.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("  ✅ Saved formation energy plot: results/optimization_formation_energy_comparison.png")'''

    code += '''

            # 3. Relative Energy Plot
            if len(final_energies) > 1:
                min_energy = min(final_energies)
                relative_energies = [(e - min_energy) * 1000 for e in final_energies]  # Convert to meV

                plt.figure(figsize=(16, 12))
                colors = ['green' if re == 0 else 'orange' for re in relative_energies]
                bars = plt.bar(range(len(structure_names)), relative_energies, color=colors, alpha=0.7)
                plt.xlabel('Structure', fontsize=22, fontweight='bold')
                plt.ylabel('Relative Energy (meV)', fontsize=22, fontweight='bold')
                plt.title('Relative Energy Comparison After Optimization (vs. Lowest Energy)', fontsize=26, fontweight='bold', pad=20)
                plt.xticks(range(len(structure_names)), [name.replace('.vasp', '').replace('POSCAR_', '') for name in structure_names], 
                          rotation=45, ha='right', fontsize=18, fontweight='bold')
                plt.yticks(fontsize=18, fontweight='bold')

                # Extend y-axis to accommodate labels above bars
                y_min, y_max = plt.ylim()
                y_range = max(relative_energies) if max(relative_energies) > 0 else 1
                plt.ylim(-y_range * 0.1, max(relative_energies) + y_range * 0.15)

                # Add vertical value labels above bars
                for i, (bar, re) in enumerate(zip(bars, relative_energies)):
                    if re > 0:
                        y_pos = bar.get_height() + y_range * 0.02
                        va_align = 'bottom'
                    else:
                        y_pos = y_range * 0.05  # Position above zero line for zero values
                        va_align = 'bottom'
                    plt.text(bar.get_x() + bar.get_width()/2, y_pos, 
                            f'{re:.1f}', ha='center', va=va_align, fontsize=16, fontweight='bold', 
                            rotation=90, color='black')

                plt.tight_layout()
                plt.savefig('results/optimization_relative_energy_comparison.png', dpi=300, bbox_inches='tight')
                plt.close()
                print("  ✅ Saved relative energy plot: results/optimization_relative_energy_comparison.png")

            # 4. Lattice Parameter Changes Plot
            print("  📏 Reading detailed optimization summary for lattice changes...")
            try:
                # Read the detailed summary file that contains lattice information
                detailed_summary_file = "results/optimization_detailed_summary.csv"
                if os.path.exists(detailed_summary_file):
                    df_lattice = pd.read_csv(detailed_summary_file)

                    if len(df_lattice) > 0:
                        plt.figure(figsize=(18, 10))

                        # Extract lattice changes
                        structures = df_lattice['Structure'].tolist()
                        a_changes = df_lattice['a_change_percent'].tolist()
                        b_changes = df_lattice['b_change_percent'].tolist()
                        c_changes = df_lattice['c_change_percent'].tolist()

                        # Create grouped bar chart
                        x = np.arange(len(structures))
                        width = 0.25

                        bars1 = plt.bar(x - width, a_changes, width, label='a parameter', color='red', alpha=0.7)
                        bars2 = plt.bar(x, b_changes, width, label='b parameter', color='green', alpha=0.7)
                        bars3 = plt.bar(x + width, c_changes, width, label='c parameter', color='blue', alpha=0.7)

                        plt.xlabel('Structure', fontsize=22, fontweight='bold')
                        plt.ylabel('Lattice Parameter Change (%)', fontsize=22, fontweight='bold')
                        plt.title('Lattice Parameter Changes After Optimization', fontsize=26, fontweight='bold', pad=20)
                        plt.xticks(x, [name.replace('.vasp', '').replace('POSCAR_', '') for name in structures], 
                                  rotation=45, ha='right', fontsize=18, fontweight='bold')
                        plt.yticks(fontsize=18, fontweight='bold')

                        # Add horizontal line at zero
                        plt.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=2)
                        plt.grid(True, alpha=0.3, axis='y')

                        # Add legend below x-axis
                        plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), 
                                  ncol=3, fontsize=18, frameon=False)

                        # Adjust layout to accommodate legend
                        plt.subplots_adjust(bottom=0.2)
                        plt.tight_layout()
                        plt.savefig('results/lattice_parameter_changes.png', dpi=300, bbox_inches='tight')
                        plt.close()
                        print("  ✅ Saved lattice changes plot: results/lattice_parameter_changes.png")
                    else:
                        print("  ⚠️ No lattice data found in detailed summary")
                else:
                    print("  ⚠️ Detailed optimization summary file not found")

            except Exception as lattice_error:
                print(f"  ⚠️ Error creating lattice changes plot: {lattice_error}")

            # Reset matplotlib settings
            plt.rcParams.update(plt.rcParamsDefault)

        except ImportError:
            print("  ⚠️ Matplotlib not available. Install with: pip install matplotlib")
        except Exception as e:
            print(f"  ⚠️ Error generating plots: {e}")

    else:
        print("  ℹ️ No successful calculations to plot")
'''

    return code
def _generate_phonon_code(phonon_params, optimization_params, calc_formation_energy,
                          resume_cache=False):
    auto_supercell      = phonon_params.get('auto_supercell', True)
    target_length       = phonon_params.get('target_supercell_length', 15.0)
    max_multiplier      = phonon_params.get('max_supercell_multiplier', 4)
    max_atoms           = phonon_params.get('max_supercell_atoms', 800)
    supercell_size      = phonon_params.get('supercell_size', (2, 2, 2))
    delta               = phonon_params.get('displacement_distance', phonon_params.get('delta', 0.01))
    temperature         = phonon_params.get('temperature', 300)
    npoints             = phonon_params.get('npoints_per_segment', phonon_params.get('npoints', 101))
    use_auto_kpath      = phonon_params.get('use_auto_kpath', True)
    manual_kpath        = phonon_params.get('manual_kpath', None)
    kpath_convention    = phonon_params.get('kpath_convention', 'setyawan_curtarolo')
    dos_mesh            = phonon_params.get('dos_mesh', (30, 30, 30))
    pre_relax           = phonon_params.get('pre_relax', True)
    pre_relax_optimizer = phonon_params.get('pre_relax_optimizer', 'LBFGS')
    pre_relax_fmax      = phonon_params.get('pre_relax_fmax', 0.01)
    pre_relax_steps     = phonon_params.get('pre_relax_steps', 100)
    pre_relax_lattice   = phonon_params.get('pre_relax_lattice_mode', 'none')
    pre_relax_fix_sym   = bool(phonon_params.get('pre_relax_fix_symmetry', False))
    pre_relax_symprec   = float(phonon_params.get('pre_relax_symprec', 1e-2))
    imag_tol_mev        = phonon_params.get('imaginary_mode_tol_mev',
                          -phonon_params.get('imaginary_freq_threshold', 0.1))
    styled_line_width   = float(phonon_params.get('styled_line_width', 1.7))
    calc_gamma_irreps   = bool(phonon_params.get('calc_gamma_irreps', False))
    irreps_tol_thz      = float(phonon_params.get('irreps_degeneracy_tolerance', 1e-3))
    irreps_symprec_val  = float(phonon_params.get('irreps_symprec', 1e-3))

    # Plot-only frequency units for the saved band/DOS PNGs.
    # CSV outputs are always in THz + meV (+ cm-1 for the Γ-point file).
    _PLOT_UNIT_FACTORS = {
        "THz":  (1.0,       "THz",        "THz"),
        "meV":  (4.136,     "meV",        "meV"),
        "cm-1": (33.35641,  "cm$^{-1}$",  "cm-1"),
    }
    plot_freq_unit_key = str(phonon_params.get('plot_freq_unit', 'meV'))
    if plot_freq_unit_key not in _PLOT_UNIT_FACTORS:
        plot_freq_unit_key = 'meV'
    plot_freq_factor, plot_freq_label_mpl, plot_freq_label_log = (
        _PLOT_UNIT_FACTORS[plot_freq_unit_key]
    )

    import json as _json
    manual_kpath_repr   = _json.dumps(manual_kpath) if manual_kpath else "None"
    use_auto_kpath_str  = str(use_auto_kpath)
    pre_relax_str       = str(pre_relax)
    dos_mesh_str        = str(list(dos_mesh))
    resume_cache_str    = str(bool(resume_cache))

    if auto_supercell:
        supercell_block = f"""
            a_len, b_len, c_len = pmg_structure.lattice.abc
            na = max(1, min({max_multiplier}, int(np.ceil({target_length} / a_len))))
            nb = max(1, min({max_multiplier}, int(np.ceil({target_length} / b_len))))
            nc = max(1, min({max_multiplier}, int(np.ceil({target_length} / c_len))))
            if len(atoms) > 50:
                na = max(1, na - 1)
                nb = max(1, nb - 1)
                nc = max(1, nc - 1)
            supercell_matrix = [[na, 0, 0], [0, nb, 0], [0, 0, nc]]
            n_sc = len(atoms) * na * nb * nc
            if n_sc > {max_atoms}:
                log(f"  ⚠️ Supercell too large ({{n_sc}} atoms) – falling back to 1×1×1")
                supercell_matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
                n_sc = len(atoms)
            log(f"  Auto-determining supercell size...")
            log(f"  Supercell: {{na}}×{{nb}}×{{nc}} → {{n_sc}} atoms")"""
    else:
        na, nb, nc = supercell_size
        supercell_block = f"""
            supercell_matrix = [[{na}, 0, 0], [0, {nb}, 0], [0, 0, {nc}]]
            n_sc = len(atoms) * {na} * {nb} * {nc}
            log(f"  Manual supercell: {na}×{nb}×{nc} → {{n_sc}} atoms")"""

    # Per-displacement force cache. One SCF per displaced supercell is what makes
    # a DFT phonon run expensive, so with an external code every finished
    # displacement is written to its own folder and a rerun of an interrupted
    # script continues at the first one that has no forces yet. Written as a
    # plain string (no f-string) so the braces below stay single.
    resume_block = '''
    # ---------------------------------------------------------------------
    # Resume support: forces of every displaced supercell are cached on disk
    # ---------------------------------------------------------------------
    # Set to False to recompute every displacement from scratch. The cache key
    # below is derived from the calculator's own parameters, so editing the
    # cutoffs / k-points / pseudopotentials in this script starts a fresh cache
    # instead of handing back forces from the old settings.
    PHONON_RESUME_CACHE = %(resume)s
    PHONON_CACHE_ROOT   = "phonon_cache"
    # Positions/cell agreement required before cached forces are accepted:
    # loose enough for the text round-trip of the cached pre-relaxed cell,
    # far tighter than the displacement it has to tell apart.
    PHONON_CACHE_TOL    = 1e-6

    def phonon_cache_dir(filename, atoms_in):
        """Cache folder for this structure, or None when caching is off."""
        if not PHONON_RESUME_CACHE:
            return None
        try:
            payload = {
                "file": os.path.basename(filename),
                "displacement": displacement_distance,
                "supercell": %(supercell)r,
                "pre_relax": [pre_relax, pre_relax_optimizer, pre_relax_fmax,
                              pre_relax_steps, pre_relax_lattice,
                              pre_relax_fix_symmetry, pre_relax_symprec],
                "calculator": repr(sorted(
                    dict(getattr(calculator, "parameters", {})).items(), key=str)),
                # The geometry itself, so an edited structure under the same
                # file name can never pick up the forces of the old one.
                "cell": np.round(np.array(atoms_in.get_cell()), 6).tolist(),
                "positions": np.round(atoms_in.get_positions(), 6).tolist(),
                "symbols": list(atoms_in.get_chemical_symbols()),
            }
            key = hashlib.sha1(
                json.dumps(payload, sort_keys=True, default=repr).encode("utf-8")
            ).hexdigest()[:12]
            base = os.path.splitext(os.path.basename(filename))[0] or "structure"
            path = os.path.join(PHONON_CACHE_ROOT, f"{base}_{key}")
            os.makedirs(path, exist_ok=True)
            return path
        except Exception as _cache_err:
            log(f"  ⚠️ Could not open the force cache ({_cache_err}) — no resume")
            return None

    def phonon_cache_slot(cache_dir, index):
        if not cache_dir:
            return None
        return os.path.join(cache_dir, f"disp-{index + 1:04d}")

    def phonon_cache_load_forces(slot, sc_atoms):
        """Forces stored for exactly this displaced supercell, or None."""
        if not slot or not os.path.isfile(os.path.join(slot, "forces.npz")):
            return None
        try:
            with np.load(os.path.join(slot, "forces.npz")) as data:
                forces = data["forces"]
                if forces.shape != (len(sc_atoms), 3):
                    return None
                if not np.array_equal(data["numbers"], sc_atoms.get_atomic_numbers()):
                    return None
                if not np.allclose(data["cell"], np.array(sc_atoms.get_cell()),
                                   atol=PHONON_CACHE_TOL):
                    return None
                if not np.allclose(data["positions"], sc_atoms.get_positions(),
                                   atol=PHONON_CACHE_TOL):
                    return None
                return forces
        except Exception:
            # A half-written file from the run that was killed: recompute it.
            return None

    def phonon_cache_store_forces(slot, sc_atoms, forces):
        """Save the forces plus the input/output files of this displacement."""
        if not slot:
            return
        try:
            os.makedirs(slot, exist_ok=True)
            source_dir = str(getattr(calculator, "directory", "") or "")
            for _fname in ("espresso.pwi", "espresso.pwo"):
                _src = os.path.join(source_dir, _fname)
                if os.path.isfile(_src):
                    shutil.copy2(_src, os.path.join(slot, _fname))
            # Written aside and renamed, so an interrupted write can never leave
            # a truncated forces.npz behind.
            _tmp = os.path.join(slot, "_forces.partial.npz")
            np.savez(_tmp,
                     forces=np.asarray(forces, dtype=float),
                     positions=sc_atoms.get_positions(),
                     cell=np.array(sc_atoms.get_cell()),
                     numbers=sc_atoms.get_atomic_numbers())
            os.replace(_tmp, os.path.join(slot, "forces.npz"))
        except Exception as _store_err:
            log(f"    ⚠️ Could not cache displacement forces ({_store_err})")

    def phonon_cache_load_relaxed(cache_dir):
        """The pre-relaxed cell of the interrupted run.

        The displacements are generated from it, so resuming has to start from
        the very same structure — a second pre-relaxation would land a hair away
        and invalidate every cached force.
        """
        if not cache_dir:
            return None
        _path = os.path.join(cache_dir, "pre_relaxed.extxyz")
        if not os.path.isfile(_path):
            return None
        try:
            return read(_path, format="extxyz")
        except Exception as _rel_err:
            log(f"  ⚠️ Cached pre-relaxed structure unusable ({_rel_err}) — relaxing again")
            return None

    def phonon_cache_store_relaxed(cache_dir, relaxed):
        if not cache_dir:
            return
        try:
            write(os.path.join(cache_dir, "pre_relaxed.extxyz"), relaxed.copy(),
                  format="extxyz")
        except Exception as _rel_err:
            log(f"  ⚠️ Could not cache the pre-relaxed structure ({_rel_err})")
''' % {
        'resume': resume_cache_str,
        'supercell': ('auto', target_length, max_multiplier, max_atoms)
                     if auto_supercell else ('manual', tuple(supercell_size)),
    }

    formation_ref_block = ""
    if calc_formation_energy:
        formation_ref_block = """
    log("🔬 Calculating atomic reference energies...")
    all_elements = set()
    for fn in structure_files:
        for sym in read(fn).get_chemical_symbols():
            all_elements.add(sym)
    log(f"🧪 Elements: {', '.join(sorted(all_elements))}")
    for elem in sorted(all_elements):
        atom_ref = Atoms(elem, positions=[(0,0,0)], cell=[20,20,20], pbc=True)
        atom_ref.calc = calculator
        reference_energies[elem] = atom_ref.get_potential_energy()
        log(f"  ✅ {elem}: {reference_energies[elem]:.6f} eV")
"""

    formation_save_block = ""
    if calc_formation_energy:
        formation_save_block = """
            fe = calculate_formation_energy(final_energy, atoms, reference_energies)
            result["formation_energy_eV_per_atom"] = fe
            if fe is not None:
                log(f"  ✅ Formation energy: {fe:.6f} eV/atom")
"""

    code = f'''    import io, warnings, hashlib, json, shutil

    def log(msg):
        print(msg)

    structure_files = expand_structure_files(sorted([
        f for f in os.listdir(".")
        if f.startswith("POSCAR") or f.endswith(".vasp")
        or f.endswith(".poscar") or f.endswith(".cif")
        or f.endswith(".xyz") or f.endswith(".extxyz")
    ]))
    results, finished_structures = load_finished_results("results/phonon_results.csv", structure_files)
    log(f"🎵 Found {{len(structure_files)}} structure files for phonon calculations")

    try:
        from phonopy import Phonopy
        from phonopy.structure.atoms import PhonopyAtoms
        log("✅ Phonopy available")
    except ImportError:
        log("❌ Phonopy not available. Install with: pip install phonopy")
        return

    EV_PER_KJMOL = 1.0 / 96.4853
    EV_PER_JKMOL = 1.0 / 96485.3

    displacement_distance   = {delta}
    temperature_display     = {temperature}
    npoints_per_segment     = {npoints}
    use_auto_kpath          = {use_auto_kpath_str}
    manual_kpath_data       = {manual_kpath_repr}
    kpath_convention        = "{kpath_convention}"
    # Blank space drawn at each k-path discontinuity, as a fraction of the
    # total path length. Set to 0.0 to butt the two branches together on a
    # single merged tick (e.g. "Z|X") instead of leaving a gap.
    KPATH_BREAK_GAP_FRAC    = 0.03
    # Line thickness (pt) of the curves in the combined phonon_bands_dos figure.
    # The dispersion curves use this value; the DOS total and the per-species
    # partials are drawn slightly thinner, in fixed proportion to it.
    STYLED_LINE_WIDTH       = {styled_line_width}
    dos_mesh                = {dos_mesh_str}
    pre_relax               = {pre_relax_str}
    pre_relax_optimizer     = "{pre_relax_optimizer}"
    pre_relax_fmax          = {pre_relax_fmax}
    pre_relax_steps         = {pre_relax_steps}
    pre_relax_lattice       = "{pre_relax_lattice}"   # 'none' | 'lengths' | 'full'
    pre_relax_fix_symmetry  = {pre_relax_fix_sym!r}   # hold the space group while pre-relaxing
    pre_relax_symprec       = {pre_relax_symprec!r}   # tolerance (Å) for detecting that space group
    imaginary_tol_mev       = {imag_tol_mev}
    imaginary_tol_thz       = imaginary_tol_mev / 4.136
    calc_gamma_irreps       = {calc_gamma_irreps!r}
    irreps_tol_thz          = {irreps_tol_thz}
    # Symmetry tolerance applied ONLY to the IrReps point-group recognition.
    # Phonopy(...) itself keeps the default tight 1e-5 Å symprec, so the
    # structure is used exactly as given for displacements / force constants.
    irreps_symprec          = {irreps_symprec_val}

    # Plot-only frequency unit (band/DOS PNGs). CSV files are unit-agnostic.
    plot_freq_factor    = {plot_freq_factor}      # THz → chosen unit
    plot_freq_label_mpl = "{plot_freq_label_mpl}" # matplotlib axis label
    plot_freq_label_log = "{plot_freq_label_log}" # plain-text label for logs
{resume_block}
    log(f"⚙️  Displacement: {{displacement_distance}} Å")
    log(f"⚙️  k-path: {{'auto (' + kpath_convention + ')' if use_auto_kpath else 'manual'}}")
    log(f"⚙️  Points/segment: {{npoints_per_segment}}")
    log(f"⚙️  DOS mesh: {{dos_mesh}}")
    log(f"⚙️  Pre-relax: {{pre_relax}} ({{pre_relax_optimizer}}, fmax={{pre_relax_fmax}} eV/Å, max {{pre_relax_steps}} steps)")
    log(f"⚙️  Imaginary mode tolerance: {{imaginary_tol_mev:.3f}} meV")
    log(f"⚙️  Plot frequency unit: {{plot_freq_label_log}}")
    if PHONON_RESUME_CACHE:
        log(f"⚙️  Force cache: ./{{PHONON_CACHE_ROOT}}/ — every finished displacement "
            f"is stored there, rerunning this script resumes from it")
    if calc_gamma_irreps:
        log(f"⚙️  Γ-point irreps: enabled "
            f"(irreps symprec {{irreps_symprec:g}} Å, "
            f"degeneracy tol {{irreps_tol_thz:g}} THz)")

    reference_energies = {{}}
{formation_ref_block}
    for struct_idx, filename in enumerate(structure_files):
        if filename in finished_structures:
            log(f"\\n⏭️ Structure {{struct_idx+1}}/{{len(structure_files)}}: {{filename}} finished in an earlier run, skipped")
            continue
        log(f"\\n🎵 Processing structure {{struct_idx+1}}/{{len(structure_files)}}: {{filename}}")
        structure_start = time.time()

        try:
            atoms = read(filename)
            atoms.calc = calculator
            log(f"  {{len(atoms)}}-atom structure loaded")

            disp_cache = phonon_cache_dir(filename, atoms)
            if disp_cache:
                log(f"  Force cache: {{os.path.abspath(disp_cache)}}")

            _cached_relaxed = phonon_cache_load_relaxed(disp_cache) if pre_relax else None
            if _cached_relaxed is not None:
                atoms = _cached_relaxed
                atoms.calc = calculator
                log("  ♻️ Reusing the pre-relaxed cell from the cache "
                    "(the cached forces belong to it)")

            if pre_relax and _cached_relaxed is None:
                log(f"  Running brief pre-phonon optimisation ({{pre_relax_optimizer}}, "
                    f"fmax={{pre_relax_fmax}} eV/Å, max {{pre_relax_steps}} steps)...")
                pre_atoms = atoms.copy()
                pre_atoms.calc = calculator

                # Optionally hold the space group fixed while pre-relaxing. The
                # constraint is released again afterwards so that phonopy sees a
                # plain structure and runs its own symmetry analysis, and so the
                # forces on the displaced supercells are not symmetrised.
                def _spg_label(_ds):
                    # Recent spglib returns a SpglibDataset (dict interface
                    # deprecated); older versions returned a plain dict.
                    _sym = getattr(_ds, "international", None)
                    _num = getattr(_ds, "number", None)
                    if _sym is None and hasattr(_ds, "get"):
                        _sym, _num = _ds.get("international"), _ds.get("number")
                    return f"{{_sym or 'unknown'}} (#{{_num if _num is not None else '?'}})"

                _pre_constraints = list(pre_atoms.constraints) if pre_atoms.constraints else []
                _pre_fix_sym = pre_relax_fix_symmetry
                if _pre_fix_sym:
                    try:
                        from ase.constraints import FixSymmetry
                        from ase.spacegroup.symmetrize import check_symmetry
                        _spg = check_symmetry(pre_atoms, symprec=pre_relax_symprec, verbose=False)
                        pre_atoms.set_constraint(
                            _pre_constraints + [FixSymmetry(pre_atoms, symprec=pre_relax_symprec)]
                        )
                        log(f"  🔷 FixSymmetry applied — holding "
                            f"{{_spg_label(_spg)}} at symprec={{pre_relax_symprec:g}} Å")
                    except ImportError:
                        _pre_fix_sym = False
                        log("  ⚠️ FixSymmetry not available — pre-relaxing without it")
                    except Exception as _sym_err:
                        _pre_fix_sym = False
                        log(f"  ⚠️ FixSymmetry failed ({{_sym_err}}) — pre-relaxing without it")

                _pre_lattice = pre_relax_lattice
                if _pre_fix_sym and _pre_lattice == "lengths":
                    # FixAnglesCellFilter sets the cell with scale_atoms=False and
                    # never routes through FixSymmetry.adjust_cell, which breaks the
                    # symmetry on the first step. The space group already fixes the
                    # angles, so relax the full cell instead.
                    _pre_lattice = "full"
                    log("  (fix-angles mode is redundant under FixSymmetry — "
                        "relaxing the full cell, symmetry still held)")

                if _pre_lattice == "lengths":
                    relax_target = FixAnglesCellFilter(
                        pre_atoms, axis_mask=(True, True, True))
                    log("  Relaxing atoms + lattice lengths (a, b, c; angles fixed)")
                elif _pre_lattice == "full":
                    relax_target = FrechetCellFilter(pre_atoms)
                    log("  Relaxing atoms + full lattice"
                        + (" (shape restricted by the space group)" if _pre_fix_sym
                           else " (lengths + angles)"))
                else:
                    relax_target = pre_atoms
                if pre_relax_optimizer == "FIRE":
                    pre_opt = FIRE(relax_target, logfile=None)
                elif pre_relax_optimizer == "FIRE2":
                    pre_opt = FIRE2(relax_target, logfile=None)
                else:
                    pre_opt = LBFGS(relax_target, logfile=None)

                # Per-step console logging + trajectory capture, mirroring the
                # Geometry Optimization mode so the pre-phonon relaxation is no
                # longer a silent step and its trajectory / optimized structure
                # are saved to optimized_structures/.
                _pre_state = {{"step": 0, "prev_E": None, "t0": time.time(),
                              "times": []}}
                _pre_traj = []

                def _log_pre_relax_step():
                    _now = time.time()
                    if _pre_state["step"] > 0:
                        _pre_state["times"].append(_now - _pre_state["t0"])
                    _pre_state["t0"] = _now
                    _pre_state["step"] += 1
                    _st = _pre_state["step"]

                    _E   = pre_atoms.get_potential_energy()
                    _F   = pre_atoms.get_forces()
                    _fmx = float(np.max(np.linalg.norm(_F, axis=1)))
                    _epa = _E / len(pre_atoms)
                    if _pre_state["prev_E"] is None:
                        _dE = float("inf")
                    else:
                        _dE = abs(_E - _pre_state["prev_E"])
                    _pre_state["prev_E"] = _E
                    try:
                        _maxstress = float(np.max(np.abs(pre_atoms.get_stress(voigt=True))))
                    except Exception:
                        _maxstress = 0.0

                    _pre_traj.append({{
                        "step": _st,
                        "energy": _E,
                        "max_force": _fmx,
                        "positions": pre_atoms.positions.copy(),
                        "cell": pre_atoms.cell.array.copy(),
                        "lattice": get_lattice_parameters(pre_atoms),
                        "forces": _F.copy(),
                    }})

                    _eta = ""
                    if _pre_state["times"]:
                        _avg = float(np.mean(_pre_state["times"]))
                        _rem = max(0, pre_relax_steps - _st)
                        _rem_t = _avg * _rem
                        if _rem_t < 60:
                            _rem_str = f"{{_rem_t:.1f}}s"
                        elif _rem_t < 3600:
                            _rem_str = f"{{_rem_t/60:.1f}}m"
                        else:
                            _rem_str = f"{{_rem_t/3600:.1f}}h"
                        _eta = f" | Max. time: {{_rem_str}} ({{_rem}} steps)"

                    log(f"    Step {{_st}}: E={{_E:.6f}} eV ({{_epa:.6f}} eV/atom), "
                        f"F_max={{_fmx:.4f}} eV/Å, Max_Stress={{_maxstress:.4f}} GPa, "
                        f"ΔE={{_dE:.2e}} eV{{_eta}}")

                pre_opt.attach(_log_pre_relax_step, interval=1)
                pre_opt.run(fmax=pre_relax_fmax, steps=pre_relax_steps)

                if _pre_fix_sym:
                    pre_atoms.set_constraint(_pre_constraints)
                    try:
                        from ase.spacegroup.symmetrize import check_symmetry
                        _spg_after = check_symmetry(pre_atoms, symprec=pre_relax_symprec,
                                                    verbose=False)
                        log(f"  🔷 Space group after pre-relax: "
                            f"{{_spg_label(_spg_after)}} — constraint released")
                    except Exception:
                        pass

                atoms = pre_atoms
                log(f"  Pre-relax ✅  E={{atoms.get_potential_energy():.6f}} eV  "
                    f"F_max={{np.max(np.linalg.norm(atoms.get_forces(), axis=1)):.4f}} eV/Å")

                # Kept so a rerun displaces exactly this cell again
                phonon_cache_store_relaxed(disp_cache, atoms)

                # Save the pre-relaxed structure (POSCAR + CIF) and the
                # optimisation trajectory into optimized_structures/, exactly
                # like the standalone Geometry Optimization script does.
                Path("optimized_structures").mkdir(exist_ok=True)
                _base_name = os.path.splitext(filename)[0]
                _base_name = _base_name.replace("POSCAR_", "").replace("POSCAR", "")
                if not _base_name:
                    _base_name = f"structure_{{struct_idx+1}}"

                _opt_vasp = f"optimized_structures/optimized-{{_base_name}}.vasp"
                log(f"  💾 Saving pre-relaxed structure to {{_opt_vasp}}")
                write_poscar_with_selective_dynamics(
                    pre_atoms, _opt_vasp, None, "Pre-phonon relaxed")
                _opt_cif = f"optimized_structures/optimized-{{_base_name}}.cif"
                if save_structure_as_cif(pre_atoms, _opt_cif):
                    log(f"  💾 Saved CIF to {{_opt_cif}} (P1, all atoms explicit)")

                if _pre_traj:
                    _traj_file = f"optimized_structures/trajectory_{{_base_name}}.xyz"
                    log(f"  📈 Saving pre-relax trajectory to {{_traj_file}}")
                    _symbols = pre_atoms.get_chemical_symbols()
                    with open(_traj_file, "w") as _tf:
                        for _fr in _pre_traj:
                            _na = len(_fr["positions"])
                            _lat = _fr["lattice"]
                            _latstr = " ".join(
                                f"{{x:.6f}}" for _row in _fr["cell"] for x in _row)
                            _tf.write(f"{{_na}}\\n")
                            _tf.write(
                                f'Step={{_fr["step"]}} Energy={{_fr["energy"]:.6f}} '
                                f'Max_Force={{_fr["max_force"]:.6f}} '
                                f'a={{_lat["a"]:.6f}} b={{_lat["b"]:.6f}} c={{_lat["c"]:.6f}} '
                                f'alpha={{_lat["alpha"]:.3f}} beta={{_lat["beta"]:.3f}} '
                                f'gamma={{_lat["gamma"]:.3f}} Volume={{_lat["volume"]:.6f}} '
                                f'Lattice="{{_latstr}}" '
                                f'Properties=species:S:1:pos:R:3:forces:R:3:total_force:R:1\\n')
                            _frc = _fr.get("forces", np.zeros_like(_fr["positions"]))
                            for _j, (_p, _f) in enumerate(zip(_fr["positions"], _frc)):
                                _sym = _symbols[_j] if _j < len(_symbols) else "X"
                                _tot = np.linalg.norm(_f)
                                _tf.write(
                                    f"{{_sym}} {{_p[0]:12.6f}} {{_p[1]:12.6f}} {{_p[2]:12.6f}} "
                                    f"{{_f[0]:12.6f}} {{_f[1]:12.6f}} {{_f[2]:12.6f}} "
                                    f"{{_tot:12.6f}}\\n")
                    log(f"  💾 Trajectory saved: {{_traj_file}}")
            elif _cached_relaxed is None:
                log("  Skipping pre-optimisation (disabled by user)")

            from pymatgen.io.ase import AseAtomsAdaptor
            pmg_structure = AseAtomsAdaptor().get_structure(atoms)
            log(f"  Converted to pymatgen structure: {{pmg_structure.composition.reduced_formula}}")

{supercell_block}

            phonopy_atoms = PhonopyAtoms(
                symbols=[str(s.specie) for s in pmg_structure],
                scaled_positions=pmg_structure.frac_coords,
                cell=pmg_structure.lattice.matrix,
            )
            # NOTE: leave `symprec` at phonopy's default (1e-5 Å) so the
            # structure is used as-is — no symmetry-driven displacement
            # reduction or refinement. The irreps block below uses its
            # OWN, looser symprec via IrReps(symprec=irreps_symprec).
            #
            # A manual k-path is written in the basis of the cell supplied here,
            # but phonopy reads band q-points in the basis of `phonon.primitive`.
            # With primitive_matrix="auto" spglib may re-derive/re-orient that
            # cell, silently sending the path along different directions (and,
            # for a non-primitive input, rescaling it). Pin the basis in that case.
            _manual_kpath_selected = bool(manual_kpath_data) and not use_auto_kpath
            if _manual_kpath_selected:
                log("  Manual k-path: pinning primitive_matrix=None so the "
                    "q-points stay in the supplied cell's basis")
            phonon = Phonopy(phonopy_atoms,
                             supercell_matrix=supercell_matrix,
                             primitive_matrix=None if _manual_kpath_selected else "auto")

            # A centred cell (R, I, F, C, …) only collapses onto its primitive
            # cell while spglib can still see the centring at phonopy's 1e-5 Å
            # tolerance, and that is easy to lose: relaxing the cell without
            # FixSymmetry drifts it enough. The run then treats the centred cell
            # as primitive and says nothing, while both the cost and the output
            # change a lot -- measured on R-3m NiBr2 (9-atom hexagonal cell):
            # 27 branches instead of 9, 54 displacements instead of 3, and no
            # Γ-point irreps. Never silent.
            #
            # The tolerance is scanned rather than fixed because how far the
            # symmetry has drifted is exactly what the user needs to know: a
            # cell that only recovers its space group at 0.1 Å has been
            # distorted, not merely rounded.
            try:
                from pymatgen.symmetry.analyzer import SpacegroupAnalyzer as _SGA_chk
                _n_prim_used = len(phonon.primitive)
                _chk_hit = None
                for _chk_tol in (1e-4, 1e-3, 1e-2, 1e-1):
                    try:
                        _chk = _SGA_chk(pmg_structure, symprec=_chk_tol)
                        _n_chk = len(_chk.get_primitive_standard_structure())
                    except Exception:
                        continue
                    if _n_chk < _n_prim_used:
                        _chk_hit = (_chk_tol, _chk.get_space_group_symbol(), _n_chk)
                        break
                if _chk_hit is not None:
                    _chk_tol, _chk_sg, _n_chk = _chk_hit
                    log(f"  ⚠️  Cell is not primitive: phonopy is treating "
                        f"{{_n_prim_used}} atoms as the primitive cell, but at a "
                        f"{{_chk_tol:g}} Å tolerance this is {{_chk_sg}}, whose "
                        f"primitive cell has {{_n_chk}} atoms.")
                    log(f"     Consequences: {{3 * _n_prim_used}} phonon branches "
                        f"instead of {{3 * _n_chk}} — the extra ones are "
                        f"zone-folded, not new physics —")
                    log(f"     more displacements to compute, and Γ-point irreps "
                        f"will be skipped.")
                    if _manual_kpath_selected:
                        log("     Cause: a manual k-path pins the cell basis, so the "
                            "supplied cell is used as-is.")
                        log("     Fix: use the automatic k-path, or supply the "
                            "primitive cell as the input structure.")
                    elif _chk_tol >= 1e-2:
                        # Only recoverable at a loose tolerance: this is a real
                        # distortion, not round-off, and it is worth saying so
                        # because it also degrades the forces and the k-path.
                        log(f"     Cause: the structure has drifted well off its "
                            f"symmetry — it is only {{_chk_sg}} within {{_chk_tol:g}} Å.")
                        if not pre_relax_fix_symmetry:
                            log("     Fix: enable 'Fix symmetry' for the "
                                "pre-relaxation (it holds the space group exactly), "
                                "or supply")
                            log("     an already-symmetrised primitive cell.")
                        else:
                            log("     Fix: supply an already-symmetrised primitive "
                                "cell.")
                    else:
                        log("     Cause: the centring is no longer exact to "
                            "phonopy's 1e-5 Å tolerance, though the structure is "
                            "still essentially symmetric.")
                        if not pre_relax_fix_symmetry:
                            log("     Fix: enable 'Fix symmetry' for the "
                                "pre-relaxation, or supply the primitive cell.")
                        else:
                            log("     Fix: supply the primitive cell as the input "
                                "structure.")
            except Exception:
                # Diagnostic only — never let it stop the calculation.
                pass

            log(f"  Generating displacements (distance={{displacement_distance}} Å)...")
            phonon.generate_displacements(distance=displacement_distance)
            supercells = phonon.supercells_with_displacements
            log(f"  Generated {{len(supercells)}} displaced supercells")

            log("  Calculating forces for displaced supercells...")
            all_forces = []
            _n_reused = 0
            _reference_done = False
            for j, sc in enumerate(supercells):
                sc_atoms = Atoms(symbols=sc.symbols, positions=sc.positions,
                                 cell=sc.cell, pbc=True)

                _slot = phonon_cache_slot(disp_cache, j)
                _cached_forces = phonon_cache_load_forces(_slot, sc_atoms)
                if _cached_forces is not None:
                    all_forces.append(_cached_forces)
                    _n_reused += 1
                    if _n_reused == 1 or (j + 1) % max(1, len(supercells) // 8) == 0:
                        log(f"    Forces: {{j+1}}/{{len(supercells)}} — ♻️ reused from "
                            f"{{os.path.basename(_slot)}}")
                    continue

                if not _reference_done and hasattr(calculator, "phonon_reference_scf"):
                    # Quantum ESPRESSO: converge the undisplaced supercell once and
                    # start every displacement from its density. Done only when a
                    # displacement really has to be computed, so a fully cached
                    # rerun costs no SCF.
                    _reference_done = True
                    _pristine = Atoms(symbols=phonon.supercell.symbols,
                                      positions=phonon.supercell.positions,
                                      cell=phonon.supercell.cell, pbc=True)
                    log(f"  🧮 SCF of the undisplaced supercell ({{len(_pristine)}} atoms) — "
                        "its density is the starting point of every displacement")
                    try:
                        _ref = calculator.phonon_reference_scf(_pristine)
                        if _ref is None:
                            log("    ℹ️ Density reuse is off — displacements start "
                                "from atomic densities")
                        else:
                            _ref_e, _ref_f = _ref
                            log(f"    E = {{_ref_e:.6f}} eV, largest residual force "
                                f"{{float(np.max(np.linalg.norm(_ref_f, axis=1))):.4f}} eV/Å")
                    except Exception as _ref_err:
                        log(f"    ⚠️ Undisplaced-supercell SCF failed ({{_ref_err}}) — "
                            "displacements start without it")

                sc_atoms.calc = calculator
                _disp_forces = sc_atoms.get_forces()
                all_forces.append(_disp_forces)
                phonon_cache_store_forces(_slot, sc_atoms, _disp_forces)
                if (j + 1) % max(1, len(supercells) // 8) == 0 or j == len(supercells) - 1:
                    log(f"    Forces: {{j+1}}/{{len(supercells)}} ({{100*(j+1)//len(supercells)}}%)")
            if hasattr(calculator, "remove_scratch"):
                # pw.x's outdir (density, wavefunctions) is large and nothing
                # reads it once the forces are in.
                try:
                    _freed = calculator.remove_scratch()
                    if _freed is not None:
                        log(f"  🧹 Removed the pw.x scratch folder ({{_freed / 1024**2:.1f}} MB)")
                except Exception as _rm_err:
                    log(f"  ⚠️ Could not remove the pw.x scratch folder ({{_rm_err}})")
            if _n_reused:
                log(f"  ♻️ Resumed: {{_n_reused}} of {{len(supercells)}} displacements came "
                    f"from the cache, {{len(supercells) - _n_reused}} were computed now")
            log("  ✅ All force calculations completed")

            phonon.forces = all_forces
            log("  Calculating force constants...")
            phonon.produce_force_constants()

            log("  Calculating phonon band structure with enhanced k-point density...")
            cumul_dist = []

            if manual_kpath_data and not use_auto_kpath:
                log(f"  Using manual k-path ({{len(manual_kpath_data)}} segments)")
                all_kpts          = []
                dist              = 0.0
                unique_labels     = []
                unique_pos        = []
                # Chunk index of each label, used to open a visible gap on the
                # x-axis at every discontinuity (see KPATH_BREAK_GAP_FRAC).
                unique_chunks     = []
                # Each contiguous sub-path is (start_idx, end_idx) in all_kpts.
                # A new chunk starts wherever a segment's start_coords differ from
                # the previous segment's end_coords (i.e., the user inserted a `|`).
                contiguous_chunks = []
                chunk_start_idx   = 0

                cell_obj = np.array(pmg_structure.lattice.matrix)
                rec_mat  = np.linalg.inv(cell_obj).T

                for seg_i, seg in enumerate(manual_kpath_data):
                    start = np.array(seg["start_coords"], dtype=float)
                    end   = np.array(seg["end_coords"],   dtype=float)
                    s_lbl = seg.get("start_label", f"P{{seg_i}}")
                    e_lbl = seg.get("end_label",   f"P{{seg_i+1}}")

                    is_discontinuity = False
                    if seg_i > 0:
                        prev_end = np.array(
                            manual_kpath_data[seg_i - 1]["end_coords"], dtype=float
                        )
                        if not np.allclose(start, prev_end, atol=1e-8):
                            is_discontinuity = True

                    if is_discontinuity:
                        contiguous_chunks.append((chunk_start_idx, len(all_kpts)))
                        chunk_start_idx = len(all_kpts)

                    cur_chunk = len(contiguous_chunks)

                    # Merge coincident labels ("X|Y") only within one chunk;
                    # across a discontinuity they stay separate so the gap
                    # inserted below can put empty space between them.
                    if (unique_pos and unique_chunks[-1] == cur_chunk
                            and abs(unique_pos[-1] - dist) < 1e-8):
                        if unique_labels[-1] != s_lbl:
                            unique_labels[-1] += "|" + s_lbl
                    else:
                        unique_labels.append(s_lbl)
                        unique_pos.append(dist)
                        unique_chunks.append(cur_chunk)

                    for j in range(npoints_per_segment):
                        t   = j / (npoints_per_segment - 1)
                        kpt = start + t * (end - start)
                        # Skip distance accumulation across a discontinuity (j=0
                        # of a new chunk): the jump in reciprocal space is not a
                        # path length. A fixed visual gap is added afterwards.
                        if all_kpts and not (is_discontinuity and j == 0):
                            dk    = (kpt - all_kpts[-1]) @ rec_mat
                            dist += float(np.linalg.norm(dk))
                        all_kpts.append(kpt)
                        cumul_dist.append(dist)

                    if (unique_pos and unique_chunks[-1] == cur_chunk
                            and abs(unique_pos[-1] - dist) < 1e-8):
                        if unique_labels[-1] != e_lbl:
                            unique_labels[-1] += "|" + e_lbl
                    else:
                        unique_labels.append(e_lbl)
                        unique_pos.append(dist)
                        unique_chunks.append(cur_chunk)

                contiguous_chunks.append((chunk_start_idx, len(all_kpts)))

                path_str = " → ".join(unique_labels)
                log(f"  Manual k-path: {{path_str}}  ({{len(all_kpts)}} k-points, "
                    f"{{len(contiguous_chunks)}} contiguous chunk(s))")
                # Pass each contiguous chunk as a separate band path so that
                # is_band_connection=True does not try to connect bands across `|`.
                bands = [all_kpts[s:e] for (s, e) in contiguous_chunks]

            else:
                try:
                    from pymatgen.symmetry.bandstructure import HighSymmKpath
                    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

                    prim = phonon.primitive
                    pmg_std = AseAtomsAdaptor().get_structure(
                        Atoms(
                            symbols=prim.symbols,
                            scaled_positions=prim.scaled_positions,
                            cell=prim.cell,
                            pbc=True,
                        )
                    )
                    sga = SpacegroupAnalyzer(pmg_std)
                    log(f"  Space group: {{sga.get_space_group_symbol()}} (#{{sga.get_space_group_number()}})")

                    _CONV = {{
                        "setyawan_curtarolo": "Setyawan-Curtarolo 2010",
                        "hinuma":             "SeeK-path / HPKOT (Hinuma 2017)",
                        "latimer_munro":      "Latimer-Munro 2020",
                    }}
                    log(f"  k-path convention: {{_CONV.get(kpath_convention, kpath_convention)}}")

                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=UserWarning,
                                                message=".*standard primitive.*")
                        try:
                            kpath_obj = HighSymmKpath(pmg_std, path_type=kpath_convention)
                        except TypeError:
                            kpath_obj = HighSymmKpath(pmg_std)

                    # pymatgen names points LaTeX-style ("\\Gamma", "\\Sigma_1",
                    # "Y_1"); render them as plain unicode for logs/ticks.
                    _GREEK = {{
                        "GAMMA": "Γ", "G": "Γ", "SIGMA": "Σ", "DELTA": "Δ",
                        "LAMBDA": "Λ", "PI": "Π", "PHI": "Φ", "OMEGA": "Ω",
                        "THETA": "Θ", "XI": "Ξ", "PSI": "Ψ", "ETA": "Η",
                        "MU": "Μ", "NU": "Ν",
                    }}

                    def _pretty_label(raw):
                        name = str(raw).strip()
                        base, _, sub = name.partition("_")
                        base = base.lstrip("\\\\")
                        base = _GREEK.get(base.upper(), base)
                        sub = sub.strip("{{}}")
                        if sub:
                            base += "".join(
                                "₀₁₂₃₄₅₆₇₈₉"[int(ch)] if ch.isdigit() else ch
                                for ch in sub
                            )
                        return base

                    path_segs    = kpath_obj.kpath["path"]
                    kpoints_dict = kpath_obj.kpath["kpoints"]
                    pmg_cell     = np.array(pmg_std.lattice.matrix)
                    rec_std      = np.linalg.inv(pmg_cell).T * 2 * np.pi

                    all_kpts        = []
                    dist            = 0.0
                    path_labels_raw = []
                    label_positions = []
                    # pymatgen returns the path as a list of *branches*; consecutive
                    # branches are not connected in reciprocal space (they are the
                    # `|` in e.g. Γ-X-M-Γ-Z-R-A-Z|X-R|M-A). Each branch is its own
                    # contiguous chunk: no distance accumulates across the jump,
                    # band connection breaks there and the plot gets a clean break.
                    contiguous_chunks = []
                    chunk_start_idx   = 0
                    label_chunks      = []

                    for br_idx, seg in enumerate(path_segs):
                        if br_idx > 0:
                            contiguous_chunks.append((chunk_start_idx, len(all_kpts)))
                            chunk_start_idx = len(all_kpts)
                        for i in range(len(seg) - 1):
                            start = np.array(kpoints_dict[seg[i]],     dtype=float)
                            end   = np.array(kpoints_dict[seg[i + 1]], dtype=float)
                            for j in range(npoints_per_segment):
                                t   = j / (npoints_per_segment - 1)
                                kpt = start + t * (end - start)
                                # First point of a new branch: freeze `dist` so the
                                # discontinuity has zero width on the x-axis.
                                is_chunk_head = (br_idx > 0 and i == 0 and j == 0)
                                if all_kpts and not is_chunk_head:
                                    dk    = (kpt - all_kpts[-1]) @ rec_std
                                    dist += float(np.linalg.norm(dk))
                                all_kpts.append(kpt)
                                cumul_dist.append(dist)
                                if j == 0:
                                    lbl = _pretty_label(seg[i])
                                    # Merge coincident labels only inside one
                                    # branch; across a discontinuity they stay
                                    # apart so the gap below separates them.
                                    if (label_positions and label_chunks[-1] == br_idx
                                            and abs(label_positions[-1] - dist) < 1e-8):
                                        if lbl not in path_labels_raw[-1].split("|"):
                                            path_labels_raw[-1] += "|" + lbl
                                    else:
                                        path_labels_raw.append(lbl)
                                        label_positions.append(dist)
                                        label_chunks.append(br_idx)
                            if i == len(seg) - 2:
                                lbl = _pretty_label(seg[-1])
                                path_labels_raw.append(lbl)
                                label_positions.append(dist)
                                label_chunks.append(br_idx)

                    contiguous_chunks.append((chunk_start_idx, len(all_kpts)))

                    seen_pos      = set()
                    unique_labels = []
                    unique_pos    = []
                    unique_chunks = []
                    for lbl, pos, ch in zip(path_labels_raw, label_positions, label_chunks):
                        key = (ch, round(pos, 8))
                        if key not in seen_pos:
                            seen_pos.add(key)
                            unique_labels.append(lbl)
                            unique_pos.append(pos)
                            unique_chunks.append(ch)

                    log(f"  High-symmetry path: {{' → '.join(unique_labels)}}  "
                        f"({{len(all_kpts)}} k-points, "
                        f"{{len(contiguous_chunks)}} contiguous branch(es))")
                    # One band path per branch so is_band_connection=True does not
                    # connect bands across a `|`.
                    bands = [all_kpts[s:e] for (s, e) in contiguous_chunks if e - s >= 2]
                    if not bands:
                        bands = [all_kpts]

                except Exception as kpath_err:
                    log(f"  ⚠️ k-path detection failed: {{kpath_err}} – using Γ–X–M–Γ fallback")
                    npts     = npoints_per_segment
                    all_kpts = []
                    dist     = 0.0
                    for seg_s, seg_e in [
                        ([0,0,0],[0.5,0,0]),
                        ([0.5,0,0],[0.5,0.5,0]),
                        ([0.5,0.5,0],[0,0,0])
                    ]:
                        for j in range(npts):
                            t   = j / (npts - 1)
                            kpt = [seg_s[k] + t*(seg_e[k]-seg_s[k]) for k in range(3)]
                            if all_kpts:
                                dist += float(np.linalg.norm(np.array(kpt) - np.array(all_kpts[-1])))
                            all_kpts.append(kpt)
                            cumul_dist.append(dist)
                    unique_labels = ["Γ", "X", "M", "Γ"]
                    unique_pos    = [0.0,
                                     cumul_dist[npts - 1],
                                     cumul_dist[2 * npts - 2],
                                     cumul_dist[-1]]
                    unique_chunks     = [0, 0, 0, 0]
                    contiguous_chunks = [(0, len(all_kpts))]
                    bands = [all_kpts]

            # ── Visible gap at every discontinuity ────────────────────────
            # Shift each branch after the first to the right by a fixed
            # fraction of the total path length, so the plot shows blank
            # space between e.g. …-Z and X-… instead of gluing both branches
            # onto one tick. Only the plotting x-axis is affected — the
            # q-points and the band connection are untouched.
            if len(contiguous_chunks) > 1 and cumul_dist:
                _total_len = float(cumul_dist[-1])
                _gap = KPATH_BREAK_GAP_FRAC * _total_len if _total_len > 0 else 0.0
                if _gap > 0:
                    for _ci, (_s, _e) in enumerate(contiguous_chunks):
                        if _ci == 0:
                            continue
                        for _i in range(_s, min(_e, len(cumul_dist))):
                            cumul_dist[_i] += _ci * _gap
                    if len(unique_chunks) == len(unique_pos):
                        unique_pos = [p + unique_chunks[_i] * _gap
                                      for _i, p in enumerate(unique_pos)]
                    log(f"  Inserted {{len(contiguous_chunks) - 1}} discontinuity "
                        f"gap(s) of {{_gap:.4f}} on the band-plot x-axis")

            phonon.run_band_structure(bands,
                                      is_band_connection=True,
                                      with_eigenvectors=True)

            band_yaml_content = None
            try:
                _buf = io.StringIO()
                phonon.write_yaml_band_structure(filename=_buf)
                band_yaml_content = _buf.getvalue()
                log("  ✅ band.yaml with eigenvectors captured")
            except TypeError:
                import tempfile as _tempfile
                with _tempfile.NamedTemporaryFile(mode="r", suffix=".yaml",
                                                  delete=False) as _tf:
                    _tmp_path = _tf.name
                phonon.write_yaml_band_structure(filename=_tmp_path)
                with open(_tmp_path) as _tf:
                    band_yaml_content = _tf.read()
                os.unlink(_tmp_path)
                log("  ✅ band.yaml captured (via temp file)")

            log("  Processing band structure data...")
            band_dict      = phonon.get_band_structure_dict()
            freq_array_raw = band_dict["frequencies"]

            # phonopy may return a list of per-path arrays (when `bands` has
            # several sub-paths from a discontinuous manual k-path) or a single
            # 3-D ndarray when there is one path. Normalize to a list of parts.
            if isinstance(freq_array_raw, np.ndarray) and freq_array_raw.ndim == 3:
                _freq_parts = [freq_array_raw[i] for i in range(freq_array_raw.shape[0])]
            elif isinstance(freq_array_raw, (list, tuple)):
                _freq_parts = [np.asarray(p) for p in freq_array_raw]
            else:
                _freq_parts = [np.asarray(freq_array_raw)]

            # Flat (no-NaN) view for data exports / Γ-point lookup.
            freq_thz   = np.concatenate(_freq_parts, axis=0)
            flat_kpts  = np.concatenate([np.asarray(b) for b in bands], axis=0)
            min_len    = min(len(cumul_dist), freq_thz.shape[0])
            dist_array = np.array(cumul_dist[:min_len])
            freq_thz   = freq_thz[:min_len]
            flat_kpts  = flat_kpts[:min_len]

            # Plot view: insert a NaN row between contiguous chunks so the band
            # plot draws clean breaks at every `|` discontinuity.
            if len(_freq_parts) > 1:
                _n_bands_plot = _freq_parts[0].shape[1]
                _nan_row      = np.full((1, _n_bands_plot), np.nan)
                _pieces_freq  = []
                _pieces_dist  = []
                _cursor       = 0
                for _idx, _part in enumerate(_freq_parts):
                    _seg_len = _part.shape[0]
                    _seg_end = min(_cursor + _seg_len, min_len)
                    if _seg_end <= _cursor:
                        break
                    if _idx > 0:
                        _pieces_freq.append(_nan_row)
                        _pieces_dist.append(np.array([dist_array[_cursor]]))
                    _pieces_freq.append(_part[: _seg_end - _cursor])
                    _pieces_dist.append(dist_array[_cursor:_seg_end])
                    _cursor = _seg_end
                freq_thz_plot   = np.concatenate(_pieces_freq, axis=0)
                dist_array_plot = np.concatenate(_pieces_dist)
            else:
                freq_thz_plot   = freq_thz
                dist_array_plot = dist_array

            log(f"  Calculating phonon DOS (mesh {{dos_mesh}})...")
            # Eigenvectors are what the species-projected DOS of the combined
            # figure is built from. They cost memory, so ask for them only when
            # the mesh is small enough; run_total_dos() is unaffected either way.
            _ev_bytes        = int(np.prod(dos_mesh)) * (3 * len(phonon.primitive)) ** 2 * 16
            _mesh_eigvecs_ok = _ev_bytes < 2_000_000_000
            if not _mesh_eigvecs_ok:
                log(f"  Mesh eigenvectors skipped (~{{_ev_bytes / 1e9:.1f}} GB) - the "
                    f"combined figure will show the total DOS only")
            phonon.run_mesh(dos_mesh, with_eigenvectors=_mesh_eigvecs_ok)
            phonon.run_total_dos()
            dos_dict     = phonon.get_total_dos_dict()
            dos_freq_thz = np.array(dos_dict["frequency_points"])
            dos_values   = np.array(dos_dict["total_dos"])

            log("  Calculating thermal properties...")
            phonon.run_thermal_properties(t_step=10, t_max=1000, t_min=0)
            thermal_dict = phonon.get_thermal_properties_dict()
            temps_K      = np.array(thermal_dict["temperatures"])

            try:
                _zpe_raw = float(thermal_dict["zero_point_energy"])
            except KeyError:
                try:
                    _zpe_raw = float(phonon.get_zero_point_energy())
                except Exception:
                    _zpe_raw = float(thermal_dict["free_energy"][0])
            _zpe_eV = _zpe_raw * EV_PER_KJMOL

            def _thermo_at(T):
                idx = int(np.argmin(np.abs(temps_K - T)))
                return {{
                    "temperature_K":          float(temps_K[idx]),
                    "free_energy_eV":         float(thermal_dict["free_energy"][idx])      * EV_PER_KJMOL,
                    "entropy_eV_per_K":       float(thermal_dict["entropy"][idx])           * EV_PER_JKMOL,
                    "heat_capacity_eV_per_K": float(thermal_dict["heat_capacity"][idx])     * EV_PER_JKMOL,
                    "zero_point_energy_eV":   _zpe_eV,
                }}

            thermo_display = _thermo_at(temperature_display)

            base_name  = filename.rsplit(".", 1)[0] if "." in filename else filename
            out_folder = Path("results") / f"phonon_{{base_name}}"
            out_folder.mkdir(parents=True, exist_ok=True)
            log(f"  Saving structure results to {{out_folder}}/")

            if band_yaml_content:
                yaml_path = out_folder / "band.yaml"
                with open(yaml_path, "w") as _f:
                    _f.write(band_yaml_content)
                log(f"  💾 band.yaml → {{yaml_path}}")

            # Save all phonon frequencies at the first Γ (zone-center) k-point.
            # Locates the first k-point whose fractional coords are (0, 0, 0) along
            # the user/auto k-path and dumps every band's frequency at that point.
            try:
                _kpts_arr = np.asarray(flat_kpts)
                _gamma_hits = np.where(np.linalg.norm(_kpts_arr, axis=1) < 1e-8)[0]
                if len(_gamma_hits) > 0:
                    _gamma_idx = int(_gamma_hits[0])
                    _gamma_freqs_thz = np.asarray(freq_thz[_gamma_idx], dtype=float)
                    _gamma_df = pd.DataFrame({{
                        "mode_index":     np.arange(1, len(_gamma_freqs_thz) + 1),
                        "frequency_THz":  _gamma_freqs_thz,
                        "frequency_meV":  _gamma_freqs_thz * 4.136,
                        "frequency_cm-1": _gamma_freqs_thz * 33.35641,
                    }})
                    _gamma_csv = out_folder / "gamma_point_frequencies.csv"
                    _gamma_df.to_csv(_gamma_csv, index=False)
                    log(f"  💾 gamma_point_frequencies.csv "
                        f"({{len(_gamma_freqs_thz)}} modes at k-point #{{_gamma_idx}}) "
                        f"→ {{_gamma_csv}}")
                else:
                    log("  ⚠️  No Γ (k = 0) point found along the k-path — "
                        "gamma_point_frequencies.csv not written")
            except Exception as _gamma_err:
                log(f"  ⚠️  Could not save Γ-point frequencies: {{_gamma_err}}")

            # Optional: assign irreducible representations to phonon modes at Γ.
            #
            # We instantiate phonopy.phonon.irreps.IrReps DIRECTLY (rather than
            # going through phonon.set_irreps) so we can pass a custom, looser
            # `symprec` only for the point-group recognition step. The phonopy
            # object itself was built with the default tight symprec, so the
            # structure / displacements / force constants are untouched —
            # the looser tolerance affects ONLY which irrep labels are assigned.
            #
            # The YAML writer hard-codes the filename `irreps.yaml` in cwd, so
            # we chdir into out_folder before calling it, then rename to
            # `gamma_irreps.yaml`.
            if calc_gamma_irreps:
                try:
                    import contextlib as _ctxlib
                    from phonopy.phonon.irreps import IrReps as _IrReps
                    log(f"  Assigning Γ-point irreps "
                        f"(irreps symprec {{irreps_symprec:g}} Å, "
                        f"degeneracy tol {{irreps_tol_thz:g}} THz, "
                        f"output unit {{plot_freq_label_log}})...")

                    # phonon.run_band_structure(...) earlier already built the
                    # dynamical matrix, so it's available here.
                    _dm = phonon.dynamical_matrix
                    if _dm is None:
                        phonon.run_qpoints([[0.0, 0.0, 0.0]])
                        _dm = phonon.dynamical_matrix

                    # IrReps' `factor` is multiplied with sqrt(eigenvalue) to
                    # produce the printed frequency. Phonopy's default factor
                    # gives THz; multiplying by `plot_freq_factor` (THz → chosen
                    # unit) yields meV or cm⁻¹ when the user picked them in
                    # "Frequency units for saved plots". The degeneracy
                    # tolerance is compared against those same frequencies, so
                    # convert it from THz to the chosen unit as well.
                    _ir_factor  = phonon.unit_conversion_factor * plot_freq_factor
                    _ir_deg_tol = irreps_tol_thz * plot_freq_factor

                    _ir = _IrReps(
                        _dm,
                        [0.0, 0.0, 0.0],
                        factor=_ir_factor,
                        symprec=irreps_symprec,
                        degeneracy_tolerance=_ir_deg_tol,
                    )
                    _ir.run()

                    # --- readable Γ-point mode table -------------------------
                    # phonopy's own output is the full character table, which is
                    # not what you want when the question is just "which
                    # frequency is which mode". Write a plain table (one row per
                    # irrep) plus a CSV, in all three units so neither file
                    # depends on the chosen plot unit.
                    #
                    # _ir_labels / _freqs / _pointgroup_symbol are phonopy
                    # internals with no public accessor, so every read is
                    # guarded: a phonopy that renames them costs the table, not
                    # the run (gamma_irreps.txt/.yaml are written regardless).
                    _deg_sets  = [list(_d) for _d in (getattr(_ir, "band_indices", None) or [])]
                    _ir_labels = getattr(_ir, "_ir_labels", None)
                    _ir_freqs  = getattr(_ir, "_freqs", None)
                    _ptg       = getattr(_ir, "_pointgroup_symbol", None) or "?"
                    if _deg_sets and _ir_freqs is not None:
                        # Back to THz first: _freqs carries the plot-unit factor.
                        _f_thz = np.asarray(_ir_freqs, dtype=float) / plot_freq_factor
                        # At Γ the three modes closest to zero are the acoustic
                        # ones. They transform as a vector, so they always fill
                        # whole irreps and a degenerate set never straddles the
                        # acoustic/optic split.
                        _ac_idx = set(int(_i) for _i in np.argsort(np.abs(_f_thz))[:3])
                        _rows = []
                        for _si, _ds in enumerate(_deg_sets):
                            _lab = None
                            if _ir_labels is not None and _si < len(_ir_labels):
                                _lab = _ir_labels[_si]
                            _i0 = int(_ds[0])
                            _rows.append({{
                                "modes": (str(_ds[0] + 1) if len(_ds) == 1
                                          else f"{{_ds[0] + 1}}-{{_ds[-1] + 1}}"),
                                "irrep": _lab if _lab else "?",
                                "degeneracy": len(_ds),
                                "frequency_THz":  float(_f_thz[_i0]),
                                "frequency_meV":  float(_f_thz[_i0]) * 4.136,
                                "frequency_cm-1": float(_f_thz[_i0]) * 33.35641,
                                "branch": ("acoustic"
                                           if all(int(_m) in _ac_idx for _m in _ds)
                                           else "optic"),
                            }})

                        def _mode_formula(_sel):
                            """'A1g + A2g + 2A2u + ...' over the chosen rows.

                            The multiplicity counts irreps, not modes, which is
                            the convention used in the spectroscopy literature
                            (3Eu means three doubly-degenerate Eu modes)."""
                            _cnt = {{}}
                            for _r in _sel:
                                _cnt[_r["irrep"]] = _cnt.get(_r["irrep"], 0) + 1
                            return " + ".join(
                                (f"{{_n}}{{_l}}" if _n > 1 else _l)
                                for _l, _n in sorted(_cnt.items())
                            ) or "(none)"

                        _tbl = [
                            "Gamma-point phonon modes and their symmetry",
                            "",
                            f"Structure:      {{base_name}}",
                            f"Point group:    {{_ptg}}",
                            f"IrReps symprec: {{irreps_symprec:g}} A",
                            f"Degeneracy tol: {{irreps_tol_thz:g}} THz",
                            "",
                            "  Mode(s)  Irrep   Deg        THz         meV       cm^-1   Branch",
                            "  -------  ------  ---  ----------  ----------  ----------  --------",
                        ]
                        for _r in _rows:
                            _tbl.append(
                                f"  {{_r['modes']:>7}}  {{_r['irrep']:<6}}  {{_r['degeneracy']:>3}}"
                                f"  {{_r['frequency_THz']:>10.4f}}  {{_r['frequency_meV']:>10.4f}}"
                                f"  {{_r['frequency_cm-1']:>10.3f}}  {{_r['branch']}}"
                            )
                        _tbl += [
                            "",
                            f"Gamma = {{_mode_formula(_rows)}}",
                            f"  acoustic: {{_mode_formula([_r for _r in _rows if _r['branch'] == 'acoustic'])}}",
                            f"  optic:    {{_mode_formula([_r for _r in _rows if _r['branch'] == 'optic'])}}",
                            "",
                            "Multiplicities count irreps, not modes: 3Eu means three",
                            "doubly-degenerate Eu modes (6 modes in total).",
                            "Negative frequencies are imaginary modes. The acoustic rows",
                            "are the three modes closest to zero and should sit at ~0.",
                            "'?' in the Irrep column means phonopy could not match a label",
                            "(point group missing from its character table, or the",
                            "tolerance is off) - try a different irreps_symprec.",
                            "",
                            "Full character tables: gamma_irreps.txt / gamma_irreps.yaml",
                            "",
                        ]
                        _tbl_path = out_folder / "gamma_irreps_table.txt"
                        _tbl_path.write_text("\\n".join(_tbl))
                        log(f"  💾 gamma_irreps_table.txt (readable) → {{_tbl_path}}")

                        _ircsv_path = out_folder / "gamma_irreps.csv"
                        pd.DataFrame(_rows).to_csv(_ircsv_path, index=False)
                        log(f"  💾 gamma_irreps.csv → {{_ircsv_path}}")

                        for _line in _tbl[7:9 + len(_rows)]:
                            log(f"    {{_line}}")
                        log(f"    Gamma = {{_mode_formula(_rows)}}")
                    else:
                        log("  ⚠️  Could not build the readable irrep table "
                            "(phonopy internals changed?) — "
                            "gamma_irreps.txt/.yaml are still written")

                    _irreps_buf = io.StringIO()
                    with _ctxlib.redirect_stdout(_irreps_buf):
                        _ir.show(show_irreps=True)
                    _irreps_header = (
                        f"# Γ-point irreducible representations\\n"
                        f"# Frequencies are reported in: {{plot_freq_label_log}}\\n"
                        f"# IrReps symprec:         {{irreps_symprec:g}} Å\\n"
                        f"# Degeneracy tolerance:   {{_ir_deg_tol:g}} {{plot_freq_label_log}} "
                        f"({{irreps_tol_thz:g}} THz)\\n"
                        f"#\\n"
                    )
                    _irreps_text = _irreps_header + _irreps_buf.getvalue()
                    _irreps_txt_path = out_folder / "gamma_irreps.txt"
                    _irreps_txt_path.write_text(_irreps_text)
                    log(f"  💾 gamma_irreps.txt ({{plot_freq_label_log}}) "
                        f"→ {{_irreps_txt_path}}")

                    _orig_cwd = os.getcwd()
                    try:
                        os.chdir(out_folder)
                        _ir.write_yaml(show_irreps=True)
                    finally:
                        os.chdir(_orig_cwd)

                    _yaml_src = out_folder / "irreps.yaml"
                    _yaml_dst = out_folder / "gamma_irreps.yaml"
                    if _yaml_src.exists():
                        if _yaml_dst.exists():
                            _yaml_dst.unlink()
                        _yaml_src.rename(_yaml_dst)
                        # Prepend a YAML comment so the unit is discoverable
                        # without consulting the txt / log.
                        _yaml_body = _yaml_dst.read_text()
                        _yaml_dst.write_text(
                            f"# Frequencies in this file are reported in: "
                            f"{{plot_freq_label_log}}\\n"
                            f"# IrReps symprec={{irreps_symprec:g}} Å, "
                            f"degeneracy tol={{_ir_deg_tol:g}} {{plot_freq_label_log}}\\n"
                            + _yaml_body
                        )
                        log(f"  💾 gamma_irreps.yaml ({{plot_freq_label_log}}) "
                            f"→ {{_yaml_dst}}")
                    else:
                        log("  ⚠️  IrReps did not produce irreps.yaml — "
                            "the point group may not be supported "
                            "(try a looser irreps_symprec)")
                except Exception as _irreps_err:
                    log(f"  ⚠️  Γ-point irreps assignment failed: {{_irreps_err}}")
                    # Two different causes, two different fixes. Phonopy raises
                    # "Non-primitve cell is used" when phonon.primitive is not
                    # actually primitive, which happens here only on the manual
                    # k-path branch: that pins primitive_matrix=None to keep the
                    # q-points in the supplied cell's basis, so a conventional
                    # (or super-) cell is never reduced. A looser symprec cannot
                    # fix that, so do not suggest it.
                    if "primitve" in str(_irreps_err) or "primitive" in str(_irreps_err):
                        log("  Cause: irreps need a primitive cell, but phonopy is "
                            "using a non-primitive one.")
                        if _manual_kpath_selected:
                            log("  A manual k-path pins primitive_matrix=None, so the "
                                "supplied cell is")
                            log("  used as-is. Switch to the automatic k-path, or "
                                "supply the primitive cell.")
                        else:
                            # The automatic path does pass primitive_matrix="auto",
                            # so reaching here means spglib could not see the
                            # centring at phonopy's 1e-5 Å tolerance -- see the
                            # "Cell is not primitive" warning emitted earlier.
                            log("  primitive_matrix='auto' could not reduce the cell "
                                "-- see the 'Cell is not")
                            log("  primitive' warning above for the cause and the fix.")
                    else:
                        log("  (Try increasing irreps_symprec — band/DOS data is unaffected.)")

            dos_csv_path = out_folder / "phonon_dos.csv"
            pd.DataFrame({{
                "frequency_THz":      dos_freq_thz,
                "frequency_meV":      dos_freq_thz * 4.136,
                "dos_states_per_THz": dos_values,
                "dos_states_per_meV": dos_values / 4.136,
            }}).to_csv(dos_csv_path, index=False)
            log(f"  💾 phonon_dos.csv → {{dos_csv_path}}")

            thermo_rows = []
            for T in [100, 300, 500, 700, 900]:
                row = _thermo_at(T)
                thermo_rows.append(row)
                log(f"    S({{T:4d}} K) = {{row['entropy_eV_per_K']:.6e}} eV/K/unit-cell")
            thermo_csv_path = out_folder / "thermodynamics.csv"
            pd.DataFrame(thermo_rows).to_csv(thermo_csv_path, index=False)
            log(f"  💾 thermodynamics.csv (eV, eV/K per unit cell) → {{thermo_csv_path}}")

            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                import matplotlib.ticker as ticker

                # Apply the user-selected plot frequency unit (THz / meV / cm-1)
                # freq_thz_plot / dist_array_plot include NaN row separators at
                # `|` discontinuities so matplotlib draws clean breaks there.
                freq_plot     = freq_thz_plot * plot_freq_factor
                dos_freq_plot = dos_freq_thz  * plot_freq_factor
                dos_per_unit  = dos_values    / plot_freq_factor

                fig, ax = plt.subplots(figsize=(8, 6))
                n_bands = freq_plot.shape[1]
                _cmap = matplotlib.colormaps["rainbow"].resampled(n_bands)
                for b in range(n_bands):
                    ax.plot(dist_array_plot, freq_plot[:, b],
                            color=_cmap(b), linewidth=0.9, alpha=0.85)
                ax.axhline(0, color="red", linewidth=0.8, linestyle="--", alpha=0.6)
                ax.set_xticks(unique_pos)
                ax.set_xticklabels(
                    [lbl.replace("Γ", r"$\\Gamma$").replace("|", "/") for lbl in unique_labels],
                    fontsize=12
                )
                for xv in unique_pos:
                    ax.axvline(xv, color="gray", linewidth=0.6, linestyle="--", alpha=0.5)
                ax.set_xlim(dist_array_plot[0], dist_array_plot[-1])
                ax.set_xlabel("Wave vector", fontsize=13)
                ax.set_ylabel(f"Frequency ({{plot_freq_label_mpl}})", fontsize=13)
                ax.tick_params(axis='both', labelsize=12)
                path_label = " → ".join(unique_labels) if unique_labels else "k-path"
                ax.set_title(f"Phonon bands – {{base_name}}\\n{{path_label}}", fontsize=11)
                ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
                plt.tight_layout()
                band_png = out_folder / "phonon_bands.png"
                fig.savefig(band_png, dpi=200, bbox_inches="tight")
                plt.close(fig)
                log(f"  💾 phonon_bands.png ({{plot_freq_label_log}}) → {{band_png}}")

                fig2, ax2 = plt.subplots(figsize=(5, 6))
                ax2.plot(dos_per_unit, dos_freq_plot, color="steelblue", linewidth=1.2)
                ax2.fill_betweenx(dos_freq_plot, 0, dos_per_unit, alpha=0.3, color="steelblue")
                ax2.axhline(0, color="red", linewidth=0.8, linestyle="--", alpha=0.6)
                ax2.set_xlabel(f"DOS (states / {{plot_freq_label_mpl}})", fontsize=13)
                ax2.set_ylabel(f"Frequency ({{plot_freq_label_mpl}})", fontsize=13)
                ax2.set_title(f"Phonon DOS – {{base_name}}", fontsize=11)
                ax2.set_xlim(left=0)
                plt.tight_layout()
                dos_png = out_folder / "phonon_dos.png"
                fig2.savefig(dos_png, dpi=200, bbox_inches="tight")
                plt.close(fig2)
                log(f"  💾 phonon_dos.png ({{plot_freq_label_log}}) → {{dos_png}}")

            except Exception as plot_err:
                log(f"  ⚠️ Plot generation failed: {{plot_err}}")

            # ------------------------------------------------------------------
            # Combined dispersion + DOS figure, presentation style.
            # Written IN ADDITION to phonon_bands.png / phonon_dos.png above -
            # neither of those is changed. Branches are coloured by index along
            # a perceptual ramp (the band structure is already computed with
            # is_band_connection=True, so a colour follows one branch through
            # crossings); the k-path discontinuities become real breaks in the
            # x-axis, marked with the conventional slashes.
            # ------------------------------------------------------------------
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                from matplotlib import colormaps as _colormaps
                from matplotlib.colors import to_hex as _to_hex
                from matplotlib.gridspec import GridSpec as _GridSpec
                from matplotlib.lines import Line2D as _Line2D
                from matplotlib.ticker import MaxNLocator as _MaxNLocator

                _SURF, _INK, _INK2, _GRID = "#ffffff", "#0b0b0b", "#52514e", "#dcdcd8"

                _d  = np.asarray(dist_array_plot, dtype=float)
                _fr = np.asarray(freq_thz_plot, dtype=float) * plot_freq_factor
                _nb = _fr.shape[1]

                # The script has already opened a blank gap at every k-path
                # discontinuity, so a jump in the distance array is exactly where
                # the axis must be broken.
                _dd   = np.diff(_d)
                _pdd  = _dd[_dd > 0]
                _med  = float(np.median(_pdd)) if _pdd.size else 0.0
                _brk  = np.where(_dd > 3.0 * _med)[0].tolist() if _med > 0 else []
                _gaps = [(float(_d[i]), float(_d[i + 1])) for i in _brk]
                _pieces, _pstart = [], float(_d[0])
                for _gl, _gr in _gaps:
                    _pieces.append((_pstart, _gl))
                    _pstart = _gr
                _pieces.append((_pstart, float(_d[-1])))

                # phonopy restarts its band ordering at each segment, and
                # consecutive segments share an x value, so a plain concatenation
                # would draw a vertical connector at every junction. Break the
                # polyline wherever x does not advance.
                _stall = np.where(np.diff(_d) <= 0.0)[0]
                if _stall.size:
                    _dl  = np.insert(_d, _stall + 1, _d[_stall])
                    _frl = np.insert(_fr, _stall + 1, np.nan, axis=0)
                else:
                    _dl, _frl = _d, _fr

                # Tick labels: keep the positions the script computed, but centre
                # a merged "A|B" label inside its gap and drop its tick mark.
                _tpos = [float(p) for p in unique_pos]
                _tlab = [str(l).replace("Γ", r"$\\Gamma$") for l in unique_labels]
                _tgap = set()
                for _k, _lab in enumerate(unique_labels):
                    if "|" in str(_lab) and _gaps and _k < len(_tpos):
                        _near = min(_gaps, key=lambda e: abs(0.5 * (e[0] + e[1]) - _tpos[_k]))
                        _tpos[_k] = 0.5 * (_near[0] + _near[1])
                        _tgap.add(_k)

                # Species-projected DOS from the mesh eigenvectors. |e_k|^2 is an
                # exact, complete partition (it sums to 1 per mode), so the
                # partials add up to the total drawn here.
                _sdos, _dos_tot = {{}}, None
                if _mesh_eigvecs_ok:
                    try:
                        _md   = phonon.get_mesh_dict()
                        _mf   = np.asarray(_md["frequencies"])
                        _mev  = np.asarray(_md["eigenvectors"])
                        _w    = np.asarray(_md["weights"], dtype=float)
                        _w    = _w / _w.sum()
                        _sym  = [str(x) for x in phonon.primitive.symbols]
                        _na   = len(_sym)
                        _sig  = max(1.5 * float(dos_freq_thz[1] - dos_freq_thz[0]),
                                    0.002 * float(dos_freq_thz[-1] - dos_freq_thz[0]))
                        _prj  = (np.abs(_mev) ** 2).reshape(
                            len(_mf), _na, 3, 3 * _na).sum(axis=2).transpose(0, 2, 1)
                        _acc  = np.zeros((len(dos_freq_thz), _na))
                        _nrm  = 1.0 / (_sig * np.sqrt(2.0 * np.pi))
                        for _iq in range(len(_mf)):
                            _g = _nrm * np.exp(-0.5 * (
                                (dos_freq_thz[:, None] - _mf[_iq][None, :]) / _sig) ** 2)
                            _acc += _w[_iq] * (_g @ _prj[_iq])
                        for _sp in sorted(set(_sym)):
                            _sdos[_sp] = _acc[:, [i for i, x in enumerate(_sym)
                                                  if x == _sp]].sum(axis=1)
                        _dos_tot = _acc.sum(axis=1)
                        log(f"  Combined figure: species-projected DOS "
                            f"(Gaussian sigma = {{_sig:.4f}} THz, partials sum to the total)")
                    except Exception as _pdos_err:
                        log(f"  ⚠️ Species-projected DOS unavailable ({{_pdos_err}}) - "
                            f"drawing the total DOS only")
                        _sdos, _dos_tot = {{}}, None
                if _dos_tot is None:
                    _dos_tot = np.asarray(dos_values, dtype=float)

                _bcol = [_to_hex(_colormaps["viridis"](x))
                         for x in np.linspace(0.0, 0.78, max(_nb, 2))][:_nb]
                _pal  = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                         "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
                _scol = {{sp: _pal[i % len(_pal)] for i, sp in enumerate(sorted(_sdos))}}

                _lw_band = float(STYLED_LINE_WIDTH)
                _lw_tot   = _lw_band * (1.6 / 1.7)   # keeps the default look at 1.7
                _lw_part  = _lw_band * (1.5 / 1.7)

                _rc = {{"font.family": "DejaVu Sans", "font.size": 14,
                       "axes.edgecolor": _INK2, "axes.linewidth": 0.8,
                       "xtick.color": _INK2, "ytick.color": _INK2,
                       "xtick.direction": "in", "ytick.direction": "in",
                       "mathtext.default": "regular"}}
                with plt.rc_context(_rc):
                    _fig = plt.figure(figsize=(9.6, 5.2), facecolor=_SURF)
                    _gs  = _GridSpec(1, 2, width_ratios=[3.1, 1.0], wspace=0.04,
                                     left=0.105, right=0.975, bottom=0.145, top=0.965)
                    _axb = _fig.add_subplot(_gs[0], facecolor=_SURF)
                    _axd = _fig.add_subplot(_gs[1], facecolor=_SURF, sharey=_axb)

                    for _b in range(_nb):
                        _axb.plot(_dl, _frl[:, _b], color=_bcol[_b], lw=_lw_band,
                                  solid_capstyle="round", zorder=3 + _b * 0.01)
                    _fmin = float(np.nanmin(_fr))
                    _fmax = float(np.nanmax(_fr))
                    if _fmin < -1e-6:
                        _axb.axhline(0.0, color=_INK2, lw=0.7, ls=(0, (4, 3)), zorder=2)
                    for _k, _x in enumerate(_tpos):
                        if _k not in _tgap and _k not in (0, len(_tpos) - 1):
                            _axb.axvline(_x, color=_GRID, lw=0.7, zorder=1)

                    # frame drawn piecewise so the axis is genuinely broken
                    _axb.spines["top"].set_visible(False)
                    _axb.spines["bottom"].set_visible(False)
                    _xtr = _axb.get_xaxis_transform()
                    for _x0, _x1 in _pieces:
                        for _y in (0.0, 1.0):
                            _axb.plot([_x0, _x1], [_y, _y], transform=_xtr, color=_INK2,
                                      lw=0.8, clip_on=False, solid_capstyle="butt", zorder=6)
                    for _gl, _gr in _gaps:
                        for _x in (_gl, _gr):
                            _axb.plot([_x, _x], [0.0, 1.0], transform=_xtr, color=_INK2,
                                      lw=0.8, clip_on=False, solid_capstyle="butt", zorder=6)
                        for _y in (0.0, 1.0):
                            _axb.plot([_gl, _gr], [_y, _y], transform=_xtr,
                                      marker=[(-1, -2.6), (1, 2.6)], markersize=7,
                                      linestyle="none", color=_INK2, mec=_INK2, mew=0.9,
                                      clip_on=False, zorder=7)

                    if _tpos:
                        _axb.set_xticks(_tpos)
                        _axb.set_xticklabels(_tlab, color=_INK, fontsize=16)
                        for _k, _t in enumerate(_axb.xaxis.get_major_ticks()):
                            if _k in _tgap:
                                _t.tick1line.set_visible(False)
                                _t.tick2line.set_visible(False)
                    _axb.set_xlim(float(_d[0]), float(_d[-1]))
                    _pad = 0.05 * (_fmax - _fmin if _fmax > _fmin else 1.0)
                    _axb.set_ylim(min(_fmin, 0.0) - _pad, _fmax + _pad)
                    _axb.set_ylabel(f"Frequency ({{plot_freq_label_mpl}})",
                                    color=_INK, fontsize=16)
                    _axb.tick_params(axis="y", labelcolor=_INK)

                    _dfreq = np.asarray(dos_freq_thz, dtype=float) * plot_freq_factor
                    _dtot  = _dos_tot / plot_freq_factor
                    _axd.plot(_dtot, _dfreq, color=_INK, lw=_lw_tot, zorder=5)
                    for _sp in sorted(_sdos):
                        _c = _scol[_sp]
                        _axd.fill_betweenx(_dfreq, 0, _sdos[_sp] / plot_freq_factor,
                                           color=_c, alpha=0.22, lw=0, zorder=3)
                        _axd.plot(_sdos[_sp] / plot_freq_factor, _dfreq, color=_c,
                                  lw=_lw_part, zorder=4)
                    if _fmin < -1e-6:
                        _axd.axhline(0.0, color=_INK2, lw=0.7, ls=(0, (4, 3)), zorder=2)
                    _axd.set_xlim(0, float(np.max(_dtot)) * 1.20 if np.max(_dtot) > 0 else 1.0)
                    _axd.set_xlabel(f"DOS (states/{{plot_freq_label_mpl}})",
                                    color=_INK, fontsize=14)
                    _axd.xaxis.set_major_locator(_MaxNLocator(nbins=3, prune="lower"))
                    _axd.tick_params(axis="x", labelcolor=_INK, labelsize=12)
                    _axd.tick_params(axis="y", labelleft=False, labelright=False)

                    if _sdos:
                        _hd = [_Line2D([], [], color=_INK, lw=2.0)] + \
                              [_Line2D([], [], color=_scol[s], lw=2.0) for s in sorted(_sdos)]
                        _lg = _axd.legend(_hd, ["total"] + sorted(_sdos), loc="upper right",
                                          frameon=True, framealpha=0.92, edgecolor=_GRID,
                                          facecolor=_SURF, handlelength=1.1,
                                          handletextpad=0.5, borderpad=0.45, fontsize=13)
                        for _t in _lg.get_texts():
                            _t.set_color(_INK)

                    _comb_png = out_folder / "phonon_bands_dos.png"
                    _comb_pdf = out_folder / "phonon_bands_dos.pdf"
                    _fig.savefig(_comb_png, dpi=300, facecolor=_SURF)
                    _fig.savefig(_comb_pdf, facecolor=_SURF)
                    plt.close(_fig)
                log(f"  💾 phonon_bands_dos.png ({{plot_freq_label_log}}) → {{_comb_png}}")
                log(f"  💾 phonon_bands_dos.pdf ({{plot_freq_label_log}}) → {{_comb_pdf}}")

            except Exception as _combined_err:
                log(f"  ⚠️ Combined band+DOS figure failed: {{_combined_err}}")

            final_energy    = atoms.get_potential_energy()
            freq_all        = freq_thz.flatten()
            valid_freq      = freq_all[~np.isnan(freq_all)]
            imaginary_modes = int(np.sum(valid_freq < imaginary_tol_thz))

            result = {{
                "structure":               filename,
                "calculation_type":        "phonon_calculation",
                "supercell_matrix":        str(supercell_matrix),
                "imaginary_modes":         imaginary_modes,
                "imaginary_tol_mev":       imaginary_tol_mev,
                "min_frequency_meV":       float(np.min(valid_freq) * 4.136) if len(valid_freq) else 0.0,
                "max_frequency_meV":       float(np.max(valid_freq) * 4.136) if len(valid_freq) else 0.0,
                "zero_point_energy_eV":    thermo_display["zero_point_energy_eV"],
                "free_energy_eV":          thermo_display["free_energy_eV"],
                "entropy_eV_per_K":        thermo_display["entropy_eV_per_K"],
                "heat_capacity_eV_per_K":  thermo_display["heat_capacity_eV_per_K"],
                "thermo_temperature_K":    thermo_display["temperature_K"],
                "energy_eV":               final_energy,
                "num_atoms":               len(atoms),
                "output_folder":           str(out_folder),
                "kpath_used":              "manual" if (manual_kpath_data and not use_auto_kpath) else "auto",
            }}
{formation_save_block}
            struct_time = time.time() - structure_start
            log(f"  ✅ Phonon calculation completed in {{struct_time:.1f}}s")
            log(f"  ✅ Energy: {{final_energy:.{{E_DEC}}f}} eV")
            log(f"  ✅ Imaginary modes: {{imaginary_modes}}")
            log(f"  ✅ Frequency range: {{result['min_frequency_meV']:.2f}}–{{result['max_frequency_meV']:.2f}} meV")
            if imaginary_modes > 0:
                log(f"  ⚠️  Structure may be dynamically unstable "
                    f"({{imaginary_modes}} modes below {{imaginary_tol_mev:.3f}} meV tolerance)")
            else:
                log(f"  ✅ Structure appears dynamically stable "
                    f"(tolerance: {{imaginary_tol_mev:.3f}} meV)")

            results.append(result)
            pd.DataFrame(results).to_csv("results/phonon_results.csv", index=False)

        except Exception as e:
            import traceback
            log(f"  ❌ Phonon calculation failed for {{filename}}: {{e}}")
            log(f"Traceback: {{traceback.format_exc()}}")
            results.append({{"structure": filename, "error": str(e)}})
            pd.DataFrame(results).to_csv("results/phonon_results.csv", index=False)

    pd.DataFrame(results).to_csv("results/phonon_results.csv", index=False)
    log(f"\\n💾 Final results saved to results/phonon_results.csv")

    with open("results/phonon_summary.txt", "w") as _sf:
        _sf.write("Phonon Calculation Results\\n")
        _sf.write("=" * 45 + "\\n\\n")
        _sf.write("Units: energies in eV, entropy/heat_capacity in eV/K, all per unit cell\\n\\n")
        for r in results:
            if "error" not in r:
                _sf.write(f"Structure : {{r['structure']}}\\n")
                _sf.write(f"Energy    : {{r['energy_eV']:.6f}} eV\\n")
                _sf.write(f"Imaginary : {{r['imaginary_modes']}} modes "
                          f"(tolerance {{r['imaginary_tol_mev']:.3f}} meV)\\n")
                _sf.write(f"Freq range: {{r['min_frequency_meV']:.2f}} – "
                          f"{{r['max_frequency_meV']:.2f}} meV\\n")
                _sf.write(f"ZPE       : {{r['zero_point_energy_eV']:.6f}} eV/unit-cell\\n")
                _sf.write(f"F(@{{r['thermo_temperature_K']:.0f}}K): "
                          f"{{r['free_energy_eV']:.6f}} eV/unit-cell\\n")
                _sf.write(f"S(@{{r['thermo_temperature_K']:.0f}}K): "
                          f"{{r['entropy_eV_per_K']:.6e}} eV/K/unit-cell\\n")
                _sf.write(f"Cv(@{{r['thermo_temperature_K']:.0f}}K): "
                          f"{{r['heat_capacity_eV_per_K']:.6e}} eV/K/unit-cell\\n")
                _sf.write(f"Output    : {{r['output_folder']}}\\n")
                if "formation_energy_eV_per_atom" in r and r["formation_energy_eV_per_atom"] is not None:
                    _sf.write(f"Ef/atom   : {{r['formation_energy_eV_per_atom']:.6f}} eV/atom\\n")
                _sf.write("\\n")
            else:
                _sf.write(f"Structure : {{r['structure']}} – ERROR: {{r['error']}}\\n\\n")
    log("💾 Summary saved to results/phonon_summary.txt")
'''
    return code


def _generate_calculator_setup_code(*args, **kwargs):
    """_generate_calculator_setup_code_base + the TurboMACE engine hook (sidebar option)."""
    import inspect
    from helpers.turbomace_engine import add_turbomace
    code = _generate_calculator_setup_code_base(*args, **kwargs)
    bound = inspect.signature(_generate_calculator_setup_code_base).bind(*args, **kwargs)
    return add_turbomace(code, bound.arguments.get("selected_model_key"))
