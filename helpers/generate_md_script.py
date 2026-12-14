import pprint
import textwrap
from collections import deque
import copy  # Import copy

from helpers.quantum_espresso import (
    is_qe_model, generate_qe_calculator_code, get_active_qe_settings,
)
from helpers.custom_model_paths import (
    mace_model_resolution_code, is_custom_mace_model,
    mace_cueq_preamble, mace_cueq_arg,
    sevennet_cueq_preamble, sevennet_cueq_arg,
    nequip_accel_preamble, nequip_accel_apply_code,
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
from helpers.nep_models import is_nep_model, generate_gpumd_md_script
from helpers.umof_models import (
    is_umof_model, generate_umof_calculator_code,
)
from helpers.uma_models import (
    is_uma_model, get_active_uma_settings, uma_checkpoint_name,
)
from helpers.sevennet_dispersion import sevennet_d3_code
from helpers.script_pruning import pruned_script
from helpers.grace_gpu_memory import grace_gpu_memory_growth
from helpers.md_pre_npt import PRE_NPT_SRC


@grace_gpu_memory_growth
@pruned_script
def generate_md_python_script(md_params, selected_model, model_size, device, dtype, thread_count,
                              mace_head=None, mace_dispersion=False, mace_dispersion_xc="pbe",
                              custom_mace_path=None, custom_upet_path=None,
                              polar_settings=None, custom_sevennet_path=None,
                              custom_grace_path=None, mace_enable_cueq=False,
                              sevennet_enable_cueq=False, nequip_accel=None):
    # A UMA model picked in the sidebar feeds the same fairchem path that this
    # panel's manual "Override with Fairchem" checkbox uses. The explicit
    # override still wins, so a hand-typed checkpoint name keeps working.
    if not md_params.get('use_fairchem') and is_uma_model(selected_model, model_size):
        _uma = get_active_uma_settings()
        md_params = copy.deepcopy(md_params)
        md_params['use_fairchem'] = True
        md_params['fairchem_model_name'] = uma_checkpoint_name(model_size)
        # None for a single-task checkpoint — fairchem then picks the task.
        md_params['fairchem_task'] = _uma.get('task')
        if _uma.get('embed_token', True) and _uma.get('hf_token'):
            md_params['fairchem_key'] = _uma['hf_token']

    # NEP: the whole trajectory runs inside GPUMD (its own run.in), so the
    # ASE-integrator script below does not apply.
    if not md_params.get('use_fairchem') and is_nep_model(selected_model, model_size):
        return generate_gpumd_md_script(md_params, model_size)

    if md_params.get('use_fairchem'):
        actual_selected_model = "Fairchem (UMA Override)"
        actual_model_size = md_params.get('fairchem_model_name', 'Unknown Fairchem Model')
        add_fairchem_imports = True
    else:
        actual_selected_model = selected_model
        actual_model_size = model_size
        add_fairchem_imports = "Fairchem" in selected_model

    is_mace_polar = (
        "POLAR" in (actual_selected_model or "").upper()
        or isinstance(actual_model_size, str) and actual_model_size.lower().startswith("polar-")
    )
    is_orbmol = (
        "ORBMOL" in (actual_selected_model or "").upper()
        or (isinstance(actual_model_size, str) and actual_model_size.lower().startswith("orbmol"))
    )
    is_orbmol_v2 = isinstance(actual_model_size, str) and actual_model_size == "orbmol_v2"
    _polar_charge = (polar_settings or {}).get("charge", 0)
    _polar_spin = (polar_settings or {}).get("spin", 1)
    _polar_efield = (polar_settings or {}).get("external_field", [0.0, 0.0, 0.0])

    # cuEquivariance (MACE + CUDA only); '' / None when it does not apply.
    _cueq_pre = mace_cueq_preamble(mace_enable_cueq, device)
    _cueq_pre_i4 = mace_cueq_preamble(mace_enable_cueq, device, indent="    ")
    _cueq_arg = mace_cueq_arg(mace_enable_cueq, device)

    # SevenNet tensor product accelerator (SevenNet + CUDA only).
    _7net_pre = sevennet_cueq_preamble(sevennet_enable_cueq, device)
    _7net_arg = sevennet_cueq_arg(sevennet_enable_cueq, device)
    _7net_kw = f", {_7net_arg}" if _7net_arg else ""

    # NequIP / Allegro kernel modifier (CUDA only).
    _nq_pre = nequip_accel_preamble(nequip_accel, device)
    _nq_apply = nequip_accel_apply_code(nequip_accel, device, model_var="_model",
                                        indent="    ")

    calculator_setup_str = ""
    imports_str = f"""
import os
import glob
import time
import sys
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from ase import units
from ase.io import read, write
from ase.build import make_supercell
from ase.md import VelocityVerlet, Langevin
from ase.md.nvtberendsen import NVTBerendsen
from ase.md.nptberendsen import NPTBerendsen

from ase.md.nptberendsen import NPTBerendsen

# Import NPT methods with availability checks
try:
    from ase.md.nose_hoover_chain import IsotropicMTKNPT
    NPT_MTK_ISO_AVAILABLE = True
except ImportError:
    NPT_MTK_ISO_AVAILABLE = False

try:
    from ase.md.nose_hoover_chain import MTKNPT
    NPT_MTK_FULL_AVAILABLE = True
except ImportError:
    NPT_MTK_FULL_AVAILABLE = False

# Inhomogeneous Berendsen for anisotropic cell (axes vary independently)
try:
    from ase.md.nptberendsen import Inhomogeneous_NPTBerendsen
    NPT_BERENDSEN_INHOMO_AVAILABLE = True
except ImportError:
    NPT_BERENDSEN_INHOMO_AVAILABLE = False

# Masked MTK for semi-isotropic cell (per-axis, no shear)
try:
    from ase.md.nose_hoover_chain import MaskedMTKNPT
    NPT_MTK_MASKED_AVAILABLE = True
except ImportError:
    NPT_MTK_MASKED_AVAILABLE = False
    
try:
    from ase.md.langevinbaoab import LangevinBAOAB
    NPT_BAOAB_AVAILABLE = True
except ImportError:
    NPT_BAOAB_AVAILABLE = False

try:
    from ase.md.melchionna import MelchionnaNPT
    NPT_MELCHIONNA_AVAILABLE = True
except ImportError:
    NPT_MELCHIONNA_AVAILABLE = False

# Legacy NPT (Nose-Hoover) for backwards compatibility
try:
    from ase.md.npt import NPT as NPTNoseHoover
    NPT_NH_AVAILABLE = True
except ImportError:
    NPT_NH_AVAILABLE = False
    
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.logger import MDLogger
from collections import deque
import io

# Optional model backends: import them if present and stay quiet if not, so a
# run that does not use them is not cluttered with warnings about them.
try:
    from nequix.calculator import NequixCalculator
except ImportError:
    pass
try:
    from nequip.model.saved_models.load_utils import load_saved_model as _nequip_load_saved_model
    from nequip.integrations.ase import NequIPCalculator
    from nequip.integrations.utils import basic_transforms, handle_chemical_species_map
except ImportError:
    pass
try:
    from deepmd.calculator import DP
except ImportError:
    pass

try:
    import GPUtil
    GPUTIL_AVAILABLE = True
except ImportError:
    print("Warning: GPUtil not found. Cannot report GPU memory usage.")
    GPUTIL_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    print("Warning: psutil not found. Cannot report RAM usage. (pip install psutil)")
    PSUTIL_AVAILABLE = False

os.environ['OMP_NUM_THREADS'] = '{thread_count}'
torch.set_num_threads({thread_count})
"""

    if add_fairchem_imports:
        imports_str += """
try:
    from fairchem.core import pretrained_mlip, FAIRChemCalculator
except ImportError:
    print("Error: fairchem-core not found. Please install with: pip install fairchem-core")
    exit()
"""

    if is_qe_model(actual_selected_model, actual_model_size):
        # Quantum ESPRESSO: external DFT binary, no MLIP setup applies.
        calculator_setup_str = generate_qe_calculator_code(
            get_active_qe_settings(), indent="")
    elif is_dpa_model(actual_selected_model, actual_model_size):
        # DPA: a DeePMD-kit checkpoint plus an optional model branch.
        calculator_setup_str = generate_dpa_calculator_code(
            actual_model_size, device=device, indent="")
    elif is_alignn_model(actual_selected_model, actual_model_size):
        # ALIGNN-FF: a Figshare checkpoint folder plus its own ASE calculator.
        calculator_setup_str = generate_alignn_calculator_code(
            actual_model_size, device=device, indent="")
    elif is_prophet_model(actual_selected_model, actual_model_size):
        # Prophet: a Hugging Face checkpoint, plus magnetic moments for the spin model.
        calculator_setup_str = generate_prophet_calculator_code(
            actual_model_size, device=device, indent="")
    elif is_hyff_model(actual_selected_model, actual_model_size):
        # HyFF: its own ASE calculator, eager engine.
        calculator_setup_str = generate_hyff_calculator_code(
            actual_model_size, device=device, indent="")
    elif is_umof_model(actual_selected_model, actual_model_size):
        # uMOF: MACE fine-tuned for MOFs, unpacked from a Figshare zip.
        calculator_setup_str = generate_umof_calculator_code(
            actual_model_size, device=device, dtype=dtype, indent="",
            enable_cueq=mace_enable_cueq)
    elif "Fairchem" in actual_selected_model:
        fairchem_model_name = md_params.get('fairchem_model_name', 'MISSING_FAIRCHEM_MODEL_NAME')
        calculator_setup_str = f"""
print("Setting up Fairchem/UMA calculator...")

fairchem_key = md_params.get('fairchem_key', None)
if fairchem_key:
    print("  Setting HF_TOKEN (Hugging Face) environment variable for UMA models...")
    os.environ['HF_TOKEN'] = str(fairchem_key)
else:
    print("  Warning: 'fairchem_key' not found in md_params. This may be required for gated UMA models.")
    print("  Proceeding without it (OK if token is already set globally).")

fairchem_task = md_params.get('fairchem_task', None) or None
if fairchem_task is None:
    # Fine for a single-task checkpoint (the eSEN / AllScAIP specialists):
    # fairchem picks the only task it has. A multi-task UMA checkpoint will
    # raise here instead, naming the tasks it accepts.
    print("  No task set — letting fairchem choose (single-task checkpoint expected).")

calc_device = "{device}" # Use the top-level device setting passed to the function

try:
    print(f"  Loading predictor for model: {fairchem_model_name} on device: {{calc_device}}")
    # Use the specific fairchem_model_name from md_params here
    predictor = pretrained_mlip.get_predict_unit("{fairchem_model_name}", device=calc_device)

    print(f"  Initializing FAIRChemCalculator with task: {{fairchem_task}}")
    calculator = FAIRChemCalculator(predictor, task_name=fairchem_task)

    print(f"✅ Fairchem/UMA {fairchem_model_name} (task: {{fairchem_task}}) initialized on {{calc_device}}")

except Exception as e:
    print(f"❌ Fairchem/UMA initialization failed on {{calc_device}}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        predictor_cpu = pretrained_mlip.get_predict_unit("{fairchem_model_name}", device="cpu")
        calculator = FAIRChemCalculator(predictor_cpu, task_name=fairchem_task)
        print("✅ Fairchem/UMA initialized on CPU (fallback)")
    except Exception as cpu_e:
        print(f"❌ Fairchem/UMA CPU fallback failed: {{cpu_e}}")
        exit()
"""

    elif "CHGNet" in actual_selected_model:
        imports_str += """
try:
    actual_model_size_str = "{actual_model_size}"
    from chgnet.model.model import CHGNet
    from chgnet.model.dynamics import CHGNetCalculator
    chgnet_version = actual_model_size_str.split("-")[1]
except ImportError:
    print("Error: CHGNet not found. Please install with: pip install chgnet")
    chgnet_version = actual_model_size_str
    exit()
"""
        calculator_setup_str = f"""
print("Setting up CHGNet calculator...")

# Parse version from model size string (e.g., "CHGNet-0.3.0" -> "0.3.0")
actual_model_size_str = "{actual_model_size}"
try:
    chgnet_version = actual_model_size_str.split("-")[1]
except IndexError:
    print(f"  Warning: Could not parse CHGNet version from '{{actual_model_size_str}}'. Using full string.")
    chgnet_version = actual_model_size_str

print(f"  CHGNet version: {{chgnet_version}}")
print(f"  Device: {device}")
print("  Note: CHGNet requires float32 precision")

original_dtype = torch.get_default_dtype()
torch.set_default_dtype(torch.float32)
try:
    # Use the parsed 'chgnet_version' variable here
    chgnet = CHGNet.load(model_name=chgnet_version, use_device="{device}", verbose=False) 
    calculator = CHGNetCalculator(model=chgnet, use_device="{device}")
    torch.set_default_dtype(original_dtype)
    # Use the 'chgnet_version' variable in the success message
    print(f"✅ CHGNet {{chgnet_version}} initialized on {device}")
except Exception as e:
    print(f"❌ CHGNet initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        # Also use 'chgnet_version' in the fallback
        chgnet = CHGNet.load(model_name=chgnet_version, use_device="cpu", verbose=False)
        calculator = CHGNetCalculator(model=chgnet, use_device="cpu")
        torch.set_default_dtype(original_dtype)
        print(f"✅ CHGNet {{chgnet_version}} initialized on CPU (fallback)")
    except Exception as cpu_e:
        print(f"❌ CHGNet CPU fallback failed: {{cpu_e}}")
        exit()
"""



    elif "MatterSim" in actual_selected_model:
        imports_str += """
try:
    from mattersim.forcefield import MatterSimCalculator
except ImportError:
    print("Error: MatterSim not found. Please install with: pip install mattersim")
    exit()
"""
        _ms_path = {"mattersim-1m": "MatterSim-v1.0.0-1M.pth",
                    "mattersim-5m": "MatterSim-v1.0.0-5M.pth"}.get(
            actual_model_size, actual_model_size)
        calculator_setup_str = f"""
print("Setting up MatterSim calculator...")
print(f"  Model: {_ms_path}")
print(f"  Device: {device}")
try:
    calculator = MatterSimCalculator(load_path="{_ms_path}", device="{device}")
    print(f"✅ MatterSim {_ms_path} initialized on {device}")
except Exception as e:
    print(f"❌ MatterSim initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        calculator = MatterSimCalculator(load_path="{_ms_path}", device="cpu")
        print("✅ MatterSim initialized on CPU (fallback)")
    except Exception as cpu_e:
        print(f"❌ MatterSim CPU fallback failed: {{cpu_e}}")
        exit()
"""

    elif is_mace_polar:
        imports_str += """
try:
    from mace.calculators import mace_polar
except ImportError:
    print("Error: mace_polar not available. Please run: pip install --upgrade mace-torch")
    exit()
"""
        calculator_setup_str = f"""
print("Setting up MACE-POLAR-1 calculator...")
print(f"🎯 Model: {actual_model_size}")
print(f"⚡ Charge:          {_polar_charge}")
print(f"⚡ Spin (2S+1):     {_polar_spin}")
print(f"⚡ External field:  {_polar_efield} V/Å")
print(f"⚙️  Device:         {device}")
print(f"⚙️  Dtype:          {dtype}")
try:
    calculator = mace_polar(
        model="{actual_model_size}",
        device="{device}",
        default_dtype="{dtype}",
    )
    print(f"✅ MACE-POLAR-1 {actual_model_size} initialized on {device}")
except Exception as e:
    print(f"❌ MACE-POLAR-1 initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        calculator = mace_polar(
            model="{actual_model_size}",
            device="cpu",
            default_dtype="{dtype}",
        )
        print("✅ MACE-POLAR-1 initialized on CPU (fallback)")
    except Exception as cpu_e:
        print(f"❌ MACE-POLAR-1 CPU fallback failed: {{cpu_e}}")
        exit()
"""

    elif "MACE-OFF" in actual_selected_model:
        _cueq_off_arg = f", {_cueq_arg}" if _cueq_arg else ""
        imports_str += """
try:
    from mace.calculators import mace_off
except ImportError:
    print("Error: MACE-OFF not found. Please install with: pip install mace-torch")
    exit()
"""
        calculator_setup_str = f"""
print("Setting up MACE-OFF calculator...")
{_cueq_pre}try:
    calculator = mace_off(
        model="{actual_model_size}", default_dtype="{dtype}", device="{device}"{_cueq_off_arg}
    )
    print(f"✅ MACE-OFF {actual_model_size} initialized on {device}")
except Exception as e:
    print(f"❌ MACE-OFF initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        calculator = mace_off(
            model="{actual_model_size}", default_dtype="{dtype}", device="cpu"
        )
        print("✅ MACE-OFF initialized on CPU (fallback)")
    except Exception as cpu_e:
        print(f"❌ MACE-OFF CPU fallback failed: {{cpu_e}}")
        exit()
"""

    elif "MACE" in actual_selected_model:  # Catch MACE after MACE-OFF
        imports_str += """
try:
    from mace.calculators import mace_mp
except ImportError:
    print("Error: MACE not found. Please install with: pip install mace-torch")
    exit()
"""
    # Check if this is a custom/local model
        is_custom_model = is_custom_mace_model(
            model_size=actual_model_size, selected_model_key=actual_selected_model,
            custom_mace_path=custom_mace_path)
        is_url_model = model_size.startswith("http://") or model_size.startswith("https://")

        if is_custom_model:
            # Custom local model: explicit path, or a *.model file auto-discovered
            # next to this generated script.
            calculator_setup_str = f"""
print("Setting up MACE calculator from local model...")

{mace_model_resolution_code(custom_mace_path, var="custom_model_path")}
print(f"⚙️  Device: {device}")
print(f"⚙️  Dtype: {dtype}")"""

            if mace_head:
                calculator_setup_str += f"""
print(f"🎯 Head: {mace_head}")"""

            if mace_dispersion:
                calculator_setup_str += f"""
print(f"🔬 Dispersion: D3-{mace_dispersion_xc}")"""

        # Build calculator arguments
            calc_args = [
                f'model=custom_model_path',
                f'device="{device}"',
                f'default_dtype="{dtype}"'
            ]

            if mace_head:
                calc_args.append(f'head="{mace_head}"')

            if mace_dispersion:
                calc_args.append(f'dispersion=True')
                calc_args.append(f'dispersion_xc="{mace_dispersion_xc}"')

            if _cueq_arg:
                calc_args.append(_cueq_arg)
            calc_args_str = ',\n        '.join(calc_args)
            calc_args_cpu_str = ',\n        '.join(
                a for a in calc_args if not a.startswith("enable_cueq")
            ).replace(f'device="{device}"', 'device="cpu"')

            calculator_setup_str += f"""
{_cueq_pre}try:
    calculator = mace_mp(
        {calc_args_str}
    )
    print(f"✅ Custom MACE model initialized on {device}")
except Exception as e:
    print(f"❌ Custom MACE initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        calculator = mace_mp(
            {calc_args_cpu_str}
        )
        print("✅ Custom MACE initialized on CPU (fallback)")
    except Exception as cpu_e:
        print(f"❌ MACE CPU fallback failed: {{cpu_e}}")
        exit()
"""

        elif is_url_model:
            calculator_setup_str = f"""
print("Setting up MACE foundation model from URL...")

def download_mace_model(model_url):
    \"\"\"Download MACE model from URL and cache it.\"\"\"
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

try:
    model_url = "{actual_model_size}"
    local_model_path = download_mace_model(model_url)
    print(f"📁 Model path: {{local_model_path}}")

    print(f"⚙️  Device: {device}")
    print(f"⚙️  Dtype: {dtype}")"""

            if mace_head:
                calculator_setup_str += f"""
    print(f"🎯 Head: {mace_head}")"""

            if mace_dispersion:
                calculator_setup_str += f"""
    print(f"🔬 Dispersion: D3-{mace_dispersion_xc}")"""

            # Build calculator arguments
            calc_args = [
                f'model=local_model_path',
                f'device="{device}"',
                f'default_dtype="{dtype}"'
            ]

            if mace_head:
                calc_args.append(f'head="{mace_head}"')

            if mace_dispersion:
                calc_args.append(f'dispersion=True')
                calc_args.append(f'dispersion_xc="{mace_dispersion_xc}"')

            if _cueq_arg:
                calc_args.append(_cueq_arg)
            calc_args_str = ',\n        '.join(calc_args)
            calc_args_cpu_str = ',\n        '.join(
                a for a in calc_args if not a.startswith("enable_cueq")
            ).replace(f'device="{device}"', 'device="cpu"')

            calculator_setup_str += f"""

{_cueq_pre_i4}    calculator = mace_mp(
        {calc_args_str}
    )
    print(f"✅ MACE foundation model initialized on {device}")

except Exception as e:
    print(f"❌ MACE initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        calculator = mace_mp(
            {calc_args_cpu_str}
        )
        print("✅ MACE initialized on CPU (fallback)")
    except Exception as cpu_e:
        print(f"❌ MACE CPU fallback failed: {{cpu_e}}")
        exit()
"""
        else:
            # Standard MACE-MP model
            calc_args = [
                f'model="{actual_model_size}"',
                f'device="{device}"',
                f'default_dtype="{dtype}"'
            ]

            if mace_dispersion:
                calc_args.append(f'dispersion=True')
                calc_args.append(f'dispersion_xc="{mace_dispersion_xc}"')
            else:
                calc_args.append(f'dispersion=False')

            if _cueq_arg:
                calc_args.append(_cueq_arg)
            calc_args_str = ',\n        '.join(calc_args)
            calc_args_cpu_str = ',\n        '.join(
                a for a in calc_args if not a.startswith("enable_cueq")
            ).replace(f'device="{device}"', 'device="cpu"')

            calculator_setup_str = f"""
print("Setting up MACE calculator...")
{_cueq_pre}try:
    calculator = mace_mp(
        {calc_args_str}
    )
    print(f"✅ MACE {actual_model_size} initialized on {device}")
except Exception as e:
    print(f"❌ MACE initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        calculator = mace_mp(
            {calc_args_cpu_str}
        )
        print("✅ MACE initialized on CPU (fallback)")
    except Exception as cpu_e:
        print(f"❌ MACE CPU fallback failed: {{cpu_e}}")
        exit()
"""

    elif "SevenNet" in actual_selected_model:
        imports_str += """
try:
    torch.serialization.add_safe_globals([slice])
except AttributeError:
    print("  ... running on older torch version, add_safe_globals not needed.")
    pass

try:
    from sevenn.calculator import SevenNetCalculator
except ImportError:
    print("Error: SevenNet not found. Please install with: pip install sevenn")
    exit()
"""
        _is_custom_sevennet = (actual_model_size == "7net:custom") or bool(custom_sevennet_path)
        if _is_custom_sevennet:
            # Custom / fine-tuned SevenNet checkpoint (.pth): explicit path, or a
            # single *.pth auto-discovered next to this generated script.
            _csp = custom_sevennet_path or ""
            calculator_setup_str = f"""
import glob
print("Setting up custom SevenNet calculator...")
{_7net_pre}
_explicit_path = r"{_csp}".strip()
if _explicit_path:
    _model_path = _explicit_path
    print(f"📁 Using explicit SevenNet checkpoint path: {{_model_path}}")
else:
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _pth_files = sorted(glob.glob(os.path.join(_script_dir, "*.pth")))
    if not _pth_files:
        raise FileNotFoundError(
            "No SevenNet '.pth' checkpoint found next to this script (" + _script_dir + "). "
            "Place your fine-tuned checkpoint here or set an explicit path in the app."
        )
    if len(_pth_files) > 1:
        print("⚠️ Multiple .pth files found; using the first: " + os.path.basename(_pth_files[0]))
    _model_path = _pth_files[0]
    print(f"📁 Auto-discovered SevenNet checkpoint: {{_model_path}}")

if not os.path.exists(_model_path):
    raise FileNotFoundError("SevenNet checkpoint not found: " + _model_path)

original_dtype = torch.get_default_dtype()
torch.set_default_dtype(torch.float32)
try:
    calculator = SevenNetCalculator(model=_model_path, device="{device}"{_7net_kw})
    torch.set_default_dtype(original_dtype)
    print(f"✅ Custom SevenNet initialized on {device}")
except Exception as e:
    print(f"❌ Custom SevenNet initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        calculator = SevenNetCalculator(model=_model_path, device="cpu")
        torch.set_default_dtype(original_dtype)
        print("✅ Custom SevenNet initialized on CPU (fallback)")
    except Exception as cpu_e:
        print(f"❌ SevenNet CPU fallback failed: {{cpu_e}}")
        exit()
"""
        else:
            calculator_setup_str = f"""
print("Setting up SevenNet calculator...")
{_7net_pre}
original_dtype = torch.get_default_dtype()
torch.set_default_dtype(torch.float32)
try:
    calculator = SevenNetCalculator(model="{actual_model_size}", device="{device}"{_7net_kw})
    torch.set_default_dtype(original_dtype)
    print(f"✅ SevenNet {actual_model_size} initialized on {device}")
except Exception as e:
    print(f"❌ SevenNet initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        calculator = SevenNetCalculator(model="{actual_model_size}", device="cpu")
        torch.set_default_dtype(original_dtype)
        print("✅ SevenNet initialized on CPU (fallback)")
    except Exception as cpu_e:
        print(f"❌ SevenNet CPU fallback failed: {{cpu_e}}")
        exit()
"""
        calculator_setup_str += sevennet_d3_code(device, indent="")
    elif "ORB" in actual_selected_model.upper() or is_orbmol:
        imports_str += """
try:
    from orb_models.forcefield import pretrained
    try:
        # New location in orb-models v0.7.0+
        from orb_models.forcefield.inference.calculator import ORBCalculator
    except ImportError:
        # Legacy location (older orb-models)
        from orb_models.forcefield.calculator import ORBCalculator
except ImportError:
    print("Error: ORB models not found. Please install with: pip install orb-models")
    exit()
"""
        precision = "float32-high" if dtype == "float32" else "float32-highest"
        _enable_stress_outer = ""
        _enable_stress_inner = ""
        if is_orbmol_v2:
            _enable_stress_outer = """
    try:
        orbff.enable_stress()
        print("⚡ OrbMol-v2 stress prediction enabled")
    except Exception as _se:
        print(f"⚠️ OrbMol-v2 enable_stress() failed: {_se}")"""
            _enable_stress_inner = """
        try:
            orbff.enable_stress()
            print("⚡ OrbMol-v2 stress prediction enabled")
        except Exception as _se:
            print(f"⚠️ OrbMol-v2 enable_stress() failed: {_se}")"""
        _orbmol_inject_outer = ""
        _orbmol_inject_inner = ""
        if is_orbmol:
            _orbmol_inject_outer = f"""
    from ase.calculators.calculator import all_changes as _ac
    _orig_calc = calculator.calculate
    _ORBMOL_CHARGE = {int(_polar_charge)}
    _ORBMOL_SPIN = {int(_polar_spin)}
    def _patched_calculate(atoms=None, properties=None, system_changes=_ac,
                           _o=_orig_calc, _c=_ORBMOL_CHARGE, _s=_ORBMOL_SPIN):
        if atoms is not None:
            atoms.info["charge"] = _c
            atoms.info["spin"] = _s
        return _o(atoms=atoms, properties=properties, system_changes=system_changes)
    calculator.calculate = _patched_calculate
    print(f"⚡ OrbMol charge/spin auto-injection enabled (charge={{_ORBMOL_CHARGE}}, spin={{_ORBMOL_SPIN}})")"""
            _orbmol_inject_inner = f"""
        from ase.calculators.calculator import all_changes as _ac
        _orig_calc = calculator.calculate
        _ORBMOL_CHARGE = {int(_polar_charge)}
        _ORBMOL_SPIN = {int(_polar_spin)}
        def _patched_calculate(atoms=None, properties=None, system_changes=_ac,
                               _o=_orig_calc, _c=_ORBMOL_CHARGE, _s=_ORBMOL_SPIN):
            if atoms is not None:
                atoms.info["charge"] = _c
                atoms.info["spin"] = _s
            return _o(atoms=atoms, properties=properties, system_changes=system_changes)
        calculator.calculate = _patched_calculate"""
        calculator_setup_str = f"""
print("Setting up ORB calculator...")
precision = "{precision}"
try:
    model_func = getattr(pretrained, "{actual_model_size}")
    _orb_result = model_func(device="{device}", precision=precision)
    # orb-models v0.7.0+ returns (model, atoms_adapter); older returns model only
    if isinstance(_orb_result, tuple):
        orbff, _atoms_adapter = _orb_result
    else:
        orbff, _atoms_adapter = _orb_result, None{_enable_stress_outer}
    if _atoms_adapter is not None:
        calculator = ORBCalculator(orbff, _atoms_adapter, device="{device}")
    else:
        calculator = ORBCalculator(orbff, device="{device}"){_orbmol_inject_outer}
    print(f"✅ ORB {actual_model_size} initialized on {device}")
except Exception as e:
    print(f"❌ ORB initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        model_func = getattr(pretrained, "{actual_model_size}")
        _orb_result = model_func(device="cpu", precision=precision)
        if isinstance(_orb_result, tuple):
            orbff, _atoms_adapter = _orb_result
        else:
            orbff, _atoms_adapter = _orb_result, None{_enable_stress_inner}
        if _atoms_adapter is not None:
            calculator = ORBCalculator(orbff, _atoms_adapter, device="cpu")
        else:
            calculator = ORBCalculator(orbff, device="cpu"){_orbmol_inject_inner}
        print("✅ ORB initialized on CPU (fallback)")
    except Exception as cpu_e:
        print(f"❌ ORB CPU fallback failed: {{cpu_e}}")
        exit()
"""
    elif actual_selected_model.startswith(("Allegro", "NequIP")):
        calculator_setup_str = f"""{_nq_pre}
print("Setting up Allegro / NequIP calculator...")
print("First use downloads the model from nequip.net, then it is cached.")
try:
    _model = _nequip_load_saved_model("{actual_model_size}")
{_nq_apply}    _model.eval()
    _md = _model.metadata
    _type_names = _md["type_names"]
    if isinstance(_type_names, str):
        _type_names = _type_names.split()
    calculator = NequIPCalculator(
        model=_model,
        device="{device}",
        transforms=basic_transforms(
            _md,
            float(_md["r_max"]),
            _type_names,
            handle_chemical_species_map(True, _type_names),
            neighborlist_backend="matscipy",
        ),
    )
    print(f"✅ {actual_selected_model} initialized on {device}")
except NameError:
    print("❌ Allegro / NequIP initialization failed: nequip not found. Is nequip-allegro installed?")
    exit()
except Exception as e:
    print(f"❌ Allegro / NequIP initialization failed on {device}: {{e}}")
    exit()
"""
    elif "Nequix" in actual_selected_model:
        # Nequix runs on JAX and picks its own device, so there is no device
        # argument to pass and no CPU fallback to attempt here.
        calculator_setup_str = f"""
print("Setting up Nequix calculator...")
try:
    try:
        calculator = NequixCalculator("{actual_model_size}", use_kernel=True)
    except ImportError:
        # OpenEquivariance kernels are an optional extra; fall back to pure JAX.
        calculator = NequixCalculator("{actual_model_size}", use_kernel=False)
        print("ℹ️ OpenEquivariance kernels unavailable, using pure-JAX path")
    print(f"✅ Nequix {actual_model_size} initialized")
except NameError:
   print(f"❌ Nequix initialization failed: NequixCalculator class not found. Is nequix installed?")
   exit()
except Exception as e:
    print(f"❌ Nequix initialization failed: {{e}}")
    exit()
"""
    elif "DeePMD" in actual_selected_model:
        calculator_setup_str = f"""
print("Setting up DeePMD calculator...")
try:
    calculator = DP(model="{actual_model_size}")
    print(f"✅ DeePMD {actual_model_size} initialized")
except NameError:
   print(f"❌ DeePMD initialization failed: DP class not found. Is deepmd-kit installed?")
   exit()
except Exception as e:
    print(f"❌ DeePMD initialization failed: {{e}}")
    exit()
"""
    elif "GRACE" in actual_selected_model:
        _is_custom_grace = (actual_model_size == "grace:custom") or bool(custom_grace_path)
        if _is_custom_grace:
            _cgp = custom_grace_path or ""
            imports_str += """
try:
    from tensorpotential.calculator import TPCalculator
except ImportError:
    print("Error: GRACE (tensorpotential) not found. Please install with: pip install grace-tensorpotential")
    exit()
"""
            calculator_setup_str = f"""
import glob
print("Setting up custom GRACE calculator...")
def _complete_grace(d):
    return os.path.exists(os.path.join(d, "saved_model.pb")) and os.path.isdir(os.path.join(d, "variables"))
model_dir = r"{_cgp}".strip()
if not model_dir:
    _here = os.path.dirname(os.path.abspath(__file__))
    _dirs = sorted({{os.path.dirname(p) for p in glob.glob(os.path.join(_here, "**", "saved_model.pb"), recursive=True)}})
    _dirs = [d for d in _dirs if _complete_grace(d)]
    if not _dirs:
        raise FileNotFoundError("No complete GRACE saved-model found next to this script (" + _here + "). A GRACE model is a FOLDER with saved_model.pb AND variables/ - copy the whole model directory, not just saved_model.pb.")
    model_dir = _dirs[0]
    print("Auto-discovered GRACE model: " + model_dir)
else:
    print("Using GRACE model: " + model_dir)
if not _complete_grace(model_dir):
    raise FileNotFoundError("'" + model_dir + "' is not a complete GRACE saved-model (needs saved_model.pb + variables/). Copy the entire model folder, not just saved_model.pb.")
calculator = TPCalculator(model=model_dir)
print("✅ Custom GRACE model initialized successfully")
"""
        else:
            imports_str += """
try:
    from tensorpotential.calculator.foundation_models import grace_fm
except ImportError:
    print("Error: GRACE (tensorpotential) not found. Please install with: pip install grace-tensorpotential")
    exit()
"""
            calculator_setup_str = f"""
print("Setting up GRACE calculator...")
print(f"Model: {actual_model_size}")
print("Note: GRACE uses TensorFlow and auto-detects GPU.")

try:
    calculator = grace_fm("{actual_model_size}")
    print(f"✅ GRACE {actual_model_size} initialized successfully")
except Exception as e:
    print(f"❌ GRACE initialization failed: {{e}}")
    print("   Make sure the model name is correct.")
    print("   You can list available models by running: grace_models list")
    exit()
"""
    elif "UPET" in actual_selected_model:
        imports_str += """
try:
    from upet.calculator import UPETCalculator
except ImportError:
    print("Error: UPET not found. Please install with: pip install upet")
    exit()
"""
        is_custom_upet_md = (actual_model_size == "upet:custom")

        if is_custom_upet_md:
            d3_block_gpu = ""
            d3_block_cpu = ""
            if mace_dispersion:
                d3_block_gpu = f'''
    try:
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        from ase.calculators.mixing import SumCalculator
        print("  Adding D3-BJ dispersion ({mace_dispersion_xc})...")
        dft_d3 = TorchDFTD3Calculator(device="{device}", xc="{mace_dispersion_xc}", damping="bj")
        calculator = SumCalculator([calculator, dft_d3])
        print(f"  ✅ D3-BJ/{mace_dispersion_xc} dispersion applied on {device}")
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

            _upet_ckpt_path = custom_upet_path or "/path/to/your/model.ckpt"
            calculator_setup_str = f"""
print("Setting up custom UPET calculator from local .ckpt file...")
upet_local_path = "{_upet_ckpt_path}"

if not os.path.exists(upet_local_path):
    print(f"❌ Custom UPET .ckpt file not found: {{upet_local_path}}")
    print("Please edit the 'upet_local_path' variable at the top of this script.")
    exit()

print(f"📁 Loading from: {{upet_local_path}}")
print(f"⚙️  Device: {device}")

try:
    from upet.calculator import UPETCalculator
    calculator = UPETCalculator(
        checkpoint_path=upet_local_path,
        device="{device}",
    )
    print(f"✅ Custom UPET model initialized successfully on {device}")
    {d3_block_gpu}
except Exception as e:
    print(f"❌ Custom UPET initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        from upet.calculator import UPETCalculator
        calculator = UPETCalculator(
            checkpoint_path=upet_local_path,
            device="cpu",
        )
        print("✅ Custom UPET initialized on CPU (fallback)")
        {d3_block_cpu}
    except Exception as cpu_e:
        print(f"❌ UPET CPU fallback failed: {{cpu_e}}")
        exit()
"""

        else:
            # Standard named UPET model
            upet_raw = actual_model_size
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
        dft_d3 = TorchDFTD3Calculator(device="{device}", xc="{mace_dispersion_xc}", damping="bj")
        calculator = SumCalculator([calculator, dft_d3])
        print(f"  ✅ D3-BJ/{mace_dispersion_xc} dispersion applied on {device}")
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

            calculator_setup_str = f"""
print("Setting up UPET calculator...")
print(f"🎯 Model: {upet_model_name}, Version: {upet_version}")
print(f"⚙️  Device: {device}")

try:
    from upet.calculator import UPETCalculator
    calculator = UPETCalculator(
        model="{upet_model_name}",
        version="{upet_version}",
        device="{device}",
    )
    print(f"✅ UPET {upet_model_name} v{upet_version} initialized successfully on {device}")
    {d3_block_gpu}
except Exception as e:
    print(f"❌ UPET initialization failed on {device}: {{e}}")
    print("Attempting fallback to CPU...")
    try:
        from upet.calculator import UPETCalculator
        calculator = UPETCalculator(
            model="{upet_model_name}",
            version="{upet_version}",
            device="cpu",
        )
        print("✅ UPET initialized on CPU (fallback)")
        {d3_block_cpu}
    except Exception as cpu_e:
        print(f"❌ UPET CPU fallback failed: {{cpu_e}}")
        exit()
"""

    else:
        calculator_setup_str = f"print('Error: Could not determine calculator type for {actual_selected_model}.')\ncalculator = None\nexit()"

    md_params_for_header = copy.deepcopy(md_params)
    md_params_for_header.pop('use_fairchem', None)
    md_params_for_header.pop('fairchem_key', None)
    md_params_for_header.pop('fairchem_task', None)
    md_params_for_header.pop('fairchem_model_name', None)
    taup_val_header = md_params_for_header.get('taup', 1000.0)
    if 'pressure_damping_time' in md_params_for_header:
        taup_val_header = md_params_for_header.pop('pressure_damping_time')
    elif 'taup' in md_params_for_header:
        taup_val_header = md_params_for_header.pop('taup')
    md_params_for_header['taup'] = taup_val_header
    md_params_header_str = pprint.pformat(md_params_for_header, indent=4, width=80)

    taup_val_body = md_params.get('taup', 1000.0)
    if 'pressure_damping_time' in md_params:
        taup_val_body = md_params.get('pressure_damping_time')
    elif 'taup' in md_params:
        taup_val_body = md_params.get('taup')
    md_params['taup'] = taup_val_body
    md_params.pop('pressure_damping_time', None)

    md_params_script_str = pprint.pformat(md_params, indent=4, width=80)
    pre_npt_src = PRE_NPT_SRC.strip()

    # TurboMACE engine (sidebar option): swaps the mace-torch part of the block.
    from helpers.turbomace_engine import add_turbomace
    calculator_setup_str = add_turbomace(calculator_setup_str, actual_selected_model, indent="")
    indented_calculator_setup = textwrap.indent(calculator_setup_str, "    ")

    custom_classes_str = """
class ConsoleMDLogger:
    def __init__(self, atoms, total_steps, log_interval=10, steps_for_avg=100,device=None,
                 timestep_fs=None):
        self.atoms = atoms
        self.total_steps = total_steps
        self.log_interval = log_interval
        # Rolling window the speed and ETA are averaged over. 100 steps rides
        # out per-step jitter (neighbour-list rebuilds, GPU scheduling) while
        # still tracking a real change in pace.
        self.step_times = deque(maxlen=steps_for_avg)
        self.step_count = 0
        self.averaging_started = False
        self.timestep_fs = timestep_fs
        # (step, wall-clock seconds, steps/s) at every log point, for the
        # throughput chart written when the run finishes.
        self.speed_history = []
        # Same, for whichever memory figure this run can read: GPU memory when
        # running on CUDA with GPUtil present, otherwise system RAM.
        self.memory_history = []
        self.memory_kind = None
        self.start_time = time.perf_counter()
        self.last_log_time = time.perf_counter()
        self.step_start_time = time.perf_counter()

        if device is not None:
            self.device_str = device
        else:
            self.device_str = "cpu"
        self.is_cuda = "cuda" in self.device_str
        self.device_id = 0
        if self.is_cuda and ":" in self.device_str:
            try:
                self.device_id = int(self.device_str.split(':')[-1])
            except (ValueError, TypeError):
                self.device_id = 0
        

    def __call__(self):
        self.step_count += 1
        current_time = time.perf_counter()
        step_duration = current_time - self.step_start_time

        if self.step_count > self.log_interval:
            self.step_times.append(step_duration)
            self.averaging_started = True

        self.step_start_time = current_time

        if self.step_count % self.log_interval == 0:
            elapsed_time = current_time - self.start_time

            avg_step_time = 0
            estimated_remaining_time = None

            if self.averaging_started and len(self.step_times) > 0:
                avg_step_time = np.mean(list(self.step_times))
                remaining_steps = self.total_steps - self.step_count
                if remaining_steps > 0:
                    estimated_remaining_time = remaining_steps * avg_step_time

            try:
                epot = self.atoms.get_potential_energy()
                ekin = self.atoms.get_kinetic_energy()
                temp = self.atoms.get_temperature()
                try:
                    stress = self.atoms.get_stress(voigt=True)
                    pressure = -np.mean(stress[:3]) / units.GPa
                except Exception:
                    pressure = None
            except Exception as e:
                print(f"  Warning: Error getting properties at step {self.step_count}: {e}")
                return

            log_str = f"  MD Step {self.step_count}/{self.total_steps}: "
            log_str += f"T = {temp:.1f} K, "
            log_str += f"E_pot = {epot:.4f} eV, "
            log_str += f"E_kin = {ekin:.4f} eV"
            if pressure is not None:
                log_str += f", P = {pressure:.2f} GPa"

            if GPUTIL_AVAILABLE and self.is_cuda:
                try:
                    gpus = GPUtil.getGPUs()
                    if self.device_id < len(gpus):
                        gpu = gpus[self.device_id]
                        log_str += f" | GPU Mem: {gpu.memoryUsed:.0f} MB"
                        self.memory_history.append(
                            (self.step_count, elapsed_time, float(gpu.memoryUsed)))
                        self.memory_kind = "gpu"
                except Exception:
                    pass # Fail silently if GPU read fails mid-run
            elif PSUTIL_AVAILABLE and (not self.is_cuda or self.device_str == "cpu"):
                try:
                    mem = psutil.virtual_memory()
                    log_str += f" | RAM Used: {mem.percent:.1f}%"
                    self.memory_history.append(
                        (self.step_count, elapsed_time, float(mem.percent)))
                    self.memory_kind = "ram"
                except Exception:
                    pass # Fail silently if RAM read fails mid-run

            if estimated_remaining_time is not None:
                if avg_step_time > 0:
                    steps_per_sec = 1.0 / avg_step_time
                    self.speed_history.append(
                        (self.step_count, elapsed_time, steps_per_sec))
                    log_str += f" | Speed: {self._fmt_speed(steps_per_sec)} steps/s"
                log_str += f" | Est. time: {self._format_time(estimated_remaining_time)}"
                log_str += f" | Elapsed: {self._format_time(elapsed_time)}"
            elif self.step_count <= self.log_interval:
                log_str += " | (Calculating time estimates...)"

            print(log_str)
            self.last_log_time = current_time

    @staticmethod
    def _fmt_speed(value):
        # Three significant figures at any rate: 670, 33.5, 2.51, 0.084.
        if value >= 100:
            return f"{value:.0f}"
        if value >= 10:
            return f"{value:.1f}"
        if value >= 1:
            return f"{value:.2f}"
        return f"{value:.3f}"

    def save_speed_report(self, basename, output_dir="md_results"):
        # Write the throughput history to CSV and chart it. The curve is the
        # rolling mean actually printed during the run; the dashed line is the
        # overall average, total steps / total wall time.
        if len(self.speed_history) < 2:
            print("  ... throughput chart skipped (too few logged points)")
            return
        try:
            os.makedirs(output_dir, exist_ok=True)
            steps = np.array([p[0] for p in self.speed_history], dtype=float)
            wall  = np.array([p[1] for p in self.speed_history], dtype=float)
            sps   = np.array([p[2] for p in self.speed_history], dtype=float)

            total_elapsed = time.perf_counter() - self.start_time
            overall = self.step_count / total_elapsed if total_elapsed > 0 else 0.0

            if self.timestep_fs:
                x_vals = steps * float(self.timestep_fs) / 1000.0
                x_label = "Simulation time (ps)"
            else:
                x_vals = steps
                x_label = "MD step"

            csv_path = os.path.join(output_dir, f"md_{basename}_speed.csv")
            pd.DataFrame({
                "step": steps.astype(int),
                "time_ps": steps * float(self.timestep_fs or 0.0) / 1000.0,
                "elapsed_s": wall,
                "steps_per_second": sps,
            }).to_csv(csv_path, index=False)

            with plt.rc_context({
                    "font.size": 22, "axes.titlesize": 26, "axes.labelsize": 24,
                    "xtick.labelsize": 20, "ytick.labelsize": 20,
                    "legend.fontsize": 20, "figure.figsize": (15, 10)}):
                fig, ax = plt.subplots()
                ax.plot(x_vals, sps, color="#2a78d6", linewidth=2.0,
                        label=f"rolling mean over {self.step_times.maxlen} steps")
                ax.axhline(overall, color="#0b0b0b", linewidth=2.0, linestyle="--",
                           label=f"overall average: {self._fmt_speed(overall)} steps/s")
                ax.annotate(f"{self._fmt_speed(overall)} steps/s",
                            xy=(1.0, overall), xycoords=("axes fraction", "data"),
                            xytext=(-8, 8), textcoords="offset points",
                            ha="right", va="bottom", fontsize=20, color="#0b0b0b")
                ax.set_xlabel(x_label)
                ax.set_ylabel("Speed (steps/s)")
                ax.set_title(f"MD throughput - {basename}")
                ax.set_ylim(bottom=0)
                ax.grid(alpha=0.3)
                ax.legend(loc="lower right")
                fig.tight_layout()
                png_path = os.path.join(output_dir, f"md_{basename}_speed.png")
                fig.savefig(png_path, dpi=200)
                plt.close(fig)

            print(f"  ... throughput chart saved to {png_path}")
            print(f"  ... overall average: {self._fmt_speed(overall)} steps/s "
                  f"({self.step_count} steps in {total_elapsed:.1f} s)")
        except Exception as e:
            print(f"  Warning: could not save throughput chart: {e}")

    def save_memory_report(self, basename, output_dir="md_results"):
        # Chart the memory figure already printed in the log line: GPU memory on
        # CUDA, otherwise system RAM. Dashed line is the mean over the run,
        # dotted line the peak - the one that decides whether it fits.
        if len(self.memory_history) < 2:
            return
        try:
            os.makedirs(output_dir, exist_ok=True)
            steps = np.array([p[0] for p in self.memory_history], dtype=float)
            wall  = np.array([p[1] for p in self.memory_history], dtype=float)
            vals  = np.array([p[2] for p in self.memory_history], dtype=float)

            if self.memory_kind == "gpu":
                y_label, unit, what = "GPU memory used (MB)", "MB", "GPU memory"
                fmt = "{:.0f}"
            else:
                y_label, unit, what = "System RAM used (%)", "%", "RAM"
                fmt = "{:.1f}"

            mean_v, peak_v = float(np.mean(vals)), float(np.max(vals))

            if self.timestep_fs:
                x_vals = steps * float(self.timestep_fs) / 1000.0
                x_label = "Simulation time (ps)"
            else:
                x_vals = steps
                x_label = "MD step"

            csv_path = os.path.join(output_dir, f"md_{basename}_memory.csv")
            pd.DataFrame({
                "step": steps.astype(int),
                "time_ps": steps * float(self.timestep_fs or 0.0) / 1000.0,
                "elapsed_s": wall,
                y_label.replace(" ", "_"): vals,
            }).to_csv(csv_path, index=False)

            with plt.rc_context({
                    "font.size": 22, "axes.titlesize": 26, "axes.labelsize": 24,
                    "xtick.labelsize": 20, "ytick.labelsize": 20,
                    "legend.fontsize": 20, "figure.figsize": (15, 10)}):
                fig, ax = plt.subplots()
                ax.plot(x_vals, vals, color="#1baf7a", linewidth=2.0, label=what)
                ax.axhline(mean_v, color="#0b0b0b", linewidth=2.0, linestyle="--",
                           label=f"average: {fmt.format(mean_v)} {unit}")
                ax.axhline(peak_v, color="#eb6834", linewidth=2.0, linestyle=":",
                           label=f"peak: {fmt.format(peak_v)} {unit}")
                for value, colour in ((mean_v, "#0b0b0b"), (peak_v, "#eb6834")):
                    ax.annotate(f"{fmt.format(value)} {unit}",
                                xy=(1.0, value), xycoords=("axes fraction", "data"),
                                xytext=(-8, 8), textcoords="offset points",
                                ha="right", va="bottom", fontsize=20, color=colour)
                ax.set_xlabel(x_label)
                ax.set_ylabel(y_label)
                ax.set_title(f"{what} - {basename}")
                # Memory sits on a large offset, so a zero-based axis would flatten
                # the very fluctuation this plot exists to show. Frame the data
                # instead, with a floor so a perfectly flat trace still gets a scale.
                lo, hi = float(np.min(vals)), float(np.max(vals))
                span = hi - lo
                pad = span * 0.12 if span > 0 else max(abs(hi) * 0.02, 1.0)
                y_lo, y_hi = lo - pad, hi + pad
                if self.memory_kind == "ram":      # a percentage cannot leave 0-100
                    y_lo, y_hi = max(0.0, y_lo), min(100.0, y_hi)
                ax.set_ylim(y_lo, y_hi)
                ax.grid(alpha=0.3)
                ax.legend(loc="lower right")
                fig.tight_layout()
                png_path = os.path.join(output_dir, f"md_{basename}_memory.png")
                fig.savefig(png_path, dpi=200)
                plt.close(fig)

            print(f"  ... {what} chart saved to {png_path}")
            print(f"  ... {what}: average {fmt.format(mean_v)} {unit}, "
                  f"peak {fmt.format(peak_v)} {unit}")
        except Exception as e:
            print(f"  Warning: could not save memory chart: {e}")

    def _format_time(self, seconds):
        if seconds < 0: return "N/A"
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            return f"{seconds / 60:.1f}m"
        else:
            return f"{seconds / 3600:.1f}h"

class XYZTrajectoryWriter:
    def __init__(self, atoms, filename="md_trajectory.xyz"):
        self.atoms = atoms
        self.filename = filename
        self.file = open(self.filename, 'w', encoding='utf-8') 
        self.step_count = 0
        print(f"  Writing XYZ trajectory to: {self.filename} (will overwrite)")

    def __call__(self):
        try:
            current_atoms = self.atoms
            positions = current_atoms.get_positions()
            forces = current_atoms.get_forces()  
            symbols = current_atoms.get_chemical_symbols()
            num_atoms = len(current_atoms)
    
            energy = current_atoms.get_potential_energy()
            temp = current_atoms.get_temperature()
            cell = current_atoms.get_cell()
            lattice_str = " ".join(f"{x:.8f}" for x in cell.array.flatten())
    
            comment = (f'Step={self.step_count} Time={self.step_count * md_params["timestep"]:.3f}fs '
                       f'Energy={energy:.6f}eV Temp={temp:.2f}K '
                       f'Lattice="{lattice_str}" Properties=species:S:1:pos:R:3:forces:R:3')
    
            self.file.write(f"{num_atoms}\\n")
            self.file.write(f"{comment}\\n")
    
            for i in range(num_atoms):
                self.file.write(f"{symbols[i]} {positions[i, 0]:15.8f} {positions[i, 1]:15.8f} {positions[i, 2]:15.8f} "
                              f"{forces[i, 0]:15.8f} {forces[i, 1]:15.8f} {forces[i, 2]:15.8f}\\n")
    
            self.file.flush()
    
            self.step_count += md_params.get('traj_interval', 1)
    
        except Exception as e:
            print(f"  Error writing XYZ frame at step {self.step_count}: {e}")

    def close(self):
        if self.file:
            self.file.close()
            self.file = None
            print(f"  Closed XYZ trajectory file: {self.filename}")

class LatticeLogger:
    def __init__(self, atoms, dyn, filename="md_lattice.log"):
        self.atoms = atoms
        self.dyn = dyn
        self.filename = filename
        self.file = open(self.filename, 'w', encoding='utf-8')

        header = f"#{'Time[ps]':>11} {'a[A]':>10} {'b[A]':>10} {'c[A]':>10} {'alpha[deg]':>10} {'beta[deg]':>10} {'gamma[deg]':>10}\\n"

        self.file.write(header)
        self.file.flush()
        print(f"  Logging lattice parameters to: {self.filename}")

    def __call__(self):
        try:
            time_ps = self.dyn.get_time() / (1000.0 * units.fs)
            cell_params = self.atoms.get_cell().cellpar()
            a, b, c, alpha, beta, gamma = cell_params

            line = f" {time_ps:11.4f} {a:10.5f} {b:10.5f} {c:10.5f} {alpha:10.5f} {beta:10.5f} {gamma:10.5f}\\n"
            self.file.write(line)
            self.file.flush()

        except Exception as e:
            print(f"  Error writing lattice frame: {e}")

    def close(self):
        if self.file:
            self.file.close()
            self.file = None
            print(f"  Closed lattice log file: {self.filename}")

class CSVLogger:
    def __init__(self, atoms, dyn, filename="md_data.csv"):
        self.atoms = atoms
        self.dyn = dyn
        self.filename = filename
        self.file = open(self.filename, 'w', encoding='utf-8')

        header = "Time[ps],a[A],b[A],c[A],alpha[deg],beta[deg],gamma[deg],Etot[eV],Epot[eV],Ekin[eV],T[K],P[GPa]\\n"
        self.file.write(header)
        self.file.flush()
        print(f"  Logging data to CSV: {self.filename}")

    def __call__(self):
        try:
            time_ps = self.dyn.get_time() / (1000.0 * units.fs)
            cell_params = self.atoms.get_cell().cellpar()
            a, b, c, alpha, beta, gamma = cell_params

            epot = self.atoms.get_potential_energy()
            ekin = self.atoms.get_kinetic_energy()
            etot = epot + ekin

            temp = self.atoms.get_temperature()
            try:
                stress = self.atoms.get_stress(voigt=True)
                pressure = -np.mean(stress[:3]) / units.GPa
            except Exception:
                pressure = np.nan

            line = (
                f"{time_ps:.4f},"
                f"{a:.5f},{b:.5f},{c:.5f},"
                f"{alpha:.5f},{beta:.5f},{gamma:.5f},"
                f"{etot:.6f},{epot:.6f},{ekin:.6f},"
                f"{temp:.2f},{pressure:.4f}\\n"
            )

            self.file.write(line)
            self.file.flush()

        except Exception as e:
            print(f"  Error writing CSV frame: {e}")

    def close(self):
        if self.file:
            self.file.close()
            self.file = None
            print(f"  Closed CSV log file: {self.filename}")


class PolarLogger:
    \"\"\"Periodically extract and log MACE-POLAR-1 outputs (dipole, charges,
    density coefficients, spin charge density) during MD.\"\"\"

    def __init__(self, atoms, dyn, basename, output_dir="md_results/polar",
                 polar_settings=None, save_per_atom_charges=True):
        import os, json
        self.atoms = atoms
        self.dyn = dyn
        self.basename = basename
        self.output_dir = output_dir
        self.polar_settings = polar_settings or {}
        self.save_per_atom_charges = save_per_atom_charges

        self.frame = 0
        os.makedirs(self.output_dir, exist_ok=True)
        self.summary_csv = os.path.join("md_results", f"md_{basename}_polar_summary.csv")
        if not os.path.exists(self.summary_csv):
            with open(self.summary_csv, "w") as f:
                f.write(
                    "step,time_ps,mu_x_eA,mu_y_eA,mu_z_eA,mu_norm_eA,mu_norm_Debye,"
                    "q_sum_e,q_min_e,q_max_e\\n"
                )
        print(f"  ⚡ PolarLogger writing per-frame outputs → {self.output_dir}/")
        print(f"  ⚡ PolarLogger summary CSV → {self.summary_csv}")

    def _apply_polar_metadata(self):
        if not self.polar_settings:
            return
        self.atoms.info["charge"] = int(self.polar_settings.get("charge", 0))
        self.atoms.info["spin"] = int(self.polar_settings.get("spin", 1))
        self.atoms.info["external_field"] = list(
            self.polar_settings.get("external_field", [0.0, 0.0, 0.0])
        )

    def __call__(self):
        try:
            self._apply_polar_metadata()
            # Force a fresh singlepoint so calculator.results reflects the current frame.
            try:
                _ = self.atoms.get_potential_energy()
            except Exception as _sp_err:
                print(f"  ⚠️ PolarLogger singlepoint failed: {_sp_err}")
                return

            res = getattr(self.atoms.calc, "results", {}) or {}
            dipole = res.get("dipole")
            charges = res.get("charges")
            rho = res.get("density_coefficients")
            rho_spin = res.get("spin_charge_density")

            step = getattr(self.dyn, "nsteps", self.frame)
            try:
                time_ps = self.dyn.get_time() / (1000.0 * units.fs)
            except Exception:
                time_ps = float("nan")

            mu_x = mu_y = mu_z = mu_norm = mu_D = float("nan")
            if dipole is not None:
                mu = np.asarray(dipole, dtype=float)
                mu_x, mu_y, mu_z = float(mu[0]), float(mu[1]), float(mu[2])
                mu_norm = float(np.linalg.norm(mu))
                mu_D = mu_norm * 4.803  # eÅ → Debye

            q_sum = q_min = q_max = float("nan")
            if charges is not None:
                q = np.asarray(charges, dtype=float)
                q_sum, q_min, q_max = float(q.sum()), float(q.min()), float(q.max())

            with open(self.summary_csv, "a") as f:
                f.write(
                    f"{step},{time_ps:.4f},{mu_x:.6f},{mu_y:.6f},{mu_z:.6f},"
                    f"{mu_norm:.6f},{mu_D:.6f},{q_sum:.6f},{q_min:.6f},{q_max:.6f}\\n"
                )

            frame_path = os.path.join(self.output_dir, f"{self.basename}_step{step:08d}.json")
            payload = {
                "basename": self.basename,
                "step": int(step),
                "time_ps": float(time_ps) if time_ps == time_ps else None,
                "dipole_eA": (np.asarray(dipole, dtype=float).tolist() if dipole is not None else None),
                "dipole_norm_eA": mu_norm if mu_norm == mu_norm else None,
                "dipole_norm_Debye": mu_D if mu_D == mu_D else None,
                "charges_e": (np.asarray(charges, dtype=float).tolist() if (charges is not None and self.save_per_atom_charges) else None),
                "charges_sum_e": q_sum if q_sum == q_sum else None,
                "charges_min_e": q_min if q_min == q_min else None,
                "charges_max_e": q_max if q_max == q_max else None,
                "density_coefficients": (np.asarray(rho).tolist() if rho is not None else None),
                "spin_charge_density":  (np.asarray(rho_spin).tolist() if rho_spin is not None else None),
            }
            import json
            with open(frame_path, "w") as f:
                json.dump(payload, f)

            self.frame += 1
        except Exception as e:
            print(f"  ⚠️ PolarLogger frame failed: {e}")


def apply_polar_metadata(atoms, polar_settings):
    \"\"\"Stamp MACE-POLAR-1 charge/spin/external-field metadata onto an Atoms object.\"\"\"
    if not polar_settings:
        return
    atoms.info["charge"] = int(polar_settings.get("charge", 0))
    atoms.info["spin"] = int(polar_settings.get("spin", 1))
    atoms.info["external_field"] = list(polar_settings.get("external_field", [0.0, 0.0, 0.0]))


def extract_polar_final(atoms, basename, polar_settings=None, output_dir="md_results"):
    \"\"\"Run a fresh singlepoint on the final frame and dump dipole/charges/etc.\"\"\"
    import json
    try:
        if polar_settings:
            apply_polar_metadata(atoms, polar_settings)
        _ = atoms.get_potential_energy()
        res = getattr(atoms.calc, "results", {}) or {}
        dipole = res.get("dipole")
        charges = res.get("charges")
        rho = res.get("density_coefficients")
        rho_spin = res.get("spin_charge_density")

        payload = {
            "basename": basename,
            "dipole_eA": (np.asarray(dipole, dtype=float).tolist() if dipole is not None else None),
            "charges_e": (np.asarray(charges, dtype=float).tolist() if charges is not None else None),
            "density_coefficients": (np.asarray(rho).tolist() if rho is not None else None),
            "spin_charge_density":  (np.asarray(rho_spin).tolist() if rho_spin is not None else None),
        }
        if dipole is not None:
            mu = np.asarray(dipole, dtype=float)
            payload["dipole_norm_eA"] = float(np.linalg.norm(mu))
            payload["dipole_norm_Debye"] = payload["dipole_norm_eA"] * 4.803
            print(f"  ⚡ Final dipole: ({mu[0]:.4f}, {mu[1]:.4f}, {mu[2]:.4f}) eÅ "
                  f"|μ|={payload['dipole_norm_eA']:.4f} eÅ = {payload['dipole_norm_Debye']:.4f} D")
        if charges is not None:
            q = np.asarray(charges, dtype=float)
            payload["charges_sum_e"] = float(q.sum())
            payload["charges_min_e"] = float(q.min())
            payload["charges_max_e"] = float(q.max())
            print(f"  ⚡ Final charges: min={q.min():.4f} e, max={q.max():.4f} e, sum={q.sum():.4f} e")

            symbols = atoms.get_chemical_symbols()
            positions = atoms.get_positions()
            n = min(len(symbols), len(q))
            rows = []
            for i in range(n):
                rows.append({
                    "atom_index": i,
                    "element": symbols[i],
                    "x_A": float(positions[i][0]),
                    "y_A": float(positions[i][1]),
                    "z_A": float(positions[i][2]),
                    "charge_e": float(q[i]),
                })
            per_atom_csv = os.path.join(output_dir, f"md_{basename}_polar_final_charges.csv")
            pd.DataFrame(rows).to_csv(per_atom_csv, index=False)
            print(f"  💾 Final per-atom charges → {per_atom_csv}")

        final_json = os.path.join(output_dir, f"md_{basename}_polar_final.json")
        with open(final_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"  💾 Final polar JSON → {final_json}")
    except Exception as e:
        print(f"  ⚠️ Final polar extraction failed: {e}")
"""
    mace_header_lines = ""
    if "MACE" in actual_selected_model and mace_head:
        mace_header_lines += f"\nMACE Head: {mace_head}"
    if "MACE" in actual_selected_model and mace_dispersion:
        mace_header_lines += f"\nMACE Dispersion: D3-{mace_dispersion_xc}"
    if "GRACE" in actual_selected_model:
        mace_header_lines += f"\nGRACE Model: {actual_model_size}"
    if is_mace_polar:
        mace_header_lines += (
            f"\nMACE-POLAR-1: charge={_polar_charge}, "
            f"spin={_polar_spin}, "
            f"E_field={_polar_efield} V/Å"
        )
    if is_orbmol:
        mace_header_lines += (
            f"\nOrbMol: charge={_polar_charge}, "
            f"spin={_polar_spin} (2S+1)"
        )
    script_content = f"""
\"\"\"
Standalone Python script for Molecular Dynamics simulation.
Generated by the uMLIP-Interactive Streamlit app.

--- SETTINGS ---
MLIP Model: {actual_selected_model}{mace_header_lines}
Model Key: {actual_model_size}
Device: {device}
Precision: {dtype}
CPU Threads: {thread_count}

MD Parameters:
{textwrap.indent(md_params_header_str, '  ')}
---
\"\"\"
{imports_str}

{custom_classes_str}

md_params = {md_params_script_str}

# ============================================================
#  SWEEP ANCHOR — used by run_sweep.sh to inject a swept value.
#  Do NOT change the format of the two lines that end with
#  "# SWEEP_TEMPERATURE" / "# SWEEP_PRESSURE_GPA": the sweep
#  driver rewrites them with `sed`. They are harmless (None)
#  when the script is run on its own.
# ============================================================
SWEEP_TEMPERATURE = None   # SWEEP_TEMPERATURE
SWEEP_PRESSURE_GPA = None   # SWEEP_PRESSURE_GPA
if SWEEP_TEMPERATURE is not None:
    md_params['temperature'] = SWEEP_TEMPERATURE
    print(f"[sweep] Overriding temperature -> {{SWEEP_TEMPERATURE}} K")
if SWEEP_PRESSURE_GPA is not None:
    md_params['target_pressure_gpa'] = SWEEP_PRESSURE_GPA
    if (md_params.get('pre_npt') or {{}}).get('enabled'):
        md_params['pre_npt']['target_pressure_gpa'] = SWEEP_PRESSURE_GPA
    print(f"[sweep] Overriding target pressure -> {{SWEEP_PRESSURE_GPA}} GPa")

# --- NPT pre-equilibration (used when md_params['pre_npt'] is enabled) ---
{pre_npt_src}

is_mace_polar = {is_mace_polar}
is_orbmol = {is_orbmol}
polar_settings = {{"charge": {_polar_charge}, "spin": {_polar_spin}, "external_field": {list(_polar_efield)}}}

def apply_orbmol_metadata(atoms, polar_settings):
    \"\"\"Stamp OrbMol charge/spin metadata onto an Atoms object.\"\"\"
    if not polar_settings:
        return
    atoms.info["charge"] = int(polar_settings.get("charge", 0))
    atoms.info["spin"] = int(polar_settings.get("spin", 1))

def run_md_stage(atoms, basename, calculator, md_params, out_prefix=None,
                 init_velocities=True, extra_observers=(), final_outputs=True):
    # One MD run of `atoms` (modified in place). Returns False if it failed.
    if out_prefix is None:
        out_prefix = f"md_results/md_{{basename}}"
    print(f"--- Starting MD for {{basename}} ---")
    print(f"  Ensemble: {{md_params['ensemble']}}")
    print(f"  Temperature: {{md_params['temperature']}} K")
    print(f"  Steps: {{md_params['n_steps']}}")
    print(f"  Timestep: {{md_params['timestep']}} fs")
    print(f"  Console Log Interval: {{md_params['log_interval']}} steps")
    print(f"  Trajectory Save Interval: {{md_params['traj_interval']}} steps")

    atoms.calc = calculator

    if is_mace_polar:
        apply_polar_metadata(atoms, polar_settings)
        print(f"  ⚡ Polar metadata set — charge={{atoms.info['charge']}}, "
              f"spin={{atoms.info['spin']}}, "
              f"E_field={{atoms.info['external_field']}} V/Å")

    if is_orbmol:
        apply_orbmol_metadata(atoms, polar_settings)
        print(f"  ⚡ OrbMol metadata set — charge={{atoms.info['charge']}}, "
              f"spin={{atoms.info['spin']}}")

    if not init_velocities:
        print(f"  Continuing with the current velocities (T = {{atoms.get_temperature():.1f}} K).")
    else:
        try:
            MaxwellBoltzmannDistribution(atoms, temperature_K=md_params['temperature'])
            if md_params.get('remove_com_motion', True):
                Stationary(atoms)
                print("  Initialized velocities (Maxwell-Boltzmann) and removed CoM motion.")
            else:
                print("  Initialized velocities (Maxwell-Boltzmann).")
        except Exception as e:
            print(f"  Warning: Could not set initial velocities. {{e}}")

    dt = md_params['timestep'] * units.fs
    # The panel labels Melchionna "NPT (Melchionna) ⚠️".
    ensemble = md_params['ensemble'].replace("⚠️", "").strip()
    temperature_K = md_params['temperature']

    md = None

    if ensemble == "NVE":
        md = VelocityVerlet(atoms, timestep=dt)
        print("  Initialized NVE (VelocityVerlet) ensemble.")

    elif ensemble == "NVT-Langevin":
        friction = md_params.get('friction', 0.02) / units.fs
        md = Langevin(atoms, timestep=dt, temperature_K=temperature_K, friction=friction)
        print(f"  Initialized NVT-Langevin ensemble (friction={{friction * units.fs:.3f}} 1/fs).")

    elif ensemble == "NVT-Berendsen":
        taut_fs = md_params.get('taut', 100.0) * units.fs
        md = NVTBerendsen(atoms, timestep=dt, temperature_K=temperature_K, taut=taut_fs)
        print(f"  Initialized NVT-Berendsen ensemble (taut={{taut_fs / units.fs:.1f}} fs).")
    
    elif ensemble == "NPT (MTK Isotropic)":
        if not NPT_MTK_ISO_AVAILABLE:
            print("\\n*** ERROR: NPT (MTK Isotropic) not available. Requires ASE >= 3.22. ***")
            sys.exit(1)
        
        tdamp_fs = md_params.get('taut', 100.0) * units.fs
        pdamp_fs = md_params.get('taup', 1000.0) * units.fs
        pressure_gpa = md_params.get('target_pressure_gpa', 0.0)
        pressure_au = pressure_gpa * units.GPa
        
        md = IsotropicMTKNPT(
            atoms,
            timestep=dt,
            temperature_K=temperature_K,
            pressure_au=pressure_au,
            tdamp=tdamp_fs,
            pdamp=pdamp_fs
        )
        
        print(f"  Initialized NPT (MTK Isotropic) ensemble.")
        print(f"    Target T: {{temperature_K}} K")
        print(f"    Target P: {{pressure_gpa}} GPa")
        print(f"    T damping (tdamp): {{tdamp_fs / units.fs:.1f}} fs")
        print(f"    P damping (pdamp): {{pdamp_fs / units.fs:.1f}} fs")

    elif ensemble == "NPT (MTK Full)":
        if not NPT_MTK_FULL_AVAILABLE:
            print("\\n*** ERROR: NPT (MTK Full) not available. Requires ASE >= 3.26. ***")
            sys.exit(1)

        tdamp_fs = md_params.get('taut', 100.0) * units.fs
        pdamp_fs = md_params.get('taup', 1000.0) * units.fs
        pressure_gpa = md_params.get('target_pressure_gpa', 0.0)
        pressure_au = pressure_gpa * units.GPa
        coupling_type = md_params.get('pressure_coupling_type', 'full_anisotropic').lower()

        if coupling_type == 'axis_selective':
            if not NPT_MTK_MASKED_AVAILABLE:
                print("\\n*** WARNING: MaskedMTKNPT not available. Falling back to full anisotropic MTK. ***")
                md = MTKNPT(
                    atoms, timestep=dt, temperature_K=temperature_K,
                    pressure_au=pressure_au, tdamp=tdamp_fs, pdamp=pdamp_fs,
                )
                print("  Initialized NPT (MTK Full, anisotropic fallback).")
            else:
                mask = (
                    bool(md_params.get('mtk_mask_a', True)),
                    bool(md_params.get('mtk_mask_b', True)),
                    bool(md_params.get('mtk_mask_c', True)),
                )
                if not any(mask):
                    print("\\n*** ERROR: All MTK mask axes are False. At least one must be True. ***")
                    sys.exit(1)

                md = MaskedMTKNPT(
                    atoms, timestep=dt, temperature_K=temperature_K,
                    pressure_au=pressure_au, tdamp=tdamp_fs, pdamp=pdamp_fs,
                    mask=mask,
                )
                print(f"  Initialized NPT (MTK Axis-Selective). Mask = {{mask}}")
                print(f"    a-axis: {{'free' if mask[0] else 'fixed'}}")
                print(f"    b-axis: {{'free' if mask[1] else 'fixed'}}")
                print(f"    c-axis: {{'free' if mask[2] else 'fixed'}}")
        else:
            md = MTKNPT(
                atoms, timestep=dt, temperature_K=temperature_K,
                pressure_au=pressure_au, tdamp=tdamp_fs, pdamp=pdamp_fs,
            )
            print("  Initialized NPT (MTK Full, fully anisotropic incl. shear).")

        print(f"    Target T: {{temperature_K}} K")
        print(f"    Target P: {{pressure_gpa}} GPa")
        print(f"    T damping (tdamp): {{tdamp_fs / units.fs:.1f}} fs")
        print(f"    P damping (pdamp): {{pdamp_fs / units.fs:.1f}} fs")

    elif ensemble == "NPT (BAOAB Langevin)":
        if not NPT_BAOAB_AVAILABLE:
            print("\\n*** ERROR: NPT (BAOAB) not available. Requires ASE dev version. ***")
            sys.exit(1)

        pressure_gpa = md_params.get('target_pressure_gpa', 0.0)
        externalstress = -pressure_gpa * units.GPa

        friction_inv_fs = md_params.get('friction', 0.02)
        if friction_inv_fs <= 0:
            print("  Warning: friction must be positive. Using default 0.02 1/fs.")
            friction_inv_fs = 0.02
        T_tau = (1.0 / friction_inv_fs) * units.fs

        P_tau = md_params.get('taup', 1000.0) * units.fs

        coupling_type = md_params.get('pressure_coupling_type', 'isotropic').lower()
        hydrostatic = (coupling_type == 'isotropic')

        # Workaround for ASE LangevinBAOAB bug where self.rng isn't set when rng=None
        rng_seed = md_params.get('rng_seed', None)
        baoab_rng = np.random.default_rng(rng_seed)

        md = LangevinBAOAB(
            atoms,
            timestep=dt,
            temperature_K=temperature_K,
            externalstress=externalstress,
            hydrostatic=hydrostatic,
            T_tau=T_tau,
            P_tau=P_tau,
            rng=baoab_rng,
        )

        print(f"  Initialized NPT (BAOAB Langevin) ensemble.")
        print(f"    Target T: {{temperature_K}} K")
        print(f"    Target P: {{pressure_gpa}} GPa (externalstress = {{externalstress:.6e}} eV/Å^3)")
        print(f"    hydrostatic: {{hydrostatic}}")
        print(f"    T_tau: {{T_tau/units.fs:.1f}} fs (from friction {{friction_inv_fs}} 1/fs)")
        print(f"    P_tau: {{P_tau/units.fs:.1f}} fs")
        print(f"    rng seed: {{rng_seed if rng_seed is not None else 'random (nondeterministic)'}}")

    elif ensemble == "NPT (Melchionna)":
        if not NPT_MELCHIONNA_AVAILABLE:
            print("\\n*** ERROR: NPT (Melchionna) not available. Requires ASE dev version. ***")
            sys.exit(1)
        
        ttime_fs = md_params.get('taut', 100.0) * units.fs
        pressure_gpa = md_params.get('target_pressure_gpa', 0.0)
        # A scalar externalstress is read by MelchionnaNPT as a pressure
        # (positive = compression), unlike LangevinBAOAB's stress.
        externalstress = pressure_gpa * units.GPa
        bulk_modulus_gpa = md_params.get('bulk_modulus', 140.0)
        taup_fs = md_params.get('taup', 1000.0) * units.fs
        pfactor = (taup_fs ** 2) * bulk_modulus_gpa * units.GPa
        
        md = MelchionnaNPT(
            atoms,
            timestep=dt,
            temperature_K=temperature_K,
            externalstress=externalstress,
            ttime=ttime_fs,
            pfactor=pfactor
        )
        
        print(f"  Initialized NPT (Melchionna) ensemble.")
        print(f"    Target T: {{temperature_K}} K")
        print(f"    Target P: {{pressure_gpa}} GPa")
    elif ensemble == "NPT (Berendsen)":
        taut_fs = md_params.get('taut', 100.0) * units.fs
        taup_fs = md_params.get('taup', 1000.0) * units.fs 

        bulk_modulus_gpa = md_params.get('bulk_modulus', 140.0)
        if bulk_modulus_gpa <= 0:
            print("  Warning: Bulk modulus must be positive. Using default 140 GPa.")
            bulk_modulus_gpa = 140.0
        compressibility_au = 1.0 / (bulk_modulus_gpa * units.GPa) 
        print(f"    Using Bulk Modulus: {{bulk_modulus_gpa:.1f}} GPa -> Compressibility: {{compressibility_au * units.GPa:.4e}} 1/GPa")

        coupling_type = md_params.get('pressure_coupling_type', 'isotropic').lower()
        pressure_gpa = md_params.get('target_pressure_gpa', 0.0)

        npt_kwargs = {{
            'timestep': dt,
            'temperature_K': temperature_K,
            'taut': taut_fs,
            'taup': taup_fs,
            'compressibility_au': compressibility_au,
            'pressure_au': pressure_gpa * units.GPa,
        }}

        if coupling_type == 'anisotropic':
            if not NPT_BERENDSEN_INHOMO_AVAILABLE:
                print("\\n*** ERROR: Inhomogeneous_NPTBerendsen not available in this ASE. ***")
                sys.exit(1)
            # Each lattice vector is scaled on its own toward the same target
            # pressure; unchecked axes keep their length. Angles stay fixed.
            mask = (
                int(md_params.get('berendsen_mask_a', True)),
                int(md_params.get('berendsen_mask_b', True)),
                int(md_params.get('berendsen_mask_c', True)),
            )
            md = Inhomogeneous_NPTBerendsen(atoms, mask=mask, **npt_kwargs)
            print(f"  Initialized NPT-Berendsen (ANISOTROPIC) ensemble.")
            print(f"    Target P: {{pressure_gpa}} GPa, axis mask (a,b,c) = {{mask}}")
        else:
            md = NPTBerendsen(atoms, **npt_kwargs)
            print(f"  Initialized NPT-Berendsen (ISOTROPIC) ensemble.")
            print(f"    Target P: {{pressure_gpa}} GPa") 

        print(f"    T coupling (taut): {{taut_fs / units.fs:.1f}} fs")
        print(f"    P coupling (taup): {{taup_fs / units.fs:.1f}} fs")

    elif ensemble == "NPT (Nose-Hoover)":
        if not NPT_NH_AVAILABLE:
             print("\\n*** ERROR: ase.md.npt.NPT (Nose-Hoover) not found. Please check your ASE installation. ***")
             sys.exit(1)

        ttime_fs = md_params.get('taut', 100.0) * units.fs
        taup_fs_val = md_params.get('taup', 1000.0) * units.fs 

        bulk_modulus_gpa = md_params.get('bulk_modulus', 140.0)
        if bulk_modulus_gpa <= 0:
            print("  Warning: Bulk modulus must be positive. Using default 140 GPa.")
            bulk_modulus_gpa = 140.0
        pfactor = (taup_fs_val**2) * bulk_modulus_gpa * units.GPa
        print(f"    Using taup={{md_params.get('taup', 1000.0)}} fs, Bulk Modulus={{bulk_modulus_gpa:.1f}} GPa -> pfactor={{pfactor / ((units.fs**2)*units.GPa):.2e}} GPa*fs^2")

        coupling_type = md_params.get('pressure_coupling_type', 'isotropic').lower()
        pressure_gpa = md_params.get('target_pressure_gpa', 0.0)
        fix_angles = md_params.get('fix_angles', True) 
        mask = None

        npt_nh_kwargs = {{}}

        if coupling_type == 'anisotropic':
            px_gpa = md_params.get('pressure_x', pressure_gpa)
            py_gpa = md_params.get('pressure_y', pressure_gpa)
            pz_gpa = md_params.get('pressure_z', pressure_gpa)

            stress_factor = units.GPa 
            px_stress = px_gpa * stress_factor
            py_stress = py_gpa * stress_factor
            pz_stress = pz_gpa * stress_factor

            externalstress = np.array([px_stress, py_stress, pz_stress, 0.0, 0.0, 0.0])

            print(f"  Initialized NPT-Nose-Hoover (ANISOTROPIC) ensemble.")
            print(f"    Target P (xx,yy,zz): {{px_gpa:.2f}}, {{py_gpa:.2f}}, {{pz_gpa:.2f}} GPa")
            npt_nh_kwargs['externalstress'] = externalstress
            if fix_angles:
                 mask = np.diag([1, 1, 1])
                 print("    Angles fixed (only diagonal strain allowed).")
            else:
                 mask = None 
                 print("    Angles variable (all strain components allowed).")
            npt_nh_kwargs['mask'] = mask


        elif coupling_type == 'directional':
            couple_x = md_params.get('couple_x', True)
            couple_y = md_params.get('couple_y', True)
            couple_z = md_params.get('couple_z', True)

            # Use 3x3 diagonal matrix mask to fix angles
            if fix_angles:
                mask = np.diag([int(couple_x), int(couple_y), int(couple_z)])
                print(f"  Initialized NPT-Nose-Hoover (DIRECTIONAL with fixed angles) ensemble.")
            else:
                mask = [int(couple_x), int(couple_y), int(couple_z)] 
                print(f"  Initialized NPT-Nose-Hoover (DIRECTIONAL with variable angles) ensemble.")

            externalstress = pressure_gpa * units.GPa 

            coupled_dirs = []
            if couple_x: coupled_dirs.append('X')
            if couple_y: coupled_dirs.append('Y')
            if couple_z: coupled_dirs.append('Z')

            print(f"    Coupling directions: {{', '.join(coupled_dirs)}}")
            print(f"    Target P: {{pressure_gpa}} GPa (applied hydrostatically to coupled directions)")

            npt_nh_kwargs['externalstress'] = externalstress
            npt_nh_kwargs['mask'] = mask

        else: # Isotropic case (default)
            externalstress = pressure_gpa * units.GPa

            print(f"  Initialized NPT-Nose-Hoover (ISOTROPIC) ensemble.")
            print(f"    Target P: {{pressure_gpa}} GPa")
            npt_nh_kwargs['externalstress'] = externalstress
             # Determine mask based on fix_angles for isotropic
            if fix_angles:
                 mask = np.diag([1, 1, 1]) # Fix shear components
                 print("    Angles fixed (only diagonal strain allowed).")
            else:
                 mask = None # Standard isotropic scaling
                 print("    Angles variable (standard isotropic scaling).")
            npt_nh_kwargs['mask'] = mask

        npt_nh_kwargs['timestep'] = dt
        npt_nh_kwargs['temperature_K'] = temperature_K
        npt_nh_kwargs['ttime'] = ttime_fs
        npt_nh_kwargs['pfactor'] = pfactor

        md = NPTNoseHoover(atoms, **npt_nh_kwargs)

        print(f"    T coupling (ttime): {{ttime_fs / units.fs:.1f}} fs")
        print(f"    P coupling used pfactor (calculated from taup & bulk modulus)")

    if md is None:
        print(f"Error: Unknown ensemble specified: '{{ensemble}}'")
        return False

    logfile = f"{{out_prefix}}.log"
    xyz_trajectory_file = f"{{out_prefix}}.xyz"
    lattice_logfile = f"{{out_prefix}}.lattice"
    csv_logfile = f"{{out_prefix}}_data.csv"

    print(f"  Logging detailed steps to: {{logfile}}")
    md.attach(
        MDLogger(
            dyn=md, 
            atoms=atoms, 
            logfile=logfile, 
            header=True, 
            stress=True, 
            peratom=False, 
            mode='w'
        ),
        interval=md_params['log_interval']
    )

    console_logger = ConsoleMDLogger(atoms, md_params['n_steps'], md_params['log_interval'],device="{device}",
                                     timestep_fs=md_params.get('timestep'))
    md.attach(console_logger, interval=1)
    # -- CLeaning the GPU RAM during the run
    def clear_torch_cache():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    md.attach(clear_torch_cache, interval=10) 
    # -- End of GPU cleaning
    xyz_writer = XYZTrajectoryWriter(atoms, xyz_trajectory_file) 
    md.attach(xyz_writer, interval=md_params['traj_interval'])

    lattice_logger = LatticeLogger(atoms, md, lattice_logfile)
    md.attach(lattice_logger, interval=md_params['log_interval'])

    csv_logger = CSVLogger(atoms, md, csv_logfile)
    md.attach(csv_logger, interval=md_params['log_interval'])

    for observer in extra_observers:
        md.attach(observer, interval=1)

    polar_logger = None
    if is_mace_polar and final_outputs:
        polar_logger = PolarLogger(
            atoms, md, basename,
            output_dir=f"md_results/polar/{{basename}}",
            polar_settings=polar_settings,
        )
        md.attach(polar_logger, interval=md_params['traj_interval'])

    print(f"\\n🚀 Running simulation for {{md_params['n_steps']}} steps...")
    start_time = time.perf_counter()
    run_ok = True
    try:
        md.run(md_params['n_steps'])
    except Exception as e:
        run_ok = False
        print(f"❌ MD RUN FAILED: {{e}}")
        import traceback
        traceback.print_exc()
    finally:
        xyz_writer.close() 
        lattice_logger.close()
        csv_logger.close()

        final_vasp_file = f"{{out_prefix}}_final.vasp"
        try:
            print(f"  Saving final structure to: {{final_vasp_file}}")
            write(final_vasp_file, atoms, format='vasp')
        except Exception as e:
            print(f"  Warning: Could not save final VASP file: {{e}}")

        if is_mace_polar and final_outputs:
            print("  ⚡ Extracting final MACE-POLAR-1 outputs...")
            extract_polar_final(atoms, basename,
                                polar_settings=polar_settings,
                                output_dir="md_results")

    end_time = time.perf_counter()
    elapsed = end_time - start_time
    print(f"\\n--- MD for {{basename}} finished in {{elapsed:.2f}} seconds ---")
    report_dir = os.path.dirname(out_prefix) or "."
    console_logger.save_speed_report(basename, output_dir=report_dir)
    console_logger.save_memory_report(basename, output_dir=report_dir)
    return run_ok


def run_md_simulation(atoms, basename, calculator):
    if not pre_npt_enabled(md_params):
        run_md_stage(atoms, basename, calculator, md_params)
        return

    pre = md_params['pre_npt']
    stage_params = pre_npt_stage_params(md_params)
    os.makedirs(PRE_NPT_DIR, exist_ok=True)
    pre_prefix = f"{{PRE_NPT_DIR}}/md_{{basename}}"
    print(f"\\n=== Stage 1/2: NPT pre-equilibration — {{stage_params['ensemble']}}, "
          f"{{stage_params['n_steps']}} steps, P = {{stage_params.get('target_pressure_gpa', 0.0)}} GPa, "
          f"T = {{stage_params['temperature']}} K ===")
    print(f"  Output: {{pre_prefix}}.*")
    v0 = atoms.get_volume()

    averager = None
    if pre.get('start_from') == "average":
        averager = PreNPTAverager(atoms, stage_params['n_steps'],
                                  pre.get('average_fraction', 0.5),
                                  md_params.get('log_interval', 10))
    if not run_md_stage(atoms, basename, calculator, stage_params, out_prefix=pre_prefix,
                        extra_observers=[averager] if averager else [],
                        final_outputs=False):
        print(f"❌ NPT pre-equilibration failed — skipping the {{md_params['ensemble']}} run of {{basename}}.")
        return

    keep_velocities = True
    start_atoms = atoms
    if averager is not None:
        averaged = averager.averaged_atoms()
        if averaged is None:
            print("  ⚠️ No NPT frames collected for the average — starting from the last NPT step.")
        else:
            start_atoms = averaged
            keep_velocities = False
            print(f"  Averaged {{len(averager.frac)}} NPT frames (last "
                  f"{{100 * pre.get('average_fraction', 0.5):.0f}}% of the run).")

    a, b, c, alpha, beta, gamma = start_atoms.cell.cellpar()
    v1 = start_atoms.get_volume()
    print(f"  Starting structure: a={{a:.4f}} b={{b:.4f}} c={{c:.4f}} Å, "
          f"α={{alpha:.2f}} β={{beta:.2f}} γ={{gamma:.2f}}°, "
          f"V={{v1:.3f}} Å³ ({{100 * (v1 / v0 - 1):+.2f}}% vs input)")
    start_file = f"{{pre_prefix}}_start_{{pre.get('start_from', 'last')}}.vasp"
    try:
        write(start_file, start_atoms, format='vasp', direct=True)
        print(f"  Saved the starting structure to {{start_file}}")
    except Exception as e:
        print(f"  Warning: could not save {{start_file}}: {{e}}")

    print(f"\\n=== Stage 2/2: {{md_params['ensemble']}} from the "
          f"{{'last NPT step' if keep_velocities else 'averaged NPT structure'}} ===")
    run_md_stage(start_atoms, basename, calculator, md_params,
                 init_velocities=not keep_velocities)


def generate_plots(basename, prefix=None):
    if prefix is None:
        prefix = f"md_results/md_{{basename}}"
    print(f"  Generating plots for: {{basename}}")

    plt.rcParams.update({{
        'font.size': 22,
        'axes.titlesize': 26,
        'axes.labelsize': 24,
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'legend.fontsize': 22,
        'figure.titlesize': 28,
        'figure.figsize': (15, 10)
    }})

    csv_file = f"{{prefix}}_data.csv"

    try:
        data = pd.read_csv(csv_file)
        if data.empty or len(data) < 1:
            print(f"    ... skipping, {{csv_file}} is empty or has no data.")
            return

        initial_vals = data.iloc[0]
        a_0 = initial_vals['a[A]']
        b_0 = initial_vals['b[A]']
        c_0 = initial_vals['c[A]']
        alpha_0 = initial_vals['alpha[deg]']
        beta_0 = initial_vals['beta[deg]']
        gamma_0 = initial_vals['gamma[deg]']

        data['a_perc'] = ((data['a[A]'] - a_0) / a_0) * 100 if a_0 != 0 else 0
        data['b_perc'] = ((data['b[A]'] - b_0) / b_0) * 100 if b_0 != 0 else 0
        data['c_perc'] = ((data['c[A]'] - c_0) / c_0) * 100 if c_0 != 0 else 0
        data['alpha_perc'] = ((data['alpha[deg]'] - alpha_0) / alpha_0) * 100 if alpha_0 != 0 else 0
        data['beta_perc'] = ((data['beta[deg]'] - beta_0) / beta_0) * 100 if beta_0 != 0 else 0
        data['gamma_perc'] = ((data['gamma[deg]'] - gamma_0) / gamma_0) * 100 if gamma_0 != 0 else 0

        data = data.dropna()
        if data.empty:
            print(f"    ... skipping, no valid data rows left after dropna in {{csv_file}}.")
            return

    except FileNotFoundError:
        print(f"    ... skipping, {{csv_file}} not found.")
        return
    except Exception as e:
        print(f"    ... skipping, error reading or processing {{csv_file}}: {{e}}")
        import traceback
        traceback.print_exc()
        return

    time_ps = data['Time[ps]']
    plot_prefix = prefix

    try:
        plt.figure()
        plt.plot(time_ps, data['T[K]'], label='Temperature')
        plt.xlabel("Time (ps)")
        plt.ylabel("Temperature (K)")
        plt.title(f"{{basename}} - Temperature vs. Time")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"{{plot_prefix}}_temperature.png")
        plt.close()
    except Exception as e:
        print(f"    ... failed to plot temperature: {{e}}")

    try:
        plt.figure()
        plt.plot(time_ps, data['P[GPa]'], label='Pressure')
        plt.xlabel("Time (ps)")
        plt.ylabel("Pressure (GPa)")
        plt.title(f"{{basename}} - Pressure vs. Time")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"{{plot_prefix}}_pressure.png")
        plt.close()
    except Exception as e:
        print(f"    ... failed to plot pressure: {{e}}")

    try:
        plt.figure()
        plt.plot(time_ps, data['Etot[eV]'], label='Total Energy', linestyle='-', linewidth=2)
        plt.xlabel("Time (ps)")
        plt.ylabel("Energy (eV)")
        plt.title(f"{{basename}} - Total Energy vs. Time")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"{{plot_prefix}}_total_energy.png")
        plt.close()
    except Exception as e:
        print(f"    ... failed to plot total energy: {{e}}")

    try:
        plt.figure()
        plt.plot(time_ps, data['Epot[eV]'], label='Potential Energy', linestyle='--')
        plt.xlabel("Time (ps)")
        plt.ylabel("Energy (eV)")
        plt.title(f"{{basename}} - Potential Energy vs. Time")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"{{plot_prefix}}_potential_energy.png")
        plt.close()
    except Exception as e:
        print(f"    ... failed to plot potential energy: {{e}}")

    try:
        plt.figure()
        plt.plot(time_ps, data['Ekin[eV]'], label='Kinetic Energy', linestyle=':')
        plt.xlabel("Time (ps)")
        plt.ylabel("Energy (eV)")
        plt.title(f"{{basename}} - Kinetic Energy vs. Time")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"{{plot_prefix}}_kinetic_energy.png")
        plt.close()
    except Exception as e:
        print(f"    ... failed to plot kinetic energy: {{e}}")

    try:
        plt.figure()
        plt.plot(time_ps, data['a[A]'], label='a (Å)')
        plt.plot(time_ps, data['b[A]'], label='b (Å)')
        plt.plot(time_ps, data['c[A]'], label='c (Å)')
        plt.ylabel("Lattice Length (Å)")
        plt.title(f"{{basename}} - Lattice Lengths vs. Time")
        plt.xlabel("Time (ps)")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"{{plot_prefix}}_lattice_lengths.png")
        plt.close()
    except Exception as e:
        print(f"    ... failed to plot lattice lengths: {{e}}")

    try:
        plt.figure()
        plt.plot(time_ps, data['alpha[deg]'], label='α (°)')
        plt.plot(time_ps, data['beta[deg]'], label='β (°)')
        plt.plot(time_ps, data['gamma[deg]'], label='γ (°)')
        plt.xlabel("Time (ps)")
        plt.ylabel("Lattice Angle (°)")
        plt.title(f"{{basename}} - Lattice Angles vs. Time")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"{{plot_prefix}}_lattice_angles.png")
        plt.close()
    except Exception as e:
        print(f"    ... failed to plot lattice angles: {{e}}")

    try:
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(15, 12))

        ax1.plot(time_ps, data['a_perc'], label='a (%)')
        ax1.plot(time_ps, data['b_perc'], label='b (%)')
        ax1.plot(time_ps, data['c_perc'], label='c (%)')
        ax1.set_ylabel("Lattice Length (% Change)")
        ax1.set_title(f"{{basename}} - Lattice Parameter % Change vs. Time")
        ax1.legend()
        ax1.grid(True, linestyle='--', alpha=0.6)

        ax2.plot(time_ps, data['alpha_perc'], label='α (%)')
        ax2.plot(time_ps, data['beta_perc'], label='β (%)')
        ax2.plot(time_ps, data['gamma_perc'], label='γ (%)')
        ax2.set_xlabel("Time (ps)")
        ax2.set_ylabel("Lattice Angle (% Change)")
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()
        plt.savefig(f"{{plot_prefix}}_lattice_perc_change.png")
        plt.close()
    except Exception as e:
        print(f"    ... failed to plot lattice percentage change: {{e}}")

    print(f"  ... plots saved to {{prefix}}_*.png")

def main():
    global md_params


{indented_calculator_setup} 

    if 'calculator' not in locals() or calculator is None:
        print("Calculator could not be initialized. Exiting.")
        exit()

    print("\\nSearching for structure files (*.cif, *.vasp, POSCAR*, *.xyz, *.extxyz)...")
    structure_files = glob.glob("*.cif") + glob.glob("*.vasp") + glob.glob("POSCAR*") + glob.glob("*.poscar") + glob.glob("*.xyz") + glob.glob("*.extxyz")

    if not structure_files:
        print("No structure files found. Please place .cif, .vasp/POSCAR or .xyz/.extxyz files in this directory.")
        exit()

    print(f"Found {{len(structure_files)}} structure(s): {{', '.join(structure_files)}}")

    os.makedirs("md_results", exist_ok=True)

    basenames_to_plot = []
    try:
        for f in structure_files:
            basename = os.path.splitext(os.path.basename(f))[0]
            basenames_to_plot.append(basename)

            try:
                print(f"\\n--- Reading structure from {{f}} ---")
                atoms = read(f)
                print(f"Read {{basename}}: {{atoms.get_chemical_formula()}} ({{len(atoms)}} atoms)")

                atoms.set_pbc(True)
                print(f"  ... Using provided cell with vectors (A): {{atoms.get_cell().lengths()}}")

                print("  ... Warming up calculator (JIT compilation)...")
                warmup_start = time.perf_counter()
                atoms.calc = calculator

                if is_mace_polar:
                    apply_polar_metadata(atoms, polar_settings)
                    print(f"      ... polar metadata applied for warmup "
                          f"(charge={{atoms.info['charge']}}, spin={{atoms.info['spin']}}, "
                          f"E_field={{atoms.info['external_field']}} V/Å)")

                if is_orbmol:
                    apply_orbmol_metadata(atoms, polar_settings)
                    print(f"      ... OrbMol metadata applied for warmup "
                          f"(charge={{atoms.info['charge']}}, spin={{atoms.info['spin']}})")

                _ = atoms.get_potential_energy()
                print("      ... energy graph compiled.")
                _ = atoms.get_forces()
                print("      ... forces graph compiled.")

                if 'NPT' in md_params['ensemble'] or pre_npt_enabled(md_params):
                    try:
                        _ = atoms.get_stress()
                        print("      ... stress graph compiled (for NPT).")
                    except Exception as e:
                        print(f"      ... warning: could not compile stress: {{e}}")

                warmup_end = time.perf_counter()
                print(f"  ... Calculator warmed up in {{warmup_end - warmup_start:.2f}}s")

                run_md_simulation(atoms, basename, calculator)

            except Exception as e:
                print(f"❌ FAILED: Error processing {{f}}: {{e}}")
                import traceback
                traceback.print_exc()

    except KeyboardInterrupt:
        print(f"\\n\\n*** KeyboardInterrupt detected. Stopping simulation run. ***")
        print("Proceeding to plot generation...")

    except Exception as e:
        print(f"\\n\\n*** An unexpected error occurred in main loop: {{e}} ***")

    finally:
        print("\\n--- Generating plots for all processed simulations ---")
        if not basenames_to_plot:
            print("No simulations were started, nothing to plot.")

        for basename in sorted(list(set(basenames_to_plot))):
            if pre_npt_enabled(md_params) and os.path.exists(f"{{PRE_NPT_DIR}}/md_{{basename}}_data.csv"):
                generate_plots(f"{{basename}} (NPT pre-equilibration)",
                               prefix=f"{{PRE_NPT_DIR}}/md_{{basename}}")
            generate_plots(basename)

        print("\\n--- All MD simulations and plotting complete ---")

if __name__ == "__main__":
    main()
"""
    return script_content.strip()
