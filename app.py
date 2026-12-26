# First statement in the file on purpose: TensorFlow reads its logging settings
# once, when it is imported, and GRACE (tensorpotential) imports it further down.
# Anything placed above this line risks pulling TF in before it is configured.
from helpers.quiet_tensorflow import configure_tf_logging, quiet_stderr
configure_tf_logging()
# A NEP-only environment (requirements/requirements-nep.txt) has no torch: NEP
# runs in GPUMD. A no-op stand-in then covers the torch housekeeping calls.
# Does nothing when torch is installed.
from helpers.optional_torch import TORCH_IS_STUB  # noqa: F401
# SevenNet imports the Unix-only fcntl; on Windows a stand-in is registered.
from helpers.windows_fcntl import FCNTL_IS_STAND_IN  # noqa: F401

from ase.constraints import FixAtoms, FixCartesian
import streamlit as st

from helpers.seo_metadata import SEO_TITLE as SEO_PAGE_TITLE
st.set_page_config(page_title=SEO_PAGE_TITLE, layout="wide", initial_sidebar_state="expanded")

import os
import pandas as pd
from datetime import datetime, date
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import threading
import copy
import queue
import time
import io
import zipfile
from pathlib import Path
from plotly.subplots import make_subplots
import psutil
import GPUtil
from collections import deque
import streamlit as st
import threading
import time
from ase.constraints import FixAtoms
from ase.io import read, write

#from helpers.phonons_help import *
#from phonon_calculator import calculate_phonons as calculate_phonons_pymatgen
from phonon_calculator import (
    calculate_phonons,
    render_phonon_results_tab,
    suggest_supercell_for_structure,
    create_phonon_data_export,
    extract_thermodynamics_at_temperatures,
    format_phonon_summary,
    extract_element_concentrations,
    get_common_elements,
    calculate_phase_diagram_data,
    find_stable_phases,
    create_phase_diagram_plot,
    create_concentration_heatmap,
    export_phase_diagram_data,
)

from helpers.generate_python_code import *
from helpers.phase_diagram import *
from helpers.monitor_resources import *
from helpers.mace_cards import *
from helpers.generate_python_code import *

from helpers.core_code_preview import generate_core_preview

from helpers.petmad_dos import (render_petmad_dos_panel, generate_petmad_dos_script,
                                 render_dos_script)

# ---------------------------------------------------------------------------
# Online / demo mode.
#
# When the environment variable MLIP_ONLINE_MODE is set to "1" (this is done by
# the thin launcher app_online.py), the app runs as a public online demo:
#   * structure upload is disabled,
#   * running simulations inside the interface is disabled,
#   * generating the standalone Python script stays fully available.
#
# It defaults to OFF, so running `streamlit run app.py` behaves exactly as
# before (no behavioural change for the local app).
# ---------------------------------------------------------------------------
ONLINE_MODE = os.environ.get("MLIP_ONLINE_MODE", "0") == "1"

# Description, keywords and structured data for search engines. Only the public
# online app is indexed, so the local app is left untouched.
if ONLINE_MODE:
    from helpers.seo_metadata import inject_seo_metadata
    inject_seo_metadata()

from helpers.nudge_elastic_band import (
    setup_neb_parameters_ui,
    run_neb_calculation,
    create_neb_trajectory_xyz,
    create_neb_plot,
    create_combined_neb_plot,
    export_neb_results,
    display_neb_results,
    render_neb_script_button,
)


from helpers.MD_settings import (
    setup_md_parameters_ui,
    run_md_simulation,
    create_md_trajectory_xyz,
    create_md_analysis_plots,
    export_md_results,
    create_npt_analysis_plots
)

from helpers.ga_optimization_module import (
    run_ga_optimization,
    setup_ga_parameters_ui,
    setup_substitution_ui,
    display_ga_results, display_ga_overview
)

from helpers.initial_settings import (
    setup_geometry_optimization_ui,
    display_optimization_info,
    DEFAULT_GEOMETRY_SETTINGS
)

from helpers.tensile_test import (
    setup_tensile_test_ui,
    run_tensile_test,
    create_stress_strain_plot,
    export_tensile_results
)

from helpers.generate_md_script import generate_md_python_script
from helpers.custom_model_paths import (
    SEVENNET_CUEQ_MODULE, SEVENNET_CUEQ_INSTALL,
    nequip_accelerators_for, nequip_accel_info,
)
from helpers.generate_md_sweep import generate_md_sweep_bash_script
from helpers.structure_preview import render_structure_preview

VIDEO_TUTORIALS = [
    ("Standalone Python script", "https://www.youtube.com/watch?v=w6hmvzC2J-8"),
    ("Calculations in the interface", "https://www.youtube.com/watch?v=xh98fQqKXaI"),
    ("Phonons", "https://www.youtube.com/watch?v=XG3N1fjijfA"),
    ("Molecular dynamics", "https://www.youtube.com/watch?v=dKhu1kIuGso"),
    ("Genetic algorithm for point defects", "https://www.youtube.com/watch?v=SXUsAsatyRQ"),
]
import helpers.quantum_espresso as qe
from helpers.quantum_espresso import (
    QE_FAMILY_NAME, QE_MODEL_KEY, QE_MODEL_VALUE, QE_DEFAULTS, QE_ENV_SETUP,
    is_qe_model, build_qe_calculator, set_active_qe_settings,
)
from helpers.dpa_models import (
    DPA_FAMILY_NAME, DPA_MODELS, DPA_ENV_SETUP,
    is_dpa_model, build_dpa_calculator, dpa_is_noncommercial,
    dpa_needs_charge_spin, set_active_dpa_settings, get_active_dpa_settings,
)
from helpers.alignn_models import (
    ALIGNN_FAMILY_NAME, ALIGNN_MODELS, ALIGNN_ENV_SETUP,
    is_alignn_model, build_alignn_calculator,
)
from helpers.prophet_models import (
    PROPHET_FAMILY_NAME, PROPHET_MODELS, PROPHET_ENV_SETUP,
    is_prophet_model, build_prophet_calculator, prophet_is_spin_model,
    set_active_prophet_spins, get_active_prophet_spins, describe_prophet_spins,
)
from helpers.turbomace_engine import (
    set_active_turbomace, turbomace_from_mace, TURBOMACE_PIP, TURBOMACE_REQUIREMENTS,
)
from helpers.hyff_models import (
    HYFF_FAMILY_NAME, HYFF_MODELS, HYFF_ENV_SETUP, HYFF_PIP,
    is_hyff_model, build_hyff_calculator, hyff_is_molecular,
    set_active_hyff_settings, get_active_hyff_settings,
)
from helpers.nep_models import (
    NEP_FAMILY_NAME, NEP_MODELS, NEP_ENV_SETUP, NEP_PRETRAINED,
    is_nep_model, nep_is_custom, nep_model_id, build_nep_calculator,
    set_active_nep_settings, get_active_nep_settings,
    nep_native_relax_supported, generate_gpumd_relax_script, run_gpumd_md_in_app,
)
from helpers.umof_models import (
    UMOF_MODELS, is_umof_model, build_umof_calculator, umof_checkpoint_name,
)
from helpers.mace_mdp import (
    MDP_MODEL_KEY, MDP_MODEL_VALUE, MDP_CALC_TYPE, MDP_ELEMENTS,
    is_mdp_model, mdp_unsupported_elements, build_mdp_calculator, mdp_runtime,
)
from helpers.uma_models import (
    UMA_FAMILY_NAME, UMA_MODELS, UMA_ENV_SETUP,
    is_uma_model, setup_uma_ui, set_active_uma_settings, uma_repo_id,
)
from helpers.sevennet_dispersion import (
    setup_sevennet_d3_ui, set_active_sevennet_d3_settings,
    attach_sevennet_d3, sevennet_d3_enabled, sevennet_d3_summary,
)
from helpers.postprocessing_scripts import render_postprocessing_panel
from helpers.birch_murnaghan_eos import (
    setup_eos_ui,
    display_eos_info,
    run_eos_calculation,
    render_eos_results,
    generate_eos_script,
)

import py3Dmol
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from ase.io import read, write
from ase import Atoms

try:
    from ase.optimize import (
        BFGS, LBFGS, FIRE, FIRE2,
        BFGSLineSearch, LBFGSLineSearch,
        GoodOldQuasiNewton, MDMin, GPMin,
        CellAwareBFGS
    )
    from ase.optimize.sciopt import SciPyFminBFGS, SciPyFminCG
    from ase.constraints import FixAtoms
    from ase.filters import ExpCellFilter, UnitCellFilter
    try:
        # FrechetCellFilter (ASE >= 3.23) supersedes the deprecated ExpCellFilter:
        # it gives consistent cell gradients and converges better. Fall back to
        # ExpCellFilter on older ASE.
        from ase.filters import FrechetCellFilter
    except ImportError:
        FrechetCellFilter = ExpCellFilter
    from ase.stress import voigt_6_to_full_3x3_stress
    from helpers.fix_angles_filter import FixAnglesCellFilter

    CELL_OPT_AVAILABLE = True
except ImportError:
    CELL_OPT_AVAILABLE = False

MACE_IMPORT_METHOD = None
MACE_AVAILABLE = False
MACE_OFF_AVAILABLE = False

import numpy as np
from ase.phonons import Phonons
from ase.data import chemical_symbols as ase_chemical_symbols
from ase.dft.kpoints import bandpath
import json
import shutil


MACE_POLAR_AVAILABLE = False
try:
    from mace.calculators import mace_polar
    MACE_POLAR_AVAILABLE = True
except ImportError:
    pass

try:
    from ase.eos import EquationOfState
    from ase.build import bulk

    ELASTIC_AVAILABLE = True
except ImportError:
    ELASTIC_AVAILABLE = False

try:
    from upet.calculator import UPETCalculator
    UPET_AVAILABLE = True
except ImportError:
    UPET_AVAILABLE = False

try:
    # quiet_stderr, not just the env vars: the remaining lines come from absl in
    # TF's C++ layer and are written straight to fd 2.
    with quiet_stderr():
        from tensorpotential.calculator.foundation_models import grace_fm
    GRACE_AVAILABLE = True
except ImportError:
    GRACE_AVAILABLE = False

# Probed rather than imported: fairchem pulls in ray/torchtnt and is only ever
# used by the generated standalone scripts, never inside this process.
try:
    import importlib.util as _uma_ilu
    UMA_AVAILABLE = _uma_ilu.find_spec("fairchem.core") is not None
except Exception:
    UMA_AVAILABLE = False

try:
    from alignn.ff.ff import AlignnAtomwiseCalculator, default_path
    ALIGNN_AVAILABLE = True
except ImportError:
    ALIGNN_AVAILABLE = False

try:
    import prophet  # noqa: F401
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

try:
    import hyff.calculator  # noqa: F401
    HYFF_AVAILABLE = True
except Exception:  # ImportError, or a CUDA/triton stack that fails on import
    HYFF_AVAILABLE = False

def gpumd_available(command=None):
    """Whether the GPUMD executable that runs NEP models can be found."""
    try:
        from helpers.nep_runtime import resolve_gpumd_command
        resolve_gpumd_command(command)
        return True
    except Exception:
        return False


GPUMD_AVAILABLE = gpumd_available()

try:
    from pet_mad.calculator import PETMADCalculator
    PETMAD_AVAILABLE = True
except ImportError:
    PETMAD_AVAILABLE = False

try:
    from deepmd.calculator import DP
    DEEPMD_AVAILABLE = True
except ImportError:
    DEEPMD_AVAILABLE = False

import torch

SETTINGS_FILE = "default_settings.json"
CUSTOM_KPATHS_FILE = "custom_kpaths.json"

# How many decimals the energy is logged with. An MLIP is not accurate anywhere
# near six decimals, so it keeps the short field; a DFT run asked to converge to
# 1e-8 Ry (1.4e-7 eV) moves only in digits a six-decimal field cannot show, and
# the log then looks frozen while the SCF is in fact still coming down.
ENERGY_DECIMALS = 6
ENERGY_DECIMALS_DFT = 10


def energy_decimals_for(is_dft):
    return ENERGY_DECIMALS_DFT if is_dft else ENERGY_DECIMALS


def load_custom_kpaths():
    """Load user-saved phonon k-paths from ``CUSTOM_KPATHS_FILE``.

    Returns a dict mapping path name → {"system": str|None, "segments": list}.
    Tolerates the legacy bare-list format (entries written before the
    crystal-system selector was added). Bad files become {} silently."""
    if not os.path.exists(CUSTOM_KPATHS_FILE):
        return {}
    try:
        with open(CUSTOM_KPATHS_FILE, "r") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        cleaned = {}
        for name, entry in data.items():
            if isinstance(entry, list):
                segs = entry
                system = None
            elif isinstance(entry, dict):
                segs = entry.get("segments", [])
                system = entry.get("system")
            else:
                continue
            if not isinstance(segs, list) or not segs:
                continue
            cleaned[str(name)] = {
                "system": str(system) if system else None,
                "segments": [dict(s) for s in segs if isinstance(s, dict)],
            }
        return cleaned
    except Exception:
        return {}


def save_custom_kpaths(paths_dict):
    """Persist the custom-paths dict to disk. Returns (True, None) or
    (False, error_message)."""
    try:
        with open(CUSTOM_KPATHS_FILE, "w") as f:
            json.dump(paths_dict, f, indent=2, ensure_ascii=False)
        return True, None
    except Exception as e:
        return False, str(e)


DEFAULT_SETTINGS = {
    'thread_count': 1,
    'selected_model': "MACE-MH-1 (Multi-head Foundation) - Non-linear ⭐",
    'selected_family': "MACE",
    'device': "cpu",
    'dtype': "float64",
    'custom_upet_path': "",
    'geometry_optimization': DEFAULT_GEOMETRY_SETTINGS,
'tensile_test': {  # Add this
        'strain_direction': 0,  # x-axis
        'strain_rate': 0.1,
        'max_strain': 10.0,
        'temperature': 300,
        'timestep': 1.0,
        'friction': 0.01,
        'equilibration_steps': 200,
        'sample_interval': 10,
        'relax_between_strain': False,
        'relax_steps': 100,
        'use_npt_transverse': False,
        'bulk_modulus': 110.0
    }
}

def render_mdp_results(mdp_result_list):
    """Results-tab section for MACE-MDP: summary table, one structure in detail,
    and CSV/JSON downloads."""
    st.markdown("---")
    st.subheader("MACE-MDP — Dipole Moment & Polarizability")

    rows = []
    for r in mdp_result_list:
        p = r['mdp_results']
        a = p['polarizability_A3']
        rows.append({
            'Structure': r['name'],
            'Formula': p['formula'],
            '|μ| (D)': p['dipole_norm_D'],
            'μx (D)': p['dipole_D'][0], 'μy (D)': p['dipole_D'][1], 'μz (D)': p['dipole_D'][2],
            'α_iso (Å³)': p['polarizability_iso_A3'],
            'Δα (Å³)': p['polarizability_anisotropy_A3'],
            'αxx (Å³)': a[0][0], 'αyy (Å³)': a[1][1], 'αzz (Å³)': a[2][2],
            'Σq (e)': p['charge_sum_e'],
        })
    df = pd.DataFrame(rows)
    st.dataframe(df.style.format({c: "{:.4f}" for c in df.columns
                                  if c not in ('Structure', 'Formula')}),
                 width='stretch', hide_index=True)

    if len(mdp_result_list) == 1:
        sel = mdp_result_list[0]
    else:
        names = [r['name'] for r in mdp_result_list]
        pick = st.selectbox("Select structure for details:", names, key="mdp_sel")
        sel = next(r for r in mdp_result_list if r['name'] == pick)
    p = sel['mdp_results']

    c1, c2, c3 = st.columns(3)
    c1.metric("Dipole |μ|", f"{p['dipole_norm_D']:.4f} D",
              help=f"{p['dipole_norm_eA']:.4f} e·Å")
    c2.metric("Isotropic α", f"{p['polarizability_iso_A3']:.4f} Å³",
              help="Tr(α)/3, as α/4πε₀")
    c3.metric("Anisotropy Δα", f"{p['polarizability_anisotropy_A3']:.4f} Å³")

    t1, t2 = st.columns(2)
    with t1:
        st.write("**Polarizability tensor α (Å³)**")
        st.dataframe(pd.DataFrame(p['polarizability_A3'], index=['x', 'y', 'z'],
                                  columns=['x', 'y', 'z']).style.format("{:.4f}"),
                     width='stretch')
        st.caption("Principal values (Å³): "
                   + ", ".join(f"{v:.4f}" for v in p['polarizability_eigenvalues_A3']))
    with t2:
        st.write("**Model charges (e)**")
        st.dataframe(pd.DataFrame({
            'Atom Index': list(range(p['n_atoms'])),
            'Element': p['symbols'],
            'Charge (e)': p['charges_e'],
        }).style.format({'Charge (e)': "{:.4f}"}), width='stretch', hide_index=True,
            height=min(35 * (p['n_atoms'] + 1) + 3, 400))

    st.caption(
        "ℹ️ MACE-MDP builds the dipole mainly from per-atom dipole vectors; the model "
        "charges add only a small Σqᵢrᵢ correction and are **not** chemical partial "
        "charges. The dipole of a charged or periodic system depends on the origin and cell, "
        "so it is only meaningful for neutral, isolated molecules. MACE-MDP was "
        "trained for organic molecules; values are reported in Debye and Å³ "
        "(model units: e·Å and e·Å²/V)."
    )

    d1, d2 = st.columns(2)
    d1.download_button("📥 Download summary (CSV)", df.to_csv(index=False),
                       file_name="mdp_summary.csv", mime="text/csv", key="mdp_dl_csv")
    d2.download_button("📥 Download all results (JSON)",
                       json.dumps({r['name']: r['mdp_results'] for r in mdp_result_list},
                                  indent=2),
                       file_name="mdp_results.json", mime="application/json",
                       key="mdp_dl_json")


def extract_polar_results(atoms, calculator, log_queue, structure_name):
    """Extract MACE-POLAR-1 specific outputs after a singlepoint."""
    try:
        log_queue.put(f"  Extracting MACE-POLAR-1 outputs for {structure_name}...")

        # Use atoms.calc.results — guaranteed to be the last computed state
        res = atoms.calc.results if (hasattr(atoms, 'calc') and atoms.calc is not None) \
              else calculator.results

        dipole   = res.get("dipole")
        charges  = res.get("charges")
        rho      = res.get("density_coefficients")
        rho_spin = res.get("spin_charge_density")

        if dipole is not None:
            dipole = np.array(dipole)
            mu_norm = float(np.linalg.norm(dipole))
            mu_D    = mu_norm * 4.803
            log_queue.put(
                f"  Dipole: ({dipole[0]:.4f}, {dipole[1]:.4f}, {dipole[2]:.4f}) eÅ"
                f"  |  |μ| = {mu_norm:.4f} eÅ = {mu_D:.4f} D"
            )
        else:
            log_queue.put("  ⚠️ No dipole in results — check model version")

        if charges is not None:
            charges = np.array(charges)
            log_queue.put(
                f"  Charges: min={charges.min():.4f} e, "
                f"max={charges.max():.4f} e, "
                f"sum={charges.sum():.4f} e"
            )
        else:
            log_queue.put("  ⚠️ No per-atom charges in results")

        if rho_spin is not None:
            log_queue.put(f"  Spin density coefficients shape: {np.array(rho_spin).shape}")
        else:
            log_queue.put("  ℹ️ No spin density (spin=1, non-polarised run)")

        return {
            "success":              True,
            "dipole":               dipole.tolist()            if dipole   is not None else None,
            "charges":              charges.tolist()           if charges  is not None else None,
            "density_coefficients": np.array(rho).tolist()    if rho      is not None else None,
            "spin_charge_density":  np.array(rho_spin).tolist()if rho_spin is not None else None,
        }
    except Exception as e:
        import traceback
        log_queue.put(f"  ⚠️ Polar output extraction failed: {e}")
        log_queue.put(traceback.format_exc())
        return {"success": False, "error": str(e)}

def extract_orbmol_results(atoms, calculator, log_queue, structure_name):
    """Extract OrbMol-v2 per-atom latent charges (captured via forward hook)."""
    try:
        res = atoms.calc.results if (hasattr(atoms, 'calc') and atoms.calc is not None) \
            else calculator.results
        charges = res.get('latent_charges')
        if charges is None:
            return {'success': False, 'error': 'latent_charges not captured (model has no LatentChargeHead?)'}
        charges = np.array(charges).reshape(-1)
        log_queue.put(
            f"  OrbMol latent charges: min={charges.min():.4f} e, "
            f"max={charges.max():.4f} e, sum={charges.sum():.4f} e"
        )
        return {
            'success': True,
            'charges': charges.tolist(),
            'charge_min': float(charges.min()),
            'charge_max': float(charges.max()),
            'charge_sum': float(charges.sum()),
        }
    except Exception as e:
        log_queue.put(f"  ⚠️ OrbMol charge extraction failed: {e}")
        return {'success': False, 'error': str(e)}


def extract_orb_confidence(atoms, calculator, log_queue, structure_name):
    try:
        log_queue.put(f"Extracting ORB-v3 confidence for {structure_name}...")

        if 'confidence' not in calculator.results:
            log_queue.put(f"  ⚠️ No confidence data - not an ORB-v3 model or forces not yet calculated")
            return {'success': False, 'error': 'Confidence not available'}

        confidences = calculator.results["confidence"]  # Shape: (num_atoms, 50)

        predicted_bin_per_atom = np.argmax(confidences, axis=-1)

        bin_width = 0.4 / 50  # 0.008 Å per bin
        per_atom_predicted_mae = predicted_bin_per_atom * bin_width

        mean_predicted_mae = float(np.mean(per_atom_predicted_mae))
        max_predicted_mae = float(np.max(per_atom_predicted_mae))


        confidence_score = 1.0 / (1.0 + mean_predicted_mae / 0.1)

        high_uncertainty_threshold = 0.1
        high_uncertainty_atoms = np.where(per_atom_predicted_mae > high_uncertainty_threshold)[0].tolist()

        log_queue.put(f"  Mean predicted MAE: {mean_predicted_mae:.4f} Å")
        log_queue.put(f"  Max predicted MAE: {max_predicted_mae:.4f} Å")
        log_queue.put(f"  Confidence score: {confidence_score:.4f}")
        log_queue.put(f"  High uncertainty atoms: {len(high_uncertainty_atoms)}/{len(atoms)}")

        return {
            'success': True,
            'per_atom_confidence_bins': predicted_bin_per_atom.tolist(),
            'per_atom_predicted_mae': per_atom_predicted_mae.tolist(),
            'confidence_distribution': confidences.tolist(),  # Full distribution
            'mean_predicted_mae': mean_predicted_mae,
            'max_predicted_mae': max_predicted_mae,
            'confidence_score': float(confidence_score),
            'high_uncertainty_atoms': high_uncertainty_atoms,
            'method': 'ORB-v3 built-in confidence head'
        }

    except Exception as e:
        log_queue.put(f"❌ Failed to extract ORB confidence for {structure_name}: {str(e)}")
        return {'success': False, 'error': str(e)}

def load_default_settings():
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, 'r') as f:
                settings = json.load(f)
        except:
            settings = DEFAULT_SETTINGS.copy()
    else:
        settings = DEFAULT_SETTINGS.copy()

    # In the online/demo version, force the server-friendly defaults and
    # ignore whatever is persisted on disk (saving is disabled online anyway).
    if ONLINE_MODE:
        settings['device'] = "cuda"
        settings['dtype'] = "float32"
        settings['thread_count'] = 4

    return settings


def save_default_settings(settings):
    try:
        with open(SETTINGS_FILE, 'w') as f:
            json.dump(settings, f)
        return True
    except:
        return False


PAGEVIEWS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pageviews.json")


def record_and_get_pageviews():
    """Count one page view per user session and return daily view statistics.

    Views are stored in a small JSON file keyed by date. Each browser session is
    counted only once (tracked via st.session_state). Note: on Streamlit Community
    Cloud the filesystem is ephemeral, so counts reset when the app reboots.
    """
    today = date.today().isoformat()

    try:
        with open(PAGEVIEWS_FILE, "r") as f:
            counts = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        counts = {}

    if not st.session_state.get("_pageview_counted", False):
        counts[today] = counts.get(today, 0) + 1
        try:
            with open(PAGEVIEWS_FILE, "w") as f:
                json.dump(counts, f)
            st.session_state["_pageview_counted"] = True
        except OSError:
            pass

    today_views = counts.get(today, 0)
    # Show up to the three most recent finished days (dates before today) that
    # have recorded views. If there are none yet, nothing extra is shown.
    finished = sorted(d for d in counts if d < today)[-3:]
    previous_days = [
        (f"{date.fromisoformat(d).day}.{date.fromisoformat(d).month}", counts[d])
        for d in finished
    ]
    return today_views, previous_days

if 'core_preview_code' not in st.session_state:
    st.session_state.core_preview_code = None

if 'default_settings' not in st.session_state:
    st.session_state.default_settings = load_default_settings()

if 'thread_count' not in st.session_state:
    st.session_state.thread_count = st.session_state.default_settings['thread_count']

os.environ['OMP_NUM_THREADS'] = str(st.session_state.thread_count)
torch.set_num_threads(st.session_state.thread_count)

# os.environ['OMP_NUM_THREADS'] = '8'
# torch.set_num_threads(8)
import json

# Settings files
THREAD_COUNT_FILE = "thread_count.txt"
SETTINGS_FILE = "default_settings.json"

if 'default_settings' not in st.session_state:
    st.session_state.default_settings = load_default_settings()

if 'thread_count' not in st.session_state:
    st.session_state.thread_count = st.session_state.default_settings['thread_count']

os.environ['OMP_NUM_THREADS'] = str(st.session_state.thread_count)
torch.set_num_threads(st.session_state.thread_count)

if 'md_trajectories' not in st.session_state:
    st.session_state.md_trajectories = {}
if 'current_md_info' not in st.session_state:
    st.session_state.current_md_info = {}

if 'thread_count' not in st.session_state:
    st.session_state.thread_count = default_thread_count

if 'structures_locked' not in st.session_state:
    st.session_state.structures_locked = False
if 'uploaded_files_processed' not in st.session_state:
    st.session_state.uploaded_files_processed = False
if 'pending_structures' not in st.session_state:
    st.session_state.pending_structures = {}
if 'computation_times' not in st.session_state:
    st.session_state.computation_times = {}
if 'structure_start_times' not in st.session_state:
    st.session_state.structure_start_times = {}
if 'total_calculation_start_time' not in st.session_state:
    st.session_state.total_calculation_start_time = None
if 'results_backup_file' not in st.session_state:
    st.session_state.results_backup_file = None

if 'ga_progress_info' not in st.session_state:
    st.session_state.ga_progress_info = {}
if 'ga_structure_timings' not in st.session_state:
    st.session_state.ga_structure_timings = []

if 'last_ga_progress_update' not in st.session_state:
    st.session_state.last_ga_progress_update = 0

if 'current_tensile_info' not in st.session_state:
    st.session_state.current_tensile_info = {}

st.markdown("""
    <style>
    div.stButton > button[kind="primary"],
    div.stButton button[data-testid="stBaseButton-primary"] {
        background-color: #0099ff; color: white; font-size: 16px; font-weight: bold;
        padding: 0.5em 1em; border: none; border-radius: 5px; height: 3em; width: 100%;
    }
    div.stButton > button[kind="primary"]:active,
    div.stButton > button[kind="primary"]:focus,
    div.stButton button[data-testid="stBaseButton-primary"]:active,
    div.stButton button[data-testid="stBaseButton-primary"]:focus {
        background-color: #007acc !important; color: white !important; box-shadow: none !important;
    }

    div.stButton > button[kind="secondary"],
    div.stButton button[data-testid="stBaseButton-secondary"] {
        background-color: #dc3545; color: white; font-size: 16px; font-weight: bold;
        padding: 0.5em 1em; border: none; border-radius: 5px; height: 3em; width: 100%;
    }
    div.stButton > button[kind="secondary"]:active,
    div.stButton > button[kind="secondary"]:focus,
    div.stButton button[data-testid="stBaseButton-secondary"]:active,
    div.stButton button[data-testid="stBaseButton-secondary"]:focus {
        background-color: #c82333 !important; color: white !important; box-shadow: none !important;
    }

    div.stButton > button[kind="tertiary"],
    div.stButton button[data-testid="stBaseButton-tertiary"] {
        background-color: #6f42c1; color: white; font-size: 16px; font-weight: bold;
        padding: 0.5em 1em; border: none; border-radius: 5px; height: 3em; width: 100%;
    }
    div.stButton > button[kind="tertiary"]:active,
    div.stButton > button[kind="tertiary"]:focus,
    div.stButton button[data-testid="stBaseButton-tertiary"]:active,
    div.stButton button[data-testid="stBaseButton-tertiary"]:focus {
        background-color: #5a2d91 !important; color: white !important; box-shadow: none !important;
    }

    div[data-testid="stDataFrameContainer"] table td,
    div[data-testid="stDataFrame"] table td { font-size: 16px !important; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stDecoration"] {display: none;}
    [data-testid="stToolbarActions"] {display: none;}
    [data-testid="stStatusWidget"] {display: none;}
    /* keep the sidebar open/close control usable */
    [data-testid="stSidebarCollapsedControl"] {visibility: visible !important; display: block !important;}
    [data-testid="collapsedControl"] {visibility: visible !important; display: block !important;}
    [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"]
        {visibility: visible !important; display: block !important;}
    </style>
""", unsafe_allow_html=True)

# Monitor CPU, GPU, RAM — hidden in the online/demo version, where it makes no
# sense (the user is not running simulations on the server).
if not ONLINE_MODE:
    display_system_monitoring_detailed()


def estimate_phonon_supercell(atoms, target_min_length=15.0, max_supercell=4, log_queue=None):
    cell = atoms.get_cell()
    cell_lengths = np.linalg.norm(cell, axis=1)  # |a|, |b|, |c|

    if log_queue:
        log_queue.put(
            f"  Unit cell lengths: a={cell_lengths[0]:.3f} Å, b={cell_lengths[1]:.3f} Å, c={cell_lengths[2]:.3f} Å")
    supercell_multipliers = []
    for length in cell_lengths:
        multiplier = max(1, int(np.ceil(target_min_length / length)))
        multiplier = min(multiplier, max_supercell)
        supercell_multipliers.append(multiplier)
    num_atoms = len(atoms)

    if num_atoms < 5:
        supercell_multipliers = [min(max_supercell, max(2, m)) for m in supercell_multipliers]

    elif num_atoms > 50:
        supercell_multipliers = [max(1, min(2, m)) for m in supercell_multipliers]

    supercell_multipliers = [max(1, m) for m in supercell_multipliers]

    supercell_size = tuple(supercell_multipliers)
    total_atoms_in_supercell = num_atoms * np.prod(supercell_size)

    if log_queue:
        log_queue.put(f"  Estimated supercell: {supercell_size}")
        log_queue.put(
            f"  Supercell lengths: {cell_lengths[0] * supercell_size[0]:.1f} × {cell_lengths[1] * supercell_size[1]:.1f} × {cell_lengths[2] * supercell_size[2]:.1f} Å")
        log_queue.put(f"  Total atoms in supercell: {total_atoms_in_supercell}")

        if total_atoms_in_supercell > 500:
            log_queue.put(f"  ⚠️ Warning: Large supercell ({total_atoms_in_supercell} atoms) - calculation may be slow")

    return supercell_size


def wrap_positions_in_cell(atoms):
    wrapped_atoms = atoms.copy()
    fractional_coords = wrapped_atoms.get_scaled_positions()
    wrapped_fractional = fractional_coords % 1.0
    wrapped_atoms.set_scaled_positions(wrapped_fractional)

    return wrapped_atoms


def load_structure(file):
    try:
        file_content = file.read()
        file.seek(0)

        with open(file.name, "wb") as f:
            f.write(file_content)

        filename = file.name.lower()

        if filename.endswith(".vasp") or filename.endswith("poscar") or filename.endswith("contcar"):
            atoms = read(file.name, format='vasp')

            selective_dynamics = None
            constraints = []

            with open(file.name, 'r') as f:
                lines = f.readlines()

            selective_line_idx = None
            for i, line in enumerate(lines):
                if line.strip().lower().startswith('selective'):
                    selective_line_idx = i
                    break

            if selective_line_idx is not None:
                coord_start = selective_line_idx + 2

                fixed_indices = []
                cartesian_constraints = []

                for i, line in enumerate(lines[coord_start:]):
                    if line.strip() == '' or line.startswith('#'):
                        break

                    parts = line.split()
                    if len(parts) >= 6:
                        fx, fy, fz = parts[3:6]

                        fix_x = fx.upper() == 'F'
                        fix_y = fy.upper() == 'F'
                        fix_z = fz.upper() == 'F'

                        if fix_x and fix_y and fix_z:
                            fixed_indices.append(i)
                        elif fix_x or fix_y or fix_z:
                            mask = [fix_x, fix_y, fix_z]
                            cartesian_constraints.append((i, mask))

                if fixed_indices:
                    constraints.append(FixAtoms(indices=fixed_indices))

                for atom_idx, mask in cartesian_constraints:
                    constraints.append(FixCartesian(atom_idx, mask))

                if constraints:
                    atoms.set_constraint(constraints)

            from pymatgen.io.ase import AseAtomsAdaptor
            mg_structure = AseAtomsAdaptor.get_structure(atoms)

            if constraints:
                mg_structure.constraints_info = constraints

        else:
            atoms = read(file.name)

            constraints_info = None
            if hasattr(atoms, 'constraints') and atoms.constraints:
                constraints_info = atoms.constraints

            from pymatgen.io.ase import AseAtomsAdaptor
            mg_structure = AseAtomsAdaptor.get_structure(atoms)

            if constraints_info:
                mg_structure.constraints_info = constraints_info

        if os.path.exists(file.name):
            os.remove(file.name)

        return mg_structure

    except Exception as e:
        st.error(f"Failed to parse {file.name}: {e}")
        if os.path.exists(file.name):
            os.remove(file.name)
        raise e


def ase_to_pymatgen_wrapped(atoms):
    wrapped_atoms = wrap_positions_in_cell(atoms)
    structure = Structure(
        lattice=wrapped_atoms.cell[:],
        species=[atom.symbol for atom in wrapped_atoms],
        coords=wrapped_atoms.positions,
        coords_are_cartesian=True
    )

    return structure


def create_wrapped_poscar_content(structure):
    wrapped_structure = structure.copy()
    frac_coords = wrapped_structure.frac_coords
    wrapped_frac_coords = frac_coords % 1.0
    wrapped_structure = Structure(
        lattice=wrapped_structure.lattice,
        species=wrapped_structure.species,
        coords=wrapped_frac_coords,
        coords_are_cartesian=False
    )

    return wrapped_structure.to(fmt="poscar")

def calculate_elastic_properties(atoms, calculator, elastic_params, log_queue, structure_name):
    try:
        log_queue.put(f"Starting elastic tensor calculation for {structure_name}")
        atoms.calc = calculator

        forces = atoms.get_forces()
        max_force = np.max(np.linalg.norm(forces, axis=1))
        if max_force > 0.05:
            log_queue.put(
                f"  ⚠️ Warning: max force = {max_force:.4f} eV/Å "
                f"— structure may not be well relaxed. "
                f"Elastic constants may be inaccurate."
            )

        E0 = atoms.get_potential_energy()
        volume = atoms.get_volume()
        log_queue.put(f"  Equilibrium energy: {E0:.6f} eV, Volume: {volume:.4f} Å³")

        eV_to_GPa = 160.21766208

        use_multi_strain = elastic_params.get('use_multi_strain', True)
        if use_multi_strain and elastic_params.get('strain_magnitudes'):
            strain_magnitudes = elastic_params['strain_magnitudes']
            log_queue.put(
                f"  Strain sampling: linear fit over "
                f"{strain_magnitudes}"
            )
        else:
            delta = elastic_params.get('strain_magnitude', 0.01)
            strain_magnitudes = [-delta, +delta]
            log_queue.put(f"  Strain sampling: central difference ±{delta}")

        ionic_relax = elastic_params.get('ionic_relax_after_strain', True)
        ionic_fmax  = elastic_params.get('ionic_relax_fmax', 0.01)
        ionic_steps = elastic_params.get('ionic_relax_steps', 50)
        ionic_opt   = elastic_params.get('ionic_relax_optimizer', 'LBFGS')
        ionic_log_interval = elastic_params.get('ionic_relax_log_interval', 1)

        if ionic_relax:
            log_queue.put(
                f"  Ionic relaxation: ON "
                f"(fmax={ionic_fmax} eV/Å, max {ionic_steps} steps, {ionic_opt})"
            )
        else:
            log_queue.put(
                f"  Ionic relaxation: OFF — "
                f"results may be less accurate for multi-atom cells"
            )

        n_atoms = len(atoms)
        if n_atoms > 1 and not ionic_relax:
            log_queue.put(
                f"  ⚠️ {n_atoms}-atom cell without ionic relaxation — "
                f"consider enabling it for accurate off-diagonal constants"
            )

        original_cell      = atoms.get_cell().copy()
        original_positions = atoms.get_positions().copy()

        def voigt_strain_tensor(voigt_idx, delta):
            e = np.zeros((3, 3))
            if voigt_idx == 0:    e[0, 0] = delta
            elif voigt_idx == 1:  e[1, 1] = delta
            elif voigt_idx == 2:  e[2, 2] = delta
            elif voigt_idx == 3:  e[1, 2] = e[2, 1] = delta / 2
            elif voigt_idx == 4:  e[0, 2] = e[2, 0] = delta / 2
            elif voigt_idx == 5:  e[0, 1] = e[1, 0] = delta / 2
            return e

        def relax_ions(atoms, fmax, max_steps, opt_name,
                       log_queue=None, label="", log_interval=1):
            if opt_name == 'FIRE':
                from ase.optimize import FIRE
                opt = FIRE(atoms, logfile=None)
            elif opt_name == 'FIRE2':
                from ase.optimize import FIRE2
                opt = FIRE2(atoms, logfile=None)
            elif opt_name == 'BFGS':
                from ase.optimize import BFGS
                opt = BFGS(atoms, logfile=None)
            else:
                from ase.optimize import LBFGS
                opt = LBFGS(atoms, logfile=None)

            step_counter = [0]

            def observer():
                step_counter[0] += 1
                if step_counter[0] % log_interval == 0:
                    current_forces = atoms.get_forces()
                    current_fmax = float(np.max(np.linalg.norm(current_forces, axis=1)))
                    if log_queue is not None:
                        log_queue.put(
                            f"        {label}ionic step {step_counter[0]:3d}: "
                            f"fmax = {current_fmax:.6f} eV/Å"
                            + (" ✅" if current_fmax <= fmax else "")
                        )

            opt.attach(observer, interval=1)
            opt.run(fmax=fmax, steps=max_steps)

            final_fmax = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
            converged = final_fmax <= fmax
            return opt.nsteps, final_fmax, converged

        def apply_strain(atoms, original_cell, original_positions, voigt_idx, delta):
            e = voigt_strain_tensor(voigt_idx, delta)
            T = np.eye(3) + e
            new_cell = np.dot(T, original_cell.T).T
            atoms.set_cell(new_cell, scale_atoms=False)
            atoms.set_positions(np.dot(T, original_positions.T).T)

        def restore(atoms, original_cell, original_positions, calculator):
            atoms.set_cell(original_cell, scale_atoms=False)
            atoms.set_positions(original_positions)
            atoms.calc = calculator

        C = np.zeros((6, 6))
        n_total = 6 * len(strain_magnitudes)
        calc_idx = 0
        voigt_names = ['xx', 'yy', 'zz', 'yz', 'xz', 'xy']

        log_queue.put(
            f"  Computing elastic tensor: "
            f"6 strain components × {len(strain_magnitudes)} magnitudes "
            f"= {n_total} deformed structures..."
        )

        for j in range(6):
            stresses_j = []
            deltas_j   = []

            for delta in strain_magnitudes:
                calc_idx += 1
                log_queue.put(
                    f"    [{calc_idx}/{n_total}] "
                    f"ε_{voigt_names[j]} = {delta:+.4f}"
                )

                apply_strain(atoms, original_cell, original_positions, j, delta)
                atoms.calc = calculator

                if ionic_relax and n_atoms > 1:
                    label = f"ε_{voigt_names[j]}={delta:+.4f} "
                    steps_taken, fmax_after, converged = relax_ions(
                        atoms,
                        ionic_fmax,
                        ionic_steps,
                        ionic_opt,
                        log_queue=log_queue,
                        label=label,
                        log_interval=ionic_log_interval
                    )

                    atoms.calc = calculator

                sigma = atoms.get_stress(voigt=True)
                stresses_j.append(sigma)
                deltas_j.append(delta)

                restore(atoms, original_cell, original_positions, calculator)

            stresses_array = np.array(stresses_j)
            deltas_array   = np.array(deltas_j)

            if len(deltas_j) >= 3:
                for i in range(6):
                    slope, _ = np.polyfit(deltas_array, stresses_array[:, i], 1)
                    C[i, j]  = slope * eV_to_GPa

                residuals = []
                for i in range(6):
                    fitted = np.polyval(
                        np.polyfit(deltas_array, stresses_array[:, i], 1),
                        deltas_array
                    )
                    residuals.append(np.max(np.abs(stresses_array[:, i] - fitted)))
                max_residual_GPa = max(residuals) * eV_to_GPa
                if max_residual_GPa > 1.0:
                    log_queue.put(
                        f"    ⚠️ Non-linear stress response for ε_{voigt_names[j]}: "
                        f"max residual = {max_residual_GPa:.2f} GPa "
                        f"(consider smaller strain magnitude)"
                    )
            else:
                for i in range(6):
                    C[i, j] = (
                        (stresses_j[1][i] - stresses_j[0][i])
                        / (deltas_j[1] - deltas_j[0])
                        * eV_to_GPa
                    )

        asymmetry = float(np.max(np.abs(C - C.T)))
        C_GPa = (C + C.T) / 2.0
        log_queue.put(f"  Max asymmetry |C_ij - C_ji|: {asymmetry:.3f} GPa")


        K_voigt = (
            C_GPa[0,0] + C_GPa[1,1] + C_GPa[2,2]
            + 2*(C_GPa[0,1] + C_GPa[0,2] + C_GPa[1,2])
        ) / 9.0

        G_voigt = (
            C_GPa[0,0] + C_GPa[1,1] + C_GPa[2,2]
            - C_GPa[0,1] - C_GPa[0,2] - C_GPa[1,2]
            + 3*(C_GPa[3,3] + C_GPa[4,4] + C_GPa[5,5])
        ) / 15.0

        K_reuss = G_reuss = K_hill = G_hill = S_GPa = None
        try:
            S_GPa   = np.linalg.inv(C_GPa)
            K_reuss = 1.0 / (
                S_GPa[0,0] + S_GPa[1,1] + S_GPa[2,2]
                + 2*(S_GPa[0,1] + S_GPa[0,2] + S_GPa[1,2])
            )
            G_reuss = 15.0 / (
                4*(S_GPa[0,0] + S_GPa[1,1] + S_GPa[2,2])
                - 4*(S_GPa[0,1] + S_GPa[0,2] + S_GPa[1,2])
                + 3*(S_GPa[3,3] + S_GPa[4,4] + S_GPa[5,5])
            )
            K_hill  = (K_voigt + K_reuss) / 2.0
            G_hill  = (G_voigt + G_reuss) / 2.0
        except np.linalg.LinAlgError:
            log_queue.put("  ⚠️ Elastic tensor is singular — Voigt averages only")

        K  = K_hill  if K_hill  is not None else K_voigt
        G  = G_hill  if G_hill  is not None else G_voigt
        E  = (9*K*G) / (3*K + G)
        nu = (3*K - 2*G) / (2*(3*K + G))

        total_mass_amu = np.sum(atoms.get_masses())
        density        = (total_mass_amu * 1.66053906660) / volume
        density_kg_m3  = density * 1000.0
        v_l   = np.sqrt((K + 4*G/3) * 1e9 / density_kg_m3)
        v_t   = np.sqrt(G * 1e9 / density_kg_m3)
        v_avg = ((1/v_l**3 + 2/v_t**3) / 3) ** (-1/3)

        h  = 6.626e-34
        kB = 1.381e-23
        total_mass_kg = total_mass_amu * 1.66054e-27
        theta_D = (h/kB) * v_avg * (
            3 * n_atoms * density_kg_m3 / (4*np.pi*total_mass_kg)
        ) ** (1/3)

        stability_criteria = check_mechanical_stability(C_GPa, log_queue)

        log_queue.put(f"✅ Elastic calculation completed for {structure_name}")
        log_queue.put(f"  Bulk modulus  (Hill): {K:.1f} GPa")
        log_queue.put(f"  Shear modulus (Hill): {G:.1f} GPa")
        log_queue.put(f"  Young's modulus:      {E:.1f} GPa")
        log_queue.put(f"  Poisson's ratio:      {nu:.3f}")
        log_queue.put(f"  Density:              {density:.3f} g/cm³")
        log_queue.put(f"  Debye temperature:    {theta_D:.1f} K")
        log_queue.put(
            f"  Method: "
            f"{'linear fit (4 strains)' if use_multi_strain else 'central difference'}, "
            f"ionic relax {'ON' if ionic_relax else 'OFF'}"
        )

        return {
            'success':            True,
            'elastic_tensor':     C_GPa.tolist(),
            'compliance_matrix':  S_GPa.tolist() if S_GPa is not None else None,
            'bulk_modulus':  {'voigt': K_voigt, 'reuss': K_reuss, 'hill': K_hill},
            'shear_modulus': {'voigt': G_voigt, 'reuss': G_reuss, 'hill': G_hill},
            'youngs_modulus':     E,
            'poisson_ratio':      nu,
            'wave_velocities':    {'longitudinal': v_l, 'transverse': v_t, 'average': v_avg},
            'debye_temperature':  theta_D,
            'density':            density,
            'mechanical_stability': stability_criteria,
            'strain_magnitude':   elastic_params.get('strain_magnitude', 0.01),
            'asymmetry_GPa':      asymmetry,
            'ionic_relax_used':   ionic_relax,
            'multi_strain_used':  use_multi_strain,
        }

    except Exception as e:
        import traceback
        log_queue.put(f"❌ Elastic calculation failed for {structure_name}: {str(e)}")
        log_queue.put(traceback.format_exc())
        return {'success': False, 'error': str(e)}

def append_to_backup_file(result, backup_file_path):
    try:
        backup_dir = os.path.dirname(backup_file_path)
        os.makedirs(backup_dir, exist_ok=True)

        name = result['name']
        energy = result.get('energy', 'N/A')
        formation_energy = result.get('formation_energy', 'N/A')

        if 'structure' in result and result['structure']:
            structure = result['structure']
            lattice = structure.lattice
            lattice_info = f"a={lattice.a:.4f}, b={lattice.b:.4f}, c={lattice.c:.4f}, α={lattice.alpha:.2f}°, β={lattice.beta:.2f}°, γ={lattice.gamma:.2f}°"
        else:
            lattice_info = "N/A"

        timestamp = datetime.now().strftime("%H:%M:%S")
        line = f"{timestamp}\t{name}\t{energy}\t{formation_energy}\t{lattice_info}\n"

        write_header = not os.path.exists(backup_file_path)

        with open(backup_file_path, 'a', encoding='utf-8') as f:
            if write_header:
                header = "Time\tStructure_Name\tTotal_Energy(eV)\tFormation_Energy(eV/atom)\tLattice_Parameters\n"
                f.write(header)
            f.write(line)

    except Exception as e:
        pass


def save_optimized_structure_backup(result, backup_dir):
    try:
        # Only save if this is a geometry optimization with a structure
        if (result.get('calc_type') == 'Geometry Optimization' and
                'structure' in result and result['structure'] and
                result.get('energy') is not None):

            structure = result['structure']
            name = result['name']

            # Create structures subdirectory
            structures_dir = os.path.join(backup_dir, "optimized_structures")
            os.makedirs(structures_dir, exist_ok=True)

            # Generate filename (remove extension and add _optimized)
            base_name = os.path.splitext(name)[0]
            poscar_filename = f"{base_name}_optimized_POSCAR.vasp"
            poscar_path = os.path.join(structures_dir, poscar_filename)

            from pymatgen.io.ase import AseAtomsAdaptor
            from ase.io import write

            new_struct = Structure(structure.lattice, [], [])
            for site in structure:
                new_struct.append(
                    species=site.species,
                    coords=site.frac_coords,
                    coords_are_cartesian=False,
                )

            ase_structure = AseAtomsAdaptor.get_atoms(new_struct)

            write(poscar_path, ase_structure, format="vasp", direct=True, sort=True)

            summary_path = os.path.join(structures_dir, f"{base_name}_optimization_summary.txt")
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write(f"Optimization Summary for {name}\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Final Energy: {result['energy']:.6f} eV\n")
                if result.get('formation_energy'):
                    f.write(f"Formation Energy: {result['formation_energy']:.6f} eV/atom\n")
                f.write(f"Convergence Status: {result.get('convergence_status', 'Unknown')}\n")
                f.write(f"Calculation Type: {result['calc_type']}\n")
                f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

                lattice = structure.lattice
                f.write("Final Lattice Parameters:\n")
                f.write(f"  a = {lattice.a:.6f} Å\n")
                f.write(f"  b = {lattice.b:.6f} Å\n")
                f.write(f"  c = {lattice.c:.6f} Å\n")
                f.write(f"  α = {lattice.alpha:.3f}°\n")
                f.write(f"  β = {lattice.beta:.3f}°\n")
                f.write(f"  γ = {lattice.gamma:.3f}°\n")
                f.write(f"  Volume = {lattice.volume:.6f} Å³\n\n")

                # Composition
                f.write(f"Composition: {structure.composition.reduced_formula}\n")
                f.write(f"Number of atoms: {len(structure)}\n\n")

                f.write(f"Optimized POSCAR saved as: {poscar_filename}\n")

            return poscar_path

    except Exception as e:
        pass

    return None


def save_ga_best_structure_backup(ga_results, structure_name, backup_dir, run_id):
    try:
        if not ga_results or not ga_results.get('best_structure'):
            return None

        best_structure = ga_results['best_structure']
        best_energy = ga_results['best_energy']

        ga_structures_dir = os.path.join(backup_dir, "ga_optimized_structures")
        os.makedirs(ga_structures_dir, exist_ok=True)

        base_name = os.path.splitext(structure_name)[0]
        poscar_filename = f"{base_name}_ga_run_{run_id + 1}_best_POSCAR.vasp"
        poscar_path = os.path.join(ga_structures_dir, poscar_filename)

        from pymatgen.io.ase import AseAtomsAdaptor
        from ase.io import write

        new_struct = Structure(best_structure.lattice, [], [])
        for site in best_structure:
            new_struct.append(
                species=site.species,
                coords=site.frac_coords,
                coords_are_cartesian=False,
            )

        ase_structure = AseAtomsAdaptor.get_atoms(new_struct)
        write(poscar_path, ase_structure, format="vasp", direct=True, sort=True)

        summary_filename = f"{base_name}_ga_run_{run_id + 1}_summary.txt"
        summary_path = os.path.join(ga_structures_dir, summary_filename)

        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(f"GA Optimization Summary for {structure_name} - Run {run_id + 1}\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Best Energy: {best_energy:.6f} eV\n")
            f.write(f"Number of GA Runs: {ga_results.get('num_runs', 'N/A')}\n")
            f.write(f"Population Size: {ga_results.get('ga_params', {}).get('population_size', 'N/A')}\n")
            f.write(f"Max Generations: {ga_results.get('ga_params', {}).get('max_generations', 'N/A')}\n")
            f.write(f"Final Generation: {len(ga_results.get('fitness_history', []))}\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            lattice = best_structure.lattice
            f.write("Best Structure Lattice Parameters:\n")
            f.write(f"  a = {lattice.a:.6f} Å\n")
            f.write(f"  b = {lattice.b:.6f} Å\n")
            f.write(f"  c = {lattice.c:.6f} Å\n")
            f.write(f"  α = {lattice.alpha:.3f}°\n")
            f.write(f"  β = {lattice.beta:.3f}°\n")
            f.write(f"  γ = {lattice.gamma:.3f}°\n")
            f.write(f"  Volume = {lattice.volume:.6f} Å³\n\n")

            f.write(f"Composition: {best_structure.composition.reduced_formula}\n")
            f.write(f"Number of atoms: {len(best_structure)}\n\n")

            if 'substitutions' in ga_results:
                f.write("Substitutions Applied:\n")
                for orig_elem, sub_info in ga_results['substitutions'].items():
                    if sub_info['new_element'] == 'VACANCY':
                        f.write(f"  {orig_elem} → VACANCY: {sub_info['n_substitute']} sites\n")
                    else:
                        f.write(f"  {orig_elem} → {sub_info['new_element']}: {sub_info['n_substitute']} sites\n")
                f.write("\n")

            f.write(f"Optimized POSCAR saved as: {poscar_filename}\n")

        return poscar_path

    except Exception as e:
        print(f"Error saving GA structure backup: {str(e)}")
        return None


def check_mechanical_stability(C, log_queue):
    try:
        criteria = {}

        eigenvals = np.linalg.eigvals(C)
        all_positive = bool(np.all(eigenvals > 0))
        criteria['positive_definite'] = all_positive

        criteria['C11_positive'] = bool(C[0, 0] > 0)
        criteria['C22_positive'] = bool(C[1, 1] > 0)
        criteria['C33_positive'] = bool(C[2, 2] > 0)
        criteria['C44_positive'] = bool(C[3, 3] > 0)
        criteria['C55_positive'] = bool(C[4, 4] > 0)
        criteria['C66_positive'] = bool(C[5, 5] > 0)

        criteria['det_positive'] = bool(np.linalg.det(C) > 0)

        if abs(C[0, 0] - C[1, 1]) < 1 and abs(C[1, 1] - C[2, 2]) < 1:
            criteria['cubic_C11_C12'] = bool(C[0, 0] > abs(C[0, 1]))
            criteria['cubic_C44'] = bool(C[3, 3] > 0)
            criteria['cubic_bulk'] = bool((C[0, 0] + 2 * C[0, 1]) > 0)

        stable = bool(all_positive and criteria['det_positive'])
        criteria['mechanically_stable'] = stable

        if stable:
            log_queue.put("  ✅ Crystal is mechanically stable")
        else:
            log_queue.put("  ❌ Crystal may be mechanically unstable")
            log_queue.put(f"    Negative eigenvalues: {eigenvals[eigenvals <= 0]}")

        return criteria

    except Exception as e:
        log_queue.put(f"  ⚠️ Error checking stability: {str(e)}")
        return {'error': str(e)}

def calculate_rmscd_score(initial_atoms, final_atoms, log_queue, structure_name):
    try:
        log_queue.put(f"  Calculating RMSCD (van de Streek & Neumann 2010) for {structure_name}...")

        G1 = initial_atoms.get_cell().array
        G2 = final_atoms.get_cell().array

        r1_all = initial_atoms.get_scaled_positions()
        r2_all = final_atoms.get_scaled_positions()

        sym1 = initial_atoms.get_chemical_symbols()
        sym2 = final_atoms.get_chemical_symbols()

        if len(sym1) != len(sym2):
            log_queue.put(f"  ⚠️ Atom count mismatch ({len(sym1)} vs {len(sym2)}) — skipping RMSCD")
            return {'success': False, 'error': 'Atom count mismatch'}

        def _compute(indices, label):
            results = []
            for idx in indices:
                dr = r1_all[idx] - r2_all[idx]
                dr = dr - np.round(dr)
                d_i = (np.linalg.norm(dr @ G1) + np.linalg.norm(dr @ G2)) / 2.0
                results.append({
                    'atom_index':     idx,
                    'element':        sym1[idx],
                    'displacement_A': float(d_i)
                })
            disps = np.array([x['displacement_A'] for x in results])
            rmscd    = float(np.sqrt(np.mean(disps ** 2)))
            max_disp = float(np.max(disps))
            mean_disp= float(np.mean(disps))

            if rmscd < 0.10:
                quality = "excellent"
                interpretation = "✅ Excellent — structure reproduced very well (< 0.10 Å)"
            elif rmscd < 0.25:
                quality = "good"
                interpretation = "✅ Good — structure correctly reproduced (< 0.25 Å)"
            elif rmscd < 0.40:
                quality = "moderate"
                interpretation = "⚠️ Moderate — possible incorrect features, disorder or large temperature effects (0.25–0.40 Å)"
            else:
                quality = "poor"
                interpretation = "❌ Large — structure likely incorrect or severely strained (> 0.40 Å)"

            log_queue.put(
                f"  RMSCD ({label}): {rmscd:.4f} Å  |  "
                f"Max = {max_disp:.4f} Å  |  Mean = {mean_disp:.4f} Å  →  {quality}"
            )
            return {
                'rmscd_A':             rmscd,
                'max_displacement_A':  max_disp,
                'mean_displacement_A': mean_disp,
                'n_atoms':             len(indices),
                'per_atom':            results,
                'per_atom_sorted':     sorted(results, key=lambda x: x['displacement_A'], reverse=True),
                'interpretation':      interpretation,
                'quality':             quality,
            }

        all_indices  = list(range(len(sym1)))
        nonh_indices = [i for i, s in enumerate(sym1) if s != 'H']
        n_h          = len(all_indices) - len(nonh_indices)

        log_queue.put(f"  Total atoms: {len(all_indices)}  |  Non-H: {len(nonh_indices)}  |  H: {n_h}")

        result_nonh = _compute(nonh_indices, "without H") if nonh_indices else None
        result_all  = _compute(all_indices,  "with H")

        return {
            'success':       True,
            'n_total_atoms': len(all_indices),
            'n_h_atoms':     n_h,
            'n_non_h_atoms': len(nonh_indices),
            'without_h':     result_nonh,
            'with_h':        result_all,
            'reference':     'van de Streek & Neumann, Acta Cryst. B66, 544–558 (2010), Eq. 3'
        }

    except Exception as e:
        log_queue.put(f"  ❌ RMSCD calculation failed for {structure_name}: {str(e)}")
        return {'success': False, 'error': str(e)}

def create_phonon_data_export(phonon_results, structure_name):
    if not phonon_results['success']:
        return None

    export_data = {
        'structure_name': structure_name,
        'frequencies_meV': phonon_results['frequencies'].tolist(),
        'kpoints': phonon_results['kpoints'].tolist(),
        'dos_energies_meV': phonon_results['dos_energies'].tolist(),
        'dos': phonon_results['dos'].tolist(),
        'supercell_size': list(phonon_results['supercell_size']),  # Convert tuple to list
        'imaginary_modes': int(phonon_results['imaginary_modes']),  # Convert numpy int to Python int
        'min_frequency_meV': float(phonon_results['min_frequency'])  # Convert numpy float to Python float
    }

    if phonon_results['thermodynamics']:
        thermo = phonon_results['thermodynamics']
        export_data['thermodynamics'] = {
            'temperature': float(thermo['temperature']),
            'zero_point_energy': float(thermo['zero_point_energy']),
            'internal_energy': float(thermo['internal_energy']),
            'heat_capacity': float(thermo['heat_capacity']),
            'entropy': float(thermo['entropy']),
            'free_energy': float(thermo['free_energy'])
        }

    return export_data


def create_elastic_data_export(elastic_results, structure_name):
    if not elastic_results['success']:
        return None

    export_data = {
        'structure_name': structure_name,
        'elastic_tensor_GPa': elastic_results['elastic_tensor'],
        'bulk_modulus_GPa': {
            'voigt': float(elastic_results['bulk_modulus']['voigt']) if elastic_results['bulk_modulus'][
                                                                            'voigt'] is not None else None,
            'reuss': float(elastic_results['bulk_modulus']['reuss']) if elastic_results['bulk_modulus'][
                                                                            'reuss'] is not None else None,
            'hill': float(elastic_results['bulk_modulus']['hill']) if elastic_results['bulk_modulus'][
                                                                          'hill'] is not None else None
        },
        'shear_modulus_GPa': {
            'voigt': float(elastic_results['shear_modulus']['voigt']) if elastic_results['shear_modulus'][
                                                                             'voigt'] is not None else None,
            'reuss': float(elastic_results['shear_modulus']['reuss']) if elastic_results['shear_modulus'][
                                                                             'reuss'] is not None else None,
            'hill': float(elastic_results['shear_modulus']['hill']) if elastic_results['shear_modulus'][
                                                                           'hill'] is not None else None
        },
        'youngs_modulus_GPa': float(elastic_results['youngs_modulus']),
        'poisson_ratio': float(elastic_results['poisson_ratio']),
        'wave_velocities_ms': {
            'longitudinal': float(elastic_results['wave_velocities']['longitudinal']),
            'transverse': float(elastic_results['wave_velocities']['transverse']),
            'average': float(elastic_results['wave_velocities']['average'])
        },
        'debye_temperature_K': float(elastic_results['debye_temperature']),
        'density_g_cm3': float(elastic_results['density']),
        'mechanical_stability': convert_stability_to_json(elastic_results['mechanical_stability'])
    }

    return export_data


def convert_stability_to_json(stability_dict):
    json_stability = {}
    for key, value in stability_dict.items():
        if isinstance(value, (np.bool_, bool)):
            json_stability[key] = bool(value)
        elif isinstance(value, (np.integer, int)):
            json_stability[key] = int(value)
        elif isinstance(value, (np.floating, float)):
            json_stability[key] = float(value)
        elif isinstance(value, np.ndarray):
            json_stability[key] = value.tolist()
        elif value is None:
            json_stability[key] = None
        else:
            json_stability[key] = value

    return json_stability


def create_elastic_data_export(elastic_results, structure_name):
    if not elastic_results['success']:
        return None

    return {
        'structure_name': structure_name,
        'elastic_tensor_GPa': elastic_results['elastic_tensor'],
        'bulk_modulus_GPa': elastic_results['bulk_modulus'],
        'shear_modulus_GPa': elastic_results['shear_modulus'],
        'youngs_modulus_GPa': elastic_results['youngs_modulus'],
        'poisson_ratio': elastic_results['poisson_ratio'],
        'wave_velocities_ms': elastic_results['wave_velocities'],
        'debye_temperature_K': elastic_results['debye_temperature'],
        'density_g_cm3': elastic_results['density'],
        'mechanical_stability': elastic_results['mechanical_stability']
    }

# Width of the blank gap drawn at each k-path discontinuity, as a fraction of
# the total path length (0 ⇒ the two branches touch at a single merged tick).
KPATH_BREAK_GAP_FRAC = 0.03

_KPATH_GREEK_MAP = {
    "GAMMA": "Γ", "G": "Γ", "SIGMA": "Σ", "DELTA": "Δ", "LAMBDA": "Λ",
    "PI": "Π", "PHI": "Φ", "OMEGA": "Ω", "THETA": "Θ", "XI": "Ξ", "PSI": "Ψ",
    "ETA": "Η", "MU": "Μ", "NU": "Ν",
}


def prettify_kpoint_label(raw):
    """LaTeX-ish pymatgen k-point name → plain unicode.

    pymatgen returns names like ``\\Gamma``, ``\\Sigma_1`` or ``Y_1``; turn
    those into ``Γ``, ``Σ₁`` and ``Y₁`` for logs, axis ticks and exports.
    """
    name = str(raw).strip()
    base, _, sub = name.partition("_")
    base = base.lstrip("\\")
    base = _KPATH_GREEK_MAP.get(base.upper(), base)
    sub = sub.strip("{}")
    if sub:
        base += "".join(
            "₀₁₂₃₄₅₆₇₈₉"[int(ch)] if ch.isdigit() else ch for ch in sub
        )
    return base


# --- per-displacement force cache ------------------------------------------
# One SCF per displaced supercell is what makes a DFT phonon run expensive, so
# every finished displacement is written to its own folder. An interrupted run
# (Ctrl-C, a full disk, a lost node) restarted with the same settings then skips
# straight to the first displacement that has no forces yet.

# Positions/cell agreement required before cached forces are accepted. Loose
# enough to survive the text round-trip of the cached pre-relaxed structure,
# far tighter than any displacement (0.01 Å) it has to tell apart.
PHONON_CACHE_TOL = 1e-6


def phonon_force_cache_dir(calculator, phonon_params, structure_name, atoms, log_queue):
    """Cache folder for this run, or None when caching does not apply.

    Only Quantum ESPRESSO gets one: a force field recomputes a displacement in
    milliseconds, so there is nothing to save and no folders worth leaving behind.
    """
    if not any(c.__name__ == 'Espresso' for c in type(calculator).__mro__):
        return None
    if not phonon_params.get('resume_from_cache', True):
        return None
    try:
        cache_dir = qe.qe_phonon_cache_dir(structure_name, phonon_params, atoms=atoms)
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir
    except Exception as exc:
        log_queue.put(f"  ⚠️ Could not open the force cache ({exc}) — running without resume")
        return None


def qe_phonon_reference_scf(calculator, phonon, log_queue):
    """Converge the undisplaced supercell once, so every displaced supercell
    starts from its density instead of from free atoms or the last displacement.
    No-op for anything but Quantum ESPRESSO."""
    if not hasattr(calculator, 'phonon_reference_scf'):
        return
    sc = phonon.supercell
    pristine = Atoms(symbols=sc.symbols, positions=sc.positions,
                     cell=sc.cell, pbc=True)
    log_queue.put(f"  🧮 SCF of the undisplaced supercell ({len(pristine)} atoms) — "
                  "its density is the starting point of every displacement")
    try:
        result = calculator.phonon_reference_scf(pristine)
    except Exception as exc:
        log_queue.put(f"    ⚠️ Undisplaced-supercell SCF failed ({exc}) — "
                      "displacements start without it")
        return
    if result is None:
        log_queue.put("    ℹ️ Density reuse is off in the QE settings — "
                      "displacements start from atomic densities")
        return
    energy, forces = result
    residual = float(np.max(np.linalg.norm(forces, axis=1)))
    log_queue.put(f"    E = {energy:.6f} eV, largest residual force {residual:.4f} eV/Å")


def qe_remove_scratch(calculator, log_queue):
    """Delete pw.x's outdir (qe_tmp) once the forces are in — the density and
    wavefunctions there are large and nothing reads them afterwards."""
    if not hasattr(calculator, 'remove_scratch'):
        return
    try:
        freed = calculator.remove_scratch()
        if freed is not None:
            log_queue.put(f"  🧹 Removed the pw.x scratch folder ({freed / 1024**2:.1f} MB)")
    except Exception as exc:
        log_queue.put(f"  ⚠️ Could not remove the pw.x scratch folder ({exc})")


def _phonon_cache_slot(cache_dir, index):
    return os.path.join(cache_dir, f"disp-{index + 1:04d}")


def _phonon_cache_matches(cached_positions, cached_cell, cached_numbers, ase_sc):
    return (
        np.array_equal(cached_numbers, ase_sc.get_atomic_numbers())
        and np.allclose(cached_cell, np.array(ase_sc.get_cell()), atol=PHONON_CACHE_TOL)
        and np.allclose(cached_positions, ase_sc.get_positions(), atol=PHONON_CACHE_TOL)
    )


def phonon_cache_load_forces(slot, ase_sc):
    """Forces stored for exactly this displaced supercell, or None."""
    path = os.path.join(slot, 'forces.npz')
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path) as data:
            forces = data['forces']
            if forces.shape != (len(ase_sc), 3):
                return None
            if not _phonon_cache_matches(data['positions'], data['cell'],
                                         data['numbers'], ase_sc):
                return None
            return forces
    except Exception:
        # A half-written file from the run that was killed: recompute it.
        return None


def phonon_cache_store_forces(slot, ase_sc, forces, calculator, log_queue):
    """Save the forces plus the pw.x input/output of this displacement."""
    try:
        os.makedirs(slot, exist_ok=True)

        source_dir = str(getattr(calculator, 'directory', '') or '')
        for fname in ('espresso.pwi', 'espresso.pwo'):
            source = os.path.join(source_dir, fname)
            if os.path.isfile(source):
                shutil.copy2(source, os.path.join(slot, fname))

        # Written aside and renamed, so an interrupted write can never leave a
        # truncated forces.npz that a later run would have to distrust.
        tmp = os.path.join(slot, '_forces.partial.npz')
        np.savez(
            tmp,
            forces=np.asarray(forces, dtype=float),
            positions=ase_sc.get_positions(),
            cell=np.array(ase_sc.get_cell()),
            numbers=ase_sc.get_atomic_numbers(),
        )
        os.replace(tmp, os.path.join(slot, 'forces.npz'))
    except Exception as exc:
        log_queue.put(f"    ⚠️ Could not cache displacement forces ({exc})")


def phonon_cache_load_relaxed(cache_dir, log_queue):
    """The pre-relaxed cell of the interrupted run, plus its logged summary.

    The displacements are generated from this structure, so resuming has to
    start from the very same one — a second pre-relaxation would land a hair
    away and invalidate every cached force.
    """
    path = os.path.join(cache_dir, 'pre_relaxed.extxyz')
    if not os.path.isfile(path):
        return None, {}
    try:
        relaxed = read(path, format='extxyz')
        summary = {}
        info_path = os.path.join(cache_dir, 'pre_relaxed.json')
        if os.path.isfile(info_path):
            with open(info_path) as handle:
                summary = json.load(handle)
        return relaxed, summary
    except Exception as exc:
        log_queue.put(f"  ⚠️ Cached pre-relaxed structure unusable ({exc}) — relaxing again")
        return None, {}


def phonon_cache_store_relaxed(cache_dir, relaxed, summary, log_queue):
    try:
        write(os.path.join(cache_dir, 'pre_relaxed.extxyz'), relaxed.copy(),
              format='extxyz')
        with open(os.path.join(cache_dir, 'pre_relaxed.json'), 'w') as handle:
            json.dump(summary, handle, indent=2)
    except Exception as exc:
        log_queue.put(f"  ⚠️ Could not cache the pre-relaxed structure ({exc})")


def calculate_phonons_pymatgen(atoms, calculator, phonon_params, log_queue, structure_name):
    try:
        log_queue.put(f"Starting Pymatgen+Phonopy phonon calculation for {structure_name}")

        try:
            from phonopy import Phonopy
            from phonopy.structure.atoms import PhonopyAtoms
            import phonopy.units as units_phonopy
        except ImportError as e:
            log_queue.put(f"❌ Missing dependencies: {str(e)}")
            return {'success': False, 'error': f'Missing phonopy: {str(e)}'}


        imag_tol_mev = float(phonon_params.get('imaginary_mode_tol_mev', -0.1))


        atoms.calc = calculator
        n_unit_cell_atoms = len(atoms)
        log_queue.put(f"  Primitive cell has {n_unit_cell_atoms} atoms")


        cache_dir = phonon_force_cache_dir(calculator, phonon_params,
                                           structure_name, atoms, log_queue)
        if cache_dir:
            log_queue.put(f"  Force cache: {cache_dir}")
            log_queue.put("    (each displacement is stored there; restarting this "
                          "run with the same settings resumes from it)")

        pre_relax_converged  = None
        pre_relax_final_fmax = None

        cached_relaxed, cached_relax_info = (
            phonon_cache_load_relaxed(cache_dir, log_queue)
            if cache_dir and phonon_params.get('pre_relax', True) else (None, {})
        )
        if cached_relaxed is not None:
            atoms = cached_relaxed
            atoms.calc = calculator
            pre_relax_converged  = cached_relax_info.get('converged')
            pre_relax_final_fmax = cached_relax_info.get('final_fmax')
            log_queue.put("  ♻️ Reusing the pre-relaxed cell from the cache "
                          "(the cached forces belong to it)")
            if pre_relax_final_fmax is not None:
                log_queue.put(f"     F_max after that pre-relax: {pre_relax_final_fmax:.4f} eV/Å")

        if cached_relaxed is None and phonon_params.get('pre_relax', True):
            log_queue.put("  Running brief pre-phonon optimization...")
            try:
                from ase.optimize import LBFGS, FIRE, FIRE2
                fmax_crit = float(phonon_params.get('pre_relax_fmax', 0.01))
                max_steps = int(phonon_params.get('pre_relax_steps', 100))
                opt_name  = str(phonon_params.get('pre_relax_optimizer', 'LBFGS')).upper()

                temp_atoms = atoms.copy()
                temp_atoms.calc = calculator

                # Optionally freeze the space group for the duration of the
                # pre-relaxation. The constraint is stripped again below so that
                # phonopy sees a plain structure and does its own symmetry analysis.
                _prev_constraints = list(temp_atoms.constraints) if temp_atoms.constraints else []
                _fix_sym = bool(phonon_params.get('pre_relax_fix_symmetry', False))
                if _fix_sym:
                    try:
                        from ase.constraints import FixSymmetry
                        from ase.spacegroup.symmetrize import check_symmetry
                        _symprec = float(phonon_params.get('pre_relax_symprec', 1e-2))
                        _spg = check_symmetry(temp_atoms, symprec=_symprec, verbose=False)
                        temp_atoms.set_constraint(
                            _prev_constraints + [FixSymmetry(temp_atoms, symprec=_symprec)]
                        )
                        log_queue.put(
                            f"  🔷 FixSymmetry applied for pre-relax — holding "
                            f"{spg_label(_spg)} at symprec={_symprec:g} Å")
                    except ImportError:
                        _fix_sym = False
                        log_queue.put("  ⚠️ FixSymmetry not available — pre-relaxing without it")
                    except Exception as _sym_err:
                        _fix_sym = False
                        log_queue.put(f"  ⚠️ FixSymmetry failed ({_sym_err}) — pre-relaxing without it")

                lattice_mode = phonon_params.get('pre_relax_lattice_mode', 'none')
                if _fix_sym and lattice_mode == 'lengths':
                    # FixAnglesCellFilter sets the cell with scale_atoms=False and
                    # never calls FixSymmetry.adjust_cell, which breaks the symmetry
                    # on the first step. The space group already constrains the
                    # angles, so relax the full cell instead.
                    lattice_mode = 'full'
                    log_queue.put("  (fix-angles mode is redundant under FixSymmetry — "
                                  "relaxing the full cell, symmetry still held)")
                relax_target, relax_desc = build_relax_target(temp_atoms, lattice_mode)
                log_queue.put(f"  Pre-relax target: {relax_desc}")
                if opt_name == 'FIRE':
                    opt = FIRE(relax_target, logfile=None)
                elif opt_name == 'FIRE2':
                    opt = FIRE2(relax_target, logfile=None)
                else:
                    opt = LBFGS(relax_target, logfile=None)
                opt.run(fmax=fmax_crit, steps=max_steps)

                if _fix_sym:
                    # Drop FixSymmetry before the displacement/force stage: leaving it
                    # attached would symmetrise the forces on the displaced supercells.
                    temp_atoms.set_constraint(_prev_constraints)
                    try:
                        from ase.spacegroup.symmetrize import check_symmetry
                        _spg_after = check_symmetry(
                            temp_atoms,
                            symprec=float(phonon_params.get('pre_relax_symprec', 1e-2)),
                            verbose=False)
                        log_queue.put(
                            f"  🔷 Space group after pre-relax: "
                            f"{spg_label(_spg_after)} — constraint released")
                    except Exception:
                        pass

                atoms = temp_atoms
                energy = atoms.get_potential_energy()
                pre_relax_final_fmax = float(
                    np.max(np.linalg.norm(atoms.get_forces(), axis=1))
                )
                pre_relax_converged = pre_relax_final_fmax <= fmax_crit

                status = "✅ converged" if pre_relax_converged\
                         else f"⚠ did NOT converge (F_max={pre_relax_final_fmax:.4f} > {fmax_crit})"
                log_queue.put(
                    f"  Pre-relax {status}: E={energy:.6f} eV  "
                    f"F_max={pre_relax_final_fmax:.4f} eV/Å"
                )

                if cache_dir:
                    phonon_cache_store_relaxed(
                        cache_dir, atoms,
                        {'energy': float(energy),
                         'final_fmax': float(pre_relax_final_fmax),
                         'converged': bool(pre_relax_converged)},
                        log_queue,
                    )
            except Exception as opt_error:
                log_queue.put(f"  ⚠️ Pre-optimization failed: {str(opt_error)}")


        from pymatgen.io.ase import AseAtomsAdaptor
        adaptor    = AseAtomsAdaptor()
        pmg_structure = adaptor.get_structure(atoms)
        log_queue.put(f"  Converted to pymatgen structure: {pmg_structure.composition}")

        phonopy_atoms = PhonopyAtoms(
            symbols=[str(site.specie) for site in pmg_structure],
            scaled_positions=pmg_structure.frac_coords,
            cell=pmg_structure.lattice.matrix,
        )


        if phonon_params.get('auto_supercell', True):
            log_queue.put("  Auto-determining supercell size...")
            a, b, c      = pmg_structure.lattice.abc
            target_len   = phonon_params.get('target_supercell_length', 15.0)
            max_mult     = phonon_params.get('max_supercell_multiplier', 4)
            na = max(1, min(max_mult, int(np.ceil(target_len / a))))
            nb = max(1, min(max_mult, int(np.ceil(target_len / b))))
            nc = max(1, min(max_mult, int(np.ceil(target_len / c))))
            if n_unit_cell_atoms > 50:
                na, nb, nc = max(1, na - 1), max(1, nb - 1), max(1, nc - 1)
            supercell_matrix = [[na, 0, 0], [0, nb, 0], [0, 0, nc]]
        else:
            sc = phonon_params.get('supercell_size', (2, 2, 2))
            supercell_matrix = [[sc[0], 0, 0], [0, sc[1], 0], [0, 0, sc[2]]]

        sc_mult           = int(np.prod([supercell_matrix[i][i] for i in range(3)]))
        n_supercell_atoms = n_unit_cell_atoms * sc_mult

        max_atoms = phonon_params.get('max_supercell_atoms', 800)
        if n_supercell_atoms > max_atoms:
            log_queue.put(
                f"  ⚠️ Supercell too large ({n_supercell_atoms} atoms), "
                f"reducing to 1×1×1"
            )
            supercell_matrix  = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            sc_mult           = 1
            n_supercell_atoms = n_unit_cell_atoms

        log_queue.put(f"  Supercell: {supercell_matrix[0][0]}×"
                      f"{supercell_matrix[1][1]}×{supercell_matrix[2][2]}"
                      f" → {n_supercell_atoms} atoms")


        # A manual k-path is written in the basis of the cell the user supplied,
        # but phonopy reads band q-points in the basis of `phonon.primitive`.
        # With primitive_matrix='auto' spglib may re-derive/re-orient that cell,
        # silently sending the path along different directions (and, for a
        # non-primitive input, rescaling it). Pin the basis in that case.
        _manual_kpath_selected = bool(phonon_params.get('manual_kpath')) and \
            not phonon_params.get('use_auto_kpath', True)
        if _manual_kpath_selected:
            log_queue.put("  Manual k-path: pinning primitive_matrix=None so the "
                          "q-points stay in the supplied cell's basis")

        phonon = Phonopy(
            phonopy_atoms,
            supercell_matrix=supercell_matrix,
            primitive_matrix=None if _manual_kpath_selected else 'auto',
            log_level=0,
        )

        displacement_distance = phonon_params.get(
            'displacement_distance',
            phonon_params.get('delta', 0.01)
        )
        log_queue.put(f"  Generating displacements (distance={displacement_distance} Å)...")
        phonon.generate_displacements(distance=displacement_distance)

        supercells     = phonon.supercells_with_displacements
        n_displacements = len(supercells)
        log_queue.put(f"  Generated {n_displacements} displaced supercells")


        log_queue.put("  Calculating forces for displaced supercells...")
        forces = []
        n_reused = 0
        reference_done = False
        for i, supercell in enumerate(supercells):
            ase_sc = Atoms(
                symbols=supercell.symbols,
                positions=supercell.positions,
                cell=supercell.cell,
                pbc=True,
            )

            slot = _phonon_cache_slot(cache_dir, i) if cache_dir else None
            if slot is not None:
                cached = phonon_cache_load_forces(slot, ase_sc)
                if cached is not None:
                    forces.append(cached)
                    n_reused += 1
                    if n_reused == 1 or (i + 1) % max(1, n_displacements // 10) == 0:
                        log_queue.put(
                            f"    Forces: {i+1}/{n_displacements} — ♻️ reused from "
                            f"{os.path.basename(slot)}"
                        )
                    continue

            if not reference_done:
                # Only once a displacement actually has to be computed, so a
                # fully cached rerun costs no SCF at all.
                reference_done = True
                qe_phonon_reference_scf(calculator, phonon, log_queue)

            ase_sc.calc = calculator
            try:
                displacement_forces = ase_sc.get_forces()
                forces.append(displacement_forces)
                if slot is not None:
                    phonon_cache_store_forces(slot, ase_sc, displacement_forces,
                                              calculator, log_queue)
                if (i + 1) % max(1, n_displacements // 10) == 0 or i == n_displacements - 1:
                    log_queue.put(
                        f"    Forces: {i+1}/{n_displacements} "
                        f"({(i+1)/n_displacements*100:.0f}%)"
                    )
            except Exception as force_error:
                log_queue.put(f"    ❌ Force calculation failed for supercell {i+1}: {force_error}")
                qe_remove_scratch(calculator, log_queue)
                return {'success': False, 'error': f'Force calculation failed: {force_error}'}

        qe_remove_scratch(calculator, log_queue)
        if n_reused:
            log_queue.put(
                f"  ♻️ Resumed: {n_reused} of {n_displacements} displacements came "
                f"from the cache, {n_displacements - n_reused} were computed now"
            )
        log_queue.put("  ✅ All force calculations completed")

        phonon.forces = forces
        log_queue.put("  Calculating force constants...")
        phonon.produce_force_constants()

        log_queue.put("  Calculating phonon band structure with enhanced k-point density...")

        npoints_per_segment = int(phonon_params.get(
            'npoints_per_segment', phonon_params.get('npoints', 101)
        ))
        manual_kpath = phonon_params.get('manual_kpath')
        use_auto_kpath = phonon_params.get('use_auto_kpath', True)
        # (start, end) index ranges of each continuous stretch of `all_kpts`;
        # filled by the manual and automatic branches, empty ⇒ one continuous path.
        contiguous_chunks = []
        # Chunk index of every entry in `unique_labels`, used to open a visible
        # gap on the x-axis at each discontinuity (see KPATH_BREAK_GAP_FRAC).
        unique_chunks = []

        # Manual k-path
        if manual_kpath and not use_auto_kpath:
            log_queue.put(f"  Using manual k-path ({len(manual_kpath)} segments)")
            from ase.cell import Cell as AseCell

            cell_obj = AseCell(pmg_structure.lattice.matrix)
            rec_mat = cell_obj.reciprocal()

            all_kpts = []
            dist = 0.0
            unique_labels = []
            unique_pos = []

            cumul_dist = []

            # Each contiguous sub-path is (start_idx, end_idx) in all_kpts.
            # A new chunk starts wherever a segment's start_coords differ from
            # the previous segment's end_coords (i.e. the user inserted a `|`).
            contiguous_chunks = []
            chunk_start_idx = 0

            for seg_idx, seg in enumerate(manual_kpath):
                start = np.array(seg["start_coords"], dtype=float)
                end = np.array(seg["end_coords"], dtype=float)
                s_lbl = seg.get("start_label", f"P{seg_idx}")
                e_lbl = seg.get("end_label", f"P{seg_idx + 1}")

                is_discontinuity = False
                if seg_idx > 0:
                    prev_end = np.array(
                        manual_kpath[seg_idx - 1]["end_coords"], dtype=float
                    )
                    if not np.allclose(start, prev_end, atol=1e-8):
                        is_discontinuity = True

                if is_discontinuity:
                    contiguous_chunks.append((chunk_start_idx, len(all_kpts)))
                    chunk_start_idx = len(all_kpts)

                cur_chunk = len(contiguous_chunks)

                # Labels are merged ("X|Y") only when they sit at the same
                # position of the SAME chunk. Across a discontinuity the two
                # labels stay separate — the gap inserted below puts empty
                # space between them.
                if (unique_pos and unique_chunks[-1] == cur_chunk
                        and abs(unique_pos[-1] - dist) < 1e-8):
                    if unique_labels[-1] != s_lbl:
                        unique_labels[-1] = unique_labels[-1] + "|" + s_lbl
                else:
                    unique_labels.append(s_lbl)
                    unique_pos.append(dist)
                    unique_chunks.append(cur_chunk)

                for j in range(npoints_per_segment):
                    t = j / (npoints_per_segment - 1)
                    kpt = start + t * (end - start)
                    # Skip distance accumulation across a discontinuity (j=0 of
                    # a new chunk): the jump in reciprocal space is meaningless
                    # as a path length; a fixed visual gap is added afterwards.
                    if all_kpts and not (is_discontinuity and j == 0):
                        dk = (kpt - all_kpts[-1]) @ rec_mat
                        dist += float(np.linalg.norm(dk))
                    all_kpts.append(kpt)
                    cumul_dist.append(dist)

                if (unique_pos and unique_chunks[-1] == cur_chunk
                        and abs(unique_pos[-1] - dist) < 1e-8):
                    if unique_labels[-1] != e_lbl:
                        unique_labels[-1] = unique_labels[-1] + "|" + e_lbl
                else:
                    unique_labels.append(e_lbl)
                    unique_pos.append(dist)
                    unique_chunks.append(cur_chunk)

            contiguous_chunks.append((chunk_start_idx, len(all_kpts)))

            path_str = " → ".join(unique_labels)
            log_queue.put(
                f"  Manual k-path: {path_str}  ({len(all_kpts)} k-points, "
                f"{len(contiguous_chunks)} contiguous chunk(s))"
            )

        # Automatic k-path
        else:
            try:
                from pymatgen.symmetry.bandstructure import HighSymmKpath
                from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
                import warnings

                sga = SpacegroupAnalyzer(pmg_structure)
                pmg_std = sga.get_primitive_standard_structure()
                log_queue.put(
                    f"  Space group: {sga.get_space_group_symbol()} "
                    f"(#{sga.get_space_group_number()})"
                )

                kpath_convention = phonon_params.get('kpath_convention', 'setyawan_curtarolo')
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning,
                                            message=".*standard primitive.*")
                    try:
                        kpath_obj = HighSymmKpath(pmg_std, path_type=kpath_convention)
                    except TypeError:
                        log_queue.put(
                            f"  ⚠ This pymatgen version does not support "
                            f"path_type='{kpath_convention}'; using default"
                        )
                        kpath_obj = HighSymmKpath(pmg_std)

                _CONV_DISPLAY = {
                    "setyawan_curtarolo": "Setyawan-Curtarolo 2010",
                    "hinuma": "SeeK-path / HPKOT (Hinuma 2017)",
                    "latimer_munro": "Latimer-Munro 2020",
                }
                log_queue.put(
                    f"  k-path convention: {_CONV_DISPLAY.get(kpath_convention, kpath_convention)}"
                )

                path_segs = kpath_obj.kpath["path"]
                kpoints_dict = kpath_obj.kpath["kpoints"]

                pmg_cell = np.array(pmg_std.lattice.matrix)
                rec_std = np.linalg.inv(pmg_cell).T * 2 * np.pi

                all_kpts = []
                cumul_dist = []
                dist = 0.0
                path_labels_raw = []
                label_positions = []

                # pymatgen returns the path as a list of *branches*. Consecutive
                # branches are NOT connected in reciprocal space — they are the
                # `|` in e.g. Γ-X-M-Γ-Z-R-A-Z|X-R|M-A. Each branch therefore
                # becomes its own contiguous chunk: no distance is accumulated
                # across the jump, band connection is broken there and the plot
                # gets a clean break instead of a phantom straight line.
                contiguous_chunks = []
                chunk_start_idx = 0

                _greek_label = prettify_kpoint_label
                label_chunks = []

                for br_idx, seg in enumerate(path_segs):
                    if br_idx > 0:
                        contiguous_chunks.append((chunk_start_idx, len(all_kpts)))
                        chunk_start_idx = len(all_kpts)
                    for i in range(len(seg) - 1):
                        start = np.array(kpoints_dict[seg[i]], dtype=float)
                        end = np.array(kpoints_dict[seg[i + 1]], dtype=float)
                        for j in range(npoints_per_segment):
                            t = j / (npoints_per_segment - 1)
                            kpt = start + t * (end - start)
                            # First point of a new branch: keep `dist` frozen so
                            # the discontinuity has zero width on the x-axis.
                            is_chunk_head = (br_idx > 0 and i == 0 and j == 0)
                            if all_kpts and not is_chunk_head:
                                dk = (kpt - all_kpts[-1]) @ rec_std
                                dist += float(np.linalg.norm(dk))
                            all_kpts.append(kpt)
                            cumul_dist.append(dist)
                            if j == 0:
                                lbl = _greek_label(seg[i])
                                # Merge coincident labels only inside the same
                                # branch; across a discontinuity they stay apart
                                # so the gap below can separate them.
                                if (label_positions and label_chunks[-1] == br_idx
                                        and abs(label_positions[-1] - dist) < 1e-8):
                                    if lbl not in path_labels_raw[-1].split("|"):
                                        path_labels_raw[-1] = path_labels_raw[-1] + "|" + lbl
                                else:
                                    path_labels_raw.append(lbl)
                                    label_positions.append(dist)
                                    label_chunks.append(br_idx)

                        if i == len(seg) - 2:
                            lbl = _greek_label(seg[-1])
                            path_labels_raw.append(lbl)
                            label_positions.append(dist)
                            label_chunks.append(br_idx)

                contiguous_chunks.append((chunk_start_idx, len(all_kpts)))

                seen_pos = set()
                unique_labels = []
                unique_pos = []
                unique_chunks = []
                for lbl, pos, ch in zip(path_labels_raw, label_positions, label_chunks):
                    key = (ch, round(pos, 8))
                    if key not in seen_pos:
                        seen_pos.add(key)
                        unique_labels.append(lbl)
                        unique_pos.append(pos)
                        unique_chunks.append(ch)

                log_queue.put(
                    f"  High-symmetry path: {' → '.join(unique_labels)}"
                    f"  ({len(all_kpts)} k-points, "
                    f"{len(contiguous_chunks)} contiguous branch(es))"
                )

            except Exception as path_error:
                contiguous_chunks = []
                log_queue.put(f"  ⚠️ High-symmetry path detection failed: {path_error}")
                log_queue.put("  Using simple Γ–X–M–Γ fallback path")
                npts = npoints_per_segment
                all_kpts, cumul_dist, dist = [], [], 0.0
                unique_labels, unique_pos = ["Γ"], [0.0]
                segs = [([0, 0, 0], [0.5, 0, 0], "X"),
                        ([0.5, 0, 0], [0.5, 0.5, 0], "M"),
                        ([0.5, 0.5, 0], [0, 0, 0], "Γ")]
                for start, end, end_lbl in segs:
                    for j in range(npts):
                        t = j / (npts - 1)
                        kpt = [start[k] + t * (end[k] - start[k]) for k in range(3)]
                        if all_kpts:
                            dk = np.array(kpt) - np.array(all_kpts[-1])
                            dist += float(np.linalg.norm(dk))
                        all_kpts.append(kpt)
                        cumul_dist.append(dist)
                    unique_labels.append(end_lbl)
                    unique_pos.append(dist)


        # Build the band paths from the contiguous chunks so that
        # is_band_connection=True connects bands *within* a continuous stretch
        # but breaks them at every `|` discontinuity. Both the manual and the
        # automatic k-path branches fill `contiguous_chunks` (the automatic one
        # from pymatgen's path branches); the fallback path is continuous.
        if not contiguous_chunks:
            contiguous_chunks = [(0, len(all_kpts))]

        # ── Visible gap at every discontinuity ────────────────────────────────
        # Each branch after the first is shifted right by a fixed fraction of
        # the total path length, so the band plot shows blank space between
        # e.g. …-Z and X-… instead of gluing the two branches at one tick.
        # Only the plotting x-axis is affected — the q-points themselves and
        # the band connection are untouched.
        if len(contiguous_chunks) > 1 and cumul_dist:
            _total_len = float(cumul_dist[-1])
            _gap = KPATH_BREAK_GAP_FRAC * _total_len if _total_len > 0 else 0.0
            if _gap > 0:
                for _ci, (_s, _e) in enumerate(contiguous_chunks):
                    if _ci == 0:
                        continue
                    _off = _ci * _gap
                    for _i in range(_s, min(_e, len(cumul_dist))):
                        cumul_dist[_i] += _off
                if len(unique_chunks) == len(unique_pos):
                    unique_pos = [p + unique_chunks[i] * _gap
                                  for i, p in enumerate(unique_pos)]
                log_queue.put(
                    f"  Inserted {len(contiguous_chunks) - 1} discontinuity gap(s) "
                    f"of {_gap:.4f} Å⁻¹ on the band-plot x-axis"
                )
        bands = [all_kpts[s:e] for (s, e) in contiguous_chunks if e - s >= 2]
        if not bands:
            bands = [all_kpts]

        phonon.run_band_structure(
            bands,
            is_band_connection=True,
            with_eigenvectors=True,
        )
        band_yaml_content = None
        try:
            import tempfile, os as _os
            with tempfile.TemporaryDirectory() as tmpdir:
                yaml_path = _os.path.join(tmpdir, "band.yaml")
                phonon.write_yaml_band_structure(filename=yaml_path)
                with open(yaml_path, "r") as fh:
                    band_yaml_content = fh.read()
            log_queue.put("  ✅ band.yaml with eigenvectors captured")
        except Exception as _exc:
            log_queue.put(f"  ⚠️ Could not capture band.yaml: {_exc}")
        log_queue.put("  Processing band structure data...")
        band_dict = phonon.get_band_structure_dict()

        raw_freq = band_dict['frequencies']
        # phonopy returns a list of per-path arrays (one per element of `bands`,
        # i.e. one per contiguous chunk) or a single 3-D ndarray when there is
        # only one path. Normalize to a list of 2-D parts so we can break the
        # plot at every discontinuity.
        if isinstance(raw_freq, np.ndarray) and raw_freq.ndim == 3:
            _freq_parts = [raw_freq[i] for i in range(raw_freq.shape[0])]
        elif isinstance(raw_freq, (list, tuple)):
            _freq_parts = [np.atleast_2d(np.array(p)) for p in raw_freq]
        else:
            _freq_parts = [np.atleast_2d(np.array(raw_freq))]

        # Flat (no-NaN) view, used for stability analysis and data export.
        frequencies = np.concatenate(_freq_parts, axis=0)
        if frequencies.ndim == 1:
            frequencies = frequencies[:, np.newaxis]

        frequencies = frequencies * units_phonopy.THzToEv * 1000
        frequencies = np.where(np.abs(frequencies) < 0.5, 0.0, frequencies)

        raw_kpts = band_dict['qpoints']
        if isinstance(raw_kpts, np.ndarray) and raw_kpts.ndim == 3:
            kpoints_band = np.concatenate(
                [raw_kpts[i] for i in range(raw_kpts.shape[0])], axis=0
            )
        elif isinstance(raw_kpts, (list, tuple)):
            kpoints_band = np.concatenate(
                [np.atleast_2d(np.array(s)) for s in raw_kpts], axis=0
            )
        else:
            kpoints_band = np.atleast_2d(np.array(raw_kpts))


        min_len = min(len(kpoints_band), len(frequencies))
        if len(kpoints_band) != len(frequencies):
            log_queue.put(
                f"  ⚠️ Length mismatch: kpoints={len(kpoints_band)}, "
                f"frequencies={len(frequencies)} → trimming to {min_len}"
            )
            kpoints_band = kpoints_band[:min_len]
            frequencies  = frequencies[:min_len]

        dist_array = np.array(cumul_dist[:min_len])

        # Plot view: insert a NaN row between contiguous chunks so the band
        # plot draws a clean break at every `|` discontinuity instead of a
        # straight line connecting the two sides of the gap.
        if len(_freq_parts) > 1:
            _n_bands_plot = frequencies.shape[1]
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
                _pieces_freq.append(frequencies[_cursor:_seg_end])
                _pieces_dist.append(dist_array[_cursor:_seg_end])
                _cursor = _seg_end
            frequencies_plot = np.concatenate(_pieces_freq, axis=0)
            dist_array_plot  = np.concatenate(_pieces_dist)
        else:
            frequencies_plot = frequencies
            dist_array_plot  = dist_array
        log_queue.put(
            f"  ✅ Band structure: {frequencies.shape[0]} k-points, "
            f"{frequencies.shape[1]} bands"
        )


        log_queue.put("  Calculating phonon DOS...")
        try:
            mesh = (phonon_params.get('dos_mesh', None)
                    or ([20,20,20] if n_supercell_atoms > 100 else [30,30,30]))
            log_queue.put(f"  Using DOS mesh: {mesh}")
            phonon.run_mesh(mesh, with_eigenvectors=False)
            phonon.run_total_dos()
            dos_dict       = phonon.get_total_dos_dict()
            dos_frequencies = (np.array(dos_dict['frequency_points'])
                               * units_phonopy.THzToEv * 1000)
            dos_values      = np.array(dos_dict['total_dos'])
            log_queue.put(f"  ✅ DOS calculated with {len(dos_frequencies)} points")
        except Exception as dos_error:
            log_queue.put(f"  ⚠️ DOS calculation failed: {dos_error}")
            pos = frequencies[~np.isnan(frequencies)]
            pos = pos[pos > 0]
            if len(pos):
                dos_frequencies = np.linspace(0, pos.max() * 1.2, 500)
                dos_values      = np.zeros(500)
                sigma = 2.0
                for f in pos:
                    dos_values += np.exp(-0.5 * ((dos_frequencies - f) / sigma)**2)
                dos_values /= len(pos) * sigma * np.sqrt(2 * np.pi)
            else:
                dos_frequencies = np.linspace(0, 50, 500)
                dos_values      = np.zeros(500)


        valid = frequencies[~np.isnan(frequencies)]
        imaginary_count = int(np.sum(valid < imag_tol_mev))
        min_frequency   = float(np.min(valid)) if len(valid) else 0.0
        is_stable       = imaginary_count == 0

        if is_stable:
            if min_frequency < 0:
                stability_notes = (
                    f"✅ Dynamically stable (most negative mode: {min_frequency:.3f} meV, "
                    f"within tolerance of {imag_tol_mev:.2f} meV)"
                )
            else:
                stability_notes = "✅ Dynamically stable (no imaginary modes)"
        else:
            stability_notes = (
                f"⚠ {imaginary_count} imaginary mode(s) below {imag_tol_mev:.2f} meV "
                f"(most negative: {min_frequency:.3f} meV)"
            )
        log_queue.put(f"  {stability_notes}")


        temp = float(phonon_params.get('temperature', 300))
        log_queue.put(f"  Calculating thermodynamics at {temp} K...")
        thermal_dict = None
        thermo_props = None

        try:
            phonon.run_thermal_properties(
                t_step=float(phonon_params.get('t_step', 10)),
                t_max =float(phonon_params.get('t_max', 1500)),
                t_min =float(phonon_params.get('t_min', 0)),
            )
            td    = phonon.get_thermal_properties_dict()
            temps = np.array(td['temperatures'])

            def _gv(key, alts=()):
                v = td.get(key)
                if v is not None:
                    return np.array(v)
                for k in alts:
                    v = td.get(k)
                    if v is not None:
                        return np.array(v)
                return None

            free_e   = _gv('free_energy',  ('helmholtz_free_energy',))
            entropy  = _gv('entropy',       ('entropies',))
            heat_cap = _gv('heat_capacity', ('cv', 'heat_capacities'))


            if 'zero_point_energy' in td:
                zpe = float(td['zero_point_energy'])
            elif free_e is not None and len(free_e):

                zpe = float(free_e[0])
            else:
                zpe = 0.0

            thermal_dict = {
                'temperatures':      temps.tolist(),
                'free_energy':       free_e.tolist()   if free_e   is not None else [],
                'entropy':           entropy.tolist()  if entropy  is not None else [],
                'heat_capacity':     heat_cap.tolist() if heat_cap is not None else [],
                'zero_point_energy': zpe,
                '_units': {
                    'free_energy':       'kJ/mol',
                    'entropy':           'J/K/mol',
                    'heat_capacity':     'J/K/mol',
                    'zero_point_energy': 'kJ/mol',
                },
            }

            idx = int(np.argmin(np.abs(temps - temp)))
            thermo_props = {
                'temperature':       float(temps[idx]),
                'zero_point_energy': zpe,
                'free_energy':       float(free_e[idx])   if free_e   is not None else None,
                'entropy':           float(entropy[idx])  if entropy  is not None else None,
                'heat_capacity':     float(heat_cap[idx]) if heat_cap is not None else None,
                '_units': thermal_dict['_units'],
            }

            def _fv(v):
                return f"{v:.4f}" if v is not None else "N/A"
            log_queue.put(
                f"  Thermodynamics at {thermo_props['temperature']:.0f} K: "
                f"ZPE={_fv(zpe)} kJ/mol  "
                f"F={_fv(thermo_props.get('free_energy'))} kJ/mol  "
                f"S={_fv(thermo_props.get('entropy'))} J/K/mol  "
                f"Cv={_fv(thermo_props.get('heat_capacity'))} J/K/mol"
            )

        except Exception as thermo_error:
            log_queue.put(f"  ⚠️ Thermodynamics calculation failed: {thermo_error}")

            pos_mev = valid[valid > 0]
            if len(pos_mev):
                kB       = 8.617333e-5
                hbar_mev = 1.0
                pos_ev   = pos_mev * 1e-3
                zpe_ev   = 0.5 * float(np.sum(pos_ev))
                zpe_kj   = zpe_ev * 96.485
                x        = np.minimum(pos_ev / (kB * max(temp, 1.0)), 700)
                ex       = np.exp(x)
                Cv_ev    = float(np.sum(kB * x**2 * ex / (ex - 1 + 1e-10)**2))
                Cv_jkmol = Cv_ev * 96485.0

                thermo_props = {
                    'temperature':       temp,
                    'zero_point_energy': zpe_kj,
                    'free_energy':       None,
                    'entropy':           None,
                    'heat_capacity':     Cv_jkmol,
                    '_units': {
                        'free_energy':       'kJ/mol',
                        'entropy':           'J/K/mol',
                        'heat_capacity':     'J/K/mol',
                        'zero_point_energy': 'kJ/mol',
                    },
                }
            else:
                thermo_props = None

        log_queue.put(f"✅ Pymatgen+Phonopy calculation completed for {structure_name}")

        return {

            'success':              True,
            'method':               'Pymatgen+Phonopy',
            'enhanced_kpoints':     True,

            'frequencies':          frequencies,
            'kpoints':              kpoints_band,
            'kpoint_distances':     dist_array,
            'frequencies_plot':     frequencies_plot,
            'kpoint_distances_plot': dist_array_plot,
            'kpoint_labels':        unique_labels,
            'kpoint_label_positions': unique_pos,

            'dos_energies':         dos_frequencies,
            'dos':                  dos_values,
            'band_yaml_content': band_yaml_content,
            'supercell_size':       tuple(supercell_matrix[i][i] for i in range(3)),
            'n_unit_cell_atoms':    n_unit_cell_atoms,
            'n_supercell_atoms':    n_supercell_atoms,
            'n_displacements':      n_displacements,

            'pre_relax_converged':  pre_relax_converged,
            'pre_relax_final_fmax': pre_relax_final_fmax,

            'imaginary_modes':      imaginary_count,
            'min_frequency':        min_frequency,
            'is_stable':            is_stable,
            'stability_notes':      stability_notes,
            'imaginary_mode_tol_mev': imag_tol_mev,
            'kpath_convention':     phonon_params.get('kpath_convention', 'setyawan_curtarolo'),

            'thermodynamics':       thermo_props,
            'thermal_properties_dict': thermal_dict,
        }

    except Exception as e:
        import traceback as _tb
        log_queue.put(f"❌ Pymatgen+Phonopy calculation failed for {structure_name}: {e}")
        log_queue.put(f"Traceback: {_tb.format_exc()}")
        return {'success': False, 'error': str(e)}


def check_and_install_phonopy():
    try:
        import phonopy
        return True, "Phonopy is available"
    except ImportError:
        return False, "Phonopy not found. Please install with: pip install phonopy"


try:
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from pymatgen.io.ase import AseAtomsAdaptor
    import phonopy.units as units_phonopy

    PHONOPY_AVAILABLE = True
except ImportError:
    PHONOPY_AVAILABLE = False
    print("⚠️ Phonopy not available for phonon calculations")

# Nequix models
try:
    from nequix.calculator import NequixCalculator

    NEQUIX_AVAILABLE = True
except ImportError:
    NEQUIX_AVAILABLE = False

# Allegro / NequIP foundation models, served from the nequip.net registry.
try:
    from nequip.model.saved_models.load_utils import load_saved_model as _nequip_load_saved_model
    from nequip.integrations.ase import NequIPCalculator
    from nequip.integrations.utils import basic_transforms, handle_chemical_species_map

    ALLEGRO_AVAILABLE = True
except ImportError:
    ALLEGRO_AVAILABLE = False


def build_allegro_calculator(model_id, device, accel_modifier=None, log=None):
    """Build an ASE calculator for an Allegro / NequIP model from nequip.net.

    The model is run eagerly. nequip-compile would be faster, but it must run on
    the same hardware the model runs on, so it is not usable from the GUI.

    ``accel_modifier`` is a nequip model modifier name (see NEQUIP_ACCELERATORS /
    ALLEGRO_ACCELERATORS) that replaces the tensor-product submodules with CUDA
    kernels — same weights, same energies, faster. It is ignored off CUDA, and a
    missing kernel package raises rather than silently running unaccelerated, so
    the user is not told a speed-up is on when it is not.
    """
    model = _nequip_load_saved_model(model_id)
    if accel_modifier and device == "cuda":
        from nequip.model.modify_utils import modify as _nequip_modify, get_all_modifiers
        available = get_all_modifiers(model)
        if accel_modifier not in available:
            # Wrong table for this architecture (an Allegro modifier on a NequIP
            # model or vice versa) — name what the model actually offers.
            raise RuntimeError(
                f"'{accel_modifier}' is not available for this model. "
                f"It offers: {sorted(k for k in available if k.startswith('enable_'))}"
            )
        info = nequip_accel_info(accel_modifier) or {}
        try:
            model = _nequip_modify(model, [dict(modifier=accel_modifier)])
        except ImportError as e:
            raise RuntimeError(
                f"{info.get('label', accel_modifier)} could not be enabled: {e}. "
                f"Install it with: {'; '.join(info.get('install', []))} "
                f"— or switch GPU acceleration off in the sidebar."
            ) from e
        if log:
            log(f"⚡ {info.get('label', accel_modifier)} enabled ({accel_modifier})")
    model.eval()
    metadata = model.metadata
    type_names = metadata["type_names"]
    if isinstance(type_names, str):
        type_names = type_names.split()
    return NequIPCalculator(
        model=model,
        device=device,
        transforms=basic_transforms(
            metadata,
            float(metadata["r_max"]),
            type_names,
            # These models' type names are chemical symbols, so map them 1:1.
            handle_chemical_species_map(True, type_names),
            neighborlist_backend="matscipy",
        ),
    )

try:
    from chgnet.model.model import CHGNet
    from chgnet.model.dynamics import CHGNetCalculator

    CHGNET_AVAILABLE = True
    CHGNET_IMPORT_METHOD = "CHGNet"
except ImportError:
    CHGNET_AVAILABLE = False

# MatterSim
try:
    from mattersim.forcefield import MatterSimCalculator

    MATTERSIM_AVAILABLE = True
except ImportError:
    MATTERSIM_AVAILABLE = False

# Orb-Models
try:
    from orb_models.forcefield import pretrained
    try:
        # New location in orb-models v0.7.0+
        from orb_models.forcefield.inference.calculator import ORBCalculator
    except ImportError:
        # Legacy location (older orb-models)
        from orb_models.forcefield.calculator import ORBCalculator

    ORB_AVAILABLE = True
except ImportError:
    ORB_AVAILABLE = False


def _attach_orbmol_charge_spin(calculator, charge, spin, model=None):
    """Wrap ORBCalculator.calculate so:
    - atoms.info['charge']/'spin'] are guaranteed on every call (optimizers/filters can swap atoms)
    - per-atom latent charges (OrbMol-v2) are captured into calculator.results['latent_charges']
      via a forward hook on the LatentChargeHead module.
    """
    try:
        from ase.calculators.calculator import all_changes
    except Exception:
        all_changes = ['positions', 'numbers', 'cell', 'pbc', 'initial_charges', 'initial_magmoms']
    _charge = int(charge)
    _spin = int(spin)
    _orig = calculator.calculate

    _slot = {}
    if model is not None:
        try:
            for _name, _sub in model.named_modules():
                if type(_sub).__name__ == "LatentChargeHead":
                    def _hook(_module, _inp, _out, _s=_slot):
                        try:
                            _s['v'] = _out.detach().cpu().numpy()
                        except Exception:
                            pass
                    _sub.register_forward_hook(_hook)
                    break
        except Exception:
            pass

    def _patched_calculate(atoms=None, properties=None, system_changes=all_changes):
        if atoms is not None:
            atoms.info["charge"] = _charge
            atoms.info["spin"] = _spin
        _slot.pop('v', None)
        ret = _orig(atoms=atoms, properties=properties, system_changes=system_changes)
        if _slot.get('v') is not None:
            calculator.results['latent_charges'] = _slot['v']
        return ret

    calculator.calculate = _patched_calculate
    return calculator

# try:
#    from orb_models.forcefield import pretrained
#    from orb_models.forcefield.calculator import ORBCalculator
#    print("✅ ORB imports successful")
#    print("Available models:", [attr for attr in dir(pretrained) if not attr.startswith('_')])
# except ImportError as e:
#    print(f"❌ Import failed: {e}")

# Added for torch 2.6 and SevenNet
torch.serialization.add_safe_globals([slice])
try:
    from sevenn.calculator import SevenNetCalculator

    SEVENNET_AVAILABLE = True
except ImportError:
    SEVENNET_AVAILABLE = False

try:
    from mace.calculators import mace_mp, mace_off

    MACE_IMPORT_METHOD = "mace_mp_and_off"
    MACE_AVAILABLE = True
    MACE_OFF_AVAILABLE = True
except ImportError:
    try:
        from mace.calculators import mace_mp

        MACE_IMPORT_METHOD = "mace_mp"
        MACE_AVAILABLE = True
        MACE_OFF_AVAILABLE = False
    except ImportError:
        try:
            from mace.calculators import MACECalculator

            MACE_IMPORT_METHOD = "MACECalculator"
            MACE_AVAILABLE = True
            MACE_OFF_AVAILABLE = False
        except ImportError:
            try:
                import mace
                from mace.calculators import MACECalculator

                MACE_IMPORT_METHOD = "MACECalculator"
                MACE_AVAILABLE = True
                MACE_OFF_AVAILABLE = False
            except ImportError:
                MACE_AVAILABLE = False


class OptimizationLogger:
    def __init__(self, log_queue, structure_name,save_trajectory=True,tetragonal_callback=None,
                 energy_decimals=ENERGY_DECIMALS):
        self.log_queue = log_queue
        self.structure_name = structure_name
        self.step_count = 0
        self.trajectory = [] if save_trajectory else None
        self.save_trajectory = save_trajectory
        self.previous_energy = None
        # A DFT run converged to 1e-8 Ry moves in digits six decimals cannot
        # show, so the QE paths ask for a wider field (see ENERGY_DECIMALS_DFT).
        self.energy_decimals = energy_decimals

        self.step_start_time = None
        self.step_times = deque(maxlen=10)  # Keep last 10 step times for averaging
        self.optimization_start_time = time.time()

    def __call__(self, optimizer=None):
        current_time = time.time()

        if self.step_start_time is not None:
            step_duration = current_time - self.step_start_time
            self.step_times.append(step_duration)

        self.step_start_time = current_time

        if optimizer is not None and hasattr(optimizer, 'atoms'):
            atoms = optimizer.atoms
            # When the optimiser wraps a cell filter (UnitCellFilter / FrechetCellFilter /
            # FixAnglesCellFilter), unwrap to the underlying Atoms so .cell/.positions are available.
            if hasattr(atoms, 'atoms'):
                atoms = atoms.atoms
            self.step_count += 1
            forces = atoms.get_forces()
            max_force = np.max(np.linalg.norm(forces, axis=1))
            energy = atoms.get_potential_energy()

            energy_change = abs(energy - self.previous_energy) if self.previous_energy is not None else float('inf')
            self.previous_energy = energy

            trajectory_step = {
                'step': self.step_count,
                'energy': energy,
                'max_force': max_force,
                'energy_change': energy_change,
                'positions': atoms.positions.copy(),
                'cell': atoms.cell.array.copy(),
                'symbols': atoms.get_chemical_symbols(),
                'forces': forces.copy(),
                'timestamp': current_time
            }
            if self.save_trajectory:
                self.trajectory.append(trajectory_step)

            avg_step_time, estimated_remaining_time, total_estimated_time = self._calculate_time_estimates(optimizer)

            elapsed_time = current_time - self.optimization_start_time
            log_message = (f"  Step {self.step_count}: "
                           f"Energy = {energy:.{self.energy_decimals}f} eV, "
                           f"Max Force = {max_force:.4f} eV/Å, ΔE = {energy_change:.2e} eV")

            # if avg_step_time > 0:
            #    log_message += f" | Avg/step: {avg_step_time:.1f}s"
            #    if estimated_remaining_time:
            #        log_message += f" | Est. remaining: {self._format_time(estimated_remaining_time)}"
            #        log_message += f" | Total est.: {self._format_time(total_estimated_time)}"

            # log_message += f" | Elapsed: {self._format_time(elapsed_time)}"

            self.log_queue.put(log_message)

            # Send enhanced progress data
            self.log_queue.put({
                'type': 'opt_step',
                'structure': self.structure_name,
                'step': self.step_count,
                'energy': energy,
                'max_force': max_force,
                'energy_change': energy_change,
                'total_steps': getattr(optimizer, 'max_steps', None),
                'avg_step_time': avg_step_time,
                'estimated_remaining_time': estimated_remaining_time,
                'total_estimated_time': total_estimated_time,
                'elapsed_time': elapsed_time
            })

            if self.save_trajectory:
                self.log_queue.put({
                    'type': 'trajectory_step',
                    'structure': self.structure_name,
                    'step': self.step_count,
                    'trajectory_data': trajectory_step
                })

    def _calculate_time_estimates(self, optimizer):
        if len(self.step_times) < 2:
            return 0, None, None

        avg_step_time = np.mean(list(self.step_times)[1:]) if len(self.step_times) > 1 else self.step_times[0]

        max_steps = getattr(optimizer, 'max_steps', None)
        if max_steps is None:
            return avg_step_time, None, None

        remaining_steps = max_steps - self.step_count
        estimated_remaining_time = remaining_steps * avg_step_time if remaining_steps > 0 else 0

        elapsed_time = time.time() - self.optimization_start_time
        total_estimated_time = elapsed_time + estimated_remaining_time

        return avg_step_time, estimated_remaining_time, total_estimated_time

    def _format_time(self, seconds):
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f}m"
        else:
            hours = seconds / 3600
            return f"{hours:.1f}h"


def create_xyz_content(trajectory_data, structure_name):
    xyz_content = ""
    for step_data in trajectory_data:
        step = step_data['step']
        energy = step_data['energy']
        positions = step_data['positions']
        cell = step_data['cell']
        symbols = step_data['symbols']
        forces = step_data['forces']
        max_force = step_data['max_force']

        xyz_content += f"{len(positions)}\n"

        a, b, c = np.linalg.norm(cell, axis=1)

        def safe_angle(v1, v2):
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            return np.degrees(np.arccos(cos_angle))

        alpha = safe_angle(cell[1], cell[2])
        beta = safe_angle(cell[0], cell[2])
        gamma = safe_angle(cell[0], cell[1])

        cell_flat = cell.flatten()
        lattice_str = " ".join([f"{x:.6f}" for x in cell_flat])

        comment = (f'Step={step} Energy={energy:.6f} Max_Force={max_force:.6f} '
                   f'Lattice="{lattice_str}" '
                   f'Properties=species:S:1:pos:R:3:forces:R:3')

        xyz_content += f"{comment}\n"

        for i, (symbol, pos, force) in enumerate(zip(symbols, positions, forces)):
            xyz_content += f"{symbol} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f} {force[0]:12.6f} {force[1]:12.6f} {force[2]:12.6f}\n"

    return xyz_content

# MACE-OMOL-0: molecules, trained on OMol25 (ωB97M-V/def2-TZVPD), ASL licence.
# Charge and spin multiplicity are read from atoms.info["charge"/"spin"] and
# default to a neutral singlet - the same as the "omol" head of MACE-MH-1.
MACE_OMOL_MODEL_KEY = "MACE-OMOL-0 (extra large) - Molecules, 83 elem [ωB97M-V]"
MACE_OMOL_URL = ("https://github.com/ACEsuit/mace-foundations/releases/download/"
                 "mace_omol_0/MACE-omol-0-extra-large-1024.model")
MACE_OMOL_HEAD = "omol"

MODEL_FAMILIES = {
    # Not an MLIP: runs ab initio DFT through an external pw.x binary.
    QE_FAMILY_NAME: {
        QE_MODEL_KEY: QE_MODEL_VALUE,
    },
    "MACE": {
        "MACE-MP-0b3 (medium)": "medium-0b3",
        "MACE-MP-0 (small) - Original": "small",
        "MACE-MP-0 (medium) - Original": "medium",
        "MACE-MP-0 (large) - Original": "large",
        "MACE-MP-0b (small) - Improved": "small-0b",
        "MACE-MP-0b (medium) - Improved": "medium-0b",
        "MACE-MP-0b2 (small) - Enhanced": "small-0b2",
        "MACE-MP-0b2 (medium) - Enhanced": "medium-0b2",
        "MACE-MP-0b2 (large) - Enhanced": "large-0b2",
        "MACE-MPA-0 (medium)": "medium-mpa-0",
        "MACE-OMAT-0 (small)": "small-omat-0",
        "MACE-OMAT-0 (medium)": "medium-omat-0",
        "MACE-MATPES-PBE-0 (medium) - No +U": "https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/MACE-matpes-pbe-omat-ft.model",
        "MACE-MATPES-r2SCAN-0 (medium) - r2SCAN": "https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/MACE-matpes-r2scan-omat-ft.model",
        "MACE-OFF23 (small) - Organic": "small",
        "MACE-OFF23 (medium) - Organic": "medium",
        "MACE-OFF23 (large) - Organic": "large",
        # Single-head model whose head is called "omol"; the sidebar fixes it
        # (see MACE_OMOL_MODEL_KEY), every URL-model path then passes head=.
        MACE_OMOL_MODEL_KEY: MACE_OMOL_URL,
        # Dipole/polarizability only - no energies; locks the calculation type.
        MDP_MODEL_KEY: MDP_MODEL_VALUE,
        "MACE-MH-0 (Multi-head Foundation) - Linear": "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-0.model",
        "MACE-MH-1 (Multi-head Foundation) - Non-linear ⭐": "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model",
        "MACE-POLAR-1 (small)  - Polarisable, 83 elem [ωB97M-V]":    "polar-1-s",
        "MACE-POLAR-1 (medium) - Polarisable, 83 elem [ωB97M-V] ⭐": "polar-1-m",
        "MACE-POLAR-1 (large)  - Polarisable, 83 elem [ωB97M-V]":    "polar-1-l",
        # Fine-tuned for metal-organic frameworks, see helpers/umof_models.py.
        **UMOF_MODELS,
        "Custom MACE Model 🔧": "custom",
    },
    "UPET / PET-MAD": {
        "UPET PET-MAD-1.5 (XS) - Materials & Molecules 102 elem [r2SCAN]": "upet:pet-mad-xs:1.5.0",
        "UPET PET-MAD-1.5 (S) - Materials & Molecules 102 elem [r2SCAN] ⭐": "upet:pet-mad-s:1.5.0",
        "UPET PET-MAD (S) - Materials & Molecules [PBEsol]": "upet:pet-mad-s:1.0.2",
        "UPET PET-OMAD (XS) - Materials & Molecules [PBEsol]": "upet:pet-omad-xs:1.0.0",
        "UPET PET-OMAD (S) - Materials & Molecules [PBEsol]": "upet:pet-omad-s:1.0.0",
        "UPET PET-OMAD (L) - Materials & Molecules [PBEsol]": "upet:pet-omad-l:0.1.0",
        "UPET PET-OAM (L) - Materials Discovery [PBE]": "upet:pet-oam-l:1.0.0",
        "UPET PET-OAM (XL) - Materials Discovery [PBE]": "upet:pet-oam-xl:1.0.0",
        "UPET PET-OMat (XS) - Materials [PBE]": "upet:pet-omat-xs:1.0.0",
        "UPET PET-OMat (S) - Materials [PBE]": "upet:pet-omat-s:1.0.0",
        "UPET PET-OMat (M) - Materials [PBE]": "upet:pet-omat-m:1.0.0",
        "UPET PET-OMat (L) - Materials [PBE]": "upet:pet-omat-l:0.1.0",
        "UPET PET-OMat (XL) - Materials [PBE]": "upet:pet-omat-xl:1.0.0",
        "UPET PET-OMATPES (L) - Materials [r2SCAN]": "upet:pet-omatpes-l:0.1.0",
        "UPET PET-SPICE (S) - Molecules [wB97M-D3]": "upet:pet-spice-s:1.0.0",
        "UPET PET-SPICE (L) - Molecules [wB97M-D3]": "upet:pet-spice-l:0.1.0",
        "Custom UPET Model (.ckpt) 🔧": "upet:custom",
    },
    "CHGNet": {
        "CHGNet-0.3.0 (Latest Universal) ⭐": "chgnet-0.3.0",
        "CHGNet-0.2.0 (Legacy Universal)": "chgnet-0.2.0",
    },
    "SevenNet": {
        # --- Nano: 105k-parameter distillation of the Omni "mpa" task. Four
        # single-task checkpoints that differ only in the radial cutoff, so the
        # cutoff is chosen through the keyword and there is no modal argument.
        # A larger cutoff is more accurate but slower.
        "SevenNet-Nano 5.5 Å (Lightweight, distilled from Omni mpa) ⭐": "7net-nano-5.5",
        "SevenNet-Nano 4.5 Å (Lightweight, fastest)": "7net-nano-4.5",
        "SevenNet-Nano 5.0 Å (Lightweight)": "7net-nano-5.0",
        "SevenNet-Nano 6.0 Å (Lightweight, largest cutoff)": "7net-nano-6.0",
        "SevenNet-0": "7net-0",
        "SevenNet-MF-OMPA (MPA Modal)": "7net-mf-ompa-mpa",
        "SevenNet-MF-OMPA (OMat24 Modal)": "7net-mf-ompa-omat24",
        "SevenNet-OMAT24": "7net-omat",
        "SevenNet-L3I5": "7net-l3i5",
        "SevenNet-Omni (mpa) - PBE(+U) ⭐": "7net-omni-mpa",
        "SevenNet-Omni (omat24) - PBE(+U)": "7net-omni-omat24",
        "SevenNet-Omni (matpes_pbe) - PBE": "7net-omni-matpes_pbe",
        "SevenNet-Omni (oc20) - RPBE": "7net-omni-oc20",
        "SevenNet-Omni (oc22) - PBE(+U)": "7net-omni-oc22",
        "SevenNet-Omni (odac23) - PBE-D3": "7net-omni-odac23",
        "SevenNet-Omni (omol25_low) - ωB97M-V": "7net-omni-omol25_low",
        "SevenNet-Omni (omol25_high) - ωB97M-V*": "7net-omni-omol25_high",
        "SevenNet-Omni (spice) - ωB97M": "7net-omni-spice",
        "SevenNet-Omni (qcml) - PBE0": "7net-omni-qcml",
        "SevenNet-Omni (pet_mad) - PBEsol": "7net-omni-pet_mad",
        "SevenNet-Omni (mp_r2scan) - r²SCAN": "7net-omni-mp_r2scan",
        "SevenNet-Omni (matpes_r2scan) - r²SCAN": "7net-omni-matpes_r2scan",
        "Custom SevenNet Model (.pth) 🔧": "7net:custom",
    },
    "MatterSim": {
        "MatterSim-v1.0.0-1M (Fast Universal)": "mattersim-1m",
        "MatterSim-v1.0.0-5M (Accurate Universal) ⭐": "mattersim-5m",
    },
    "ORB": {
        "ORB-v3 Conservative OMAT (Recommended) ⭐": "orb_v3_conservative_inf_omat",
        "ORB-v3 Conservative OMol (Molecular)": "orb_v3_conservative_omol",
        "ORB-v3 Direct OMAT (Fast)": "orb_v3_direct_inf_omat",
        "ORB-v3 Direct OMol (Molecular Fast)": "orb_v3_direct_omol",
        "ORB-v3 Conservative 20-neighbors OMAT": "orb_v3_conservative_20_omat",
        "ORB-v3 Direct 20-neighbors OMAT": "orb_v3_direct_20_omat",
        "ORB-v2 (Legacy)": "orb_v2",
        "OrbMol-v1 Conservative (Molecular, OMol25)": "orbmol_v1_conservative",
        "OrbMol-v1 Direct (Molecular, OMol25)": "orbmol_v1_direct",
        "OrbMol-v2 (Learnable Electrostatics, OMol25+OPoly26) ⭐": "orbmol_v2",
    },
    "Nequix": {
        # --- OAM models (OMat24 + sAlex + MPtrj), broadest training data ---
        "Nequix-OAM-1-PFT (OMat24+sAlex+MPtrj+MDR Phonon) ⭐": "nequix-oam-1-pft",
        "Nequix-OAM-1 (OMat24+sAlex+MPtrj) ⭐": "nequix-oam-1",
        # --- OMat24 only ---
        "Nequix-OMAT-1 (OMat24, VASP 54)": "nequix-omat-1",
        # --- MPtrj models ---
        "Nequix-MP-1-PFT (MPtrj+MDR Phonon)": "nequix-mp-1-pft",
        # nequix-mp-1-pft-no-cotrain is in the nequix registry but its checkpoint
        # URL 404s upstream, so it is deliberately not offered here.
        "Nequix-MP-1 (MPtrj, Universal Materials)": "nequix-mp-1",
    },
    # Allegro and NequIP share one family: same package, same loader, and the
    # model id carries the architecture. Names must not start with "Nequix",
    # which is a different code path dispatched on that prefix.
    "Allegro / NequIP": {
        # --- Allegro architecture (strictly local, scales to large systems) ---
        "Allegro-OAM-L (OMat24+sAlex+MPtrj) ⭐": "nequip.net:mir-group/Allegro-OAM-L:0.1",
        "Allegro-MP-L (MPtrj)": "nequip.net:mir-group/Allegro-MP-L:0.1",
        # --- NequIP architecture ---
        "NequIP-OAM-XL (OMat24+sAlex+MPtrj, largest)": "nequip.net:mir-group/NequIP-OAM-XL:0.1",
        "NequIP-OAM-L (OMat24+sAlex+MPtrj) ⭐": "nequip.net:mir-group/NequIP-OAM-L:0.1",
        "NequIP-OAM-M (OMat24+sAlex+MPtrj, medium)": "nequip.net:mir-group/NequIP-OAM-M:0.1",
        "NequIP-OAM-S (OMat24+sAlex+MPtrj, small/fast)": "nequip.net:mir-group/NequIP-OAM-S:0.1",
        "NequIP-MP-L (MPtrj)": "nequip.net:mir-group/NequIP-MP-L:0.1",
    },
    "GRACE": {
        # --- SMAX models (recommended for general use) ---
        "GRACE-1L-SMAX-large (SMAX only, 1L)": "GRACE-1L-SMAX-large",
        "GRACE-1L-SMAX-OMAT-large (SMAX+OMat24, 1L) ⭐": "GRACE-1L-SMAX-OMAT-large",
        "GRACE-2L-SMAX-medium (SMAX only, 2L)": "GRACE-2L-SMAX-medium",
        "GRACE-2L-SMAX-large (SMAX only, 2L)": "GRACE-2L-SMAX-large",
        "GRACE-2L-SMAX-OMAT-medium (SMAX+OMat24, 2L) ⭐": "GRACE-2L-SMAX-OMAT-medium",
        "GRACE-2L-SMAX-OMAT-large (SMAX+OMat24, 2L) ⭐": "GRACE-2L-SMAX-OMAT-large",
        # --- OMAT models ---
        "GRACE-FS-OMAT (OMat24, FS-like local, fastest)": "GRACE-FS-OMAT",
        "GRACE-1L-OMAT (OMat24, small)": "GRACE-1L-OMAT",
        "GRACE-1L-OMAT-medium-base (OMat24, medium base)": "GRACE-1L-OMAT-medium-base",
        "GRACE-1L-OMAT-medium-ft-E (OMat24, medium, energy fine-tuned) ⭐": "GRACE-1L-OMAT-medium-ft-E",
        "GRACE-1L-OMAT-large-base (OMat24, large base)": "GRACE-1L-OMAT-large-base",
        "GRACE-1L-OMAT-large-ft-E (OMat24, large, energy fine-tuned)": "GRACE-1L-OMAT-large-ft-E",
        "GRACE-2L-OMAT (OMat24, small)": "GRACE-2L-OMAT",
        "GRACE-2L-OMAT-medium-base (OMat24, medium base)": "GRACE-2L-OMAT-medium-base",
        "GRACE-2L-OMAT-medium-ft-E (OMat24, medium, energy fine-tuned) ⭐": "GRACE-2L-OMAT-medium-ft-E",
        "GRACE-2L-OMAT-large-base (OMat24, large base)": "GRACE-2L-OMAT-large-base",
        "GRACE-2L-OMAT-large-ft-E (OMat24, large, energy fine-tuned)": "GRACE-2L-OMAT-large-ft-E",
        # --- OAM models (OMat24 + sAlex + MPtraj) ---
        "GRACE-FS-OAM (OAM, FS-like local, fastest)": "GRACE-FS-OAM",
        "GRACE-1L-OAM (OAM, small)": "GRACE-1L-OAM",
        "GRACE-1L-OMAT-medium-ft-AM (OAM, medium)": "GRACE-1L-OMAT-medium-ft-AM",
        "GRACE-1L-OMAT-large-ft-AM (OAM, large)": "GRACE-1L-OMAT-large-ft-AM",
        "GRACE-2L-OAM (OAM, small)": "GRACE-2L-OAM",
        "GRACE-2L-OMAT-medium-ft-AM (OAM, medium) ⭐": "GRACE-2L-OMAT-medium-ft-AM",
        "GRACE-2L-OMAT-large-ft-AM (OAM, large) ⭐": "GRACE-2L-OMAT-large-ft-AM",
        # --- Legacy MP models ---
        "GRACE-1L-MP-r6 (MPtraj, 6Å cutoff)": "GRACE-1L-MP-r6",
        "GRACE-2L-MP-r5 (MPtraj, 5Å cutoff)": "GRACE-2L-MP-r5",
        "GRACE-2L-MP-r6 (MPtraj, 6Å cutoff)": "GRACE-2L-MP-r6",
        "Custom GRACE Model (local) 🔧": "grace:custom",
    },
    # Script-only: gated weights + its own torch pin, see helpers/uma_models.py.
    UMA_FAMILY_NAME: UMA_MODELS,
    # Script-only by default: deepmd-kit pins its own torch, so it only runs
    # in-process when the app itself is started from the DPA environment.
    DPA_FAMILY_NAME: DPA_MODELS,
    ALIGNN_FAMILY_NAME: ALIGNN_MODELS,
    PROPHET_FAMILY_NAME: PROPHET_MODELS,
    HYFF_FAMILY_NAME: HYFF_MODELS,
    # NEP runs only in GPUMD (external CUDA binary), see helpers/nep_models.py.
    NEP_FAMILY_NAME: NEP_MODELS,
}

# Which model a family opens on when it is selected. Keyed on the model id
# rather than its menu label, so re-wording a label cannot silently break it.
# A saved selected_model belonging to the family still takes precedence.
FAMILY_DEFAULT_MODEL = {
    # The DPA list is ordered by reported accuracy, so slot 0 is DPA4-Plus --
    # the heaviest model in the family. Open on Neo instead: it is what the
    # model card recommends for general use, at ~1/8 the parameters and
    # 12.1 vs 10.0 meV/atom. Both are CC-BY-NC-4.0; DPA-3.3-1M (Omat24) is the
    # one to switch to when the licence has to be permissive.
    DPA_FAMILY_NAME:  "dpa:deepmodelingcommunity/DPA4-OMat24|DPA4-Neo-OMat24-v20260805.pt||",
    "GRACE":          "GRACE-2L-OMAT-medium-ft-AM",
    "MatterSim":      "mattersim-5m",
    "UPET / PET-MAD": "upet:pet-mad-s:1.5.0",
    HYFF_FAMILY_NAME: "hyff:mat-pro",
    NEP_FAMILY_NAME:  "nep:nep89",
}

# Flat dict kept for backward compatibility (script generation, etc.)
MACE_MODELS = {k: v for family in MODEL_FAMILIES.values() for k, v in family.items()}

# ---------------------------------------------------------------------------
# Per-model-family environment setup instructions.
#
# Used in online mode to tell the user which packages they need to install in a
# fresh virtual environment before running the standalone script they generated.
# The keys match the family names used in MODEL_FAMILIES.
# ---------------------------------------------------------------------------
# Only the packages the *generated standalone script* actually imports are
# listed here (ase, pymatgen, numpy, pandas, matplotlib, torch, the MLIP package
# itself, plus matscipy/phonopy for relaxation/phonon runs). The GUI-only
# packages from requirements.txt (streamlit, plotly, py3Dmol, psutil, gputil, …)
# are intentionally left out. Versions match the project's requirements files.
_CORE_SCI = "ase==3.29.0 pymatgen==2025.10.7 matscipy==1.2.0 phonopy==2.40.0 numpy pandas matplotlib"
_CORE_SCI_ASE327 = "ase==3.27.0 pymatgen==2025.10.7 matscipy==1.2.0 phonopy==2.40.0 numpy pandas matplotlib"

FAMILY_ENV_SETUP = {
    QE_FAMILY_NAME: QE_ENV_SETUP,
    "MACE": {
        "pip": f"pip install torch==2.8.0 mace-torch==0.3.17 torch-dftd {_CORE_SCI}",
        "note": "mace-torch on torch 2.8 (torch-dftd is needed for D3 dispersion in MACE-MH).",
    },
    "UPET / PET-MAD": {
        "pip": f"pip install upet==0.2.1 torch-dftd {_CORE_SCI_ASE327}",
        "note": "upet / PET-MAD pins ASE 3.27 (torch-dftd is needed for dispersion).",
    },
    "CHGNet": {
        "pip": f"pip install torch==2.8.0 chgnet==0.3.8 {_CORE_SCI}",
        "note": "chgnet on torch 2.8.",
    },
    "SevenNet": {
        # SevenNet-Nano only exists on the development branch (0.13.1.dev); the
        # 0.13.0 release on PyPI does not know the 7net-nano-* keywords, so
        # install sevenn straight from the GitHub main branch.
        "pip": (
            f"pip install torch==2.8.0 "
            f"\"sevenn @ git+https://github.com/MDIL-SNU/SevenNet.git@main\" {_CORE_SCI}"
        ),
        "note": "sevenn from the GitHub main branch on torch 2.8 (SevenNet-Nano is not in the 0.13.0 release).",
    },
    "ORB": {
        "pip": (
            f"pip install torch==2.8.0 orb-models==0.7.0 {_CORE_SCI} "
            "\"pynanoflann @ git+https://github.com/dwastberg/pynanoflann.git@af434039ae14bedcbb838a7808924d6689274168\""
        ),
        "note": "orb-models on torch 2.8 (ORB needs pynanoflann from GitHub).",
    },
    "Nequix": {
        "pip": f"pip install nequix==0.4.5 {_CORE_SCI}",
        "note": "nequix runs on JAX (pip pulls jax[cuda12] on Linux), not torch.",
    },
    "Allegro / NequIP": {
        "pip": f"pip install torch==2.8.0 nequip-allegro==0.8.3 {_CORE_SCI}",
        "note": "nequip-allegro on torch 2.8; models download from nequip.net on first use.",
    },
    "MatterSim": {
        # mattersim 1.2.3+ pulls in phono3py, which needs phonopy>=3.5 and so
        # cannot coexist with the phonopy this app uses; 1.2.2 is the last
        # phono3py-free release. MatterSim also does not support ASE 3.27+ yet.
        # matscipy is dropped here on purpose: it needs ase>=3.26, which
        # MatterSim's ase==3.25 pin rules out, and only NequIP/Allegro use it.
        "pip": ("pip install torch \"mattersim==1.2.0\" ase==3.25.0 "
                "pymatgen==2025.10.7 phonopy==2.41.0 "
                "numpy pandas matplotlib"),
        "note": "mattersim needs its own environment (pinned to 1.2.0 on ASE 3.25).",
    },
    "GRACE": {
        "pip": f"pip install tensorpotential torch==2.8.0 scipy==1.17.1 {_CORE_SCI_ASE327}",
        "note": "GRACE needs tensorpotential on torch 2.8 (and ASE 3.27).",
    },
    UMA_FAMILY_NAME: UMA_ENV_SETUP,
    DPA_FAMILY_NAME: DPA_ENV_SETUP,
    ALIGNN_FAMILY_NAME: ALIGNN_ENV_SETUP,
    PROPHET_FAMILY_NAME: PROPHET_ENV_SETUP,
    HYFF_FAMILY_NAME: HYFF_ENV_SETUP,
    NEP_FAMILY_NAME: NEP_ENV_SETUP,
}


def render_online_script_setup_info(selected_family, selected_model):
    """In online mode, explain how to run the generated standalone script:
    create a virtual environment, install the right packages for the selected
    MLIP, drop the structures next to the script, and run it."""
    setup = FAMILY_ENV_SETUP.get(selected_family, FAMILY_ENV_SETUP["MACE"])
    st.info(
        f"📦 **Before running the generated script for `{selected_model}` "
        f"({selected_family}):**\n\n"
        f"1. **Create & activate a virtual environment** (so packages don't clash):\n"
        f"   ```bash\n"
        f"   python3 -m venv mlip_env\n"
        f"   source mlip_env/bin/activate      # Windows: mlip_env\\Scripts\\activate\n"
        f"   ```\n"
        f"2. **Install only the packages needed** to run the generated script for "
        f"the selected MLIP — {setup['note']}\n"
        f"   ```bash\n"
        f"   {setup['pip']}\n"
        f"   ```\n"
        f"3. **Put every structure you want to compute** (`.cif`, `POSCAR`/`.vasp`, "
        f"extended `.xyz`, `.lmp`, …) **into the same folder as the downloaded script.**\n"
        f"4. **Run the script** from that folder:\n"
        f"   ```bash\n"
        f"   python <downloaded_script>.py\n"
        f"   ```\n\n"
        f"💡 Use the **📂 Generate Python Script (Will use POSCAR/CIF files in the same "
        f"folder ...)** button below — it reads the structures sitting next to it."
    )


def is_url_model(model_size):
    return isinstance(model_size, str) and (model_size.startswith("http://") or model_size.startswith("https://"))


def is_multihead_model(selected_model):
    # uMOF-MH names MACE-MH-1 in its label, but has its own fixed head.
    if is_umof_model(selected_model):
        return False
    return "Multi-head" in selected_model or "MH-0" in selected_model or "MH-1" in selected_model

def is_polar_model(selected_model_name):
    return "POLAR" in selected_model_name.upper()

def is_orbmol_model(selected_model_name, model_size=None):
    """OrbMol family models (orbmol_v1_*, orbmol_v2). Require atoms.info['charge'] and atoms.info['spin']."""
    if selected_model_name and "ORBMOL" in selected_model_name.upper():
        return True
    if isinstance(model_size, str) and model_size.lower().startswith("orbmol"):
        return True
    return False

def download_mace_foundation_model(model_url, log_queue=None):
    from pathlib import Path
    import urllib.request


    model_filename = model_url.split("/")[-1]

    cache_dir = Path.home() / ".cache" / "mace_foundation_models"
    cache_dir.mkdir(parents=True, exist_ok=True)

    model_path = cache_dir / model_filename

    if model_path.exists():
        if log_queue:
            log_queue.put(f"✅ Using cached model: {model_filename}")
            log_queue.put(f"   Location: {model_path}")
        return str(model_path)

    # Download the model
    if log_queue:
        log_queue.put(f"📥 Downloading foundation model: {model_filename}")
        log_queue.put(f"   This may take a few minutes (38-57 MB)...")

    try:
        urllib.request.urlretrieve(model_url, str(model_path))

        if log_queue:
            log_queue.put(f"✅ Model downloaded successfully!")
            log_queue.put(f"   Cached at: {model_path}")

        return str(model_path)

    except Exception as e:
        if log_queue:
            log_queue.put(f"❌ Failed to download model: {str(e)}")
        if model_path.exists():
            model_path.unlink()
        raise Exception(f"Failed to download MACE foundation model: {str(e)}")

PHONON_ZERO_THRESHOLD = 0.001  # meV


def filter_near_zero_frequencies(frequencies, threshold=PHONON_ZERO_THRESHOLD):
    filtered = frequencies.copy()
    mask = np.abs(filtered) < threshold
    filtered[mask] = 0.0
    return filtered


MACE_ELEMENTS = {
    "MACE-MP-0": ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
                  "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
                  "Kr",
                  "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",
                  "Xe",
                  "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
                  "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra",
                  "Ac", "Th", "Pa", "U", "Np", "Pu"],
    "MACE-OFF": ["H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]

}


def view_structure(structure, height=300, width=400):
    try:
        cif_writer = CifWriter(structure)
        cif_string = str(cif_writer)

        view = py3Dmol.view(width=width, height=height)
        view.addModel(cif_string, 'cif')
        view.setStyle({'sphere': {'scale': 0.6}})
        view.addUnitCell()
        view.zoomTo()

        return view._make_html()
    except:
        return f"<div style='height:{height}px;width:{width}px;background-color:#f0f0f0;display:flex;align-items:center;justify-content:center;'>Structure preview unavailable</div>"


def check_mace_compatibility(structure, selected_model_key="MACE-MP-0 (medium) - Original"):
    elements = list(set([site.specie.symbol for site in structure]))

    if "OFF" in selected_model_key:
        model_type = "MACE-OFF"
    else:
        model_type = "MACE-MP-0"

    supported_elements = MACE_ELEMENTS[model_type]
    unsupported = [elem for elem in elements if elem not in supported_elements]

    return len(unsupported) == 0, unsupported, elements, model_type


def get_model_type_from_selection(selected_model_name):
    if selected_model_name in HYFF_MODELS:
        return "HyFF", "Tencent Hunyuan force field (materials: H-Pu, molecules: H-Bi)"
    if "OFF" in selected_model_name:
        return "MACE-OFF", "Organic molecules (H, C, N, O, F, P, S, Cl, Br, I)"
    elif "SevenNet" in selected_model_name:
        return "SevenNet", "Universal potential (89 elements)"
    elif "MatterSim" in selected_model_name:
        return "MatterSim", "Universal potential (89 elements, high T/P, specifically made for bulk materials)"
    elif "ORB" in selected_model_name:
        return "ORB", "Universal potential with confidence estimation"
    elif "Nequix" in selected_model_name:
        return "Nequix", "Universal materials potential (foundation model)"
    elif selected_model_name.startswith("Allegro"):
        return "Allegro", "Universal potential (foundation model, strictly local)"
    elif selected_model_name.startswith("NequIP"):
        return "NequIP", "Universal potential (foundation model)"
    else:
        return "Model", "foundation"


def pymatgen_to_ase(structure):
    atoms = Atoms(
        symbols=[str(site.specie) for site in structure],
        positions=structure.cart_coords,
        cell=structure.lattice.matrix,
        pbc=True
    )

    wrapped_atoms = wrap_positions_in_cell(atoms)

    if hasattr(structure, 'constraints_info') and structure.constraints_info:
        if isinstance(structure.constraints_info, list):
            wrapped_atoms.set_constraint(structure.constraints_info)
        else:
            wrapped_atoms.set_constraint([structure.constraints_info])

    return wrapped_atoms


def _save_qe_defaults(qe_settings):
    """Persist the Quantum ESPRESSO panel to default_settings.json.

    Kept next to the other defaults so a saved pw.x path, pseudopotential
    library and cutoffs survive a restart. Returns True when it was written.
    """
    if ONLINE_MODE:
        return False
    settings = dict(st.session_state.default_settings)
    settings['qe_settings'] = dict(qe_settings)
    if save_default_settings(settings):
        st.session_state.default_settings = settings
        return True
    return False


def structure_to_cif(structure, symprec=None):
    """CIF text for a pymatgen structure, site properties included.

    CifWriter formats every site property with "{:.8f}", so a non-numeric one
    (a selective_dynamics flag triple, a per-atom vector) makes it raise
    "unsupported format string passed to list.__format__". Scalars are kept,
    short numeric vectors become one column per component, the rest is dropped.
    """
    from pymatgen.io.cif import CifWriter

    struct = structure.copy()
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
                continue
            struct.remove_site_property(name)
            labels = "xyz" if len(sample) == 3 else None
            for i, column in enumerate(columns):
                struct.add_site_property(
                    f"{name}_{labels[i] if labels else i + 1}", column)
        else:
            struct.remove_site_property(name)
    return str(CifWriter(struct, symprec=symprec, write_site_properties=True))


def calculate_atomic_reference_energies(unique_elements, calculator, log_queue):
    reference_energies = {}

    log_queue.put("Calculating atomic reference energies...")

    for element in unique_elements:
        try:
            log_queue.put(f"  Calculating reference energy for {element}...")

            atom = Atoms(element, positions=[(0, 0, 0)], cell=[20, 20, 20], pbc=True)
            atom.calc = calculator

            energy = atom.get_potential_energy()
            reference_energies[element] = energy

            log_queue.put(f"  ✅ {element}: {energy:.6f} eV")

        except Exception as e:
            log_queue.put(f"  ❌ Failed to calculate reference energy for {element}: {str(e)}")
            reference_energies[element] = None

    return reference_energies


def get_atomic_concentrations(structure):
    element_counts = {}
    total_atoms = len(structure)

    for site in structure:
        element = site.specie.symbol
        element_counts[element] = element_counts.get(element, 0) + 1

    concentrations = {}
    for element, count in element_counts.items():
        concentrations[element] = (count / total_atoms) * 100

    return concentrations


def get_all_elements_from_results(results):
    all_elements = set()
    for result in results:
        if 'structure' in result and result['structure']:
            for site in result['structure']:
                all_elements.add(site.specie.symbol)
    return sorted(list(all_elements))


def calculate_formation_energy(structure_energy, structure, reference_energies):
    if structure_energy is None:
        return None

    element_counts = {}
    for site in structure:
        element = site.specie.symbol
        element_counts[element] = element_counts.get(element, 0) + 1

    total_reference_energy = 0
    for element, count in element_counts.items():
        if element not in reference_energies or reference_energies[element] is None:
            return None
        total_reference_energy += count * reference_energies[element]

    total_atoms = sum(element_counts.values())
    formation_energy_per_atom = (structure_energy - total_reference_energy) / total_atoms

    return formation_energy_per_atom


def create_cell_filter(atoms, optimization_params):
    pressure = optimization_params.get('pressure', 0.0)
    cell_constraint = optimization_params.get('cell_constraint', 'Lattice parameters only (fix angles)')
    optimize_lattice = optimization_params.get('optimize_lattice', {'a': True, 'b': True, 'c': True})
    hydrostatic = optimization_params.get('hydrostatic_strain', False)

    pressure_eV_A3 = pressure * 0.00624150913

    if cell_constraint == "Full cell (lattice + angles)":
        if hydrostatic:
            return FrechetCellFilter(atoms, scalar_pressure=pressure_eV_A3, hydrostatic_strain=True)
        else:
            return FrechetCellFilter(atoms, scalar_pressure=pressure_eV_A3)

    elif cell_constraint == "Tetragonal (a=b, optimize a and c)":

        return FrechetCellFilter(atoms, scalar_pressure=pressure_eV_A3)

    else:  # "Lattice parameters only (fix angles)"
        if hydrostatic:
            return UnitCellFilter(atoms, scalar_pressure=pressure_eV_A3, hydrostatic_strain=True)
        else:
            # Scale each lattice vector's length independently while keeping its
            # direction fixed, so the cell angles are preserved exactly for any
            # cell (a Cartesian shear mask only does this for orthogonal cells).
            axis_mask = (optimize_lattice['a'], optimize_lattice['b'], optimize_lattice['c'])
            return FixAnglesCellFilter(atoms, axis_mask=axis_mask, scalar_pressure=pressure_eV_A3)


# Lattice-relaxation options shared by the Phonon and Elastic pre-optimisation.
LATTICE_OPT_LABELS = {
    "Atomic positions only": "none",
    "Atoms + lattice parameters (a, b, c; fix angles)": "lengths",
    "Atoms + full lattice (lengths + angles)": "full",
}


def spg_label(dataset):
    """'Fm-3m (#225)' from an ASE/spglib symmetry dataset.

    Recent spglib returns a ``SpglibDataset`` whose dict interface is
    deprecated; older versions returned a plain dict. Handle both.
    """
    sym = getattr(dataset, "international", None)
    num = getattr(dataset, "number", None)
    if sym is None and hasattr(dataset, "get"):
        sym, num = dataset.get("international"), dataset.get("number")
    return f"{sym or 'unknown'} (#{num if num is not None else '?'})"


def build_relax_target(atoms, lattice_mode):
    """Wrap ``atoms`` in a cell filter for a pre-relaxation step.

    ``lattice_mode``:
        ``'none'``    – optimise atomic positions only (cell held fixed)
        ``'lengths'`` – optimise atoms + a, b, c lengths (angles fixed)
        ``'full'``    – optimise atoms + full cell (lengths and angles)

    Returns ``(opt_target, description)``. The optimiser is run on
    ``opt_target`` but the underlying ``atoms`` object is updated in place.
    Falls back to atoms-only when the cell-filter classes are unavailable.
    """
    if lattice_mode in ("lengths", "full") and CELL_OPT_AVAILABLE:
        if lattice_mode == "lengths":
            # FixAnglesCellFilter scales a, b, c lengths with directions frozen,
            # so angles stay fixed for non-orthogonal cells too.
            return (FixAnglesCellFilter(atoms),
                    "atoms + lattice lengths (a, b, c; angles fixed)")
        return FrechetCellFilter(atoms), "atoms + full lattice (lengths + angles)"
    return atoms, "atomic positions only"


def check_selective_dynamics(atoms):
    if not hasattr(atoms, 'constraints') or not atoms.constraints:
        return False, 0, len(atoms)

    total_atoms = len(atoms)
    constrained_atoms = set()

    for constraint in atoms.constraints:
        try:
            if isinstance(constraint, FixAtoms):
                fixed_indices = constraint.get_indices()
                constrained_atoms.update(fixed_indices)
            else:
                constrained_atoms.add(0)
        except Exception:
            continue

    has_constraints = len(constrained_atoms) > 0
    total_constrained = len(constrained_atoms)


    return has_constraints, total_constrained, total_atoms


def setup_optimization_constraints(atoms, optimization_params):
    opt_type = optimization_params.get('optimization_type', 'Both atoms and cell')

    has_constraints, total_constrained, total_atoms = check_selective_dynamics(atoms)

    # Preserve existing constraints
    existing_constraints = atoms.constraints if hasattr(atoms, 'constraints') and atoms.constraints else []

    if opt_type == "Atoms only (fixed cell)":
        # Keep existing constraints (selective dynamics)
        return atoms, None, None

    elif opt_type == "Cell only (fixed atoms)":
        # For cell-only optimization, we want to keep atoms fixed
        existing = list(atoms.constraints) if atoms.constraints else []
        atoms.set_constraint(existing + [FixAtoms(indices=list(range(len(atoms))))])

        cell_constraint = optimization_params.get('cell_constraint', 'Lattice parameters only (fix angles)')

        # Handle tetragonal for cell-only optimization
        if cell_constraint == "Tetragonal (a=b, optimize a and c)":
            mask = [True, True, True, False, False, False]  # a, b, c can change; angles fixed
            pressure = optimization_params.get('pressure', 0.0)
            pressure_eV_A3 = pressure * 0.00624150913

            cell_filter = UnitCellFilter(atoms, mask=mask, scalar_pressure=pressure_eV_A3)

            # Create callback to enforce a=b after each step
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

            return cell_filter, "cell_only", enforce_tetragonal
        else:
            cell_filter = create_cell_filter(atoms, optimization_params)
            return cell_filter, "cell_only", None

    else:  # Both atoms and cell

        cell_constraint = optimization_params.get('cell_constraint', 'Lattice parameters only (fix angles)')

        if cell_constraint == "Tetragonal (a=b, optimize a and c)":
            mask = [True, True, True, False, False, False]  # a, b, c can change; angles fixed

            pressure = optimization_params.get('pressure', 0.0)
            pressure_eV_A3 = pressure * 0.00624150913

            cell_filter = UnitCellFilter(atoms, mask=mask, scalar_pressure=pressure_eV_A3)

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

            return cell_filter, "both", enforce_tetragonal

        cell_filter = create_cell_filter(atoms, optimization_params)
        return cell_filter, "both", None


class CellOptimizationLogger:
    def __init__(self, log_queue, structure_name, opt_mode="both",save_trajectory=True, tetragonal_callback=None,
                 energy_decimals=ENERGY_DECIMALS):
        self.log_queue = log_queue
        self.structure_name = structure_name
        self.step_count = 0
        self.trajectory = [] if save_trajectory else None
        self.save_trajectory = save_trajectory
        self.previous_energy = None
        self.energy_decimals = energy_decimals
        self.opt_mode = opt_mode
        self.tetragonal_callback = tetragonal_callback

        self.step_start_time = None
        self.step_times = deque(maxlen=10)
        self.optimization_start_time = time.time()

    def __call__(self, optimizer=None):
        current_time = time.time()

        if self.step_start_time is not None:
            step_duration = current_time - self.step_start_time
            self.step_times.append(step_duration)

        self.step_start_time = current_time

        if optimizer is not None:
            if hasattr(optimizer.atoms, 'atoms'):
                atoms = optimizer.atoms.atoms
            else:
                atoms = optimizer.atoms

            self.step_count += 1

            try:
                forces = atoms.get_forces()
                max_force = np.max(np.linalg.norm(forces, axis=1))
                energy = atoms.get_potential_energy()
                stress = None
                max_stress = 0.0

                if self.opt_mode in ["cell_only", "both"]:
                    try:
                        stress_voigt = atoms.get_stress(voigt=True)
                        stress = stress_voigt
                        max_stress = np.max(np.abs(stress_voigt))
                    except Exception as e:
                        self.log_queue.put(f"  Warning: Could not get stress: {str(e)}")

                energy_change = abs(energy - self.previous_energy) if self.previous_energy is not None else float('inf')
                self.previous_energy = energy

                trajectory_step = {
                    'step': self.step_count,
                    'energy': energy,
                    'max_force': max_force,
                    'max_stress': max_stress,
                    'energy_change': energy_change,
                    'positions': atoms.positions.copy(),
                    'cell': atoms.cell.array.copy(),
                    'symbols': atoms.get_chemical_symbols(),
                    'forces': forces.copy(),
                    'stress': stress.copy() if stress is not None else None,
                    'timestamp': current_time
                }
                if self.save_trajectory:
                    self.trajectory.append(trajectory_step)

                avg_step_time, estimated_remaining_time, total_estimated_time = self._calculate_time_estimates(
                    optimizer)

                elapsed_time = current_time - self.optimization_start_time

                energy_text = (f"  Step {self.step_count}: "
                               f"Energy = {energy:.{self.energy_decimals}f} eV, ")
                if self.opt_mode == "cell_only":
                    log_message = (energy_text +
                                   f"Max Stress = {max_stress:.4f} GPa, ΔE = {energy_change:.2e} eV")
                elif self.opt_mode == "both":
                    log_message = (energy_text +
                                   f"Max Force = {max_force:.4f} eV/Å, Max Stress = {max_stress:.4f} GPa, "
                                   f"ΔE = {energy_change:.2e} eV")
                else:
                    log_message = (energy_text +
                                   f"Max Force = {max_force:.4f} eV/Å, ΔE = {energy_change:.2e} eV")

                # if avg_step_time > 0:
                #    log_message += f" | Avg/step: {avg_step_time:.1f}s"
                #    if estimated_remaining_time:
                #        log_message += f" | Est. remaining: {self._format_time(estimated_remaining_time)}"
                #        log_message += f" | Total est.: {self._format_time(total_estimated_time)}"

                # log_message += f" | Elapsed: {self._format_time(elapsed_time)}"

                self.log_queue.put(log_message)

                self.log_queue.put({
                    'type': 'opt_step',
                    'structure': self.structure_name,
                    'step': self.step_count,
                    'energy': energy,
                    'max_force': max_force,
                    'max_stress': max_stress,
                    'energy_change': energy_change,
                    'total_steps': getattr(optimizer, 'max_steps', None),
                    'avg_step_time': avg_step_time,
                    'estimated_remaining_time': estimated_remaining_time,
                    'total_estimated_time': total_estimated_time,
                    'elapsed_time': elapsed_time
                })

                if self.save_trajectory:
                    self.log_queue.put({
                        'type': 'trajectory_step',
                        'structure': self.structure_name,
                        'step': self.step_count,
                        'trajectory_data': trajectory_step
                    })
                if self.tetragonal_callback is not None:
                    old_a, old_b, new_ab = self.tetragonal_callback()
                    if abs(old_a - old_b) > 1e-6:  # Only log if there was a change
                        self.log_queue.put(
                            f"  🔷 Tetragonal constraint enforced: a={old_a:.6f} Å, b={old_b:.6f} Å → a=b={new_ab:.6f} Å")
            except Exception as e:
                self.log_queue.put(f"  Error in optimization step {self.step_count}: {str(e)}")

    def _calculate_time_estimates(self, optimizer):
        if len(self.step_times) < 2:
            return 0, None, None

        # Average time per step (excluding first step which is usually slower)
        avg_step_time = np.mean(list(self.step_times)[1:]) if len(self.step_times) > 1 else self.step_times[0]

        # Get maximum steps from optimizer
        max_steps = getattr(optimizer, 'max_steps', None)
        if max_steps is None:
            return avg_step_time, None, None

        remaining_steps = max_steps - self.step_count
        estimated_remaining_time = remaining_steps * avg_step_time if remaining_steps > 0 else 0

        elapsed_time = time.time() - self.optimization_start_time
        total_estimated_time = elapsed_time + estimated_remaining_time

        return avg_step_time, estimated_remaining_time, total_estimated_time

    def _format_time(self, seconds):
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f}m"
        else:
            hours = seconds / 3600
            return f"{hours:.1f}h"


def run_mace_calculation(structure_data, calc_type, model_size, device, optimization_params, phonon_params,
                         elastic_params, calc_formation_energy, log_queue, stop_event, substitutions=None,
                         ga_params=None,  neb_initial=None, neb_finals=None,mace_head=None, mace_dispersion=False, mace_dispersion_xc="pbe",
                         custom_upet_path=None,
                         polar_settings=None, eos_params=None, custom_sevennet_path=None,
                         custom_grace_path=None, custom_mace_path=None,
                         mace_enable_cueq=False, sevennet_enable_cueq=False,
                         nequip_accel=None, md_params=None, use_turbomace=False):
    import time
    eos_b0_collected = []  # bulk moduli (GPa) from successful Birch-Murnaghan fits
    try:
        total_start_time = time.time()
        log_queue.put({
            'type': 'total_start_time',
            'start_time': total_start_time
        })
        if calc_type == "NEB Calculation":
            log_queue.put("NEB calculation mode - using separate structure handling")
        elif not structure_data:
            log_queue.put("❌ No structures provided")
            log_queue.put("CALCULATION_FINISHED")
            return

        # UMA never runs in-process: gated weights plus its own torch pin. The
        # button is disabled for it, so reaching here means some other entry
        # point routed a UMA model in — stop with a message rather than falling
        # through the chain below and silently setting up MACE.
        if is_uma_model(selected_model, model_size):
            log_queue.put(
                "❌ UMA models cannot run inside this interface — generate a "
                "standalone script instead (see the sidebar for the token and "
                "task, then use the 'Generate Python Script' buttons)."
            )
            log_queue.put("CALCULATION_FINISHED")
            return

        is_qe = is_qe_model(selected_model, model_size)
        # Width of the energy field in the log lines below (see ENERGY_DECIMALS).
        e_dec = energy_decimals_for(is_qe)
        is_chgnet = model_size.startswith("chgnet")
        is_sevennet = selected_model.startswith("SevenNet") or str(model_size).startswith("7net")
        is_mattersim = selected_model.startswith("MatterSim")
        is_orbmol = is_orbmol_model(selected_model, model_size)
        is_orb = selected_model.startswith("ORB") or is_orbmol
        is_nequix = selected_model.startswith("Nequix")
        is_allegro = selected_model.startswith(("Allegro", "NequIP"))
        is_deepmd = selected_model.startswith("DeePMD")
        is_dpa = is_dpa_model(selected_model, model_size)
        is_alignn = is_alignn_model(selected_model, model_size)
        is_prophet = is_prophet_model(selected_model, model_size)
        is_hyff = is_hyff_model(selected_model, model_size)
        is_nep = is_nep_model(selected_model, model_size)
        is_umof = is_umof_model(selected_model, model_size)

        #GRACE
        is_grace = selected_model.startswith("GRACE") or model_size == "grace:custom"
        #PET-MAD
        is_upet = model_size.startswith("upet:")
        is_custom_upet_model = (model_size == "upet:custom")
        is_mace_polar = is_polar_model(selected_model)
        is_mdp = is_mdp_model(selected_model, model_size)
        if is_mdp:
            # MACE-MDP predicts no energies: there is nothing to reference.
            calc_formation_energy = False

        if is_dpa:
            # DPA runs in-process only when the app itself was started from an
            # environment carrying deepmd-kit and its pinned torch (see
            # requirements/requirements-dpa.txt). That is a supported setup, so try it
            # rather than refusing outright, and say what is wrong on failure.
            log_queue.put("Setting up DPA (DeePMD-kit) calculator...")
            if dpa_is_noncommercial(model_size):
                log_queue.put("   ⚠️ DPA4 weights are CC-BY-NC-4.0 — non-commercial use only.")
            try:
                _dpa_cfg = get_active_dpa_settings()
                calculator = build_dpa_calculator(
                    model_size, device=device, charge=_dpa_cfg["charge"],
                    spin=_dpa_cfg["spin"], log=log_queue.put)
                log_queue.put("✅ DPA calculator initialized successfully")
            except Exception as e:
                log_queue.put(f"❌ DPA initialization failed: {e}")
                log_queue.put(
                    "   deepmd-kit pins the exact torch it was compiled against, so it "
                    "cannot share this app's environment unless the app itself was "
                    "started from the DPA one."
                )
                log_queue.put(
                    "   Either run the app from a DPA environment "
                    "(pip install -r requirements/requirements-dpa.txt), or generate a standalone "
                    "script and run it there."
                )
                log_queue.put("CALCULATION_FINISHED")
                return
        elif is_qe:
            log_queue.put("Setting up Quantum ESPRESSO (pw.x) calculator...")
            qe_settings = qe.get_active_qe_settings()

            problems = qe.validate_qe_settings(qe_settings)
            if problems:
                for problem in problems:
                    log_queue.put(f"❌ {problem}")
                log_queue.put("CALCULATION_FINISHED")
                return

            # Where the stress is certainly needed, say so up front: "auto"
            # would otherwise spend one extra pw.x run discovering it.
            if qe_settings.get('compute_stress', 'auto') == 'auto':
                _cell_is_relaxed = (
                    calc_type == "Geometry Optimization"
                    and optimization_params.get('optimization_type')
                    != "Atoms only (fixed cell)"
                )
                if _cell_is_relaxed or calc_type in (
                        "Elastic Properties", "Birch-Murnaghan EOS",
                        "Virtual Tensile Test"):
                    qe_settings = dict(qe_settings, compute_stress='always')
                    qe.set_active_qe_settings(qe_settings)
                    log_queue.put("  Stress:         computed every step "
                                  "(this calculation needs it)")
                elif calc_type == "Phonon Calculation":
                    log_queue.put("  Stress:         skipped for the displaced "
                                  "supercells (phonons only need forces)")

            try:
                calculator = build_qe_calculator(
                    qe_settings, log=lambda msg: log_queue.put(msg)
                )
                log_queue.put("✅ Quantum ESPRESSO calculator initialized successfully")
            except Exception as e:
                log_queue.put(f"❌ Quantum ESPRESSO initialization failed: {str(e)}")
                log_queue.put("CALCULATION_FINISHED")
                return

        elif is_upet:
            log_queue.put("Setting up UPET calculator...")
            log_queue.put(f"Selected model: {selected_model}")
            log_queue.put(f"Device: {device}")

            if not UPET_AVAILABLE:
                log_queue.put("❌ UPET not available! Please install: pip install upet")
                log_queue.put("CALCULATION_FINISHED")
                return

            try:
                if is_custom_upet_model:
                    if not custom_upet_path or not os.path.exists(custom_upet_path):
                        log_queue.put("❌ Custom UPET model path is invalid or not provided")
                        log_queue.put("CALCULATION_FINISHED")
                        return

                    log_queue.put(f"Loading custom UPET model from: {custom_upet_path}")
                    calculator = UPETCalculator(
                        checkpoint_path=custom_upet_path,
                        device=device,
                    )
                    log_queue.put(f"✅ Custom UPET model initialized successfully on {device}")

                else:
                    _, upet_model_name, upet_version = model_size.split(":")
                    log_queue.put(f"  Model: {upet_model_name}, Version: {upet_version}")
                    calculator = UPETCalculator(
                        model=upet_model_name,
                        version=upet_version,
                        device=device,
                    )
                    log_queue.put(f"✅ UPET {upet_model_name} v{upet_version} initialized successfully on {device}")

                if mace_dispersion:
                    try:
                        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
                        from ase.calculators.mixing import SumCalculator
                        log_queue.put(f"  Adding D3-BJ dispersion correction ({mace_dispersion_xc})...")
                        dft_d3 = TorchDFTD3Calculator(device=device, xc=mace_dispersion_xc, damping="bj")
                        calculator = SumCalculator([calculator, dft_d3])
                        log_queue.put(f"✅ D3-BJ/{mace_dispersion_xc} dispersion applied successfully on {device}")
                    except ImportError:
                        log_queue.put("⚠️ torch-dftd not installed — skipping dispersion correction.")
                    except Exception as d3_err:
                        log_queue.put(f"⚠️ D3 dispersion setup failed ({d3_err}) — continuing without it")

            except Exception as e:
                log_queue.put(f"❌ UPET initialization failed on {device}: {str(e)}")
                if device == "cuda":
                    log_queue.put("⚠️ GPU initialization failed, falling back to CPU...")
                    try:
                        if is_custom_upet_model:
                            calculator = UPETCalculator(
                                checkpoint_path=custom_upet_path,
                                device="cpu",
                            )
                        else:
                            calculator = UPETCalculator(
                                model=upet_model_name,
                                version=upet_version,
                                device="cpu",
                            )
                        log_queue.put("✅ UPET initialized successfully on CPU (fallback)")
                    except Exception as cpu_error:
                        log_queue.put(f"❌ CPU fallback also failed: {str(cpu_error)}")
                        log_queue.put("CALCULATION_FINISHED")
                        return
                else:
                    log_queue.put("CALCULATION_FINISHED")
                    return
        elif is_nequix:
            # Nequix setup
            log_queue.put("Setting up Nequix calculator...")
            log_queue.put(f"Selected model: {selected_model}")
            log_queue.put(f"Device: {device}")

            try:
                try:
                    calculator = NequixCalculator(model_size, use_kernel=True)
                except ImportError:
                    # OpenEquivariance kernels are an optional extra; fall back to pure JAX.
                    calculator = NequixCalculator(model_size, use_kernel=False)
                    log_queue.put("ℹ️ OpenEquivariance kernels unavailable, using pure-JAX path")
                log_queue.put(f"✅ Nequix {model_size} initialized successfully")

            except Exception as e:
                log_queue.put(f"❌ Nequix initialization failed: {str(e)}")
                return

        elif is_allegro:
            # Allegro / NequIP setup
            log_queue.put("Setting up Allegro / NequIP calculator...")
            log_queue.put(f"Selected model: {selected_model}")
            log_queue.put(f"Device: {device}")
            log_queue.put("First use downloads the model from nequip.net (then cached).")

            try:
                calculator = build_allegro_calculator(
                    model_size, device, accel_modifier=nequip_accel,
                    log=log_queue.put,
                )
                log_queue.put(f"✅ {selected_model} initialized successfully")

            except Exception as e:
                log_queue.put(f"❌ Allegro / NequIP initialization failed: {str(e)}")
                return

        elif is_grace:
            log_queue.put("Setting up GRACE calculator...")
            log_queue.put(f"Selected model: {selected_model}")
            log_queue.put(f"Model ID: {model_size}")
            log_queue.put(f"Device: {device}")

            if not GRACE_AVAILABLE:
                log_queue.put("❌ GRACE (tensorpotential) not available!")
                log_queue.put("   Install with: pip install grace-tensorpotential")
                log_queue.put("CALCULATION_FINISHED")
                return

            try:
                if model_size == "grace:custom":
                    # Local fine-tuned GRACE saved-model directory (folder with
                    # saved_model.pb AND variables/, e.g. gracemaker '.../final_model').
                    _complete = (custom_grace_path and os.path.isdir(custom_grace_path)
                                 and os.path.exists(os.path.join(custom_grace_path, "saved_model.pb"))
                                 and os.path.isdir(os.path.join(custom_grace_path, "variables")))
                    if not _complete:
                        log_queue.put("❌ Custom GRACE: the path is not a complete GRACE saved-model folder.")
                        log_queue.put("   It must be the FOLDER containing 'saved_model.pb' AND a 'variables/' sub-folder")
                        log_queue.put("   (plus 'assets/') — e.g. '.../seed/1/final_model'. Copy the whole folder, not just saved_model.pb.")
                        log_queue.put("CALCULATION_FINISHED")
                        return
                    from tensorpotential.calculator import TPCalculator
                    calculator = TPCalculator(model=custom_grace_path)
                    log_queue.put(f"✅ Custom GRACE model initialized from {custom_grace_path}")
                else:
                    calculator = grace_fm(model_size)
                    log_queue.put(f"✅ GRACE {model_size} initialized successfully")
            except Exception as e:
                log_queue.put(f"❌ GRACE initialization failed: {str(e)}")
                log_queue.put("   Make sure the model name / path is correct.")
                log_queue.put("   Available models: run 'grace_models list' in your terminal.")
                log_queue.put("CALCULATION_FINISHED")
                return
        elif is_deepmd:
            log_queue.put("Setting up DeePMD calculator...")
            try:
                model_path = model_size  #
                calculator = DP(model=model_path)
                log_queue.put(f"✅ DeePMD {model_size} initialized successfully")
            except Exception as e:
                log_queue.put(f"❌ DeePMD initialization failed: {str(e)}")
                return
        elif is_prophet:
            log_queue.put("Setting up Prophet (Kairos) calculator...")
            try:
                calculator = build_prophet_calculator(
                    model_size, device=device, log=log_queue.put)
                log_queue.put("✅ Prophet calculator initialized successfully")
            except Exception as e:
                log_queue.put(f"❌ Prophet initialization failed: {e}")
                log_queue.put(
                    "   Either run the app from a Prophet environment "
                    "(pip install -r requirements/requirements-prophet.txt), or generate a "
                    "standalone script and run it there.")
                return
        elif is_nep:
            # NEP runs only in GPUMD: no fallback to any other calculator.
            log_queue.put("Setting up NEP calculator (GPUMD)...")
            try:
                calculator = build_nep_calculator(model_size, log=log_queue.put)
                log_queue.put("✅ NEP calculator initialized (GPUMD)")
                if calc_type == "Molecular Dynamics":
                    log_queue.put("   MD runs natively in GPUMD (one run.in per structure)")
            except Exception as e:
                log_queue.put(f"❌ NEP initialization failed: {e}")
                log_queue.put("   NEP models run only in GPUMD. Build it (https://gpumd.org), then put "
                              "`gpumd` on PATH, set GPUMD_COMMAND, or give its path in the sidebar.")
                log_queue.put("CALCULATION_FINISHED")
                return
        elif is_hyff:
            log_queue.put("Setting up HyFF (Tencent Hunyuan) calculator...")
            try:
                calculator = build_hyff_calculator(
                    model_size, device=device, log=log_queue.put)
                log_queue.put("✅ HyFF calculator initialized successfully")
                if dtype == "float64":
                    log_queue.put("   ℹ️ HyFF runs in FP32; the float64 setting does not apply.")
            except Exception as e:
                log_queue.put(f"❌ HyFF initialization failed: {e}")
                log_queue.put(
                    "   Either run the app from a HyFF environment "
                    "(pip install -r requirements/requirements-hyff.txt), or generate a "
                    "standalone script and run it there.")
                log_queue.put(f"   Install: {HYFF_PIP}")
                log_queue.put("CALCULATION_FINISHED")
                return
        elif is_alignn:
            log_queue.put("Setting up ALIGNN-FF calculator...")
            try:
                calculator = build_alignn_calculator(
                    model_size, device=device, log=log_queue.put)
                log_queue.put("✅ ALIGNN-FF calculator initialized successfully")
            except Exception as e:
                log_queue.put(f"❌ ALIGNN-FF initialization failed: {e}")
                log_queue.put(
                    "   Either run the app from an ALIGNN environment "
                    "(pip install -r requirements/requirements-alignn.txt), or generate a "
                    "standalone script and run it there.")
                return
        elif is_orb:
            # ORB setup
            log_queue.put("Setting up ORB calculator...")
            log_queue.put(f"Selected model: {selected_model}")
            log_queue.put(f"Model function: {model_size}")
            log_queue.put(f"Device: {device}")

            if is_orbmol:
                _ps = polar_settings or {}
                _orbmol_charge = int(_ps.get('charge', 0))
                _orbmol_spin = int(_ps.get('spin', 1))
                log_queue.put(f"  OrbMol total charge:     {_orbmol_charge}")
                log_queue.put(f"  OrbMol spin (2S+1):      {_orbmol_spin}")

            try:
                # Convert dtype to ORB precision format
                if dtype == "float32":
                    precision = "float32-high"
                else:
                    precision = "float32-highest"  # Higher precision option

                log_queue.put(f"Precision: {precision}")

                model_function = getattr(pretrained, model_size)
                _orb_result = model_function(
                    device=device,
                    precision=precision
                )
                # orb-models v0.7.0+ returns (model, atoms_adapter); older returns model only
                if isinstance(_orb_result, tuple):
                    orbff, _atoms_adapter = _orb_result
                else:
                    orbff, _atoms_adapter = _orb_result, None
                if is_orbmol and model_size == "orbmol_v2":
                    try:
                        orbff.enable_stress()
                        log_queue.put("  ⚡ OrbMol-v2 stress prediction enabled")
                    except Exception as _se:
                        log_queue.put(f"  ⚠️ OrbMol-v2 enable_stress() failed: {_se}")
                if _atoms_adapter is not None:
                    calculator = ORBCalculator(orbff, _atoms_adapter, device=device)
                else:
                    calculator = ORBCalculator(orbff, device=device)
                if is_orbmol:
                    _attach_orbmol_charge_spin(calculator, _orbmol_charge, _orbmol_spin, model=orbff)
                    log_queue.put(
                        f"  ⚡ OrbMol charge/spin auto-injection enabled "
                        f"(charge={_orbmol_charge}, spin={_orbmol_spin})"
                    )
                log_queue.put(f"✅ ORB {model_size} initialized successfully on {device}")

            except Exception as e:
                log_queue.put(f"❌ ORB initialization failed on {device}: {str(e)}")
                if device == "cuda":
                    log_queue.put("⚠️ GPU initialization failed, falling back to CPU...")
                    try:
                        model_function = getattr(pretrained, model_size)
                        _orb_result = model_function(
                            device="cpu",
                            precision=precision
                        )
                        if isinstance(_orb_result, tuple):
                            orbff, _atoms_adapter = _orb_result
                        else:
                            orbff, _atoms_adapter = _orb_result, None
                        if is_orbmol and model_size == "orbmol_v2":
                            try:
                                orbff.enable_stress()
                                log_queue.put("  ⚡ OrbMol-v2 stress prediction enabled")
                            except Exception as _se:
                                log_queue.put(f"  ⚠️ OrbMol-v2 enable_stress() failed: {_se}")
                        if _atoms_adapter is not None:
                            calculator = ORBCalculator(orbff, _atoms_adapter, device="cpu")
                        else:
                            calculator = ORBCalculator(orbff, device="cpu")
                        if is_orbmol:
                            _attach_orbmol_charge_spin(calculator, _orbmol_charge, _orbmol_spin, model=orbff)
                        log_queue.put("✅ ORB initialized successfully on CPU (fallback)")
                    except Exception as cpu_error:
                        log_queue.put(f"❌ CPU fallback also failed: {str(cpu_error)}")
                        return
                else:
                    return
        elif is_mattersim:
            # MatterSim setup
            log_queue.put("Setting up MatterSim calculator...")
            log_queue.put(f"Selected model: {selected_model}")
            log_queue.put(f"Device: {device}")

            try:
                if model_size == "mattersim-1m":
                    model_path = "MatterSim-v1.0.0-1M.pth"
                elif model_size == "mattersim-5m":
                    model_path = "MatterSim-v1.0.0-5M.pth"
                else:
                    model_path = model_size

                log_queue.put(f"Model path: {model_path}")

                calculator = MatterSimCalculator(
                    load_path=model_path,
                    device=device
                )
                log_queue.put(f"✅ MatterSim {model_path} initialized successfully on {device}")

            except Exception as e:
                log_queue.put(f"❌ MatterSim initialization failed on {device}: {str(e)}")
                if device == "cuda":
                    log_queue.put("⚠️ GPU initialization failed, falling back to CPU...")
                    try:
                        calculator = MatterSimCalculator(
                            load_path=model_path,
                            device="cpu"
                        )
                        log_queue.put("✅ MatterSim initialized successfully on CPU (fallback)")
                    except Exception as cpu_error:
                        log_queue.put(f"❌ CPU fallback also failed: {str(cpu_error)}")
                        return
                else:
                    return
        elif is_chgnet:
            # CHGNet setup
            log_queue.put("Setting up CHGNet calculator...")
            chgnet_version = model_size.split("-")[1]
            log_queue.put(f"CHGNet version: {chgnet_version}")
            log_queue.put(f"Device: {device}")
            log_queue.put("Note: CHGNet requires float32 precision")

            try:
                original_dtype = torch.get_default_dtype()
                torch.set_default_dtype(torch.float32)

                chgnet = CHGNet.load(model_name=chgnet_version, use_device=device, verbose=False)
                calculator = CHGNetCalculator(model=chgnet, use_device=device)

                torch.set_default_dtype(original_dtype)

                log_queue.put(f"✅ CHGNet {chgnet_version} initialized successfully on {device}")
            except Exception as e:
                log_queue.put(f"❌ CHGNet initialization failed on {device}: {str(e)}")
                if device == "cuda":
                    log_queue.put("⚠️ GPU initialization failed, falling back to CPU...")
                    try:
                        chgnet = CHGNet.load(model_name=chgnet_version, use_device="cpu", verbose=False)
                        calculator = CHGNetCalculator(model=chgnet, use_device="cpu")
                        log_queue.put("✅ CHGNet initialized successfully on CPU (fallback)")
                    except Exception as cpu_error:
                        log_queue.put(f"❌ CPU fallback also failed: {str(cpu_error)}")
                        return
                else:
                    return

        elif is_sevennet:
            log_queue.put("Setting up SevenNet calculator...")
            log_queue.put(f"Selected model: {selected_model}")
            log_queue.put(f"Device: {device}")
            log_queue.put("Note: SevenNet requires float32 precision")

            # Custom / fine-tuned SevenNet checkpoint: resolve to the explicit path.
            # (Auto-discovery from the script folder only applies to generated
            #  standalone scripts, not to a live in-app run.)
            if model_size == "7net:custom":
                if not custom_sevennet_path or not os.path.exists(custom_sevennet_path):
                    log_queue.put("❌ Custom SevenNet selected but no valid checkpoint path was provided.")
                    log_queue.put("   Please set an explicit path to your .pth file in the sidebar for a live run.")
                    log_queue.put("CALCULATION_FINISHED")
                    return
                model_size = custom_sevennet_path
                log_queue.put(f"📁 Using custom SevenNet checkpoint: {model_size}")

            # cuEquivariance: CUDA-only. SevenNet would only warn and fall back to
            # e3nn, so the missing package is reported as an error instead.
            _accel = {}
            if sevennet_enable_cueq and device == "cuda":
                import importlib.util as _accel_ilu
                if _accel_ilu.find_spec(SEVENNET_CUEQ_MODULE) is None:
                    log_queue.put("❌ cuEquivariance acceleration is enabled, but the "
                                  f"'{SEVENNET_CUEQ_MODULE}' package is not installed.")
                    log_queue.put("   Install it with:")
                    for _accel_cmd in SEVENNET_CUEQ_INSTALL:
                        log_queue.put(f"     {_accel_cmd}")
                    log_queue.put("   ...or untick '⚡ cuEquivariance acceleration' "
                                  "in the sidebar.")
                    log_queue.put("CALCULATION_FINISHED")
                    return
                _accel = {'enable_cueq': True}
                log_queue.put("⚡ cuEquivariance acceleration enabled for SevenNet")

            try:
                original_dtype = torch.get_default_dtype()
                torch.set_default_dtype(torch.float32)

                if model_size == "7net-mf-ompa-mpa":
                    calculator = SevenNetCalculator(model='7net-mf-ompa', modal='mpa', device=device, **_accel)
                    log_queue.put("✅ SevenNet 7net-mf-ompa (MPA modal) initialized successfully")
                elif model_size == "7net-mf-ompa-omat24":
                    calculator = SevenNetCalculator(model='7net-mf-ompa', modal='omat24', device=device, **_accel)
                    log_queue.put("✅ SevenNet 7net-mf-ompa (OMat24 modal) initialized successfully")
                elif model_size.startswith("7net-omni-"):
                    modal = model_size.split("7net-omni-")[1]
                    calculator = SevenNetCalculator(model='7net-omni', modal=modal, device=device, **_accel)
                    log_queue.put(f"✅ SevenNet-Omni ({modal}) initialized successfully on {device}")
                else:
                    calculator = SevenNetCalculator(model=model_size, device=device, **_accel)
                    log_queue.put(f"✅ SevenNet {model_size} initialized successfully on {device}")

                torch.set_default_dtype(original_dtype)

            except Exception as e:
                log_queue.put(f"❌ SevenNet initialization failed on {device}: {str(e)}")
                if device == "cuda":
                    log_queue.put("⚠️ GPU initialization failed, falling back to CPU...")
                    try:
                        if model_size == "7net-mf-ompa-mpa":
                            calculator = SevenNetCalculator(model='7net-mf-ompa', modal='mpa', device="cpu")
                        elif model_size == "7net-mf-ompa-omat24":
                            calculator = SevenNetCalculator(model='7net-mf-ompa', modal='omat24', device="cpu")
                        elif model_size.startswith("7net-omni-"):
                            modal = model_size.split("7net-omni-")[1]
                            calculator = SevenNetCalculator(model='7net-omni', modal=modal, device="cpu")
                        else:
                            calculator = SevenNetCalculator(model=model_size, device="cpu")
                        log_queue.put("✅ SevenNet initialized successfully on CPU (fallback)")
                        device = "cpu"
                    except Exception as cpu_error:
                        log_queue.put(f"❌ CPU fallback also failed: {str(cpu_error)}")
                        return
                else:
                    return

            # D3 dispersion, if the sidebar asked for it. Applied after the
            # calculator exists so the GPU path and the CPU fallback above are
            # both covered; raises rather than silently running uncorrected.
            if sevennet_d3_enabled():
                try:
                    calculator = attach_sevennet_d3(
                        calculator, device, log=log_queue.put)
                except Exception as _d3_err:
                    log_queue.put(f"❌ {_d3_err}")
                    log_queue.put("CALCULATION_FINISHED")
                    return
        elif is_umof:
            # Ahead of the MACE-POLAR branch: uMOF-POLAR is a polar model too
            # (its charge/spin settings still apply), but loads a local file.
            _umof_name = umof_checkpoint_name(model_size)[:-len(".model")]
            log_queue.put(f"Setting up {_umof_name} calculator (MACE fine-tuned for MOFs)...")
            try:
                calculator = build_umof_calculator(
                    model_size, device=device, dtype=dtype,
                    enable_cueq=mace_enable_cueq, log=log_queue.put)
                log_queue.put(f"✅ {_umof_name} initialised on {device}")
            except Exception as e:
                log_queue.put(f"❌ {_umof_name} initialization failed: {e}")
                if "graph_longrange" in str(e):
                    log_queue.put("   uMOF-POLAR needs graph_longrange: pip install graph-longrange==0.4.4")
                log_queue.put("CALCULATION_FINISHED")
                return
        elif is_mdp:
            log_queue.put("Setting up MACE-MDP (dipole & polarizability) calculator...")
            try:
                calculator = build_mdp_calculator(device=device, dtype=dtype,
                                                  enable_cueq=mace_enable_cueq)
                log_queue.put(f"✅ MACE-MDP initialised on {device}")
            except Exception as e:
                log_queue.put(f"❌ MACE-MDP initialization failed: {e}")
                if device == "cuda":
                    try:
                        calculator = build_mdp_calculator(device="cpu", dtype=dtype)
                        log_queue.put("✅ MACE-MDP initialised on CPU (fallback)")
                    except Exception as cpu_err:
                        log_queue.put(f"❌ CPU fallback failed: {cpu_err}")
                        log_queue.put("CALCULATION_FINISHED")
                        return
                else:
                    log_queue.put("CALCULATION_FINISHED")
                    return
        elif is_mace_polar:
            log_queue.put("Setting up MACE-POLAR-1 calculator...")
            if not MACE_POLAR_AVAILABLE:
                log_queue.put("❌ mace_polar not available — pip install --upgrade mace-torch")
                log_queue.put("CALCULATION_FINISHED")
                return

            _ps = polar_settings or {}
            _charge = _ps.get('charge', 0)
            _spin = _ps.get('spin', 1)
            _efield = _ps.get('external_field', [0.0, 0.0, 0.0])

            log_queue.put(f"  Model:          {model_size}")
            log_queue.put(f"  Charge:         {_charge}")
            log_queue.put(f"  Spin (2S+1):    {_spin}")
            log_queue.put(f"  External field: {_efield} V/Å")
            log_queue.put(f"  Device:         {device}")
            log_queue.put(f"  Dtype:          {dtype}")

            try:
                calculator = mace_polar(
                    model=model_size,
                    device=device,
                    default_dtype=dtype,
                )
                log_queue.put(f"✅ MACE-POLAR-1 ({model_size}) initialised on {device}")
            except Exception as e:
                log_queue.put(f"❌ MACE-POLAR-1 init failed: {e}")
                if "graph_longrange" in str(e):
                    log_queue.put("   MACE-POLAR-1 needs graph_longrange: pip install graph-longrange==0.4.4")
                    log_queue.put("CALCULATION_FINISHED")
                    return
                if device == "cuda":
                    try:
                        calculator = mace_polar(model=model_size, device="cpu", default_dtype=dtype)
                        log_queue.put("✅ MACE-POLAR-1 initialised on CPU (fallback)")
                    except Exception as cpu_err:
                        log_queue.put(f"❌ CPU fallback failed: {cpu_err}")
                        log_queue.put("CALCULATION_FINISHED")
                        return
                else:
                    log_queue.put("CALCULATION_FINISHED")
                    return
        else:
            log_queue.put("Setting up MACE calculator...")
            log_queue.put(f"Using import method: {MACE_IMPORT_METHOD}")

            # cuEquivariance acceleration: CUDA-only. If it was requested but the
            # package is missing, stop rather than quietly running without it.
            _cueq = {}
            if mace_enable_cueq and device == "cuda":
                try:
                    import cuequivariance  # noqa: F401
                except ImportError:
                    log_queue.put("❌ cuEquivariance acceleration is enabled, but the "
                                  "'cuequivariance' package is not installed.")
                    log_queue.put("   Install it with: pip install cuequivariance "
                                  "cuequivariance-torch cuequivariance-ops-torch-cu12")
                    log_queue.put("   ...or untick '⚡ cuEquivariance acceleration' in the sidebar.")
                    log_queue.put("CALCULATION_FINISHED")
                    return
                _cueq = {'enable_cueq': True}
                log_queue.put("⚡ cuEquivariance acceleration enabled")

            # Custom / fine-tuned MACE .model file: resolve to the explicit path.
            # (Auto-discovery from the script folder only applies to generated
            #  standalone scripts, not to a live in-app run.)
            if model_size == "custom":
                if not custom_mace_path or not os.path.exists(custom_mace_path):
                    log_queue.put("❌ Custom MACE selected but no valid .model path was provided.")
                    log_queue.put("   Please set an explicit path to your .model file in the sidebar for a live run.")
                    log_queue.put("CALCULATION_FINISHED")
                    return
                model_size = custom_mace_path
                log_queue.put(f"📁 Using custom MACE model: {model_size}")

            log_queue.put(f"Model identifier: {model_size}")
            log_queue.put(f"Device: {device}")

            # Get MACE configuration from session state
            #mace_config = st.session_state.get('mace_config', {})
            ##mace_head = mace_config.get('head')
            #mace_dispersion = mace_config.get('dispersion', False)
            #mace_dispersion_xc = mace_config.get('dispersion_xc', 'pbe')

            # Log configuration
            if mace_head:
                log_queue.put(f"📊 Prediction head: {mace_head}")
            if mace_dispersion:
                log_queue.put(f"🔬 D3 dispersion: Enabled ({mace_dispersion_xc})")

            calculator = None

            is_mace_off = "OFF" in selected_model

            # Check if model needs to be downloaded from URL
            # Check if model needs to be downloaded from URL
            if is_url_model(model_size):
                log_queue.put(f"Model requires download from URL")

                try:
                    # Download and cache the model
                    local_model_path = download_mace_foundation_model(model_size, log_queue)
                    log_queue.put(f"Initializing calculator from: {local_model_path}")

                    # Check if this is a multi-head model
                    is_mh = is_multihead_model(selected_model)

                    # For multi-head models, head is required
                    if is_mh and not mace_head:
                        log_queue.put("❌ Multi-head model requires head selection!")
                        log_queue.put(
                            "Available heads: omat_pbe, matpes_r2scan, omol, mp_pbe_refit_add, spice_wB97M, oc20_usemppbe")
                        return

                    if MACE_IMPORT_METHOD == "mace_mp_and_off" or MACE_IMPORT_METHOD == "mace_mp":
                        try:
                            calc_kwargs = {
                                'model': local_model_path,
                                'device': device,
                                'default_dtype': dtype,
                            }

                            if mace_head:
                                calc_kwargs['head'] = mace_head
                                log_queue.put(f"Using head: {mace_head}")

                            if mace_dispersion:
                                calc_kwargs['dispersion'] = True
                                calc_kwargs['dispersion_xc'] = mace_dispersion_xc
                                log_queue.put(f"Using D3 dispersion: {mace_dispersion_xc}")

                            calculator = mace_mp(**calc_kwargs, **_cueq)
                            log_queue.put(f"✅ MACE calculator initialized from downloaded model on {device}")

                        except Exception as e:
                            log_queue.put(f"❌ mace_mp failed: {str(e)}")
                            if device == "cuda":
                                log_queue.put("⚠️ Trying CPU fallback...")
                                calc_kwargs['device'] = "cpu"
                                calculator = mace_mp(**calc_kwargs)
                                log_queue.put("✅ Calculator initialized on CPU (fallback)")
                            else:
                                raise
                    else:
                        log_queue.put("❌ URL-based models require mace_mp import method")
                        return

                except Exception as e:
                    log_queue.put(f"❌ Failed to initialize calculator from URL: {str(e)}")
                    return

            elif is_mace_off and not MACE_OFF_AVAILABLE:
                log_queue.put(
                    "❌ MACE-OFF models requested but not available. Please update your MACE installation.")
                return

            elif MACE_IMPORT_METHOD == "mace_mp_and_off":
                try:
                    if is_mace_off:
                        log_queue.put(
                            f"Initializing MACE-OFF calculator on {device}...")
                        calculator = mace_off(
                            model=model_size, default_dtype=dtype, device=device, **_cueq)
                        log_queue.put(
                            f"✅ MACE-OFF calculator initialized successfully on {device}")
                    else:
                        log_queue.put(
                            f"Initializing MACE-MP calculator on {device}...")
                        calculator = mace_mp(
                            model=model_size,
                            dispersion=mace_dispersion,
                            dispersion_xc=mace_dispersion_xc if mace_dispersion else None,
                            default_dtype=dtype,
                            device=device,
                            **_cueq
                        )
                        log_queue.put(
                            f"✅ MACE-MP calculator initialized successfully on {device}")
                except Exception as e:
                    log_queue.put(
                        f"❌ Calculator initialization failed on {device}: {str(e)}")
                    if device == "cuda":
                        log_queue.put(
                            "⚠️ GPU initialization failed, falling back to CPU...")
                        try:
                            if is_mace_off:
                                calculator = mace_off(
                                    model=model_size, default_dtype=dtype, device="cpu")
                            else:
                                calculator = mace_mp(
                                    model=model_size,
                                    dispersion=mace_dispersion,
                                    dispersion_xc=mace_dispersion_xc if mace_dispersion else None,
                                    default_dtype=dtype,
                                    device="cpu"
                                )
                            log_queue.put(
                                "✅ Calculator initialized successfully on CPU (fallback)")
                        except Exception as cpu_error:
                            log_queue.put(
                                f"❌ CPU fallback also failed: {str(cpu_error)}")
                            return
                    else:
                        return

            elif MACE_IMPORT_METHOD == "mace_mp":
                if is_mace_off:
                    log_queue.put(
                        "❌ MACE-OFF models requested but only MACE-MP available. Please update your MACE installation.")
                    return
                try:
                    log_queue.put(
                        f"Initializing mace_mp calculator on {device}...")
                    calculator = mace_mp(
                        model=model_size,
                        dispersion=mace_dispersion,
                        dispersion_xc=mace_dispersion_xc if mace_dispersion else None,
                        default_dtype=dtype,
                        device=device,
                        **_cueq
                    )
                    log_queue.put(
                        f"✅ mace_mp calculator initialized successfully on {device}")
                except Exception as e:
                    log_queue.put(
                        f"❌ mace_mp initialization failed on {device}: {str(e)}")
                    if device == "cuda":
                        log_queue.put(
                            "⚠️ GPU initialization failed, falling back to CPU...")
                        try:
                            calculator = mace_mp(
                                model=model_size,
                                dispersion=mace_dispersion,
                                dispersion_xc=mace_dispersion_xc if mace_dispersion else None,
                                default_dtype=dtype,
                                device="cpu"
                            )
                            log_queue.put(
                                "✅ mace_mp calculator initialized successfully on CPU (fallback)")
                        except Exception as cpu_error:
                            log_queue.put(
                                f"❌ CPU fallback also failed: {str(cpu_error)}")
                            return
                    else:
                        return

            elif MACE_IMPORT_METHOD == "MACECalculator":
                if is_mace_off:
                    log_queue.put(
                        "❌ MACE-OFF models not supported with MACECalculator import method.")
                    return
                log_queue.put(
                    "Warning: Using MACECalculator - you may need to provide model paths manually")
                try:
                    calculator = MACECalculator(device=device)
                    log_queue.put(f"✅ MACECalculator initialized on {device}")
                except Exception as e:
                    log_queue.put(
                        f"❌ MACECalculator initialization failed on {device}: {str(e)}")
                    if device == "cuda":
                        log_queue.put(
                            "⚠️ GPU initialization failed, falling back to CPU...")
                        try:
                            calculator = MACECalculator(device="cpu")
                            log_queue.put(
                                "✅ MACECalculator initialized on CPU (fallback)")
                        except Exception as cpu_error:
                            log_queue.put(
                                f"❌ CPU fallback also failed: {str(cpu_error)}")
                            return
                    else:
                        return
            else:
                log_queue.put(
                    "❌ MACE not available - please install with: pip install mace-torch")
                return

        if calculator is None:
            log_queue.put("❌ Failed to create calculator")
            return

        if use_turbomace:
            log_queue.put("Switching MACE to the TurboMACE engine "
                          "(the first run converts the model, which can take a few minutes)...")
            try:
                calculator = turbomace_from_mace(calculator)
                log_queue.put("✅ TurboMACE engine active")
            except Exception as e:
                log_queue.put(f"❌ TurboMACE failed: {e}")
                log_queue.put(f"   Install it with: {TURBOMACE_PIP}  (or {TURBOMACE_REQUIREMENTS}), "
                              "or untick 'TurboMACE engine' in the sidebar.")
                log_queue.put("CALCULATION_FINISHED")
                return

        log_queue.put("Calculator setup complete, starting structure calculations...")

        reference_energies = {}
        if calc_formation_energy and calc_type != "NEB Calculation":
            all_elements = set()
            for structure in structure_data.values():
                for site in structure:
                    all_elements.add(site.specie.symbol)

            reference_energies = calculate_atomic_reference_energies(all_elements, calculator, log_queue)
            log_queue.put(f"✅ Reference energies calculated for: {', '.join(all_elements)}")

        if calc_type == "NEB Calculation":
            log_queue.put(f"DEBUG: Using passed parameters - initial: {neb_initial is not None}, finals: {len(neb_finals) if neb_finals else 0}")

            if not neb_initial or not neb_finals:
                log_queue.put("❌ No NEB structures configured")
                log_queue.put("CALCULATION_FINISHED")
                return
            else:
                log_queue.put(f"Starting NEB calculations: 1 initial → {len(neb_finals)} final states")

                for i, (final_name, final_structure) in enumerate(neb_finals.items()):
                    if stop_event.is_set():
                        log_queue.put("Calculation stopped by user")
                        break

                    structure_start_time = time.time()
                    neb_structure_name = f"Initial_to_{final_name}"

                    log_queue.put({
                        'type': 'structure_start_time',
                        'structure': neb_structure_name,
                        'start_time': structure_start_time
                    })

                    log_queue.put(f"Processing NEB {i + 1}/{len(neb_finals)}: Initial → {final_name}")
                    log_queue.put(
                        {'type': 'progress', 'current': i, 'total': len(neb_finals), 'name': neb_structure_name})

                    try:
                        neb_results = run_neb_calculation(
                            neb_initial,
                            final_structure,
                            calculator,
                            neb_params,
                            log_queue,
                            stop_event,
                            neb_structure_name
                        )

                        if neb_results['success']:
                            energy = neb_results['energies'][0]
                            log_queue.put(f"✅ NEB completed: {neb_structure_name}")
                        else:
                            log_queue.put(f"❌ NEB failed: {neb_structure_name}")
                            energy = None

                        log_queue.put({
                            'type': 'result',
                            'name': neb_structure_name,
                            'energy': energy,
                            'formation_energy': None,
                            'structure': neb_initial,
                            'calc_type': calc_type,
                            'convergence_status': None,
                            'phonon_results': None,
                            'elastic_results': None,
                            'ga_results': None,
                            'md_results': None,
                            'tensile_results': None,
                            'neb_results': neb_results,
                            'orb_confidence': None
                        })

                        structure_end_time = time.time()
                        structure_duration = structure_end_time - structure_start_time

                        log_queue.put({
                            'type': 'structure_end_time',
                            'structure': neb_structure_name,
                            'end_time': structure_end_time,
                            'duration': structure_duration,
                            'calc_type': calc_type
                        })

                    except Exception as e:
                        log_queue.put(f"❌ Error in NEB calculation {neb_structure_name}: {str(e)}")
                        import traceback
                        log_queue.put(f"Traceback: {traceback.format_exc()}")

                        structure_end_time = time.time()
                        structure_duration = structure_end_time - structure_start_time

                        log_queue.put({
                            'type': 'structure_end_time',
                            'structure': neb_structure_name,
                            'end_time': structure_end_time,
                            'duration': structure_duration,
                            'calc_type': calc_type,
                            'failed': True
                        })

                        log_queue.put({
                            'type': 'result',
                            'name': neb_structure_name,
                            'energy': None,
                            'structure': neb_initial,
                            'calc_type': calc_type,
                            'error': str(e)
                        })
        else:
            for i, (name, structure) in enumerate(structure_data.items()):
                if stop_event.is_set():
                    log_queue.put("Calculation stopped by user")
                    break

                structure_start_time = time.time()
                log_queue.put({
                    'type': 'structure_start_time',
                    'structure': name,
                    'start_time': structure_start_time
                })

                log_queue.put(f"Processing structure {i + 1}/{len(structure_data)}: {name}")
                log_queue.put({'type': 'progress', 'current': i, 'total': len(structure_data), 'name': name})

                if is_qe:
                    # Lets the calculator pick up this structure's spin/+U file.
                    qe.set_active_structure_name(name)

                try:
                    atoms = pymatgen_to_ase(structure)
                    atoms.calc = calculator

                    if is_mdp:
                        # No energy to test or report: the dipole, polarizability
                        # and charges are the whole calculation.
                        try:
                            _mdp = mdp_runtime()
                            mdp_results = _mdp["mdp_properties"](atoms, calculator)
                            for _line in _mdp["mdp_summary_lines"](mdp_results):
                                log_queue.put(_line)
                            log_queue.put(f"✅ Dipole & polarizability for {name}")
                            _mdp_error = None
                        except Exception as mdp_error:
                            mdp_results = {'success': False, 'error': str(mdp_error)}
                            _mdp_error = str(mdp_error)
                            log_queue.put(f"❌ MACE-MDP failed for {name}: {mdp_error}")
                        _result = {
                            'type': 'result',
                            'name': name,
                            'energy': None,
                            'structure': structure,
                            'calc_type': calc_type,
                            'mdp_results': mdp_results,
                        }
                        if _mdp_error:
                            _result['error'] = _mdp_error
                        log_queue.put(_result)
                        log_queue.put({
                            'type': 'structure_end_time',
                            'structure': name,
                            'end_time': time.time(),
                            'duration': time.time() - structure_start_time,
                            'calc_type': calc_type,
                        })
                        continue

                    if is_mace_polar:
                        _ps = polar_settings or {}
                        atoms.info["charge"] = int(_ps.get("charge", 0))
                        atoms.info["spin"] = int(_ps.get("spin", 1))
                        atoms.info["external_field"] = list(_ps.get("external_field", [0., 0., 0.]))
                        log_queue.put(
                            f"  Polar metadata set — charge={atoms.info['charge']}, "
                            f"spin={atoms.info['spin']}, "
                            f"E_field={atoms.info['external_field']} V/Å"
                        )

                    if is_orbmol:
                        _ps = polar_settings or {}
                        atoms.info["charge"] = int(_ps.get("charge", 0))
                        atoms.info["spin"] = int(_ps.get("spin", 1))
                        log_queue.put(
                            f"  OrbMol metadata set — charge={atoms.info['charge']}, "
                            f"spin={atoms.info['spin']}"
                        )

                    log_queue.put(f"Testing calculator with {name}...")

                    try:
                        test_energy = atoms.get_potential_energy()
                        test_forces = atoms.get_forces()
                        log_queue.put(f"✅ Calculator test successful for {name}")
                        log_queue.put(
                            f"Initial energy: {test_energy:.{e_dec}f} eV, Initial max force: {np.max(np.abs(test_forces)):.6f} eV/Å")
                    except Exception as calc_error:
                        log_queue.put(f"❌ Calculator test failed for {name}: {str(calc_error)}")
                        log_queue.put({
                            'type': 'result',
                            'name': name,
                            'energy': None,
                            'structure': structure,
                            'calc_type': calc_type,
                            'error': f"Calculator test failed: {str(calc_error)}"
                        })
                        continue

                    energy = None
                    final_structure = structure
                    convergence_status = None
                    phonon_results = None
                    rmscd_results = None
                    elastic_results = None
                    eos_results = None
                    orb_confidence = None
                    polar_results = None
                    orbmol_results = None
                    if is_orb:
                        orb_confidence = extract_orb_confidence(atoms, calculator, log_queue, name)
                    if calc_type == "Energy Only":
                        try:
                            energy = atoms.get_potential_energy()
                            log_queue.put(f"✅ Energy for {name}: {energy:.{e_dec}f} eV")
                        except Exception as energy_error:
                            log_queue.put(f"❌ Energy calculation failed for {name}: {str(energy_error)}")
                            raise energy_error


                    elif calc_type == "Geometry Optimization":

                        log_queue.put(f"Starting geometry optimization for {name}")

                        opt_type = optimization_params['optimization_type']
                        log_queue.put(f"Optimization type: {opt_type}")

                        atoms = pymatgen_to_ase(structure)
                        atoms.calc = calculator

                        if is_mace_polar:
                            _ps = polar_settings or {}
                            atoms.info["charge"] = int(_ps.get("charge", 0))
                            atoms.info["spin"] = int(_ps.get("spin", 1))
                            atoms.info["external_field"] = list(_ps.get("external_field", [0., 0., 0.]))

                        if is_orbmol:
                            _ps = polar_settings or {}
                            atoms.info["charge"] = int(_ps.get("charge", 0))
                            atoms.info["spin"] = int(_ps.get("spin", 1))

                        # RMSCD
                        _calc_rmscd = optimization_params.get('calculate_rmscd', False)
                        initial_atoms_for_rmscd = atoms.copy() if _calc_rmscd else None
                        if optimization_params.get('fix_symmetry', False):
                            try:
                                from ase.constraints import FixSymmetry
                                from ase.spacegroup.symmetrize import check_symmetry
                                spg_info = check_symmetry(atoms, symprec=1e-2, verbose=False)
                                spg_symbol = spg_info.get("international", "unknown")
                                spg_number = spg_info.get("number", "?")
                                existing = list(atoms.constraints) if atoms.constraints else []
                                atoms.set_constraint(existing + [FixSymmetry(atoms)])
                                log_queue.put(
                                    f"  🔷 FixSymmetry applied — preserving space group {spg_symbol} (#{spg_number})")
                            except ImportError:
                                log_queue.put("  ⚠️ FixSymmetry not available")
                            except Exception as _sym_err:
                                log_queue.put(f"  ⚠️ FixSymmetry failed ({_sym_err}), continuing without it")
                        has_constraints, fixed_atoms, total_atoms = check_selective_dynamics(atoms)

                        if has_constraints:
                            log_queue.put(
                                f"📌 Selective dynamics detected: {fixed_atoms}/{total_atoms} atoms are constrained")
                            log_queue.put(
                                f"  Constrained atoms will respect their original selective dynamics during optimization")
                        else:
                            log_queue.put(
                                f"🔄 No selective dynamics found - all {total_atoms} atoms will be optimized")

                        if optimization_params.get('cell_constraint'):
                            log_queue.put(f"Cell constraint: {optimization_params['cell_constraint']}")

                        if optimization_params.get('pressure', 0) > 0:
                            log_queue.put(f"External pressure: {optimization_params['pressure']} GPa")

                        if optimization_params.get('hydrostatic_strain'):
                            log_queue.put("Using hydrostatic strain constraint")

                        log_queue.put({
                            'type': 'opt_start',
                            'structure': name,
                            'max_steps': optimization_params['max_steps'],
                            'fmax': optimization_params['fmax'],
                            'ediff': optimization_params['ediff'],
                            'optimization_type': opt_type,
                            'stress_threshold': optimization_params.get('stress_threshold', 0.1)
                        })

                        try:
                            save_traj = optimization_params.get('save_trajectory', True)
                            optimization_object, opt_mode, tetragonal_callback = setup_optimization_constraints(atoms,
                                                                                                                optimization_params)


                            # Check if this is tetragonal mode
                            is_tetragonal = (tetragonal_callback is not None)

                            log_decimals = energy_decimals_for(is_qe)
                            if opt_mode:
                                logger = CellOptimizationLogger(log_queue, name, opt_mode, save_trajectory=save_traj,
                                                                tetragonal_callback=tetragonal_callback,
                                                                energy_decimals=log_decimals)
                            else:
                                logger = OptimizationLogger(log_queue, name, save_trajectory=save_traj,
                                                            energy_decimals=log_decimals)

                            opt_name = optimization_params['optimizer']

                            if opt_name == "LBFGS":
                                optimizer = LBFGS(optimization_object, logfile=None)
                            elif opt_name == "FIRE":
                                optimizer = FIRE(optimization_object, logfile=None)
                            elif opt_name == "FIRE2":
                                optimizer = FIRE2(optimization_object, logfile=None)
                            elif opt_name == "BFGSLineSearch (QuasiNewton)":
                                optimizer = BFGSLineSearch(optimization_object, logfile=None)
                            elif opt_name == "LBFGSLineSearch":
                                optimizer = LBFGSLineSearch(optimization_object, logfile=None)
                            elif opt_name == "GoodOldQuasiNewton":
                                optimizer = GoodOldQuasiNewton(optimization_object, logfile=None)
                            elif opt_name == "MDMin":
                                optimizer = MDMin(optimization_object, logfile=None)
                            elif opt_name == "GPMin":
                                if len(atoms) > 100:
                                    log_queue.put("⚠️ GPMin not recommended for >100 atoms. Using BFGS instead.")
                                    optimizer = BFGS(optimization_object, logfile=None)
                                else:
                                    optimizer = GPMin(optimization_object, logfile=None, update_hyperparams=True)
                            elif opt_name == "SciPyFminBFGS":
                                optimizer = SciPyFminBFGS(optimization_object, logfile=None)
                            elif opt_name == "SciPyFminCG":
                                optimizer = SciPyFminCG(optimization_object, logfile=None)
                            else:  # Default fallback
                                optimizer = BFGS(optimization_object, logfile=None)

                            optimizer.max_steps = optimization_params['max_steps']
                            optimizer.attach(lambda: logger(optimizer), interval=1)
                            force_divergence_threshold = optimization_params.get('force_divergence_threshold', 500)
                            _diverged = False

                            # Set convergence criteria based on optimization type
                            if opt_type == "Cell only (fixed atoms)":
                                fmax_criterion = 0.1
                            if is_tetragonal or (opt_type == "Cell only (fixed atoms)" and tetragonal_callback):
                                # Use manual convergence loop for tetragonal mode
                                log_queue.put(f"  🔷 Tetragonal mode: will check convergence manually")

                                fmax_criterion = optimization_params['fmax']

                                for step in range(optimization_params['max_steps']):
                                    optimizer.run(fmax=fmax_criterion, steps=1)

                                    if hasattr(optimization_object, 'atoms'):
                                        current_atoms = optimization_object.atoms
                                    else:
                                        current_atoms = optimization_object

                                    # Check convergence
                                    forces = current_atoms.get_forces()
                                    max_force = np.max(np.linalg.norm(forces, axis=1))
                                    energy = current_atoms.get_potential_energy()
                                    if max_force > force_divergence_threshold:
                                        log_queue.put(f"  ⛔ Force divergence at step {step + 1}: "
                                                      f"F_max={max_force:.2f} eV/Å > {force_divergence_threshold} eV/Å — stopping")
                                        _diverged = True
                                        break

                                    # Check stress for cell optimization
                                    try:
                                        stress_voigt = current_atoms.get_stress(voigt=True)
                                        max_stress = np.max(np.abs(stress_voigt))
                                    except:
                                        max_stress = 0.0

                                    # Convergence — force (and stress for cell modes) only,
                                    # matching standard ASE optimizer behavior. Energy change is
                                    # logged for reference but is NOT required for convergence.
                                    energy_change = None
                                    if logger.trajectory and len(logger.trajectory) > 1:
                                        energy_change = abs(
                                            logger.trajectory[-1]['energy'] - logger.trajectory[-2]['energy'])

                                    if opt_type == "Atoms only (fixed cell)":
                                        force_converged = max_force < optimization_params['fmax']
                                        stress_converged = True
                                        converged = force_converged
                                    elif opt_type == "Cell only (fixed atoms)":
                                        force_converged = True
                                        stress_converged = max_stress < optimization_params.get('stress_threshold', 0.1)
                                        converged = stress_converged
                                    else:  # Both
                                        force_converged = max_force < optimization_params['fmax']
                                        stress_converged = max_stress < optimization_params.get('stress_threshold', 0.1)
                                        converged = force_converged and stress_converged

                                    if converged:
                                        log_queue.put(f"  ✅ Tetragonal optimization converged at step {step + 1}!")
                                        if opt_type == "Cell only (fixed atoms)":
                                            log_queue.put(
                                                f"     Stress: {max_stress:.4f} < {optimization_params.get('stress_threshold', 0.1)} GPa ✓")
                                        else:
                                            log_queue.put(
                                                f"     Force: {max_force:.4f} < {optimization_params['fmax']} eV/Å ✓")
                                            if opt_type != "Atoms only (fixed cell)":
                                                log_queue.put(
                                                    f"     Stress: {max_stress:.4f} < {optimization_params.get('stress_threshold', 0.1)} GPa ✓")
                                        if energy_change is not None:
                                            log_queue.put(
                                                f"     Energy change: {energy_change:.2e} eV (informational)")
                                        break

                                    if step >= optimization_params['max_steps'] - 1:
                                        log_queue.put(
                                            f"  ⚠️ Reached maximum steps ({optimization_params['max_steps']})")
                                        break
                            else:
                                # For non-tetragonal modes, use standard ASE convergence
                                fmax_criterion = optimization_params['fmax']
                                for _conv in optimizer.irun(fmax=fmax_criterion,
                                                            steps=optimization_params['max_steps']):
                                    if hasattr(optimization_object, 'atoms'):
                                        _check_atoms = optimization_object.atoms
                                    else:
                                        _check_atoms = optimization_object
                                    _forces = _check_atoms.get_forces()
                                    _max_f = np.max(np.linalg.norm(_forces, axis=1))
                                    if _max_f > force_divergence_threshold:
                                        log_queue.put(f"  ⛔ Force divergence at step {optimizer.nsteps}: "
                                                      f"F_max={_max_f:.2f} eV/Å > {force_divergence_threshold} eV/Å — stopping")
                                        _diverged = True
                                        break

                            # Get final structure
                            if hasattr(optimization_object, 'atoms'):
                                final_atoms = optimization_object.atoms
                            else:
                                final_atoms = optimization_object

                            energy = final_atoms.get_potential_energy()
                            final_forces = final_atoms.get_forces()
                            max_final_force = np.max(np.linalg.norm(final_forces, axis=1))

                            force_converged = max_final_force < optimization_params['fmax']
                            energy_converged = False
                            stress_converged = True

                            if len(logger.trajectory) > 1:
                                final_energy_change = logger.trajectory[-1]['energy_change']
                                energy_converged = final_energy_change < optimization_params['ediff']

                            if opt_mode in ["cell_only", "both"]:
                                try:
                                    final_stress = final_atoms.get_stress(voigt=True)
                                    max_final_stress = np.max(np.abs(final_stress))
                                    stress_converged = max_final_stress < 0.1
                                    log_queue.put(f"  Final stress: {max_final_stress:.4f} GPa")
                                except:
                                    stress_converged = True

                            # Determine convergence status
                            if opt_type == "Atoms only (fixed cell)":
                                if _diverged:
                                    convergence_status = "FORCE_DIVERGED"
                                elif opt_type == "Atoms only (fixed cell)":
                                    if force_converged and energy_converged:
                                        convergence_status = "CONVERGED (Force & Energy)"
                                elif force_converged:
                                    convergence_status = "CONVERGED (Force)"
                                else:
                                    convergence_status = "MAX STEPS REACHED"
                            elif opt_type == "Cell only (fixed atoms)":
                                if stress_converged and energy_converged:
                                    convergence_status = "CONVERGED (Stress & Energy)"
                                elif stress_converged:
                                    convergence_status = "CONVERGED (Stress)"
                                else:
                                    convergence_status = "MAX STEPS REACHED"
                            else:  # Both
                                if force_converged and stress_converged and energy_converged:
                                    convergence_status = "CONVERGED (Force, Stress & Energy)"
                                elif force_converged and stress_converged:
                                    convergence_status = "CONVERGED (Force & Stress)"
                                elif force_converged:
                                    convergence_status = "CONVERGED (Force only)"
                                else:
                                    convergence_status = "MAX STEPS REACHED"

                            optimized_structure = ase_to_pymatgen_wrapped(final_atoms)
                            final_structure = optimized_structure

                            # RMSCD calculation (van de Streek & Neumann 2010, Eq. 3)
                            rmscd_results = None
                            if _calc_rmscd and initial_atoms_for_rmscd is not None:
                                rmscd_results = calculate_rmscd_score(
                                    initial_atoms_for_rmscd, final_atoms, log_queue, name,
                                )

                            # Log final results
                            if opt_mode == "cell_only":
                                log_queue.put(
                                    f"✅ Optimization {convergence_status} for {name}: Final energy = {energy:.{e_dec}f} eV, Final max stress = {max_final_stress:.4f} GPa ({optimizer.nsteps} steps)")
                            elif opt_mode == "both":
                                log_queue.put(
                                    f"✅ Optimization {convergence_status} for {name}: Final energy = {energy:.{e_dec}f} eV, Final max force = {max_final_force:.4f} eV/Å, Final max stress = {max_final_stress:.4f} GPa ({optimizer.nsteps} steps)")
                            else:
                                log_queue.put(
                                    f"✅ Optimization {convergence_status} for {name}: Final energy = {energy:.{e_dec}f} eV, Final max force = {max_final_force:.4f} eV/Å ({optimizer.nsteps} steps)")

                            log_queue.put({
                                'type': 'complete_trajectory',
                                'structure': name,
                                'trajectory': logger.trajectory
                            })
                            log_queue.put({
                                'type': 'opt_complete',
                                'structure': name,
                                'final_steps': optimizer.nsteps if not is_tetragonal else len(logger.trajectory),
                                'converged': force_converged and stress_converged and energy_converged,
                                'force_converged': force_converged,
                                'energy_converged': energy_converged,
                                'stress_converged': stress_converged,
                                'convergence_status': convergence_status
                            })

                        except Exception as opt_error:
                            log_queue.put(f"❌ Optimization failed for {name}: {str(opt_error)}")
                            try:
                                energy = atoms.get_potential_energy()
                                final_structure = structure
                                log_queue.put(f"⚠️  Using initial energy for {name}: {energy:.{e_dec}f} eV")
                            except:
                                raise opt_error







                    elif calc_type == "GA Structure Optimization":
                        if not substitutions:
                            log_queue.put("❌ No substitutions configured for GA optimization")
                            continue

                        log_queue.put(f"Starting GA structure optimization for {name}")
                        log_queue.put(f"Substitutions: {substitutions}")
                        log_queue.put(f"GA parameters: {ga_params}")

                        # Use the structure (which should be the supercell if set)
                        base_structure = structure
                        log_queue.put(f"Using structure with {len(base_structure)} atoms")

                        # Run GA optimization
                        ga_results = None
                        try:
                            # Start GA optimization in a separate thread
                            ga_thread = threading.Thread(
                                target=run_ga_optimization,
                                args=(base_structure, calculator, substitutions, ga_params, log_queue, stop_event)
                            )
                            ga_thread.start()

                            # Wait for GA thread to complete
                            ga_thread.join()

                            # Process messages - look for GA results
                            temp_messages = []
                            ga_finished = False

                            # Keep processing until we get the finish signal
                            while not ga_finished:
                                try:
                                    msg = log_queue.get(timeout=1.0)

                                    if isinstance(msg, dict) and msg.get('type') == 'ga_result':
                                        ga_results = msg
                                        energy = msg['best_energy']
                                        final_structure = msg['best_structure']
                                        log_queue.put(
                                            f"✅ GA optimization completed for {name}: Best energy = {energy:.{e_dec}f} eV")

                                    elif msg == "GA_OPTIMIZATION_FINISHED":
                                        ga_finished = True
                                        log_queue.put(f"🏁 GA optimization finished for {name}")

                                    else:
                                        temp_messages.append(msg)

                                except queue.Empty:
                                    # Check if thread is still alive
                                    if not ga_thread.is_alive():
                                        # Thread finished but no finish message received
                                        log_queue.put("⚠️ GA thread finished unexpectedly")
                                        break
                                    continue

                            # Put back non-GA messages
                            for msg in temp_messages:
                                log_queue.put(msg)

                            if ga_results is None:
                                log_queue.put(f"⚠️ No GA results received for {name}")
                                energy = None

                        except Exception as ga_error:
                            log_queue.put(f"❌ GA optimization failed for {name}: {str(ga_error)}")
                            import traceback
                            log_queue.put(f"Traceback: {traceback.format_exc()}")
                            energy = None
                            ga_results = None


                    elif calc_type == "Phonon Calculation":
                        if optimization_params['max_steps'] > 0:
                            log_queue.put(f"Running brief pre-phonon optimization for {name}")
                            temp_atoms = atoms.copy()
                            temp_atoms.calc = calculator
                            try:
                                temp_optimizer = LBFGS(temp_atoms, logfile=None)
                                temp_optimizer.run(fmax=0.02, steps=50)
                                atoms = temp_atoms
                                energy = atoms.get_potential_energy()
                                log_queue.put(f"Pre-phonon optimization completed. Energy: {energy:.{e_dec}f} eV")

                            except Exception as pre_opt_error:
                                log_queue.put(f"⚠️ Pre-optimization failed: {str(pre_opt_error)}")
                                energy = atoms.get_potential_energy()

                        phonon_results = calculate_phonons_pymatgen(atoms, calculator, phonon_params, log_queue, name)
                        if phonon_results['success']:
                            energy = atoms.get_potential_energy()

                    elif calc_type == "Elastic Properties":
                        pre_optimize = elastic_params.get('pre_optimize', True)
                        pre_opt_steps = elastic_params.get('pre_opt_steps', 400)

                        if pre_optimize and pre_opt_steps > 0:
                            opt_name = elastic_params.get('pre_opt_optimizer', 'LBFGS')
                            fmax_val = elastic_params.get('pre_opt_fmax', 0.01)
                            log_queue.put(
                                f"Running pre-elastic {opt_name} optimization for {name} "
                                f"(fmax={fmax_val} eV/Å, max {pre_opt_steps} steps)..."
                            )
                            temp_atoms = atoms.copy()
                            temp_atoms.calc = calculator
                            lattice_mode = elastic_params.get('pre_opt_lattice_mode', 'none')
                            relax_target, relax_desc = build_relax_target(temp_atoms, lattice_mode)
                            log_queue.put(f"  Pre-elastic optimization target: {relax_desc}")
                            temp_logger = OptimizationLogger(log_queue, f"{name}_pre_elastic_opt",
                                                             energy_decimals=e_dec)
                            try:
                                # Select optimizer
                                if opt_name == "LBFGS":
                                    temp_optimizer = LBFGS(relax_target, logfile=None)
                                elif opt_name == "FIRE":
                                    temp_optimizer = FIRE(relax_target, logfile=None)
                                elif opt_name == "FIRE2":
                                    temp_optimizer = FIRE2(relax_target, logfile=None)
                                elif opt_name == "BFGSLineSearch (QuasiNewton)":
                                    temp_optimizer = BFGSLineSearch(relax_target, logfile=None)
                                elif opt_name == "LBFGSLineSearch":
                                    temp_optimizer = LBFGSLineSearch(relax_target, logfile=None)
                                elif opt_name == "MDMin":
                                    temp_optimizer = MDMin(relax_target, logfile=None)
                                elif opt_name == "SciPyFminBFGS":
                                    temp_optimizer = SciPyFminBFGS(relax_target, logfile=None)
                                elif opt_name == "SciPyFminCG":
                                    temp_optimizer = SciPyFminCG(relax_target, logfile=None)
                                else:  # BFGS default
                                    temp_optimizer = BFGS(relax_target, logfile=None)

                                temp_optimizer.attach(lambda: temp_logger(temp_optimizer), interval=1)
                                temp_optimizer.run(fmax=fmax_val, steps=pre_opt_steps)
                                atoms = temp_atoms

                                final_fmax = float(
                                    np.max(np.linalg.norm(atoms.get_forces(), axis=1))
                                )
                                converged = final_fmax <= fmax_val
                                energy = atoms.get_potential_energy()
                                status = "✅ converged" if converged else f"⚠️ did NOT converge (F_max={final_fmax:.4f})"
                                log_queue.put(
                                    f"Pre-elastic optimization {status} for {name}: "
                                    f"E={energy:.{e_dec}f} eV, F_max={final_fmax:.4f} eV/Å "
                                    f"({temp_optimizer.nsteps} steps)"
                                )
                            except Exception as pre_opt_error:
                                log_queue.put(
                                    f"⚠️ Pre-elastic optimization failed for {name}: {str(pre_opt_error)}"
                                )
                                log_queue.put(
                                    "Continuing with elastic calculation on potentially unoptimized structure.")
                                energy = atoms.get_potential_energy()
                        else:
                            log_queue.put(
                                f"Skipping pre-optimization for {name} (disabled by user). "
                                "Ensure the structure is already well-relaxed."
                            )

                        elastic_results = calculate_elastic_properties(
                            atoms, calculator, elastic_params, log_queue, name
                        )
                        if elastic_results['success']:
                            energy = atoms.get_potential_energy()
                    elif calc_type == "Molecular Dynamics":
                        log_queue.put(f"Starting molecular dynamics simulation for {name}")

                        # Run MD simulation
                        if is_nep:
                            # NEP: the whole trajectory runs inside GPUMD.
                            md_results = run_gpumd_md_in_app(atoms, model_size, md_params, log_queue,
                                                             name, stop_event=stop_event)
                        else:
                            md_results = run_md_simulation(atoms, calculator, md_params, log_queue, name,
                                                           stop_event=stop_event)

                        if md_results['success']:
                            energy = md_results['final_energy']

                            final_atoms_object = md_results['final_atoms']
                            final_structure = ase_to_pymatgen_wrapped(final_atoms_object)

                            if md_results.get('stopped'):
                                log_queue.put(f"⏹️ MD for {name} stopped; the frames recorded so far are kept")
                            else:
                                log_queue.put(f"✅ MD simulation completed for {name}")
                        else:
                            log_queue.put(f"❌ MD simulation failed for {name}")
                            energy = None
                            final_structure = structure  # Keep original structure
                            md_results = None
                    elif calc_type == "Birch-Murnaghan EOS":
                        log_queue.put(f"Starting Birch–Murnaghan EOS calculation for {name}")

                        atoms = pymatgen_to_ase(structure)
                        atoms.calc = calculator

                        eos_results = run_eos_calculation(
                            atoms, calculator, eos_params or {}, log_queue, name, stop_event
                        )

                        if eos_results and eos_results.get('success'):
                            energy = eos_results['E0']
                            final_structure = structure
                            eos_b0_collected.append(eos_results['B0_GPa'])
                            log_queue.put(f"✅ Birch–Murnaghan EOS completed for {name}")
                        else:
                            log_queue.put(f"❌ Birch–Murnaghan EOS failed for {name}")
                            energy = None

                    elif calc_type == "Virtual Tensile Test":
                        log_queue.put(f"Starting virtual tensile test for {name}")

                        tensile_results = run_tensile_test(atoms, calculator, tensile_params, log_queue, name, stop_event)

                        if tensile_results['success']:
                            energy = atoms.get_potential_energy()
                            final_structure = structure
                            log_queue.put(f"✅ Tensile test completed for {name}")
                        else:
                            log_queue.put(f"❌ Tensile test failed for {name}")
                            energy = None
                            tensile_results = None

                    elif calc_type == "NEB Calculation":
                        log_queue.put(
                            f"DEBUG: Received NEB structures - initial: {neb_initial is not None}, finals: {len(neb_finals) if neb_finals else 0}")

                        if not neb_initial or not neb_finals:
                            log_queue.put("❌ No NEB structures configured")
                            log_queue.put("CALCULATION_FINISHED")
                            return

                        log_queue.put(f"Starting NEB calculations: 1 initial → {len(neb_finals)} final states")

                        log_queue.put(f"Starting NEB calculations: 1 initial → {len(neb_finals)} final states")

                        initial_structure = neb_initial

                        for final_name, final_structure in neb_finals.items():
                            if stop_event.is_set():
                                log_queue.put("Calculation stopped by user")
                                break

                            structure_start_time = time.time()
                            log_queue.put({
                                'type': 'structure_start_time',
                                'structure': f"Initial_to_{final_name}",
                                'start_time': structure_start_time
                            })

                            log_queue.put(f"Processing NEB: Initial → {final_name}")

                            neb_structure_name = f"Initial_to_{final_name}"

                            try:
                                neb_results = run_neb_calculation(
                                    initial_structure,
                                    final_structure,
                                    calculator,
                                    neb_params,
                                    log_queue,
                                    stop_event,
                                    neb_structure_name
                                )

                                if neb_results['success']:
                                    energy = neb_results['energies'][0]
                                    log_queue.put(f"✅ NEB completed: {neb_structure_name}")
                                else:
                                    log_queue.put(f"❌ NEB failed: {neb_structure_name}")
                                    energy = None

                                log_queue.put({
                                    'type': 'result',
                                    'name': neb_structure_name,
                                    'energy': energy,
                                    'structure': initial_structure,
                                    'calc_type': calc_type,
                                    'neb_results': neb_results
                                })

                                structure_end_time = time.time()
                                structure_duration = structure_end_time - structure_start_time

                                log_queue.put({
                                    'type': 'structure_end_time',
                                    'structure': neb_structure_name,
                                    'end_time': structure_end_time,
                                    'duration': structure_duration,
                                    'calc_type': calc_type
                                })

                            except Exception as e:
                                log_queue.put(f"❌ Error in NEB calculation {neb_structure_name}: {str(e)}")

                                structure_end_time = time.time()
                                structure_duration = structure_end_time - structure_start_time

                                log_queue.put({
                                    'type': 'structure_end_time',
                                    'structure': neb_structure_name,
                                    'end_time': structure_end_time,
                                    'duration': structure_duration,
                                    'calc_type': calc_type,
                                    'failed': True
                                })

                                log_queue.put({
                                    'type': 'result',
                                    'name': neb_structure_name,
                                    'energy': None,
                                    'structure': initial_structure,
                                    'calc_type': calc_type,
                                    'error': str(e)
                                })

                    if is_mace_polar and energy is not None:
                        polar_results = extract_polar_results(
                            atoms, calculator, log_queue, name
                        )

                    orbmol_results = None
                    if is_orbmol and energy is not None:
                        orbmol_results = extract_orbmol_results(
                            atoms, calculator, log_queue, name
                        )

                    formation_energy = None
                    if calc_formation_energy and energy is not None:
                        formation_energy = calculate_formation_energy(energy, structure, reference_energies)
                        if formation_energy is not None:
                            log_queue.put(f"✅ Formation energy for {name}: {formation_energy:.{e_dec}f} eV/atom")
                        else:
                            log_queue.put(f"⚠️ Could not calculate formation energy for {name}")

                    log_queue.put({
                        'type': 'result',
                        'name': name,
                        'energy': energy,
                        'formation_energy': formation_energy,
                        'structure': final_structure,
                        'calc_type': calc_type,
                        'convergence_status': convergence_status,
                        'phonon_results': phonon_results,
                        'elastic_results': elastic_results,
                        'rmscd_results': rmscd_results,
                        'ga_results': ga_results if calc_type == "GA Structure Optimization" else None,
                        'md_results': md_results if calc_type == "Molecular Dynamics" else None,
                        'tensile_results': tensile_results if calc_type == "Virtual Tensile Test" else None,
                        'eos_results': eos_results if calc_type == "Birch-Murnaghan EOS" else None,
                        'orb_confidence': orb_confidence,
                        'polar_results': polar_results,
                        'orbmol_results': orbmol_results,
                    })

                    structure_end_time = time.time()
                    structure_duration = structure_end_time - structure_start_time

                    log_queue.put({
                        'type': 'structure_end_time',
                        'structure': name,
                        'end_time': structure_end_time,
                        'duration': structure_duration,
                        'calc_type': calc_type
                    })
                except Exception as e:

                    structure_end_time = time.time()
                    structure_duration = structure_end_time - structure_start_time

                    log_queue.put({
                        'type': 'structure_end_time',
                        'structure': name,
                        'end_time': structure_end_time,
                        'duration': structure_duration,
                        'calc_type': calc_type,
                        'failed': True
                    })

                    log_queue.put(f"❌ Error calculating {name}: {str(e)}")
                    log_queue.put(f"Error type: {type(e).__name__}")
                    log_queue.put({
                        'type': 'result',
                        'name': name,
                        'energy': None,
                        'structure': structure,
                        'calc_type': calc_type,
                        'error': str(e),
                        'polar_results': None,
                    })
        if calc_type == "Birch-Murnaghan EOS" and eos_b0_collected:
            import numpy as _np
            _b0 = _np.asarray(eos_b0_collected, dtype=float)
            _std = float(_b0.std(ddof=1)) if _b0.size > 1 else 0.0
            log_queue.put(
                f"📊 Average bulk modulus B0 over {_b0.size} structure(s): "
                f"{float(_b0.mean()):.3f} ± {_std:.3f} GPa"
            )

        total_end_time = time.time()
        total_duration = total_end_time - total_start_time

        log_queue.put({
            'type': 'total_end_time',
            'end_time': total_end_time,
            'total_duration': total_duration
        })
    except Exception as e:
        log_queue.put(f"❌ Fatal error in calculation thread: {str(e)}")
        log_queue.put(f"Error type: {type(e).__name__}")
        import traceback
        log_queue.put(f"Traceback: {traceback.format_exc()}")

    finally:
        # Every QE workflow (GO, MD, elastic, EOS, ...) leaves pw.x's outdir
        # behind; nothing reads it once the run is over. `calculator` is unbound
        # when the thread returned before building one.
        _calculator = locals().get('calculator')
        if _calculator is not None:
            qe_remove_scratch(_calculator, log_queue)
        log_queue.put("CALCULATION_FINISHED")


#st.title("uMLIP-Interactive: Compute properties with universal MLIPs")


def _supporter_logos_html():
    """FZU and IMPLANT logos (linked) for the Model Selection heading, as inline images."""
    import base64
    logos = [
        ("FZU – Institute of Physics of the Czech Academy of Sciences",
         "https://www.fzu.cz/en", "fzu_logo.svg", 21),
        ("IMPLANT group", "https://implant.fs.cvut.cz/", "implant_logo.png", 34),
    ]
    html = []
    for name, url, fname, height in logos:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images", fname)
        if not os.path.exists(path):
            continue
        mime = "image/svg+xml" if fname.endswith(".svg") else "image/png"
        with open(path, "rb") as fh:
            data = base64.b64encode(fh.read()).decode()
        # flex-shrink:0 — in the narrow sidebar the logos would otherwise be
        # squeezed horizontally and distorted.
        html.append(f'<a href="{url}" target="_blank" title="{name}" style="flex-shrink:0;line-height:0;">'
                    f'<img src="data:{mime};base64,{data}" alt="{name}" '
                    f'style="height:{height}px;width:auto;"></a>')
    return ('<span style="display:inline-flex;align-items:center;gap:6px;flex-shrink:0;">'
            + "".join(html) + '</span>')


def _journal_badge_html():
    """'Published in' badge linking to the article (same style as in SimplySQS).

    A journal logo saved as images/jmrt_logo.(svg|png|webp) replaces the text
    badge; otherwise the journal name is drawn as text, next to the cover
    thumbnail images/jmrt_cover.(jpg|png|webp) when that file is present.
    """
    import base64
    img_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
    mimes = {".svg": "image/svg+xml", ".webp": "image/webp", ".jpg": "image/jpeg", ".png": "image/png"}

    def _first(names):
        for n in names:
            p = os.path.join(img_dir, n)
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    return f"data:{mimes[os.path.splitext(n)[1]]};base64,{base64.b64encode(fh.read()).decode()}"
        return None

    url = "https://doi.org/10.1016/j.jmrt.2026.02.204"
    title = ("M. Lebeda et al. (2026). Revealing interstitial energetics in Ti-23Nb-0.7Ta-2Zr gum metal "
             "base alloy via universal machine learning interatomic potentials. "
             "Journal of Materials Research and Technology, 41, 6766-6774")
    logo = _first(("jmrt_logo.svg", "jmrt_logo.png", "jmrt_logo.webp"))
    if logo:
        badge = (f'<img src="{logo}" alt="Journal of Materials Research and Technology" '
                 'style="max-height:44px;max-width:100%;width:auto;">')
    else:
        cover = _first(("jmrt_cover.jpg", "jmrt_cover.png", "jmrt_cover.webp"))
        cover_html = (f'<img src="{cover}" alt="Journal of Materials Research and Technology cover" '
                      'style="height:56px;width:auto;flex:none;border-radius:2px;'
                      'box-shadow:0 1px 3px rgba(0,0,0,0.3);">' if cover else "")
        # without the cover, a coloured bar on the left takes its place
        bar = "" if cover else "border-left:4px solid #e9711c;padding-left:8px;"
        badge = (
            '<span style="display:inline-flex;align-items:center;gap:10px;">' + cover_html +
            f'<span style="display:inline-block;{bar}padding-top:2px;padding-bottom:2px;'
            'line-height:1.05;font-family:Georgia,\'Times New Roman\',serif;color:#1f4e8c;">'
            '<span style="font-size:0.78em;font-style:italic;">Journal of</span><br>'
            '<span style="font-size:0.95em;font-weight:700;white-space:nowrap;">'
            'Materials Research and Technology</span></span></span>')
    return ('<div style="font-size:0.85em;opacity:0.8;margin:14px 0 6px 0;">Published in</div>'
            f'<a href="{url}" target="_blank" title="{title}" style="text-decoration:none;">'
            + badge + '</a>')


colx1, colx2 = st.columns([2,1])
with colx1:
    st.markdown("""
    <div style="
        display: flex;
        align-items: baseline;
        gap: 12px;
        flex-wrap: wrap;
        padding: 10px 0;
    ">
        <!-- App Name -->
        <span style="
            font-size: 38px;
            font-weight: 800;
            color: #111;
        ">
            uMLIP-Interactive
        </span>
        <!-- Subtitle -->
        <span style="
            font-size: 18px;
            color: #666;
            font-weight: 400;
        ">
            Compute properties with universal MLIPs
        </span>
        <!-- Balanced Badge -->
        <span style="
            font-size: 13px;
            font-weight: 600;
            background-color: #e8f0ff;
            color: #2f5fd0;
            padding: 4px 11px;
            border-radius: 10px;
        ">
            v0.14.7 · 12/14/2026
        </span>
    </div>
    """, unsafe_allow_html=True)
with colx2:
    # to cite the universal MLIPs
    show_citations = st.checkbox("📚 Show Model **Citations & GitHub** Repositories", value=False)
if show_citations:
    from helpers.cite_models import  create_citation_info
    create_citation_info()


# the box pointing to the desktop version, next to the info box (the desktop version itself sets False)
SHOW_DESKTOP_BANNER = True
DESKTOP_VERSION_URL = "https://github.com/bracerino/uMLIP-Interactive-Desktop"
# direct download of the Windows installer; change with each release (tag and file name)
DESKTOP_WINDOWS_URL = DESKTOP_VERSION_URL + "/releases/download/v0.1.4/uMLIP-Interactive-0.1.4-Setup.exe"
_GITHUB_LOGO = ('<svg height="18" width="18" viewBox="0 0 16 16" aria-hidden="true" style="fill:currentColor;vertical-align:-3px;">'
                '<path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94'
                '-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07'
                '-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0'
                ' 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25'
                '.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>')


def _desktop_version_html():
    """The box pointing to the installable desktop version (the desktop version leaves it out)."""
    logo = _GITHUB_LOGO.replace('height="18" width="18"', 'height="15" width="15"')
    return f"""
    <div style="flex:0 0 27%;min-width:200px;max-width:360px;margin:10px 0;padding:14px 16px;border-radius:8px;
                border:1px solid #d9dde4;background:#f4f5f7;color:#2d3440;font-family:Arial, sans-serif;
                font-size:15px;line-height:1.5;display:flex;flex-direction:column;justify-content:center;">
      <div>🖥️ <b>New: uMLIP-Interactive Desktop</b> <span style="font-size:11.5px;font-weight:700;background:#e2e6ec;
      color:#4a5568;padding:1px 7px;border-radius:6px;">beta</span></div>
      <div style="margin-top:4px;">Installers for Windows and Ubuntu, with a job queue.</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;">
        <a href="{DESKTOP_WINDOWS_URL}" style="background:#0f6cbd;color:#fff;font-weight:600;font-size:13.5px;
           padding:6px 12px;border-radius:8px;text-decoration:none;display:inline-block;max-width:100%;box-sizing:border-box;">⬇️ Windows installer</a>
        <a href="{DESKTOP_VERSION_URL}" target="_blank" style="background:#24292f;color:#fff;font-weight:600;font-size:13.5px;
           padding:6px 12px;border-radius:8px;text-decoration:none;display:inline-block;max-width:100%;box-sizing:border-box;">{logo}&nbsp;GitHub</a>
      </div>
    </div>
    """



if 'structures' not in st.session_state:
    st.session_state.structures = {}
if 'results' not in st.session_state:
    st.session_state.results = []
if 'calculation_running' not in st.session_state:
    st.session_state.calculation_running = False


LOG_TAIL_LINES = 300


def render_calculation_log(messages, height=300, tail=LOG_TAIL_LINES):
    """The live calculation log, kept scrolled to the newest line.

    While a calculation runs the page reruns twice a second, and a plain
    text area is rebuilt from scratch every time - which snaps it back to the
    oldest line on screen, exactly the part nobody is waiting for. This writes
    the lines newest-first into a `column-reverse` flex box instead: the
    browser lays such a box out from its bottom edge, so it opens on the newest
    line while the lines themselves still read top-to-bottom in chronological
    order. No script is involved, so nothing flickers on a rerun, and if the
    style is ever dropped the newest line simply ends up first instead.
    """
    import html as _html

    tail = max(1, int(tail))
    lines = list(messages)[-tail:]
    hidden = max(0, len(messages) - len(lines))

    # Newest first in the markup; column-reverse puts it back the right way up.
    body = "".join(
        '<div class="calc-log-line">%s</div>' % (_html.escape(str(line)) or "&nbsp;")
        for line in reversed(lines)
    )

    st.markdown(
        """
        <style>
        .calc-log-box {
            display: flex;
            flex-direction: column-reverse;   /* opens pinned to the newest line */
            overflow-y: auto;
            height: %dpx;
            padding: 10px 14px;
            border: 1px solid rgba(128, 128, 128, 0.35);
            border-radius: 8px;
            background: #fbfbfb;
            color: #1f1f1f;
            font-family: "Source Code Pro", ui-monospace, SFMono-Regular,
                         Menlo, Consolas, monospace;
            font-size: 13px;
            line-height: 1.45;
            scrollbar-width: auto;
            scrollbar-color: #888 #f1f1f1;
        }
        .calc-log-line {
            white-space: pre-wrap;
            word-break: break-word;
        }
        .calc-log-box::-webkit-scrollbar { width: 12px; height: 12px; }
        .calc-log-box::-webkit-scrollbar-track {
            background: #f1f1f1; border-radius: 10px;
        }
        .calc-log-box::-webkit-scrollbar-thumb {
            background: #888; border-radius: 10px;
        }
        .calc-log-box::-webkit-scrollbar-thumb:hover { background: #555; }
        @media (prefers-color-scheme: dark) {
            .calc-log-box {
                background: #12161c;
                color: #e6e6e6;
                border-color: rgba(200, 200, 200, 0.25);
                scrollbar-color: #666 #22262c;
            }
            .calc-log-box::-webkit-scrollbar-track { background: #22262c; }
            .calc-log-box::-webkit-scrollbar-thumb { background: #666; }
        }
        </style>
        """ % int(height),
        unsafe_allow_html=True,
    )
    st.markdown("**Calculation Log**")
    st.markdown('<div class="calc-log-box">%s</div>' % body,
                unsafe_allow_html=True)
    if hidden:
        st.caption("Showing the last %d of %d lines - the newest is at the "
                   "bottom." % (len(lines), len(messages)))


if 'log_messages' not in st.session_state:
    st.session_state.log_messages = []
if 'log_queue' not in st.session_state:
    st.session_state.log_queue = queue.Queue()
if 'stop_event' not in st.session_state:
    st.session_state.stop_event = threading.Event()
if 'current_structure_progress' not in st.session_state:
    st.session_state.current_structure_progress = {}
if 'optimization_steps' not in st.session_state:
    st.session_state.optimization_steps = {}
if 'optimization_trajectories' not in st.session_state:
    st.session_state.optimization_trajectories = {}
if 'current_optimization_info' not in st.session_state:
    st.session_state.current_optimization_info = {}
if 'last_update_time' not in st.session_state:
    st.session_state.last_update_time = 0


def format_duration(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


with st.sidebar:
    # One row: the sidebar is too narrow for st.header plus the logos, so the
    # heading is drawn slightly smaller and kept on one line.
    st.markdown(
        '<div style="display:flex;align-items:center;justify-content:space-between;'
        'gap:6px;margin:0.4rem 0 0.8rem 0;">'
        '<span style="font-size:1.15rem;font-weight:700;white-space:nowrap;">Model Selection</span>'
        + _supporter_logos_html() + '</div>',
        unsafe_allow_html=True,
    )

    defaults = st.session_state.default_settings
    family_names = list(MODEL_FAMILIES.keys())

    default_family = "MACE"
    for fam, models in MODEL_FAMILIES.items():
        if defaults.get('selected_model') in models:
            default_family = fam
            break

    selected_family = st.selectbox(
        "Model Family",
        family_names,
        index=family_names.index(default_family),
        help="Choose the calculator family first, then pick a specific version below."
    )

    family_models = MODEL_FAMILIES[selected_family]
    model_keys = list(family_models.keys())

    default_model_index = 0
    _family_pick = FAMILY_DEFAULT_MODEL.get(selected_family)
    if _family_pick is not None:
        for _i, _label in enumerate(model_keys):
            if family_models[_label] == _family_pick:
                default_model_index = _i
                break
    if defaults.get('selected_model') in model_keys:
        default_model_index = model_keys.index(defaults['selected_model'])

    selected_model = st.selectbox(
        f"Select {selected_family} Model",
        model_keys,
        index=default_model_index
    )
    model_size = family_models[selected_model]

    # Quantum ESPRESSO is an external DFT code, not an MLIP: it has its own
    # settings block and none of the MLIP options below apply to it.
    use_qe = is_qe_model(selected_model, model_size)
    if use_qe:
        # pw.x has far more settings than an MLIP, so its panel gets its own tab.
        st.info(
            "🧪 The **Quantum ESPRESSO settings** are in their own tab, "
            "*🧪 QE Settings*."
        )
        # Saved defaults seed the panel the first time it is drawn this session.
        if 'qe_settings' not in st.session_state:
            _saved_qe = st.session_state.default_settings.get('qe_settings')
            if _saved_qe:
                st.session_state['qe_settings'] = dict(_saved_qe)
        set_active_qe_settings(st.session_state.get('qe_settings'))
        # Kept only so the rest of the app (which assumes an MLIP) stays happy.
        device = "cpu"
        dtype = "float64"
        mace_head = None
        mace_dispersion = False
        mace_dispersion_xc = "pbe"
        custom_mace_path = None
        custom_upet_path = None
        st.session_state['polar_settings'] = {}

    # UMA (fairchem) is an MLIP, but a script-only one: gated weights plus a
    # torch pin of its own. Its panel is drawn further down, once the compute
    # device has been picked.
    use_uma = is_uma_model(selected_model, model_size)
    if not use_uma:
        set_active_uma_settings(None)

    # DPA: only some checkpoints were trained with a frame-level total charge
    # and spin multiplicity as inputs. Ask for them just for those -- the rest
    # ignore the values entirely, so a box there would be misleading.
    if is_dpa_model(selected_model, model_size):
        if dpa_needs_charge_spin(model_size):
            _dpa_saved = get_active_dpa_settings()
            st.markdown("---")
            st.markdown("### ⚡ DPA charge / spin")
            _c1, _c2 = st.columns(2)
            with _c1:
                _dpa_charge = st.number_input(
                    "Total charge", value=int(_dpa_saved["charge"]), step=1,
                    min_value=-10, max_value=10, key="dpa_charge",
                    help="Net charge of the whole cell, in units of e.")
            with _c2:
                _dpa_spin = st.number_input(
                    "Spin multiplicity", value=int(_dpa_saved["spin"]), step=1,
                    min_value=1, max_value=11, key="dpa_spin",
                    help="2S+1: 1 = closed shell, 2 = doublet (one unpaired "
                         "electron), 3 = triplet, ...")
            set_active_dpa_settings({"charge": int(_dpa_charge),
                                     "spin": int(_dpa_spin)})
        else:
            # Single-task DPA4-OMat24 / DPA-3.1 / DPA-2.4: no such input.
            set_active_dpa_settings(None)
    else:
        set_active_dpa_settings(None)

    # HyFF molecular (OMol25) models take a total charge and spin multiplicity;
    # the materials models do not, so the inputs are shown only for the former.
    if is_hyff_model(selected_model, model_size) and hyff_is_molecular(model_size):
        _hyff_saved = get_active_hyff_settings()
        st.markdown("---")
        st.markdown("### ⚡ HyFF charge / spin")
        _c1, _c2 = st.columns(2)
        with _c1:
            _hyff_charge = st.number_input(
                "Total charge", value=int(_hyff_saved["charge"]), step=1,
                min_value=-10, max_value=10, key="hyff_charge",
                help="Net charge of the whole system, in units of e.")
        with _c2:
            _hyff_mult = st.number_input(
                "Spin multiplicity", value=int(_hyff_saved["multiplicity"]), step=1,
                min_value=1, max_value=11, key="hyff_multiplicity",
                help="2S+1: 1 = closed shell, 2 = doublet, 3 = triplet, ... "
                     "atoms.info['charge'] / ['multiplicity'] in an extxyz file "
                     "override these per structure.")
        set_active_hyff_settings({"charge": int(_hyff_charge),
                                  "multiplicity": int(_hyff_mult)})
    else:
        set_active_hyff_settings(None)

    # ------------------------------------------------------------------
    # NEP: the model is a nep.txt file run by GPUMD (external CUDA binary).
    # No fallback: without a working GPUMD, NEP calculations do not run.
    # ------------------------------------------------------------------
    if is_nep_model(selected_model, model_size):
        from helpers.nep_runtime import nep_model_info as _nep_info_fn
        from helpers.nep_models import nep_cache_dir as _nep_cache_dir
        st.markdown("---")
        st.markdown("### ⚡ NEP / GPUMD")
        _nep_cmd = st.text_input(
            "GPUMD executable",
            value=st.session_state.get("nep_gpumd_command_saved",
                                       st.session_state.default_settings.get("nep_gpumd_command", "")),
            placeholder="gpumd  (on PATH, or $GPUMD_COMMAND)",
            key="nep_gpumd_command_widget",
            help="Path to the `gpumd` binary. Empty: $GPUMD_COMMAND, then `gpumd` on PATH. "
                 "The same value goes into the generated scripts (they also honour "
                 "$GPUMD_COMMAND at run time).")
        if gpumd_available(_nep_cmd):
            from helpers.nep_runtime import resolve_gpumd_command as _nep_resolve
            st.success(f"✅ GPUMD found: `{' '.join(_nep_resolve(_nep_cmd))}`")
        else:
            st.error(
                "❌ GPUMD not found. NEP models run **only** in GPUMD — build it "
                "(`git clone https://github.com/brucefan1983/GPUMD && cd GPUMD/src && make gpumd`, "
                "with `-arch=sm_XX` for your GPU) and give its path above. "
                "Scripts can still be generated and run where GPUMD is installed.")

        _nep_custom_path = ""
        if nep_is_custom(model_size):
            _nep_custom_path = st.text_input(
                "Path to nep.txt",
                value=st.session_state.get("nep_custom_path_saved", ""),
                placeholder="/path/to/nep.txt",
                key="nep_custom_path_widget",
                help="Your NEP model file. Empty: the generated script uses a single "
                     "nep*.txt file placed next to it (an explicit path is needed for a "
                     "run inside the app).")
            if _nep_custom_path:
                _p = os.path.expanduser(_nep_custom_path)
                if os.path.isfile(_p):
                    try:
                        _inf = _nep_info_fn(_p)
                        st.success(f"✅ NEP model: {len(_inf['elements'])} element(s) "
                                   f"({' '.join(_inf['elements'][:20])}"
                                   f"{' …' if len(_inf['elements']) > 20 else ''}), "
                                   f"cutoff {_inf['rc_radial']}/{_inf['rc_angular']} Å")
                    except Exception as _e:
                        st.error(f"❌ Not a valid NEP model: {_e}")
                else:
                    st.error("❌ File not found at this path")
            else:
                st.info("ℹ️ No path set — the generated script will look for a single "
                        "`nep*.txt` next to itself. Set a path to run inside the app.")
        else:
            _fname, _url, _desc = NEP_PRETRAINED[nep_model_id(model_size)]
            _cached = os.path.join(_nep_cache_dir(), _fname)
            st.caption(f"{_desc}. File `{_fname}` "
                       + ("is cached." if os.path.isfile(_cached)
                          else f"downloads on first use to `{_nep_cache_dir()}`."))
        st.caption("MD and geometry optimization run natively in GPUMD; other calculations "
                   "call GPUMD once per energy/force evaluation (~0.3–1.5 s start-up each).")
        # Kept outside the widget keys so they survive switching model family.
        st.session_state["nep_gpumd_command_saved"] = _nep_cmd
        if nep_is_custom(model_size):
            st.session_state["nep_custom_path_saved"] = _nep_custom_path
        set_active_nep_settings({"custom_path": _nep_custom_path,
                                 "gpumd_command": _nep_cmd})
    else:
        set_active_nep_settings(None)

    # ------------------------------------------------------------------
    # Prophet-Spin: the energy is E(R, M), so the magnetic configuration is
    # an input like the geometry. Structure files carry no moments, so they
    # are set here and stamped onto every single point.
    # ------------------------------------------------------------------
    if is_prophet_model(selected_model, model_size) and prophet_is_spin_model(model_size):
        _spins_saved = get_active_prophet_spins()
        st.markdown("---")
        st.markdown("### 🧲 Prophet-Spin magnetic moments")
        st.caption("Moments in μB; the same values go into the generated script.")

        _detected_elements = sorted({
            site.specie.symbol
            for structure in (st.session_state.get('structures') or {}).values()
            for site in structure
        })
        _n_atoms = [len(structure) for structure in
                    (st.session_state.get('structures') or {}).values()]

        _mode_labels = {"element": "Per element", "atom": "Per atom",
                        "predict": "Predict (moment head)"}
        _mode_order = list(_mode_labels)
        _saved_mode = _spins_saved.get('mode', 'element')
        _mode_choice = st.radio(
            "Set moments", [_mode_labels[_m] for _m in _mode_order], horizontal=True,
            index=_mode_order.index(_saved_mode) if _saved_mode in _mode_order else 0,
            key="prophet_spin_mode",
            help="Per element: one value for every atom of that element. "
                 "Per atom: one value per atom, in the order they appear in the file. "
                 "Predict: Prophet's moment head predicts the moments itself, and the "
                 "values below are only seeds that fix the magnetic ordering (their signs).")
        _mode = next(_m for _m in _mode_order if _mode_labels[_m] == _mode_choice)

        _predict = _mode == "predict"
        if _predict:
            st.caption("Seeds set the ordering by their signs (+/+ ferromagnetic, "
                       "+/− antiferromagnetic); the moment head predicts the moments.")
            _seed_mode_labels = {"element": "Seeds per element", "atom": "Seeds per atom"}
            _seed_order = list(_seed_mode_labels)
            _saved_seed = _spins_saved.get('seed_mode', 'element')
            _seed_choice = st.radio(
                "Seed moments", [_seed_mode_labels[_m] for _m in _seed_order],
                horizontal=True,
                index=_seed_order.index(_saved_seed) if _saved_seed in _seed_order else 0,
                key="prophet_seed_mode")
            _seed_mode = next(_m for _m in _seed_order if _seed_mode_labels[_m] == _seed_choice)
        else:
            _seed_mode = _spins_saved.get('seed_mode', 'element')

        _noncollinear = False
        if not _predict:
            _noncollinear = st.checkbox(
                "Non-collinear (give x, y, z instead of one value)",
                value=st.session_state.get("prophet_spin_noncollinear", False),
                key="prophet_spin_noncollinear",
                help="Prophet-Spin accepts collinear (N,) or non-collinear (N, 3) moments.")

        _spins = {"mode": _mode, "seed_mode": _seed_mode,
                  "per_element": {}, "per_atom": []}
        _mode = _seed_mode if _predict else _mode

        if _mode == "element":
            # Taken from the loaded structures, but editable: the moments can be
            # set before anything is uploaded, and extra elements can be added
            # for structures that will be used later.
            if not st.session_state.get("prophet_spin_elements"):
                st.session_state["prophet_spin_elements"] = " ".join(
                    _detected_elements or list((_spins_saved.get('per_element') or {})))
            _elements_raw = st.text_input(
                "Elements", key="prophet_spin_elements",
                placeholder="Fe O",
                help="Which elements to set moments for, e.g. 'Fe O'. Pre-filled from "
                     "the loaded structures; edit it freely.")
            _elements, _unknown = [], []
            for _tok in _elements_raw.replace(",", " ").split():
                _sym = _tok.strip().capitalize()
                if _sym not in ase_chemical_symbols:
                    _unknown.append(_tok)
                elif _sym not in _elements:
                    _elements.append(_sym)
            if _unknown:
                st.error(f"❌ not an element: {', '.join(_unknown)}")
            _missing = [_el for _el in _detected_elements if _el not in _elements]
            if _missing:
                st.warning(f"⚠️ the loaded structures also contain {', '.join(_missing)} — "
                           "the run stops with an error unless every element has a moment.")
            _saved_elements = _spins_saved.get('per_element') or {}
            for _el in _elements:
                _prev = _saved_elements.get(_el)
                if _noncollinear:
                    _cols = st.columns([1, 1, 1, 3])
                    _prev_vec = list(_prev) if isinstance(_prev, (list, tuple)) else [0.0, 0.0, float(_prev or 0.0)]
                    _vec = []
                    for _i, _axis in enumerate(("x", "y", "z")):
                        with _cols[_i]:
                            _vec.append(st.number_input(
                                f"{_el} m{_axis} (μB)", value=float(_prev_vec[_i]),
                                step=0.1, format="%.2f", key=f"prophet_spin_{_el}_{_axis}"))
                    _spins["per_element"][_el] = _vec
                else:
                    _cols = st.columns([1, 3])
                    with _cols[0]:
                        _prev_val = _prev[2] if isinstance(_prev, (list, tuple)) else _prev
                        _spins["per_element"][_el] = st.number_input(
                            f"{_el} (μB)", value=float(_prev_val or 0.0), step=0.1,
                            format="%.2f", key=f"prophet_spin_{_el}")
        else:
            _hint = f" ({_n_atoms[0]} atoms in the first structure)" if _n_atoms else ""
            _raw = st.text_area(
                f"One value per atom{_hint}" if not _noncollinear else
                f"Three values (x y z) per atom{_hint}",
                value=st.session_state.get("prophet_spin_per_atom_raw", ""),
                key="prophet_spin_per_atom_raw",
                placeholder="2.5 -2.5 2.5 -2.5",
                help="Separated by spaces, commas or newlines, in the order the atoms "
                     "appear in the structure file.")
            _numbers = []
            _bad = None
            for _tok in _raw.replace(",", " ").split():
                try:
                    _numbers.append(float(_tok))
                except ValueError:
                    _bad = _tok
                    break
            if _bad is not None:
                st.error(f"❌ '{_bad}' is not a number")
            elif _numbers:
                if _noncollinear:
                    if len(_numbers) % 3:
                        st.error(f"❌ {len(_numbers)} values is not a whole number of x, y, z triples")
                    else:
                        _spins["per_atom"] = [_numbers[_i:_i + 3] for _i in range(0, len(_numbers), 3)]
                else:
                    _spins["per_atom"] = _numbers
                if _spins["per_atom"] and _n_atoms and len(_spins["per_atom"]) not in _n_atoms:
                    st.warning(
                        f"⚠️ {len(_spins['per_atom'])} moments given, but the loaded "
                        f"structures have {', '.join(str(_n) for _n in sorted(set(_n_atoms)))} atoms — "
                        "the run will stop with an error unless the counts match.")

        set_active_prophet_spins(_spins)
        st.info(f"🧲 Magnetic moments: {describe_prophet_spins(_spins)}")
    else:
        set_active_prophet_spins(None)

    is_custom_mace = (not use_qe) and (selected_model == "Custom MACE Model 🔧")
    custom_mace_path = None

    if is_custom_mace:
        st.markdown("---")
        st.markdown("### 🔧 Custom MACE Model Configuration")

        custom_mace_path = st.text_input(
            "Path to .model file *",
            value="",
            placeholder="/path/to/your/model.model",
            help="Provide the full path to your custom MACE .model file"
        )

        # Validate the path
        if custom_mace_path:
            import os

            if os.path.exists(custom_mace_path):
                if os.path.isfile(custom_mace_path):
                    if custom_mace_path.endswith('.model'):
                        st.success(f"✅ Model file found")
                        model_name = os.path.basename(custom_mace_path)
                        model_dir = os.path.dirname(custom_mace_path)
                        st.info(f"**Name:** `{model_name}`\n\n**Path:** `{model_dir}`")
                    else:
                        st.warning("⚠️ File should have .model extension")
                elif os.path.isdir(custom_mace_path):
                    st.error("❌ This is a directory. Please provide the full path to the .model file.")
                    try:
                        model_files = [f for f in os.listdir(custom_mace_path) if f.endswith('.model')]
                        if model_files:
                            st.info(f"Found {len(model_files)} .model file(s) in this directory:")
                            for mf in model_files[:5]:
                                st.code(os.path.join(custom_mace_path, mf))
                    except:
                        pass
                else:
                    st.error("❌ Path exists but is not a regular file")
            else:
                st.error("❌ File not found at this path")
        else:
            st.info(
                "ℹ️ No path set — the generated standalone script will look for a "
                "single `.model` file in its own folder at run time. "
                "For a **live** run in this app, please set an explicit path above."
            )
    is_custom_upet = (not use_qe) and (selected_model == "Custom UPET Model (.ckpt) 🔧")
    custom_upet_path = None

    if is_custom_upet:
        st.markdown("---")
        st.markdown("### 🔧 Custom UPET Model Configuration")

        custom_upet_path = st.text_input(
            "Path to .ckpt file *",
            value="",
            placeholder="/path/to/your/model.ckpt",
            help="Provide the full path to your custom UPET .ckpt checkpoint file"
        )

        if custom_upet_path:
            if os.path.exists(custom_upet_path):
                if os.path.isfile(custom_upet_path):
                    if custom_upet_path.endswith('.ckpt'):
                        st.success(f"✅ Model file found")
                        st.info(
                            f"**Name:** `{os.path.basename(custom_upet_path)}`\n\n**Path:** `{os.path.dirname(custom_upet_path)}`")
                    else:
                        st.warning("⚠️ File should have .ckpt extension")
                else:
                    st.error("❌ This is a directory. Please provide the full path to the .ckpt file.")
            else:
                st.error("❌ File not found at this path")
        else:
            st.warning("⚠️ Please provide a path to your custom UPET .ckpt file")

    is_custom_sevennet = (not use_qe) and (selected_model == "Custom SevenNet Model (.pth) 🔧")
    custom_sevennet_path = None

    if is_custom_sevennet:
        st.markdown("---")
        st.markdown("### 🔧 Custom SevenNet Model Configuration")

        custom_sevennet_path = st.text_input(
            "Path to fine-tuned .pth checkpoint (optional)",
            value="",
            placeholder="/path/to/checkpoint_best.pth  (leave empty to auto-detect)",
            help=(
                "Provide the full path to a SevenNet checkpoint (e.g. a fine-tuned "
                "checkpoint_best.pth). Leave EMPTY to have the generated standalone "
                "script automatically load the single .pth file placed in the same "
                "folder as the script."
            ),
        ).strip()

        if custom_sevennet_path:
            if os.path.exists(custom_sevennet_path):
                if os.path.isfile(custom_sevennet_path):
                    if custom_sevennet_path.endswith('.pth'):
                        st.success("✅ Checkpoint file found")
                        st.info(
                            f"**Name:** `{os.path.basename(custom_sevennet_path)}`\n\n"
                            f"**Path:** `{os.path.dirname(custom_sevennet_path)}`"
                        )
                    else:
                        st.warning("⚠️ File should have a .pth extension")
                elif os.path.isdir(custom_sevennet_path):
                    st.error("❌ This is a directory. Please provide the full path to the .pth file.")
                    try:
                        pths = [f for f in os.listdir(custom_sevennet_path) if f.endswith('.pth')]
                        if pths:
                            st.info(f"Found {len(pths)} .pth file(s) in this directory:")
                            for pf in pths[:5]:
                                st.code(os.path.join(custom_sevennet_path, pf))
                    except Exception:
                        pass
                else:
                    st.error("❌ Path exists but is not a regular file")
            else:
                st.error("❌ File not found at this path")
        else:
            st.info(
                "ℹ️ No path set — the generated standalone script will look for a "
                "single `.pth` checkpoint in its own folder at run time. "
                "For a **live** run in this app, please set an explicit path above."
            )

    is_custom_grace = (not use_qe) and (selected_model == "Custom GRACE Model (local) 🔧")
    custom_grace_path = None

    if is_custom_grace:
        st.markdown("---")
        st.markdown("### 🔧 Custom GRACE Model Configuration")

        custom_grace_path = st.text_input(
            "Path to a fine-tuned GRACE saved-model folder (optional)",
            value="",
            placeholder="/path/to/seed/1/final_model   (leave empty to auto-detect)",
            help=(
                "Provide the path to a GRACE saved-model directory (the folder that "
                "contains 'saved_model.pb', e.g. a gracemaker '.../final_model'). "
                "Leave EMPTY to have the generated standalone script auto-detect a "
                "GRACE saved-model located in the same folder as the script."
            ),
        ).strip()

        if custom_grace_path:
            if os.path.isdir(custom_grace_path):
                _has_pb = os.path.exists(os.path.join(custom_grace_path, "saved_model.pb"))
                _has_vars = os.path.isdir(os.path.join(custom_grace_path, "variables"))
                if _has_pb and _has_vars:
                    st.success("✅ Complete GRACE saved-model folder found")
                    st.info(f"**Path:** `{custom_grace_path}`")
                elif _has_pb and not _has_vars:
                    st.error(
                        "❌ Incomplete model: `saved_model.pb` is here but the "
                        "`variables/` sub-folder is missing. A GRACE model is a whole "
                        "**folder** — copy the entire `final_model/` (with `variables/` "
                        "and `assets/`), not just `saved_model.pb`."
                    )
                else:
                    st.warning(
                        "⚠️ This folder has no `saved_model.pb`. Point to the model "
                        "directory itself (e.g. `.../final_model`)."
                    )
                    try:
                        subs = [d for d in os.listdir(custom_grace_path)
                                if os.path.exists(os.path.join(custom_grace_path, d, "saved_model.pb"))]
                        if subs:
                            st.info("Found saved-model(s) in sub-folders:")
                            for s in subs[:5]:
                                st.code(os.path.join(custom_grace_path, s))
                    except Exception:
                        pass
            elif os.path.isfile(custom_grace_path):
                st.error("❌ This is a file. GRACE models are folders — point to the saved-model directory.")
            else:
                st.error("❌ Folder not found at this path")
        else:
            st.info(
                "ℹ️ No path set — the generated standalone script will auto-detect a "
                "GRACE saved-model (a folder containing `saved_model.pb`) next to the "
                "script. For a **live** run in this app, please set an explicit path above."
            )

    is_petmad = selected_model.startswith("PET-MAD")
    is_chgnet = selected_model.startswith("CHGNet")

    is_sevennet = selected_model.startswith("SevenNet") or is_custom_sevennet

    is_mattersim = selected_model.startswith("MatterSim")
    is_nequix = selected_model.startswith("Nequix")
    is_allegro = selected_model.startswith(("Allegro", "NequIP"))
    if st.button("🔍 Check available calculators"):
        availability = {
            "MACE": MACE_AVAILABLE,
            "MACE-OFF": MACE_OFF_AVAILABLE,
            "CHGNet": CHGNET_AVAILABLE,
            "SevenNet": SEVENNET_AVAILABLE,
            "MatterSim": MATTERSIM_AVAILABLE,
            "ORB": ORB_AVAILABLE,
            "Nequix": NEQUIX_AVAILABLE,
            "Allegro / NequIP": ALLEGRO_AVAILABLE,
            "UPET": UPET_AVAILABLE,
            "GRACE": GRACE_AVAILABLE,
            "UMA (fairchem)": UMA_AVAILABLE,
            "ALIGNN-FF": ALIGNN_AVAILABLE,
            "Prophet (Kairos)": PROPHET_AVAILABLE,
            "HyFF": HYFF_AVAILABLE,
            "GPUMD (NEP)": GPUMD_AVAILABLE,
        }
        available = [name for name, ok in availability.items() if ok]
        not_available = [name for name, ok in availability.items() if not ok]
        st.success(f"✅ Packages installed: {', '.join(available)}")
        if not_available:
            st.error(f"❌ Packages not installed: {', '.join(not_available)}")

    # Device/precision are MLIP concepts; pw.x gets its hardware settings from
    # the Quantum ESPRESSO block above.
    if not use_qe:
        cols1, cols2 = st.columns([1, 1])
        with cols1:
            default_device_index = 0 if defaults['device'] == "cpu" else 1
            device_option = st.radio(
                "Compute Device",
                ["CPU", "GPU (CUDA)"],
                index=default_device_index,
                help="GPU will be much faster if available. Falls back to CPU if GPU unavailable."
            )
            device = "cuda" if device_option == "GPU (CUDA)" else "cpu"

        with cols2:
            if use_uma:
                # fairchem has no dtype argument: the working precision comes
                # from the inference preset instead ('turbo' adds TF32).
                st.info("UMA precision follows the inference preset below.")
                dtype = "float32"
            elif not selected_model.startswith("CHGNet"):
                default_precision_index = 0 if defaults['dtype'] == "float32" else 1
                precision_option = st.radio(
                    "Precision",
                    ["Float32", "Float64"],
                    index=default_precision_index,
                    help="Float32 uses less memory but lower precision. Float64 is more accurate but uses more memory."
                )
                dtype = "float32" if precision_option == "Float32" else "float64"
            else:
                st.info("CHGNet uses fixed precision.")
                dtype = "float32"
        mace_head = None
        mace_dispersion = False
        mace_dispersion_xc = "pbe"

    # UMA options: token, task, inference preset, and the molecular electronic
    # state. Drawn here because it needs the device chosen just above.
    uma_settings = None
    if use_uma:
        # No save_settings_function: the panel only updates the in-memory
        # defaults, so the settings file is written by the "Save as Default"
        # button rather than on every widget interaction.
        uma_settings = setup_uma_ui(
            model_size,
            device=device,
            default_settings=st.session_state.default_settings,
            save_settings_function=None,
        )

    # cuEquivariance acceleration (enable_cueq): MACE-only and GPU-only. Same model
    # and weights, faster equivariant kernels. Off by default (needs the extra
    # cuequivariance packages); the user can tick it on GPU. MACE-POLAR is excluded (polarisable heads are not covered).
    mace_enable_cueq = False
    is_mace_family = ((not use_qe) and "MACE" in selected_model
                      and "POLAR" not in selected_model.upper())

    # TurboMACE engine (helpers/turbomace_engine.py): same MACE model evaluated
    # by TurboMACE's C++/CUDA engine. Not for MDP (no energies) and MACE-OMOL
    # (charge/spin go through mace-torch); POLAR is excluded above.
    mace_use_turbomace = False
    if (is_mace_family and selected_model not in (MDP_MODEL_KEY, MACE_OMOL_MODEL_KEY)
            and device in ("cuda", "cpu")):
        mace_use_turbomace = st.checkbox(
            "TurboMACE engine (faster MACE)",
            value=False,
            key="mace_use_turbomace",
            help=(
                "Evaluates the same MACE model with TurboMACE (github.com/SMTG-Bham/"
                "TurboMACE): same results, several times faster on GPU. The model is "
                "converted once (a few minutes) and cached in ~/.cache/turbomace. "
                "Applies to in-app runs and to every generated script. GPU needs "
                "NVIDIA compute capability 8.0+ (RTX 30xx or newer). Install: "
                f"{TURBOMACE_PIP} (or {TURBOMACE_REQUIREMENTS})."
            ),
        )
        if mace_use_turbomace:
            import importlib.util as _ilu
            if _ilu.find_spec("turbomace") is None:
                st.warning(
                    "⚠️ **TurboMACE is not installed here**: generated scripts will use it, "
                    "but an in-app run will stop with an error.\n\n"
                    f"```\n{TURBOMACE_PIP}\n```")
            if device == "cuda":
                try:
                    import torch as _t
                    if _t.cuda.is_available() and _t.cuda.get_device_capability(0)[0] < 8:
                        st.warning("⚠️ This GPU is older than compute capability 8.0; "
                                   "TurboMACE's pip wheels do not support it.")
                except Exception:
                    pass
    set_active_turbomace({"enabled": True, "model_key": selected_model}
                         if mace_use_turbomace else None)

    if is_mace_family and device == "cuda" and not mace_use_turbomace:
        mace_enable_cueq = st.checkbox(
            "⚡ cuEquivariance acceleration (enable_cueq)",
            value=False,
            key="mace_enable_cueq",
            help=(
                "Runs MACE with the cuEquivariance CUDA kernels — same model and "
                "weights, typically ~2x faster on GPU. Requires the 'cuequivariance' "
                "packages (pip install cuequivariance cuequivariance-torch "
                "cuequivariance-ops-torch-cu12). If they are missing, the run stops "
                "with an error instead of silently continuing without acceleration."
            ),
        )
        if mace_enable_cueq:
            import importlib.util as _ilu
            if _ilu.find_spec("cuequivariance") is None:
                st.error(
                    "❌ **cuequivariance is not installed** in this environment — the "
                    "calculation will stop when it starts.\n\n"
                    "Install it with:\n"
                    "```\npip install cuequivariance cuequivariance-torch "
                    "cuequivariance-ops-torch-cu12\n```\n"
                    "or untick the box above to run without acceleration."
                )

    # cuEquivariance acceleration for SevenNet: GPU-only. Same model and weights,
    # faster tensor product kernels. SevenNet only warns ("No tensor product
    # accelerator is enabled...") and silently runs on plain e3nn when the package
    # is missing, so it is validated here and the run stops instead.
    sevennet_enable_cueq = False
    if (not use_qe) and "SevenNet" in selected_model and device == "cuda":
        import importlib.util as _ilu
        _cueq_installed = _ilu.find_spec(SEVENNET_CUEQ_MODULE) is not None
        sevennet_enable_cueq = st.checkbox(
            "⚡ cuEquivariance acceleration (enable_cueq)",
            # Off by default; the user opts in.
            value=False,
            key="sevennet_enable_cueq",
            help=(
                "Runs SevenNet with the cuEquivariance CUDA kernels — same model "
                "and weights, only faster. Without it SevenNet warns that no "
                "tensor product accelerator is enabled and falls back to plain "
                "e3nn. Installed via requirements/requirements-sevennet.txt; if it is missing, "
                "the run stops with an error instead of silently continuing "
                "without acceleration."
            ),
        )
        if sevennet_enable_cueq and not _cueq_installed:
            st.error(
                "❌ **cuequivariance is not installed** in this environment — the "
                "calculation will stop when it starts.\n\n"
                "Install it with:\n```\n" + "\n".join(SEVENNET_CUEQ_INSTALL) + "\n```\n"
                "or untick the box above to run without acceleration."
            )

    # GPU acceleration for NequIP / Allegro: nequip applies these as "model
    # modifiers" to the loaded model, swapping the tensor-product submodules for
    # CUDA kernels while keeping the weights. Which ones exist depends on the
    # architecture, so the table is picked per model family. A selectbox rather
    # than a checkbox because there is more than one kernel backend to choose
    # from, and no single one is right for every install.
    nequip_accel = None
    _nequip_accels = {} if use_qe else nequip_accelerators_for(selected_model)
    if _nequip_accels and device == "cuda":
        import importlib.util as _ilu
        _accel_keys = [None] + list(_nequip_accels)
        # Allegro and NequIP offer disjoint modifiers, so switching family leaves
        # the widget's remembered value outside the new option list — which
        # Streamlit rejects outright. Drop it and fall back to `index` instead.
        if "nequip_accel" in st.session_state and st.session_state.nequip_accel not in _accel_keys:
            del st.session_state["nequip_accel"]

        def _accel_label(key):
            if key is None:
                return "None (plain e3nn kernels)"
            _info = _nequip_accels[key]
            _mark = "✅" if _ilu.find_spec(_info["module"]) else "⬇️"
            return f"⚡ {_info['label']} ({key}) {_mark}"

        nequip_accel = st.selectbox(
            "⚡ GPU acceleration (nequip model modifier)",
            _accel_keys,
            # Default to the first kernel of the family's table that is installed
            # here (Triton for Allegro, cuEquivariance for NequIP), else to none:
            # on Windows neither comes with PyTorch, and a default that stops
            # every run with "No module named 'triton'" helps nobody.
            index=next((i for i, k in enumerate(_accel_keys)
                        if k and _ilu.find_spec(_nequip_accels[k]["module"])), 0),
            format_func=_accel_label,
            key="nequip_accel",
            help=(
                "Replaces the tensor product kernels with CUDA implementations — "
                "same model, same weights, same energies, only faster. Measured "
                "on a 216-atom Si cell: Allegro-MP-L 262 → 33 ms/step, "
                "NequIP-OAM-S ~10 → 8.4 ms/step. ✅ means the kernel package is "
                "already installed here; ⬇️ means it still has to be installed, "
                "and the run will stop with an error rather than quietly running "
                "unaccelerated."
            ),
        )

    col_mult1, col_mult2 = st.columns([1, 1])
    # Only show for MACE models (not other calculators)

    if not use_qe \
            and not any(x in selected_model for x in ["CHGNet", "SevenNet", "MatterSim", "ORB", "Nequix", "Allegro", "NequIP"]) \
            and not is_orbmol_model(selected_model, model_size):
       # st.markdown("---")

        is_mh_model = is_multihead_model(selected_model)

        if is_umof_model(selected_model, model_size):
            # No head or D3 options: the head is fixed and the training data
            # (r2SCAN-D4) already include dispersion, so D3 would double count it.
            with col_mult1:
                st.caption("🎯 Prediction head: `r2scan+d4` (fixed for uMOF)")
            with col_mult2:
                st.caption("🔬 Training data: uMOF dataset computed at the r2SCAN-D4 level.")
        elif selected_model == MACE_OMOL_MODEL_KEY:
            # One head only. No D3 either: ωB97M-V already contains non-local
            # (VV10) dispersion, so D3 on top would count it twice.
            mace_head = MACE_OMOL_HEAD
            with col_mult1:
                st.caption(f"🎯 Prediction head: `{MACE_OMOL_HEAD}` (fixed for MACE-OMOL-0)")
            with col_mult2:
                st.caption("🔬 Trained on OMol25 (ωB97M-V/def2-TZVPD, dispersion included). "
                           "Neutral singlet unless the structure's `atoms.info` sets "
                           "`charge` / `spin` (multiplicity). Academic Software License "
                           "(non-commercial).")
        elif is_mh_model:
            #st.subheader("🎯 Multi-Head Configuration")
            #st.success("Multi-head model - head selection required")
            with col_mult1:
                mace_head = st.selectbox(
                    "Select Prediction Head *",
                    ["omat_pbe", "matpes_r2scan", "omol", "mp_pbe_refit_add", "spice_wB97M", "oc20_usemppbe"],
                    index=0,  # Default to omat_pbe (recommended)
                    help="REQUIRED: Select which head to use for predictions"
                )

            with st.expander("ℹ️ About Prediction Heads"):
                st.markdown("""
                **Available Heads** (from model):

                - **omat_pbe** ⭐ (Recommended): State-of-the-art across inorganic, organic, surfaces. Trained on OMAT dataset with PBE.

                - **matpes_r2scan**: MATPES dataset with r2SCAN functional. Good for strongly correlated materials.

                - **omol**: Organic molecules (OMOL dataset). Best for molecular systems and conformations.

                - **mp_pbe_refit_add**: Materials Project PBE refit. Good for general materials.

                - **spice_wB97M**: SPICE dataset with ωB97M-D3. Excellent for small molecules and reactions.

                - **oc20_usemppbe**: Open Catalyst 2020. Optimized for catalysis and surface reactions.

                **Note**: The `omat_pbe` head demonstrates state-of-the-art performance and is recommended for most applications.

                📄 Paper: https://arxiv.org/abs/2510.25380
                """)



        # Dispersion correction
            with col_mult2:
                st.subheader("🔬 Dispersion Correction")
                mace_dispersion = st.checkbox(
                    "Enable D3 Dispersion",
                    value=False,
                    help="Add D3 dispersion correction for van der Waals interactions"
                )

                if mace_dispersion:
                    mace_dispersion_xc = st.selectbox(
                        "Functional",
                        ["pbe", "pbesol", "rpbe", "b-lyp", "revpbe"],
                        index=0
                    )
                    st.caption(f"D3-{mace_dispersion_xc} will be applied")

    # Store in session state
    polar_charge = 0
    polar_spin = 1
    polar_efield = [0.0, 0.0, 0.0]

    if is_polar_model(selected_model) and not use_qe:
        st.markdown("---")
        st.subheader("⚡ MACE-POLAR-1 Settings")

        if not MACE_POLAR_AVAILABLE:
            st.error(
                "❌ `mace_polar` not found — update MACE: "
                "`pip install --upgrade mace-torch`"
            )

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            polar_charge = st.number_input(
                "Total charge",
                min_value=-10, max_value=10, value=0, step=1,
                help="Net charge of the system (integer). Written to `atoms.info['charge']`."
            )
        with col_p2:
            polar_spin = st.number_input(
                "Spin multiplicity (2S+1)",
                min_value=1, max_value=20, value=1, step=1,
                help="Number of unpaired electrons + 1. Written to `atoms.info['spin']`."
            )

        st.write("**External electric field (V/Å)**")
        col_ef1, col_ef2, col_ef3 = st.columns(3)
        with col_ef1:
            ef_x = st.number_input("Ex", value=0.0, format="%.4f", key="ef_x")
        with col_ef2:
            ef_y = st.number_input("Ey", value=0.0, format="%.4f", key="ef_y")
        with col_ef3:
            ef_z = st.number_input("Ez", value=0.0, format="%.4f", key="ef_z")
        polar_efield = [ef_x, ef_y, ef_z]

        st.caption(
            "📄 [MACE-POLAR-1 docs](https://mace-docs.readthedocs.io/en/latest/guide/polar_mace.html) · "
            "[arXiv:2602.19411](https://arxiv.org/abs/2602.19411)"
        )

    elif is_orbmol_model(selected_model, model_size):
        st.markdown("---")
        _is_v2 = (model_size == "orbmol_v2")
        st.subheader("⚡ OrbMol Settings" + (" (v2 — Learnable Electrostatics)" if _is_v2 else ""))

        if not ORB_AVAILABLE:
            st.error(
                "❌ `orb-models` not found — install: `pip install orb-models`"
            )

        col_o1, col_o2 = st.columns(2)
        with col_o1:
            polar_charge = st.number_input(
                "Total charge",
                min_value=-10, max_value=10, value=0, step=1,
                key="orbmol_charge",
                help="Net charge of the system (integer). Written to `atoms.info['charge']`."
            )
        with col_o2:
            polar_spin = st.number_input(
                "Spin multiplicity (2S+1)",
                min_value=1, max_value=20, value=1, step=1,
                key="orbmol_spin",
                help="Number of unpaired electrons + 1. Written to `atoms.info['spin']`."
            )

        if _is_v2:
            st.caption(
                "OrbMol-v2 — trained on OMol25 + OPoly26 (ωB97M-V/def2-TZVPD)."
            )
        else:
            st.caption(
                "OrbMol v1 (conservative/direct) — trained on OMol25 (ωB97M-V/def2-TZVPD). "
                "Note: training data does not contain periodic systems."
            )
        st.caption(
            "📄 [Orb models docs](https://github.com/orbital-materials/orb-models)"
        )

    # Store for use in the calculation thread
    st.session_state['polar_settings'] = {
        'charge': polar_charge,
        'spin': polar_spin,
        'external_field': polar_efield,
    }
    if model_size.startswith("upet:") and not use_qe:
        with col_mult2:
            st.subheader("🔬 Dispersion Correction")
            mace_dispersion = st.checkbox(
                "Enable D3 Dispersion (torch-dftd)",
                value=False,
                key="upet_dispersion_enable",
                help="Add D3-BJ correction via torch-dftd. Install with: pip install torch-dftd",
            )
            if mace_dispersion:
                mace_dispersion_xc = st.selectbox(
                    "Functional",
                    ["r2scan", "pbe", "pbesol", "b-lyp", "revpbe"],
                    index=0,
                    key="upet_dispersion_xc",
                    help="r2scan matches PET-MAD-1.5 training functional.",
                )
                st.caption(f"D3-BJ/{mace_dispersion_xc} will be applied via torch-dftd")

    if 'mace_config' not in st.session_state:
        st.session_state.mace_config = {}

    st.session_state.mace_config = {
        'head': mace_head,
        'dispersion': mace_dispersion,
        'dispersion_xc': mace_dispersion_xc,
        'enable_cueq': mace_enable_cueq,
        'turbomace': mace_use_turbomace,
    }
    # Rewritten on every rerun so a stale pick cannot survive a switch to CPU or
    # to a non-SevenNet model (the widget's own key would keep the old value).
    st.session_state.sevennet_config = {'enable_cueq': sevennet_enable_cueq}

    # SevenNet D3 dispersion. Same rule as the cuEquivariance pick above: the
    # panel is only drawn for a SevenNet model, and the cached settings are
    # cleared otherwise so a leftover choice cannot follow the user to another
    # model family.
    if is_sevennet and not use_qe:
        setup_sevennet_d3_ui(device=device,
                             default_settings=st.session_state.default_settings)
    else:
        set_active_sevennet_d3_settings(None)
    # Same reason as above: rewritten every rerun so a modifier picked for an
    # Allegro model cannot leak into a NequIP run (or into a CPU run).
    st.session_state.nequip_config = {'accel': nequip_accel}
    col_c1, col_c2 = st.columns([1, 1])
    with col_c1:
        st.session_state.thread_count = st.number_input(
            "CPU Threads",
            min_value=1,
            max_value=32,
            value=st.session_state.thread_count,
            step=1,
            help="Number of CPU threads for calculations"
        )

    with col_c2:
        if st.button("💾 Save as Default", disabled=ONLINE_MODE):
            new_settings = {
                'thread_count': st.session_state.thread_count,
                'selected_model': selected_model,
                'device': device,
                'dtype': dtype
            }
            # UMA's task / preset are worth keeping; its access token is not
            # (setup_uma_ui never puts the token in here).
            _saved_uma = st.session_state.default_settings.get('uma_settings')
            if _saved_uma:
                new_settings['uma_settings'] = _saved_uma
            # Path of the GPUMD binary that runs NEP models.
            _gpumd_cmd = st.session_state.get('nep_gpumd_command_saved') or \
                st.session_state.default_settings.get('nep_gpumd_command')
            if _gpumd_cmd:
                new_settings['nep_gpumd_command'] = _gpumd_cmd

            if save_default_settings(new_settings):
                st.session_state.default_settings = new_settings
                os.environ['OMP_NUM_THREADS'] = str(st.session_state.thread_count)
                torch.set_num_threads(st.session_state.thread_count)
                st.toast("✅ All settings saved as default!")
            else:
                st.toast("❌ Failed to save settings")

    # Page-view counter, online demo only: locally there is a single user, so
    # the number would be meaningless. Never let a counter problem break the
    # sidebar.
    if ONLINE_MODE:
        try:
            today_views, previous_days = record_and_get_pageviews()
            st.markdown("---")
            caption = f"📈 Page views today: **{today_views}**"
            if previous_days:
                caption += " (" + ", ".join(
                    f"{day} - **{views}**" for day, views in previous_days) + ")"
            st.caption(caption + ".")
        except Exception:
            pass
css = '''
<style>
/* Two sets of selectors on purpose: Streamlit built tabs on BaseWeb up to
   ~1.57 ([data-baseweb="tab-list"] with <button> tabs) and switched to plain
   elements with test ids afterwards ([data-testid="stTab"], role="tablist").
   Keeping both means the styling survives either version. */

/* Tab label */
.stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p,
.stTabs [data-testid="stTab"] p,
.stTabs [role="tab"] p {
    font-size: 1.15rem !important;
    color: #1e3a8a !important;
    font-weight: 600 !important;
    margin: 0 !important;
}

/* Tab strip */
.stTabs [data-baseweb="tab-list"],
.stTabs [role="tablist"] {
    gap: 20px !important;
}

/* A single tab */
.stTabs [data-baseweb="tab-list"] button,
.stTabs [data-testid="stTab"],
.stTabs [role="tab"] {
    background-color: #f0f4ff !important;
    border-radius: 12px !important;
    padding: 8px 16px !important;
    transition: all 0.3s ease !important;
    border: none !important;
    color: #1e3a8a !important;
}

.stTabs [data-baseweb="tab-list"] button:hover,
.stTabs [data-testid="stTab"]:hover,
.stTabs [role="tab"]:hover {
    background-color: #dbe5ff !important;
    cursor: pointer;
}

.stTabs [data-baseweb="tab-list"] button[aria-selected="true"],
.stTabs [data-testid="stTab"][aria-selected="true"],
.stTabs [role="tab"][aria-selected="true"],
.stTabs [role="tab"][data-selected="true"] {
    background-color: #e0e7ff !important;
    color: #1e3a8a !important;
    font-weight: 700 !important;
    box-shadow: 0 2px 6px rgba(30, 58, 138, 0.3) !important;
}

.stTabs [data-baseweb="tab-list"] button:focus,
.stTabs [data-testid="stTab"]:focus,
.stTabs [role="tab"]:focus {
    outline: none !important;
}
</style>
'''

st.markdown(css, unsafe_allow_html=True)

if st.session_state.calculation_running:
    with st.container():
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            with st.spinner("Calculation in progress..."):
                st.info("The calculations are running, please wait. 😊")
                if st.session_state.get('progress_text', ''):
                    st.write(f"📈 {st.session_state.progress_text}")
                st.write("👀 **Switch to 'Calculation Console' tab for detailed output**")
                if st.button(
                        "🛑 Stop Calculation (the current structure will still finish)",
                        key="stop_top"):
                    st.session_state.stop_event.set()

    if st.session_state.get('total_steps', 0) > 0:
        progress_value = st.session_state.progress / st.session_state.total_steps
        st.progress(progress_value, text=st.session_state.get('progress_text', ''))


_tab_labels = ["📁 Structure Upload & Setup"]
if use_qe:
    # pw.x has far more settings than an MLIP, so it gets a tab of its own.
    _tab_labels.append("🧪 QE Settings")
_tab_labels += ["✅ Start Calculations", "🖥️ Calculation Console",
                "📊 Results & Analysis", "📈 Optimization Trajectories and Convergence"]

_tabs = st.tabs(_tab_labels)
if use_qe:
    tab1, tab_qe, tab_st, tab2, tab3, tab4 = _tabs
else:
    tab_qe = None
    tab1, tab_st, tab2, tab3, tab4 = _tabs

# Rendered before everything else so the settings the rest of the page reads are
# the ones on screen, whichever tab the user is looking at.
if tab_qe is not None:
    with tab_qe:
        _qe_structures = st.session_state.get('structures', {})
        qe_settings = qe.render_qe_settings(
            saved=st.session_state.get('qe_settings'),
            symbols=sorted({
                str(sp.symbol)
                for structure in _qe_structures.values()
                for sp in getattr(structure, 'composition', {})
            }) or None,
            structure_names=list(_qe_structures.keys()),
            structure_sizes={name: structure.num_sites
                             for name, structure in _qe_structures.items()},
            on_save_defaults=_save_qe_defaults,
        )
        st.session_state['qe_settings'] = qe_settings
        set_active_qe_settings(qe_settings)

with tab1:
    if ONLINE_MODE:
        st.sidebar.info(
            "🌐 **Online version:** generate standalone Python scripts only. "
            "To upload structures and run simulations, "
            "[install the app locally](https://github.com/bracerino/uMLIP-Interactive)."
        )
    else:
        st.sidebar.header("Upload Structure Files")
    if ONLINE_MODE:
        uploaded_files = None
    elif not st.session_state.structures_locked:
        uploaded_files = st.sidebar.file_uploader(
            "Upload structure files (CIF, POSCAR, LMP, XSF, PW, CFG, etc.)",
            accept_multiple_files=True,
            type=None,
            help="Upload multiple structure files for batch processing. Supports CIF, POSCAR, LMP, XSF, PW, CFG and other ASE-compatible formats",
            key="structure_uploader"
        )

        if uploaded_files:
            new_structures = {}
            upload_errors = []

            for uploaded_file in uploaded_files:
                try:
                    structure = load_structure(uploaded_file)
                    new_structures[uploaded_file.name] = structure
                except Exception as e:
                    upload_errors.append(f"Error reading {uploaded_file.name}: {str(e)}")

            if upload_errors:
                for error in upload_errors:
                    st.error(error)

            if new_structures:
                st.session_state.pending_structures.update(new_structures)
                st.info(f"📁 {len(new_structures)} new structures ready to be added")

                total_after_addition = len(st.session_state.structures) + len(st.session_state.pending_structures)
                st.write(f"Current structures: {len(st.session_state.structures)}")
                st.write(f"Pending structures: {len(st.session_state.pending_structures)}")

                if st.sidebar.button("✅ Accept & Add Structures", type="primary"):
                    st.session_state.structures.update(st.session_state.pending_structures)
                    added_count = len(st.session_state.pending_structures)
                    st.session_state.pending_structures = {}
                    st.success(f"✅ Added {added_count} structures. Total: {len(st.session_state.structures)}")
                    #st.rerun()

        if st.session_state.structures:
            st.success(f"✅ {len(st.session_state.structures)} structures loaded and ready to be locked.")

            with st.expander("📋 View Current Structures", expanded=False):
                for i, (name, structure) in enumerate(st.session_state.structures.items(), 1):
                    st.write(f"{i}. **{name}** - {structure.composition.reduced_formula} ({structure.num_sites} atoms)")

        col1, col2 = st.columns(2)

        with col1:
            if st.sidebar.button("🔒 Lock Structures for Calculation",
                                 disabled=len(st.session_state.structures) == 0, type='primary'):
                st.session_state.structures_locked = True
                st.success("🔒 Structures locked! You can now start calculations.")
                #st.rerun()

        with col2:
            if st.sidebar.button("🗑️ Clear All Structures", type='secondary'):
                st.session_state.structures = {}
                st.session_state.pending_structures = {}
                st.session_state.results = []
                st.session_state.optimization_trajectories = {}
                st.success("All structures cleared")
                st.rerun()

    else:
        st.success(f"🔒 Structures Locked ({len(st.session_state.structures)} structures). "
                   f"📌 Structures are locked to avoid refreshing during the calculation run. Use 'Unlock' to modify.")

        with st.expander("📋 Locked Structures", expanded=False):
            for i, (name, structure) in enumerate(st.session_state.structures.items(), 1):
                col1, col2, col3 = st.columns([3, 2, 2])
                with col1:
                    st.write(f"**{i}. {name}**")
                with col2:
                    st.write(f"{structure.composition.reduced_formula}")
                with col3:
                    st.write(f"{structure.num_sites} atoms")

        if st.sidebar.button("🔓 Unlock (Double-click)", type='secondary',
                             disabled=st.session_state.calculation_running):
            st.session_state.structures_locked = False
            st.info("🔓 Structures unlocked. You can now modify the structure list.")
            #st.rerun()
        if st.session_state.calculation_running:
            st.warning("⚠️ Cannot unlock structures while calculation is running")
    st.sidebar.info(
        "Try also the main application **[XRDlicious](https://xrdlicious.com)**. 🌀 Developed by **[IMPLANT team](https://implant.fs.cvut.cz/)**. "
        "📺 **[Quick tutorial here](https://youtu.be/xh98fQqKXaI?si=JaOUFhYoMQvPmNbB)**. See our corresponding **[article](https://www.sciencedirect.com/science/article/pii/S2238785426004540)**. Spot a bug or have a feature requests? Let us know at **lebedmi2@cvut.cz**. "
        "🫶 **[Donations](https://buymeacoffee.com/bracerino)** always appreciated!"
    )

    st.sidebar.markdown("""
<style>
.github-btn {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    width: 100%;
    padding: 10px 16px;
    border-radius: 10px;
    border: 1px solid rgba(91, 140, 255, 0.45);
    background: linear-gradient(135deg, #57606a 0%, #6e7b8c 100%);
    color: #ffffff !important;
    font-weight: 600;
    text-decoration: none !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
}
.github-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(91, 140, 255, 0.45);
    border-color: rgba(91, 140, 255, 0.9);
}
.github-btn svg {
    flex-shrink: 0;
    fill: #ffffff;
}
</style>
<a class="github-btn" href="https://github.com/bracerino/mace-md-gui" target="_blank">
    <svg height="20" width="20" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
        0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01
        1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95
        0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0
        1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0
        3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0
        .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/>
    </svg>
    GitHub page
</a>
""", unsafe_allow_html=True)
    st.sidebar.markdown(_journal_badge_html(), unsafe_allow_html=True)
    # The info boxes and the desktop box are drawn as one row, so they touch and share a height.
    _info_boxes = []
    if True:
        if st.session_state.structures:
            pass
        else:
            # The upload prompt is not shown online; only the citation block below is.
            upload_info = "" if ONLINE_MODE else """
              <strong>ℹ️ Info:</strong> Please upload at least one crystal structure file
              (<code>.cif</code>, <code>.poscar / .vasp / POSCAR</code>, <code>extended .xyz</code>, <code>.lmp</code>).
              Alternatively, you can select a calculation setup, configure it, generate the standalone
              Python script, and run it directly in a folder containing your crystal structure."""
            _info_boxes.append(
                f"""
            <div style="
              background-color: #e8f4fd;
              border-left: 6px solid #2196f3;
              padding: 15px;
              border-radius: 8px;
              font-family: Arial, sans-serif;
              color: #0d47a1;
              max-width: 1100px;
              margin: 10px 0;
            ">
              {upload_info}
              <div style="margin-top: 8px;">
              If you like the uMLIP-Interactive, please
              <strong><a style="color:#0b63c4;" href="https://www.sciencedirect.com/science/article/pii/S2238785426004540" target="_blank">📖 cite this work</a></strong>.
              Please also cite the:
              <strong><a style="color:#0b63c4;" href="https://doi.org/10.1088/1361-648X/aa680e" target="_blank">📖 Atomic Simulation Environment (ASE)</a></strong>
              and the publications corresponding to the employed uMLIPs:
              <strong><span style="color:#0b63c4;">(see 'Show Model Citations' in the right corner)</span></strong>
              </div>
            </div>
                """
            )

        if ONLINE_MODE:
            _info_boxes.append(
                """
            <div style="
              background-color: #fff4e5;
              border-left: 6px solid #ff9800;
              padding: 15px;
              border-radius: 8px;
              font-family: Arial, sans-serif;
              color: #663c00;
              max-width: 1100px;
              margin: 10px 0;
            ">
              <strong>🌐 Online version.</strong> Running simulations in the interface
              and uploading structures are <strong>disabled</strong> here. You can
              configure any calculation below and <strong>generate the standalone
              Python script</strong>, then run it on your own machine.
              <div style="margin-top: 8px;">
              ▶️ To run simulations directly in the interface (with structure upload),
              please <strong>install and compile the app locally</strong>:
              <a style="color:#0b63c4;" href="https://github.com/bracerino/uMLIP-Interactive" target="_blank">github.com/bracerino/uMLIP-Interactive</a>.
              </div>
            </div>
                """
            )
    if _info_boxes:
        # side by side at every width: the desktop box keeps about a quarter of the row
        _row = ('<div style="display:flex;gap:10px;align-items:stretch;">'
                '<div style="flex:1;min-width:0;">' + "".join(_info_boxes) + '</div>'
                + (_desktop_version_html() if SHOW_DESKTOP_BANNER else "") + '</div>')
        # one line per tag: indented lines would otherwise be read as code by Markdown
        st.markdown(" ".join(l.strip() for l in _row.splitlines() if l.strip()), unsafe_allow_html=True)

    if True:
        col_tutorials, col_preview_toggle = st.columns([2, 1])
        with col_preview_toggle:
            show_preview = st.checkbox("Show Structure Preview", value=False)
        with col_tutorials:
            with st.expander("🎥 Video tutorials", expanded=False):
                # The player is created only for the picked video, so no YouTube
                # iframe is loaded until somebody asks for one.
                st.markdown("\n".join(f"- [{title}]({url})" for title, url in VIDEO_TUTORIALS))
                tutorial_titles = [title for title, _ in VIDEO_TUTORIALS]
                picked_tutorial = st.selectbox("Play here", tutorial_titles, index=None,
                                               placeholder="Choose a tutorial to play in the app",
                                               key="video_tutorial_pick")
                if picked_tutorial:
                    st.video(dict(VIDEO_TUTORIALS)[picked_tutorial])

        if show_preview:
            render_structure_preview(st.session_state.structures)

        st.divider()

        if use_qe:
            st.info(
                "🧪 The **Quantum ESPRESSO settings** live in their own tab "
                "(*🧪 QE Settings*, next to this one)."
            )

        st.header("Calculation Setup")

        use_mdp = is_mdp_model(selected_model, model_size)
        if use_mdp:
            # MACE-MDP knows ten elements only; the model itself would just fail
            # with "<Z> is not in list".
            _mdp_bad = {
                name: mdp_unsupported_elements([site.specie.symbol for site in struct])
                for name, struct in st.session_state.structures.items()
            }
            _mdp_bad = {name: bad for name, bad in _mdp_bad.items() if bad}
            all_compatible = not _mdp_bad
            if _mdp_bad:
                st.error(
                    "⚠️ MACE-MDP supports only " + ", ".join(MDP_ELEMENTS) + ". Remove: "
                    + "; ".join(f"{name} ({', '.join(bad)})" for name, bad in _mdp_bad.items()))
        else:
            all_compatible = all(check_mace_compatibility(struct)[0] for struct in st.session_state.structures.values())

        if not all_compatible and not use_mdp:
            st.error(
                "⚠️ Some structures contain elements not supported by MACE-MP-0. Please remove incompatible structures.")

        col_calc_setup, col_calc_image = st.columns([2, 1.6])

        with col_calc_setup:
            if use_mdp:
                # MACE-MDP predicts no energies or forces, so every other
                # calculation type is meaningless for it.
                calc_type = st.radio(
                    "Calculation Type",
                    [MDP_CALC_TYPE],
                    help="MACE-MDP predicts dipoles and polarizabilities only, so this "
                         "is the only calculation it can run.",
                )
                st.info(
                    "**MACE-MDP** predicts the **dipole moment** and the **polarizability "
                    "tensor** of organic molecules "
                    f"({', '.join(MDP_ELEMENTS)}). It gives no energies or forces, so the "
                    "other calculation types are hidden. Pick another model to get them back.  \n"
                    "Trained on SPICE-α; Academic Software License (non-commercial). "
                    "Paper: Gönnheimer et al., ChemRxiv (2026), "
                    "[10.26434/chemrxiv.15000716](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15000716)."
                )
                calculate_formation_energy_flag = False
            else:
                calc_type = st.radio(
                    "Calculation Type",
                    ["Energy Only", "Geometry Optimization", "Birch-Murnaghan EOS", "Phonon Calculation",
                     "Elastic Properties", "Finite-T Elastic Properties",
                     "GA Structure Optimization", "PET-MAD-DOS","Molecular Dynamics",
                     "Virtual Tensile Test", "Ion Implantation", "Energy Grid Scan", "NEB Calculation",
                     "Selected postprocessing scripts"],
                    help="Choose the type of calculation to perform"
                )

                calculate_formation_energy_flag = st.checkbox(
                    "Calculate Formation Energy",
                    value=not use_qe,
                    help="Calculate formation energy per atom"
                )

            if use_qe and calculate_formation_energy_flag:
                # References are isolated atoms in a 20 Å box — one full DFT run
                # per element, and spin-unpolarised atoms are poor references.
                st.warning(
                    "⚠️ With Quantum ESPRESSO each reference energy is a separate "
                    "DFT run on an isolated atom in a 20 Å box: very slow, and "
                    "unreliable unless you enable spin polarisation. Consider "
                    "switching this off."
                )

        with col_calc_image:
            illustration_name = (
                calc_type.lower()
                .replace("-", " ")
                .replace("/", " ")
                .replace("&", "and")
                .strip()
                .replace(" ", "_")
            )
            illustration_path = os.path.join(
                "images", "illustration_modes", f"{illustration_name}.png"
            )

            if os.path.exists(illustration_path):
                # Scale the image proportionally to fit a fixed-height window
                # (aspect ratio preserved, no scrolling).
                import base64
                with open(illustration_path, "rb") as _img_f:
                    _img_b64 = base64.b64encode(_img_f.read()).decode()
                st.markdown(
                    f"""
                    <div style="display:flex; justify-content:center; align-items:center; height:360px;">
                        <img src="data:image/png;base64,{_img_b64}"
                             style="max-height:100%; max-width:100%; object-fit:contain;" />
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                svg_image = create_calculation_type_image(calc_type)

                st.iframe(
                    f"""
                    <div style="display: flex; justify-content: center; align-items: center; height: 220px; padding: 10px;">
                        {svg_image}
                    </div>
                    """,
                    height=240
                )
        with col_calc_image:
            _calc_type_captions = {
                "Energy Only": "⚡ **Fast** — single point energy calculation, ideal for energy comparisons.",
                "Geometry Optimization": "🔄 **Structure relaxation** — optimizes atomic positions & lattice parameters.",
                "Birch-Murnaghan EOS": "📈 **Equation of state** — E(V) scan fitted to Birch–Murnaghan for V₀, bulk modulus B₀ & B₀'.",
                "Phonon Calculation": "🎵 **Vibrational analysis** — phonon dispersion & DOS, thermodynamic properties.",
                "Elastic Properties": "⚙️ **Mechanical properties** — elastic tensor & moduli (bulk, shear, Young's).",
                "Finite-T Elastic Properties": "🌡️⚙️ **Elastic constants at temperature** — stress–strain MD after an NPT pre-equilibration, C_ij(T) with error bars.",
                "GA Structure Optimization": "🧬 **Evolutionary optimization** — optimal substitution patterns & defect configurations.",
                "Energy Grid Scan": "🗺️ **3-D energy map** — probe-atom energy on a grid (interstitial / adsorption scan).",
                "Ion Implantation": "☄️ **Ion implantation** (NEP/GPUMD) — ions shot one by one into a slab with electronic stopping & ZBL; depth distribution of the implanted ions.",
                "Molecular Dynamics": "🌡️ **Molecular dynamics** — time evolution, NVE / NVT / NPT ensembles.",
                "Virtual Tensile Test": "🔧 **Virtual tensile test** — uniaxial strain ramp, stress-strain response & mechanical strength.",
                "PET-MAD-DOS": "📊 **PET-MAD-DOS** — electronic density of states from the PET-MAD universal model.",
                "Selected postprocessing scripts": "🛠️ **Postprocessing scripts** — generate standalone scripts to analyse existing results.",
                "NEB Calculation": "🧗 **NEB** — minimum energy path & migration barrier between two endpoints.",
                MDP_CALC_TYPE: "**Dipole & polarizability** — dipole moment & polarizability tensor from MACE-MDP.",
            }
            if calc_type in _calc_type_captions:
                st.caption(_calc_type_captions[calc_type])
        if calc_type == "Molecular Dynamics":
            #st.warning("**!!! UNDER CONSTRUCTION !!! NOT EVERTHING WORKING YET PROPERLY FOR THIS OPTION**")
            _md_is_nep = is_nep_model(selected_model, model_size)
            md_params = setup_md_parameters_ui(
                default_settings=st.session_state.default_settings,
                save_settings_function=save_default_settings,
                gpumd=_md_is_nep,
            )
            if _md_is_nep:
                st.info("⚡ **NEP:** the MD runs natively in **GPUMD** — in the app and in the "
                        "generated script (one `run.in` per structure; files are kept in "
                        "`md_results/gpumd_<name>/`). Only GPUMD's own ensembles are offered "
                        "above; coupling times are converted to time steps.")
            st.divider()
            st.subheader("Generate Standalone MD Script")

            if 'generated_md_script' not in st.session_state:
                st.session_state.generated_md_script = None
            if 'generated_sweep_bash' not in st.session_state:
                st.session_state.generated_sweep_bash = None

            md_tab_script, md_tab_sweep = st.tabs(
                ["📝 Standalone MD Script", "🔁 Temperature / Pressure Sweep"]
            )

            with md_tab_script:
                if st.button("📝 Generate MD Python Script (using current settings)", key="generate_md_script_button",
                             type="secondary"):
                    try:
                        current_selected_model = selected_model
                        current_model_size = model_size
                        current_device = device
                        current_dtype = dtype
                        current_thread_count = st.session_state.thread_count
                        mace_config = st.session_state.get('mace_config', {})
                        mace_head_for_script = mace_config.get('head')
                        mace_dispersion_for_script = mace_config.get('dispersion', False)
                        mace_dispersion_xc_for_script = mace_config.get('dispersion_xc', 'pbe')
                        generated_script = generate_md_python_script(
                            md_params,
                            current_selected_model,
                            current_model_size,
                            current_device,
                            current_dtype,
                            current_thread_count,
                            mace_head=mace_head_for_script,
                            mace_dispersion=mace_dispersion_for_script,
                            mace_dispersion_xc=mace_dispersion_xc_for_script,
                            mace_enable_cueq=st.session_state.get('mace_config', {}).get('enable_cueq', False),
                            sevennet_enable_cueq=st.session_state.get('sevennet_config', {}).get('enable_cueq', False),
                            nequip_accel=st.session_state.get('nequip_config', {}).get('accel'),
                            custom_mace_path=custom_mace_path,
                            custom_upet_path=custom_upet_path if is_custom_upet else None,
                            polar_settings=st.session_state.get('polar_settings', {}),
                            custom_sevennet_path=custom_sevennet_path if is_custom_sevennet else None,
                            custom_grace_path=custom_grace_path if is_custom_grace else None,
                        )
                        st.session_state.generated_md_script = generated_script
                        st.success("✅ MD script generated successfully!")
                    except Exception as e:
                        st.error(f"❌ Failed to generate script: {str(e)}")
                        st.session_state.generated_md_script = None

                if st.session_state.generated_md_script:
                    with st.expander("🐍 View Generated MD Script", expanded=True):
                        st.code(st.session_state.generated_md_script, language='python')

                        st.download_button(
                            label="💾 Download MD Script (.py)",
                            data=st.session_state.generated_md_script,
                            file_name="run_md_simulation.py",
                            mime="text/x-python",
                            key="download_generated_md_script",
                            type='primary'
                        )
                    st.info("""
                            **Instructions:**
                            1. Save the script (e.g., `run_md_simulation.py`).
                            2. Place your structure files (`.cif`, `.vasp`, `POSCAR`) in the same directory.
                            3. Create a subdirectory named `md_results`.
                            4. Ensure necessary libraries are installed (`pip install ase mace-torch ...`).
                            5. Run the script from your terminal: `python run_md_simulation.py`
                            """)

            with md_tab_sweep:
                st.caption(
                    "Generate a bash script that re-uses the standalone MD script and runs it "
                    "once per value over a temperature or pressure range. Each value gets its "
                    "own folder; after a folder finishes, its averaged structure and aggregate "
                    "plots (volume, lattice, energy vs. the swept variable) are updated. "
                    "The run is resumable — finished folders are skipped automatically. "
                    "You can generate this driver independently — you just need to also download "
                    "the **Standalone MD Script** (first tab) and place it next to it before running."
                )

                sweep_c1, sweep_c2, sweep_c3, sweep_c4 = st.columns(4)
                with sweep_c1:
                    sweep_var_label = st.selectbox(
                        "Sweep variable",
                        ["Temperature (K)", "Pressure (GPa)"],
                        key="md_sweep_var",
                    )
                sweep_var = "temperature" if sweep_var_label.startswith("Temperature") else "pressure"
                with sweep_c2:
                    sweep_start = st.number_input(
                        "Start", value=300.0 if sweep_var == "temperature" else 0.0,
                        step=10.0, key="md_sweep_start",
                    )
                with sweep_c3:
                    sweep_end = st.number_input(
                        "End", value=1000.0 if sweep_var == "temperature" else 10.0,
                        step=10.0, key="md_sweep_end",
                    )
                with sweep_c4:
                    sweep_step = st.number_input(
                        "Step", value=100.0 if sweep_var == "temperature" else 1.0,
                        min_value=0.0001, step=1.0, key="md_sweep_step",
                    )

                sweep_o1, sweep_o2 = st.columns(2)
                with sweep_o1:
                    sweep_use_last = st.checkbox(
                        "Chain runs: use the last MD-step structure as the next initial",
                        value=True, key="md_sweep_use_last",
                        help="If unchecked, every value starts from the original input structure(s).",
                    )
                with sweep_o2:
                    sweep_avg_pct = st.slider(
                        "Use last % of MD steps for averaging", min_value=5, max_value=100,
                        value=50, step=5, key="md_sweep_avg_pct",
                        help="The average structure and statistics are computed only from the final "
                             "part of each trajectory (the equilibrated part). For example, 50 % means "
                             "the last half of the saved MD frames are averaged and the earlier frames "
                             "are ignored; 100 % averages the whole trajectory.",
                    )
                sweep_avg_frac = sweep_avg_pct / 100.0
                st.caption(
                    f"➡️ Averaging will use the **last {sweep_avg_pct}%** of the saved trajectory "
                    f"frames of each run (the earlier {100 - sweep_avg_pct}% is discarded as equilibration)."
                )

                _errbar_options = {
                    "Standard deviation (±1σ)": "std",
                    "Standard error of the mean (±SEM)": "sem",
                    "None (no error bars)": "none",
                }
                sweep_errbar_label = st.selectbox(
                    "Error bars on plots",
                    list(_errbar_options.keys()),
                    index=0, key="md_sweep_errbar",
                    help="Standard deviation shows the spread of the quantity over the averaged "
                         "MD frames. SEM = std / √N (smaller; reflects uncertainty of the mean). "
                         "Choose None to plot just the mean curve with no error bars.",
                )
                sweep_errbar_mode = _errbar_options[sweep_errbar_label]

                if st.button("📝 Generate Sweep Driver (run_sweep.sh)", key="generate_sweep_button",
                             type="secondary"):
                    try:
                        st.session_state.generated_sweep_bash = generate_md_sweep_bash_script(
                            sweep_var=sweep_var,
                            start=sweep_start,
                            end=sweep_end,
                            step=sweep_step,
                            use_last_structure=sweep_use_last,
                            avg_fraction=sweep_avg_frac,
                            errorbar_mode=sweep_errbar_mode,
                            main_script_name="run_md_simulation.py",
                        )
                        st.success("✅ Self-contained sweep driver generated!")
                        if st.session_state.get('generated_md_script') is None:
                            st.warning(
                                "Don't forget to also generate and download the **Standalone MD Script** "
                                "(first tab) — the sweep driver runs it for each value."
                            )
                    except Exception as e:
                        st.error(f"❌ Failed to generate sweep script: {str(e)}")
                        st.session_state.generated_sweep_bash = None

                if st.session_state.generated_sweep_bash:
                    st.caption(
                        "ℹ️ The averaging + plotting step is embedded directly inside "
                        "`run_sweep.sh` (as a Python heredoc), so this single file is all you need "
                        "besides the MD script and your structures."
                    )
                    with st.expander("📜 View Sweep Driver (run_sweep.sh)", expanded=True):
                        st.code(st.session_state.generated_sweep_bash, language='bash')

                    st.download_button(
                        label="💾 Download run_sweep.sh",
                        data=st.session_state.generated_sweep_bash,
                        file_name="run_sweep.sh",
                        mime="text/x-shellscript",
                        key="download_sweep_bash",
                        type='primary',
                    )

                    st.info("""
                            **How to run the sweep:**
                            1. Put `run_md_simulation.py`, `run_sweep.sh`
                               and your structure files (`.cif` / `.vasp` / `POSCAR*`) in the **same** folder.
                            2. (Optional) Open `run_sweep.sh` and adjust the *USER SETTINGS* block
                               (range, `PYTHON_BIN`, chaining, averaging fraction).
                            3. Run it: `bash run_sweep.sh`
                            4. Each value runs in its own `temperature_<val>` / `pressure_<val>` folder.
                               Aggregated averages, the averaged-structure trajectory, `sweep_summary.csv`
                               and plots appear under `sweep_averages/`.
                            5. To resume after an interruption, just run `bash run_sweep.sh` again —
                               finished folders (those with a `.sweep_done` marker) are skipped.
                            """)
        if calc_type == "PET-MAD-DOS":
            render_petmad_dos_panel(st.session_state.structures)
        if calc_type in ("Virtual Tensile Test", "Finite-T Elastic Properties") \
                and is_nep_model(selected_model, model_size):
            st.info("⚡ **NEP:** in the generated script every MD stage (equilibration, each "
                    "strain increment / strain state) runs as one GPUMD run, and the 0 K "
                    "relaxation uses GPUMD's FIRE minimizer. Thermostats map to GPUMD's "
                    "(Langevin → `nvt_lan`, Berendsen → `nvt_ber`, Nose-Hoover → `nvt_nhc`), "
                    "barostats to `npt_ber` / `npt_mttk`.")
        if calc_type == "Virtual Tensile Test":
            tensile_params = setup_tensile_test_ui(
                default_settings=st.session_state.default_settings,
                save_settings_function=save_default_settings
            )

            st.markdown("---")
            st.subheader("Generate Standalone Tensile Test Script")

            if 'generated_tensile_script' not in st.session_state:
                st.session_state.generated_tensile_script = None


            from helpers.generate_tensile_test_python_script import generate_tensile_test_python_script
            if st.button("📝 Generate Tensile Test Python Script (using current settings)",
                         key="generate_tensile_script_button",
                         type="secondary"):
                try:
                    current_selected_model = selected_model
                    current_model_size = model_size
                    current_device = device
                    current_dtype = dtype
                    current_thread_count = st.session_state.thread_count

                    # Call the tensile script generation function, passing tensile_params
                    generated_script = generate_tensile_test_python_script(
                        tensile_params,
                        current_selected_model,
                        current_model_size,
                        current_device,
                        current_dtype,
                        current_thread_count,
                        custom_sevennet_path=custom_sevennet_path if is_custom_sevennet else None,
                        custom_grace_path=custom_grace_path if is_custom_grace else None,
                        mace_enable_cueq=st.session_state.get('mace_config', {}).get('enable_cueq', False),
                        sevennet_enable_cueq=st.session_state.get('sevennet_config', {}).get('enable_cueq', False),
                        nequip_accel=st.session_state.get('nequip_config', {}).get('accel'),
                        custom_mace_path=custom_mace_path if is_custom_mace else None,
                        mace_head=st.session_state.get('mace_config', {}).get('head'),
                        mace_dispersion=st.session_state.get('mace_config', {}).get('dispersion', False),
                        mace_dispersion_xc=st.session_state.get('mace_config', {}).get('dispersion_xc', 'pbe'),
                    )
                    st.session_state.generated_tensile_script = generated_script
                    st.success("✅ Tensile test script generated successfully!")
                except Exception as e:
                    st.error(f"❌ Failed to generate tensile script: {str(e)}")
                    st.session_state.generated_tensile_script = None

            if st.session_state.generated_tensile_script:
                with st.expander("🐍 View Generated Tensile Test Script", expanded=True):
                    st.code(st.session_state.generated_tensile_script, language='python')


                    st.download_button(
                        label="💾 Download Tensile Script (.py)",
                        data=st.session_state.generated_tensile_script,
                        file_name="run_tensile_test.py",
                        mime="text/x-python",
                        key="download_generated_tensile_script",
                        type='primary'
                    )
                st.info("""
                        **Instructions (Tensile Test):**
                        1. Save the script (e.g., `run_tensile_test.py`).
                        2. Place your structure file (`.cif`, `.vasp`, `POSCAR`) in the same directory. **(Usually only one structure per test)**.
                        3. Ensure necessary libraries are installed (`pip install ase pandas matplotlib ...`).
                        4. Run the script from your terminal: `python run_tensile_test.py`
                        5. Results (`_tensile_data.csv`, plots `.png`) will be saved in the `md_results` subdirectory.
                        """)
        if calc_type == "Finite-T Elastic Properties":
            from helpers.finite_temperature_elastic import setup_finite_t_elastic_ui
            from helpers.generate_finite_t_elastic_script import (
                generate_finite_t_elastic_python_script,
            )

            finite_t_elastic_params = setup_finite_t_elastic_ui(
                default_settings=st.session_state.default_settings,
                save_settings_function=save_default_settings,
            )

            st.markdown("---")
            st.subheader("Generate Standalone Finite-T Elastic Script")

            if 'generated_finite_t_elastic_script' not in st.session_state:
                st.session_state.generated_finite_t_elastic_script = None

            if st.button("📝 Generate Finite-T Elastic Python Script (using current settings)",
                         key="generate_finite_t_elastic_script_button",
                         type="secondary"):
                try:
                    st.session_state.generated_finite_t_elastic_script = (
                        generate_finite_t_elastic_python_script(
                            finite_t_elastic_params,
                            selected_model,
                            model_size,
                            device,
                            dtype,
                            st.session_state.thread_count,
                            custom_sevennet_path=custom_sevennet_path if is_custom_sevennet else None,
                            custom_grace_path=custom_grace_path if is_custom_grace else None,
                            custom_mace_path=custom_mace_path if is_custom_mace else None,
                            mace_enable_cueq=st.session_state.get('mace_config', {}).get('enable_cueq', False),
                            sevennet_enable_cueq=st.session_state.get('sevennet_config', {}).get('enable_cueq', False),
                            nequip_accel=st.session_state.get('nequip_config', {}).get('accel'),
                            mace_head=st.session_state.get('mace_config', {}).get('head'),
                            mace_dispersion=st.session_state.get('mace_config', {}).get('dispersion', False),
                            mace_dispersion_xc=st.session_state.get('mace_config', {}).get('dispersion_xc', 'pbe'),
                        )
                    )
                    st.success("✅ Finite-T elastic script generated successfully!")
                except Exception as e:
                    st.error(f"❌ Failed to generate finite-T elastic script: {str(e)}")
                    st.session_state.generated_finite_t_elastic_script = None

            if st.session_state.generated_finite_t_elastic_script:
                with st.expander("🐍 View Generated Finite-T Elastic Script", expanded=True):
                    st.code(st.session_state.generated_finite_t_elastic_script, language='python')

                    st.download_button(
                        label="💾 Download Finite-T Elastic Script (.py)",
                        data=st.session_state.generated_finite_t_elastic_script,
                        file_name="run_finite_t_elastic.py",
                        mime="text/x-python",
                        key="download_generated_finite_t_elastic_script",
                        type='primary'
                    )
                st.info("""
                        **Instructions (Finite-T Elastic Properties):**
                        1. Save the script (e.g., `run_finite_t_elastic.py`).
                        2. Place **one** structure file (`.cif`, `.vasp`, `POSCAR`) next to it.
                        3. Install the dependencies (`pip install ase pandas matplotlib ...`) plus your MLIP.
                        4. Run it: `python run_finite_t_elastic.py`
                        5. Results land in `elastic_md_results/`:

                        ```
                        elastic_md_results/
                          <name>_elastic_vs_temperature.csv         across all temperatures
                          <name>_finite_T_elastic.json              every number, machine readable
                          <name>_relaxed_0K.xyz                     relaxed input structure
                          <name>_checkpoint.json + checkpoint/      resume data
                          summary_plots/                            publication-ready, PNG + PDF
                            <name>_elastic_constants_vs_T           C_ij(T), 0 K anchor at T=0
                            <name>_bulk_modulus_vs_T                one figure per quantity
                            <name>_shear_modulus_vs_T
                            <name>_youngs_modulus_vs_T
                            <name>_poisson_ratio_vs_T
                            <name>_debye_temperature_vs_T
                            <name>_thermal_expansion_vs_T
                            <name>_thermal_softening_vs_T
                          T_300K/                                   one folder per temperature
                            <name>_T300K_strain_states.csv          averaged stress per strain
                            <name>_T300K_stress_samples.csv         every stress sample
                            <name>_T300K_elastic_summary.txt        C_ij, moduli, stability
                            <name>_T300K_stress_strain.png          fits
                            <name>_T300K_stress_convergence.png     running averages
                            <name>_T300K_npt_reference.xyz          equilibrated cell
                            convergence/                            only with the convergence check
                              <name>_T300K_convergence.csv            C_ij after every check
                              <name>_T300K_convergence_constants.png  all C_ij vs production time
                              <name>_T300K_convergence_C11.png        one figure per constant
                              <name>_T300K_convergence_bulk_modulus.png    K vs production time
                              <name>_T300K_convergence_shear_modulus.png   G vs production time
                              <name>_T300K_convergence_youngs_modulus.png  E vs production time
                              <name>_T300K_convergence_moduli.png     K, G, E together
                              <name>_T300K_convergence_drift.png      change vs the tolerance
                            trajectories/                           one .xyz per strain state
                          T_600K/  ...
                        ```

                        **Reading the output:** check `*_stress_convergence.png` first — if the
                        running stress averages have not flattened, extend the NVT production
                        steps (or enlarge the supercell) before trusting C_ij.

                        **Adaptive production length:** with the convergence check switched on,
                        all strain states of one temperature advance together and C_ij is
                        re-fitted after every check interval; the runs stop once the change
                        stays below the tolerance, and the NVT production steps only act as an
                        upper limit. The `convergence/` folder shows how the constants settled —
                        if the drift figure never drops below the dashed tolerance line, raise
                        the production cap. Those files (CSV and PNGs) are rewritten after every
                        check, so you can watch the constants settle while the run is still
                        going; the vector PDFs are added when the temperature finishes.

                        **Interrupted?** Just run the script again — it reloads every finished
                        strained run from the checkpoint and computes only what is missing.
                        """)

        if calc_type == "Ion Implantation":
            from helpers.ion_implantation import setup_ion_implantation_ui
            from helpers.generate_ion_implantation_script import generate_ion_implantation_script

            ion_params = setup_ion_implantation_ui(
                model_size, is_nep_model(selected_model, model_size),
                structures=st.session_state.get("structures"),
            )
            if ion_params is not None:
                st.markdown("---")
                if 'generated_ion_implantation_script' not in st.session_state:
                    st.session_state.generated_ion_implantation_script = None
                if st.button("📝 Generate Ion Implantation Python Script (using current settings)",
                             key="generate_ion_implantation_script_button", type="primary"):
                    try:
                        st.session_state.generated_ion_implantation_script = \
                            generate_ion_implantation_script(ion_params, model_size)
                        st.success("✅ Ion implantation script generated!")
                    except Exception as e:
                        st.error(f"❌ Failed to generate the ion implantation script: {e}")
                        st.session_state.generated_ion_implantation_script = None
                if st.session_state.generated_ion_implantation_script:
                    with st.expander("🐍 View Generated Ion Implantation Script", expanded=True):
                        st.code(st.session_state.generated_ion_implantation_script, language='python')
                    st.download_button(
                        label="💾 Download Ion Implantation Script (.py)",
                        data=st.session_state.generated_ion_implantation_script,
                        file_name="run_ion_implantation.py",
                        mime="text/x-python",
                        key="download_generated_ion_implantation_script",
                        type='primary',
                    )
                    st.info("""
                        **Instructions (Ion Implantation):**
                        1. Save the script (e.g. `run_ion_implantation.py`) and put **one** structure file next to it.
                        2. GPUMD must be available (`$GPUMD_COMMAND` or `gpumd` on PATH); the NEP model downloads on first use.
                        3. Run: `python run_ion_implantation.py`
                        4. Results in `implantation_results/`: `depth_distribution.png` (updated every 5 ions),
                           `ions.csv`, `depth_profile.csv`, `ion_tracks.csv`, `final_structure.xyz`.
                        """)

        if calc_type == "Energy Grid Scan":
            from helpers.energy_grid_scan import (
                setup_energy_grid_scan_ui,
                generate_energy_grid_scan_script,
                render_energy_grid_viewer,
            )

            tab_gen, tab_out = st.tabs(
                ["📝 Generate standalone script", "📊 Output analysis"]
            )

            with tab_gen:
                energy_grid_params = setup_energy_grid_scan_ui(
                    default_settings=st.session_state.get("default_settings"),
                    save_settings_function=save_default_settings,
                )

                st.markdown("---")
                st.subheader("Generate Standalone Energy Grid Scan Script")

                if "generated_energy_grid_script" not in st.session_state:
                    st.session_state.generated_energy_grid_script = None

                if st.button(
                    "📝 Generate Energy Grid Scan Script (using current settings)",
                    key="generate_energy_grid_script_button",
                    type="secondary",
                ):
                    try:
                        mace_config = st.session_state.get("mace_config", {})
                        generated_script = generate_energy_grid_scan_script(
                            energy_grid_params,
                            model_size=model_size,
                            device=device,
                            dtype=dtype,
                            thread_count=st.session_state.thread_count,
                            selected_model_key=selected_model,
                            mace_head=mace_config.get("head"),
                            mace_dispersion=mace_config.get("dispersion", False),
                            mace_dispersion_xc=mace_config.get("dispersion_xc", "pbe"),
                            mace_enable_cueq=st.session_state.get('mace_config', {}).get('enable_cueq', False),
                            sevennet_enable_cueq=st.session_state.get('sevennet_config', {}).get('enable_cueq', False),
                            nequip_accel=st.session_state.get('nequip_config', {}).get('accel'),
                            custom_mace_path=custom_mace_path if is_custom_mace else None,
                            custom_upet_path=custom_upet_path if is_custom_upet else None,
                            polar_settings=st.session_state.get("polar_settings", {}),
                            custom_sevennet_path=custom_sevennet_path if is_custom_sevennet else None,
                            custom_grace_path=custom_grace_path if is_custom_grace else None,
                        )
                        st.session_state.generated_energy_grid_script = generated_script
                        st.success("✅ Energy grid scan script generated successfully!")
                    except Exception as exc:
                        st.error(f"❌ Failed to generate script: {exc}")
                        st.session_state.generated_energy_grid_script = None

                if st.session_state.generated_energy_grid_script:
                    with st.expander("🐍 View Generated Energy Grid Scan Script", expanded=True):
                        st.code(
                            st.session_state.generated_energy_grid_script,
                            language="python",
                        )
                        st.download_button(
                            label="💾 Download Energy Grid Scan Script (.py)",
                            data=st.session_state.generated_energy_grid_script,
                            file_name="run_energy_grid_scan.py",
                            mime="text/x-python",
                            key="download_generated_energy_grid_script",
                            type="primary",
                        )
                    st.info(
                        "**Instructions (Energy Grid Scan):**\n"
                        "1. Save the script (e.g. `run_energy_grid_scan.py`).\n"
                        "2. Place one or more structure files (`.cif`, `.vasp`, `POSCAR*`) "
                        "in the same directory.\n"
                        "3. Install dependencies (`pip install ase pandas numpy torch …` "
                        "plus the MLIP package matching your model selection).\n"
                        "4. Run: `python run_energy_grid_scan.py`.\n"
                        "5. Per-structure results land in "
                        "`energy_grid_results/<basename>/` as `energy_grid.npz`, "
                        "`energy_grid.csv`, and (optionally) `energy_grid.xsf` for "
                        "VESTA / XCrysDen visualisation.\n"
                        "6. Switch to the **📊 Output analysis** tab and upload an "
                        "`energy_grid.npz` to render 3-D volume / 2-D slice views."
                    )

            with tab_out:
                render_energy_grid_viewer()
        if calc_type == "NEB Calculation":
            neb_params = setup_neb_parameters_ui()

            render_neb_script_button(
                neb_params=neb_params,
                selected_model=selected_model,
                model_size=model_size,
                device=device,
                dtype=dtype,
                thread_count=st.session_state.thread_count,
                mace_head=mace_head,
                mace_dispersion=mace_dispersion,
                mace_dispersion_xc=mace_dispersion_xc,
                mace_enable_cueq=st.session_state.get('mace_config', {}).get('enable_cueq', False),
                sevennet_enable_cueq=st.session_state.get('sevennet_config', {}).get('enable_cueq', False),
                nequip_accel=st.session_state.get('nequip_config', {}).get('accel'),
                custom_mace_path=custom_mace_path if is_custom_mace else None,
                custom_sevennet_path=custom_sevennet_path if is_custom_sevennet else None,
                custom_grace_path=custom_grace_path if is_custom_grace else None,
            )
        if calc_type == "Selected postprocessing scripts":
            render_postprocessing_panel()
        optimization_params = {
            'optimizer': "BFGS",
            'fmax': 0.05,
            'ediff': 1e-4,
            'max_steps': 200,

        }
        phonon_params = {
            'supercell_size': (2, 2, 2),
            'delta': 0.01,
            'auto_kpath': True,
            'npoints': 100,
            'dos_points': 1000,
            'dos_sigma': 1.0,
            'temperature': 300
        }
        elastic_params = {
            'strain_magnitude': 0.01,
            'density': None
        }
        eos_params = {
            'optimize_positions': False,
            'volume_range_pct': 10.0,
            'volume_step_pct': 2.0,
            'optimizer': "LBFGS",
            'fmax': 0.01,
            'max_steps': 300,
            'save_trajectory': True,
        }

        if calc_type == "Birch-Murnaghan EOS":
            eos_params = setup_eos_ui(
                default_settings=st.session_state.default_settings,
                save_settings_function=save_default_settings,
            )
            display_eos_info(eos_params)

            st.markdown("---")
            st.subheader("Generate Standalone Birch–Murnaghan EOS Script")

            if 'generated_eos_script' not in st.session_state:
                st.session_state.generated_eos_script = None

            if st.button("📝 Generate EOS Python Script (using current settings)",
                         key="generate_eos_script_button", type="secondary"):
                try:
                    mace_config = st.session_state.get('mace_config', {})
                    st.session_state.generated_eos_script = generate_eos_script(
                        eos_params,
                        model_size=model_size,
                        device=device,
                        dtype=dtype,
                        thread_count=st.session_state.thread_count,
                        selected_model_key=selected_model,
                        mace_head=mace_config.get('head'),
                        mace_dispersion=mace_config.get('dispersion', False),
                        mace_dispersion_xc=mace_config.get('dispersion_xc', 'pbe'),
                        mace_enable_cueq=st.session_state.get('mace_config', {}).get('enable_cueq', False),
                        sevennet_enable_cueq=st.session_state.get('sevennet_config', {}).get('enable_cueq', False),
                        nequip_accel=st.session_state.get('nequip_config', {}).get('accel'),
                        custom_mace_path=custom_mace_path if is_custom_mace else None,
                        custom_upet_path=custom_upet_path if is_custom_upet else None,
                        polar_settings=st.session_state.get('polar_settings', {}),
                        custom_sevennet_path=custom_sevennet_path if is_custom_sevennet else None,
                        custom_grace_path=custom_grace_path if is_custom_grace else None,
                    )
                    st.success("✅ EOS script generated successfully!")
                except Exception as exc:
                    st.error(f"❌ Failed to generate EOS script: {exc}")
                    st.session_state.generated_eos_script = None

            if st.session_state.generated_eos_script:
                with st.expander("🐍 View Generated EOS Script", expanded=True):
                    st.code(st.session_state.generated_eos_script, language='python')
                    st.download_button(
                        label="💾 Download EOS Script (.py)",
                        data=st.session_state.generated_eos_script,
                        file_name="run_birch_murnaghan_eos.py",
                        mime="text/x-python",
                        key="download_generated_eos_script",
                        type='primary',
                    )
                st.info(
                    "**Instructions (Birch–Murnaghan EOS):**\n"
                    "1. Save the script (e.g. `run_birch_murnaghan_eos.py`).\n"
                    "2. Place one or more structure files (`.cif`, `.vasp`, `POSCAR*`) "
                    "in the same directory.\n"
                    "3. Install dependencies (`pip install ase numpy scipy matplotlib` "
                    "plus the MLIP package matching your model selection).\n"
                    "4. Run: `python run_birch_murnaghan_eos.py`.\n"
                    "5. Per-structure results land in `eos_results/<basename>/` as "
                    "`eos_data.csv`, `eos_fit.png` and `eos_summary.txt`.\n"
                    "6. With **more than one structure**, aggregate files are also "
                    "written directly under `eos_results/`: `eos_summary_all.csv` "
                    "(one row per structure), `eos_statistics.txt` (average / std / "
                    "min / max bulk modulus) and `bulk_modulus_by_structure.png` "
                    "(bulk modulus vs. structure index).\n\n"
                    "💡 You can also run this calculation directly in the interface "
                    "with the **▶️ Start Batch Calculation** button below."
                )

        if calc_type == "GA Structure Optimization":
            st.divider()
            st.markdown("<br><br>", unsafe_allow_html=True)
            st.subheader("🔢 Supercell Generation")
            if not st.session_state.structures:
                st.warning("⚠️ Please upload at least one structure first")
            else:
                first_structure_name = list(st.session_state.structures.keys())[0]
                first_structure = st.session_state.structures[first_structure_name]

                st.info(f"🧬 **GA Optimization will use base structure:** {first_structure_name}")
                st.info(
                    f"📊 **Base composition:** {first_structure.composition.reduced_formula} ({len(first_structure)} atoms)")

                if 'supercell_confirmed' not in st.session_state:
                    st.session_state.supercell_confirmed = False
                if 'confirmed_supercell_structure' not in st.session_state:
                    st.session_state.confirmed_supercell_structure = None

                if not st.session_state.supercell_confirmed:

                    col_super1, col_super2, col_super3, col_super4 = st.columns(4)

                    with col_super1:
                        enable_supercell = st.checkbox("Generate Supercell", value=False,
                                                       help="Create a larger supercell before applying substitutions")

                    supercell_structure = first_structure

                    if enable_supercell:
                        with col_super2:
                            supercell_a = st.number_input("a-direction", min_value=1, max_value=10, value=2, step=1)
                        with col_super3:
                            supercell_b = st.number_input("b-direction", min_value=1, max_value=10, value=2, step=1)
                        with col_super4:
                            supercell_c = st.number_input("c-direction", min_value=1, max_value=10, value=2, step=1)

                        st.session_state.supercell_multipliers = [supercell_a, supercell_b, supercell_c]

                        supercell_structure = first_structure.copy()
                        supercell_structure.make_supercell([supercell_a, supercell_b, supercell_c])

                        st.success(
                            f"✅ Supercell preview: {supercell_structure.composition.reduced_formula} ({len(supercell_structure)} atoms)")

                        col_info1, col_info2 = st.columns(2)
                        with col_info1:
                            st.write("**Original Structure:**")
                            st.write(f"• Atoms: {len(first_structure)}")
                            st.write(f"• Formula: {first_structure.composition.reduced_formula}")
                            st.write(
                                f"• Lattice: {first_structure.lattice.a:.3f} × {first_structure.lattice.b:.3f} × {first_structure.lattice.c:.3f} Å")

                        with col_info2:
                            st.write("**Supercell Preview:**")
                            st.write(f"• Atoms: {len(supercell_structure)}")
                            st.write(f"• Formula: {supercell_structure.composition.reduced_formula}")
                            st.write(
                                f"• Lattice: {supercell_structure.lattice.a:.3f} × {supercell_structure.lattice.b:.3f} × {supercell_structure.lattice.c:.3f} Å")
                            st.write(f"• Multiplier: {supercell_a}×{supercell_b}×{supercell_c}")

                        st.subheader("📊 Concentration Resolution Analysis")

                        unique_elements = list(set([site.specie.symbol for site in supercell_structure]))

                        for element in unique_elements:
                            original_count = sum(1 for site in first_structure if site.specie.symbol == element)
                            supercell_count = sum(1 for site in supercell_structure if site.specie.symbol == element)

                            col_elem1, col_elem2 = st.columns(2)

                            with col_elem1:
                                st.write(f"**{element} atoms:**")
                                st.write(f"• Original: {original_count} atoms")
                                st.write(f"• Supercell: {supercell_count} atoms")

                            with col_elem2:
                                st.write(f"**Concentration steps:**")
                                if original_count == 1:
                                    st.write("• Original: 0%, 100% (2 options)")
                                else:
                                    original_step = 100 / original_count
                                    st.write(f"• Original: {original_step:.1f}% steps ({original_count + 1} options)")

                                supercell_step = 100 / supercell_count
                                st.write(f"• Supercell: {supercell_step:.1f}% steps ({supercell_count + 1} options)")

                    col_confirm1, col_confirm2 = st.columns([1, 3])

                    with col_confirm1:
                        if st.button("✅ Confirm Structure", type="primary", ):
                            st.session_state.supercell_confirmed = True
                            st.session_state.confirmed_supercell_structure = supercell_structure
                            st.success("✅ Structure confirmed!")
                            st.rerun()

                    with col_confirm2:
                        if enable_supercell:
                            st.info("⚠️ Confirm the supercell configuration before proceeding to substitution setup")

                else:
                    confirmed_structure = st.session_state.confirmed_supercell_structure
                    is_supercell = len(confirmed_structure) > len(first_structure)

                    if is_supercell:
                        st.success(
                            f"✅ **Confirmed Supercell:** {confirmed_structure.composition.reduced_formula} ({len(confirmed_structure)} atoms)")
                    else:
                        st.success(
                            f"✅ **Confirmed Original Structure:** {confirmed_structure.composition.reduced_formula} ({len(confirmed_structure)} atoms)")

                    col_confirmed1, col_confirmed2, col_confirmed3 = st.columns(3)

                    with col_confirmed1:
                        st.write("**Structure Details:**")
                        st.write(f"• Atoms: {len(confirmed_structure)}")
                        st.write(f"• Formula: {confirmed_structure.composition.reduced_formula}")
                        st.write(
                            f"• Lattice: {confirmed_structure.lattice.a:.3f} × {confirmed_structure.lattice.b:.3f} × {confirmed_structure.lattice.c:.3f} Å")

                    with col_confirmed2:
                        if is_supercell:
                            volume_ratio = confirmed_structure.lattice.volume / first_structure.lattice.volume
                            multiplier = round(volume_ratio ** (1 / 3))
                            st.write("**Supercell Info:**")
                            st.write(f"• Multiplier: ~{multiplier}×{multiplier}×{multiplier}")
                            st.write(f"• Volume ratio: {volume_ratio:.1f}×")
                            st.write(f"• Atom ratio: {len(confirmed_structure) / len(first_structure):.0f}×")
                        if st.button("🔄 Reset Structure", type="secondary",
                                     ):
                            st.session_state.supercell_confirmed = False
                            st.session_state.confirmed_supercell_structure = None
                            st.session_state.substitutions = {}
                            st.session_state.ga_base_structure = None
                            st.info("🔄 Structure reset. You can now reconfigure the supercell.")
                            st.rerun()

                if st.session_state.supercell_confirmed and st.session_state.confirmed_supercell_structure:
                    working_structure = st.session_state.confirmed_supercell_structure

                    substitutions = setup_substitution_ui(working_structure)
                    st.session_state.substitutions = substitutions
                    st.session_state.ga_base_structure = working_structure

                    ga_params = setup_ga_parameters_ui(
                        working_structure=working_structure,
                        substitutions=substitutions,
                        load_structure_func=load_structure
                    )
                    st.session_state.ga_params = ga_params

                    if not substitutions:
                        st.warning("⚠️ Please configure at least one element substitution to enable GA optimization")
                    else:
                        st.subheader("✅ GA Configuration Summary")

                        total_atoms = len(working_structure)
                        total_substitutions = 0
                        total_vacancies = 0

                        for element, sub_info in substitutions.items():
                            if 'concentration_list' in sub_info:
                                concentration = sub_info['concentration_list'][0]
                                element_count = sub_info['element_count']
                                n_substitute = int(element_count * concentration)

                                if sub_info['new_element'] == 'VACANCY':
                                    total_vacancies += n_substitute
                                else:
                                    total_substitutions += n_substitute
                            else:
                                if 'n_substitute' in sub_info:
                                    if sub_info['new_element'] == 'VACANCY':
                                        total_vacancies += sub_info['n_substitute']
                                    else:
                                        total_substitutions += sub_info['n_substitute']

                        col_val1, col_val2, col_val3, col_val4 = st.columns(4)

                        with col_val1:
                            st.metric("Total Atoms", total_atoms)
                        with col_val2:
                            st.metric("Substitutions", total_substitutions)
                        with col_val3:
                            st.metric("Substitution %", f"{(total_substitutions / total_atoms) * 100:.1f}%")
                        with col_val4:
                            st.metric("GA Runs", ga_params.get('num_runs', 1))
                    st.subheader(
                        "✅ Start the GA run by changing the Tab to 'Start Calculations' at the top of the site.")
                else:
                    st.info("👆 Please confirm your structure configuration above before setting up substitutions")
            display_ga_overview()
        if calc_type == "Geometry Optimization":
            optimization_params = setup_geometry_optimization_ui(
                default_settings=st.session_state.default_settings,
                cell_opt_available=CELL_OPT_AVAILABLE,
                save_settings_function=save_default_settings
            )
            display_optimization_info(optimization_params)
            if is_nep_model(selected_model, model_size):
                _native, _why = nep_native_relax_supported(optimization_params)
                if _native:
                    st.info("⚡ **NEP:** the generated script relaxes natively in GPUMD "
                            "(`minimize fire`, zero pressure). A run inside the app uses ASE's "
                            "optimizer with GPUMD forces (one GPUMD call per step).")
                else:
                    st.info(f"⚡ **NEP:** GPUMD's own minimizer cannot do {_why}, so the "
                            "relaxation uses ASE's optimizer with GPUMD forces (one GPUMD call "
                            "per step). For the fast native relaxation pick *Atoms only*, or "
                            "*Both atoms and cell* with *Full cell* or *hydrostatic strain* at 0 GPa.")

        elif calc_type == "Phonon Calculation":
            st.subheader("Phonon Calculation Parameters")

            try:
                from phonon_calculator import suggest_supercell_for_structure

                _suggest_available = True
            except ImportError:
                _suggest_available = False

            phonon_params: dict = {}

            _phonon_defaults = st.session_state.default_settings.get('phonon_calculation', {})

            def _pg(key, fallback):
                """Saved phonon default for ``key`` or ``fallback`` (type-matched)."""
                val = _phonon_defaults.get(key, fallback)
                if isinstance(fallback, bool):
                    return bool(val)
                if isinstance(fallback, int) and not isinstance(fallback, bool):
                    try:
                        return int(val)
                    except (TypeError, ValueError):
                        return fallback
                if isinstance(fallback, float):
                    try:
                        return float(val)
                    except (TypeError, ValueError):
                        return fallback
                return val

            st.write("### 🔲 Supercell")

            auto_supercell = st.checkbox(
                "Automatic supercell size estimation", value=_pg('auto_supercell', True),
                help="Automatically estimate the supercell so each dimension is at least "
                     "'target length' Å long.")
            phonon_params["auto_supercell"] = auto_supercell

            if auto_supercell:
                col_a1, col_a2, col_a3 = st.columns(3)
                with col_a1:
                    target_length = st.number_input(
                        "Target supercell length (Å)",
                        min_value=8.0, max_value=150.0, value=_pg('target_supercell_length', 15.0), step=1.0,
                        help="Minimum supercell length per Cartesian direction")
                with col_a2:
                    max_multiplier = st.number_input(
                        "Max multiplier per axis",
                        min_value=1, max_value=50, value=4, step=1,
                        help="Cap on any single supercell expansion factor")
                with col_a3:
                    max_atoms = st.number_input(
                        "Max supercell atoms",
                        min_value=50, max_value=200_000, value=800, step=50,
                        help="Hard cap on total atoms in the supercell")

                phonon_params.update({
                    "target_supercell_length": target_length,
                    "max_supercell_multiplier": int(max_multiplier),
                    "max_supercell_atoms": int(max_atoms),
                })
                st.info(f"Supercell will be sized automatically to achieve ≥ {target_length:.0f} Å per dimension.")

            else:
                st.write("**Manual supercell specification**")

                _default_sc = (2, 2, 2)
                if _suggest_available:
                    _atoms_for_suggest = st.session_state.get("atoms") or st.session_state.get("selected_atoms")
                    if _atoms_for_suggest is not None:
                        try:
                            _default_sc = suggest_supercell_for_structure(_atoms_for_suggest)
                        except Exception:
                            pass

                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    supercell_x = st.number_input("Supercell Na", min_value=1, value=int(_default_sc[0]), step=1)
                with col_m2:
                    supercell_y = st.number_input("Supercell Nb", min_value=1, value=int(_default_sc[1]), step=1)
                with col_m3:
                    supercell_z = st.number_input("Supercell Nc", min_value=1, value=int(_default_sc[2]), step=1)

                phonon_params["supercell_size"] = (int(supercell_x), int(supercell_y), int(supercell_z))

            if use_qe:
                st.write("### ♻️ Resume interrupted runs")
                phonon_params["resume_from_cache"] = st.checkbox(
                    "Cache the forces of every displaced supercell",
                    value=_pg('resume_from_cache', True),
                    help="Each displaced supercell is stored in its own folder under "
                         "<QE working directory>/phonon_cache/, together with its "
                         "espresso.pwi/espresso.pwo. If the run is interrupted, "
                         "starting it again with the same settings skips every "
                         "displacement that already finished and continues with the "
                         "rest. Changing the cutoffs, k-points, pseudopotentials, "
                         "supercell, displacement distance or pre-relax settings "
                         "starts a fresh cache, so stale forces are never reused.")
                if phonon_params["resume_from_cache"]:
                    _qe_work_dir = os.path.abspath(os.path.expanduser(
                        qe.get_active_qe_settings().get('work_dir') or 'qe_calc'))
                    st.caption(f"Cache location: `{os.path.join(_qe_work_dir, 'phonon_cache')}`")

            st.write("### ⚡ Displacement & Thermodynamics")
            col_d1, col_d2 = st.columns(2)
            with col_d1:
                phonon_params["displacement_distance"] = st.number_input(
                    "Displacement distance (Å)",
                    min_value=0.001, max_value=0.1, value=_pg('displacement_distance', 0.01), step=0.001, format="%.3f",
                    help="Finite-displacement amplitude for force constant evaluation")
            with col_d2:
                phonon_params["temperature"] = st.number_input(
                    "Temperature for thermodynamics (K)",
                    min_value=0, max_value=5000, value=_pg('temperature', 300), step=10,
                    help="Single temperature at which F, S, Cv snapshot is reported")

            st.write("### 📏 Frequency units for saved plots")
            _PLOT_UNIT_OPTIONS = {
                "meV (millielectronvolt)": "meV",
                "THz (terahertz)":         "THz",
                "cm⁻¹ (wavenumber)":       "cm-1",
            }
            _unit_labels = list(_PLOT_UNIT_OPTIONS.keys())
            _saved_unit = _phonon_defaults.get('plot_freq_unit', 'meV')
            _unit_idx = next((i for i, lbl in enumerate(_unit_labels)
                              if _PLOT_UNIT_OPTIONS[lbl] == _saved_unit), 0)
            _unit_label = st.selectbox(
                "Y-axis units in saved phonon_bands.png, phonon_dos.png and phonon_bands_dos.png",
                options=_unit_labels,
                index=_unit_idx,
                help="Applies to the band-structure and DOS images written "
                     "by the standalone Python script, including the combined "
                     "phonon_bands_dos.png/.pdf figure. The CSV outputs always include "
                     "THz, meV, and cm⁻¹ columns. "
                     "Conversions used: 1 THz = 4.13567 meV = 33.35641 cm⁻¹.",
            )
            phonon_params["plot_freq_unit"] = _PLOT_UNIT_OPTIONS[_unit_label]

            st.write("### 📐 k-point path for dispersion")

            auto_kpath = st.checkbox(
                "Use automatic high-symmetry k-path (recommended)", value=_pg('use_auto_kpath', True),
                help="Uses Pymatgen + SpacegroupAnalyzer to detect the correct "
                     "high-symmetry path for the crystal's Bravais lattice")
            phonon_params["use_auto_kpath"] = auto_kpath

            if auto_kpath:
                col_kp1, col_kp2 = st.columns(2)
                with col_kp1:
                    phonon_params["npoints_per_segment"] = st.number_input(
                        "k-points per segment", min_value=10, max_value=500,
                        value=_pg('npoints_per_segment', 101), step=10,
                        help="Sampling density along each high-symmetry segment")
                with col_kp2:
                    _CONVENTION_OPTIONS = {
                        "Setyawan-Curtarolo (2010)": "setyawan_curtarolo",
                        "SeeK-path / HPKOT (Hinuma 2017)": "hinuma",
                        "Latimer-Munro (2020)": "latimer_munro",
                    }
                    _CONVENTION_HELP = (
                        "**Setyawan-Curtarolo** — original widely-used convention; "
                        "default in most phonon codes.\n\n"
                        "**SeeK-path / HPKOT** — Hinuma et al. 2017; used by VESTA, "
                        "AiiDA, and many DFT tutorials. "
                        "For HCP this gives Γ→K→M instead of Γ→M→K.\n\n"
                        "**Latimer-Munro** — newer convention optimised for "
                        "minimal path length."
                    )
                    _conv_labels = list(_CONVENTION_OPTIONS.keys())
                    _saved_conv = _phonon_defaults.get('kpath_convention', 'setyawan_curtarolo')
                    _conv_idx = next((i for i, lbl in enumerate(_conv_labels)
                                      if _CONVENTION_OPTIONS[lbl] == _saved_conv), 0)
                    chosen_label = st.selectbox(
                        "k-path convention",
                        options=_conv_labels,
                        index=_conv_idx,
                        help=_CONVENTION_HELP,
                    )
                    phonon_params["kpath_convention"] = _CONVENTION_OPTIONS[chosen_label]
                phonon_params["manual_kpath"] = None
            else:
                st.info(
                    "1. Pick the **crystal system / Bravais lattice** — the "
                    "available high-symmetry labels and their fractional "
                    "coordinates follow the Setyawan-Curtarolo convention for "
                    "that lattice.\n"
                    "2. For each segment, pick a **From** and **To** point — "
                    "coordinates auto-fill. Adding a new segment auto-chains "
                    "from the previous segment's endpoint.\n"
                    "3. Coordinates can be edited manually, or pick **Custom…** "
                    "to enter a non-standard point.")

                phonon_params["npoints_per_segment"] = st.number_input(
                    "k-points per segment", min_value=10, max_value=500, value=101, step=10,
                    key="phonon_kpath_npoints")

                # ── Body-centred tetragonal cell parameters ────────────────
                # BCT high-symmetry coordinates are not constant: η (and ζ for
                # BCT2) depend on c/a of the CONVENTIONAL cell, so the two
                # BCT entries of the library below are rebuilt from these two
                # numbers on every render. Seed them from the first loaded
                # structure so the defaults are already correct.
                if ("phonon_kpath_bct_a" not in st.session_state
                        or "phonon_kpath_bct_c" not in st.session_state):
                    _seed_a, _seed_c = 4.0, 6.0
                    try:
                        _structs = st.session_state.get("structures", {})
                        if _structs:
                            _s0 = next(iter(_structs.values()))
                            if not hasattr(_s0, "lattice"):
                                from pymatgen.io.ase import AseAtomsAdaptor
                                _s0 = AseAtomsAdaptor().get_structure(_s0)
                            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
                            _lat = SpacegroupAnalyzer(
                                _s0).get_conventional_standard_structure().lattice
                            _seed_a, _seed_c = float(_lat.a), float(_lat.c)
                    except Exception:
                        pass
                    st.session_state.setdefault("phonon_kpath_bct_a", _seed_a)
                    st.session_state.setdefault("phonon_kpath_bct_c", _seed_c)

                _bct_a = float(st.session_state.get("phonon_kpath_bct_a", 4.0)) or 4.0
                _bct_c = float(st.session_state.get("phonon_kpath_bct_c", 6.0)) or 6.0
                _bct_eta1 = (1.0 + _bct_c ** 2 / _bct_a ** 2) / 4.0
                _bct_eta2 = (1.0 + _bct_a ** 2 / _bct_c ** 2) / 4.0
                _bct_zeta = _bct_a ** 2 / (2.0 * _bct_c ** 2)

                BCT1_SYSTEM = "Tetragonal I (BCT1, c < a)"
                BCT2_SYSTEM = "Tetragonal I (BCT2, c > a)"
                TRIGR_SYSTEM = "Trigonal R (R-3m #166 etc., hexagonal setting)"

                # ── Lattice-aware high-symmetry point library ──────────────
                # Coordinates follow the Setyawan-Curtarolo (2010) convention.
                # The same label means different points in different Bravais
                # lattices (e.g. tetragonal-P R = (0, 1/2, 1/2) vs. cubic-P
                # R = (1/2, 1/2, 1/2)), so the user picks the system first.
                KPATH_BRAVAIS_LIBRARY = {
                    "Cubic P (simple cubic)": {
                        "Γ": (0.0, 0.0, 0.0),
                        "X": (0.0, 0.5, 0.0),
                        "M": (0.5, 0.5, 0.0),
                        "R": (0.5, 0.5, 0.5),
                    },
                    "Cubic F (FCC)": {
                        "Γ": (0.0, 0.0, 0.0),
                        "X": (0.5, 0.0, 0.5),
                        "L": (0.5, 0.5, 0.5),
                        "W": (0.5, 0.25, 0.75),
                        "U": (0.625, 0.25, 0.625),
                        "K": (0.375, 0.375, 0.75),
                    },
                    "Cubic I (BCC)": {
                        "Γ": (0.0, 0.0, 0.0),
                        "H": (0.5, -0.5, 0.5),
                        "N": (0.0, 0.0, 0.5),
                        "P": (0.25, 0.25, 0.25),
                    },
                    "Tetragonal P": {
                        "Γ": (0.0, 0.0, 0.0),
                        "X": (0.0, 0.5, 0.0),
                        "M": (0.5, 0.5, 0.0),
                        "Z": (0.0, 0.0, 0.5),
                        "R": (0.0, 0.5, 0.5),
                        "A": (0.5, 0.5, 0.5),
                    },
                    # BCT1 — body-centred tetragonal with c < a.
                    # η = (1 + c²/a²)/4.  SC path:  Γ-X-M-Γ-Z-P-N-Z₁-M | X-P
                    BCT1_SYSTEM: {
                        "Γ": (0.0, 0.0, 0.0),
                        "M": (-0.5, 0.5, 0.5),
                        "N": (0.0, 0.5, 0.0),
                        "P": (0.25, 0.25, 0.25),
                        "X": (0.0, 0.0, 0.5),
                        "Z": (_bct_eta1, _bct_eta1, -_bct_eta1),
                        "Z₁": (-_bct_eta1, 1.0 - _bct_eta1, _bct_eta1),
                    },
                    # BCT2 — body-centred tetragonal with c > a.
                    # η = (1 + a²/c²)/4, ζ = a²/(2c²).
                    # SC path:  Γ-X-Y-Σ-Γ-Z-Σ₁-N-P-Y₁-Z | X-P
                    BCT2_SYSTEM: {
                        "Γ": (0.0, 0.0, 0.0),
                        "N": (0.0, 0.5, 0.0),
                        "P": (0.25, 0.25, 0.25),
                        "Σ": (-_bct_eta2, _bct_eta2, _bct_eta2),
                        "Σ₁": (_bct_eta2, 1.0 - _bct_eta2, -_bct_eta2),
                        "X": (0.0, 0.0, 0.5),
                        "Y": (-_bct_zeta, _bct_zeta, 0.5),
                        "Y₁": (0.5, 0.5, -_bct_zeta),
                        "Z": (0.5, 0.5, -0.5),
                    },
                    "Orthorhombic P": {
                        "Γ": (0.0, 0.0, 0.0),
                        "X": (0.5, 0.0, 0.0),
                        "Y": (0.0, 0.5, 0.0),
                        "Z": (0.0, 0.0, 0.5),
                        "S": (0.5, 0.5, 0.0),
                        "T": (0.0, 0.5, 0.5),
                        "U": (0.5, 0.0, 0.5),
                        "R": (0.5, 0.5, 0.5),
                    },
                    "Hexagonal": {
                        "Γ": (0.0, 0.0, 0.0),
                        "M": (0.5, 0.0, 0.0),
                        "K": (1.0 / 3.0, 1.0 / 3.0, 0.0),
                        "A": (0.0, 0.0, 0.5),
                        "L": (0.5, 0.0, 0.5),
                        "H": (1.0 / 3.0, 1.0 / 3.0, 0.5),
                    },
                    # Rhombohedral (R-centred) groups — R-3m #166, R-3c #167,
                    # R-3 #148, … — described in their HEXAGONAL setting. The
                    # triple hexagonal cell has a hexagonal reciprocal basis, so
                    # the points are the hexagonal ones; this entry exists
                    # because an R-3m user has no reason to guess that
                    # "Hexagonal" is the table they want. NOTE: this is for the
                    # hexagonal cell, not the primitive rhombohedral one — see
                    # the caption drawn when it is selected.
                    TRIGR_SYSTEM: {
                        "Γ": (0.0, 0.0, 0.0),
                        "M": (0.5, 0.0, 0.0),
                        "K": (1.0 / 3.0, 1.0 / 3.0, 0.0),
                        "A": (0.0, 0.0, 0.5),
                        "L": (0.5, 0.0, 0.5),
                        "H": (1.0 / 3.0, 1.0 / 3.0, 0.5),
                    },
                    "Other / Custom (free entry)": {
                        # Only Γ pre-defined; user enters labels and coords manually.
                        "Γ": (0.0, 0.0, 0.0),
                    },
                }
                CUSTOM_LABEL_SENTINEL = "Custom…"
                AUTO_SYSTEM_LABEL = "🔍 From loaded structure (auto-detected)"

                # Lattices whose Setyawan-Curtarolo coordinates depend on the
                # cell parameters — body-centred tetragonal (P, Σ, Σ₁, Y, Y₁, …),
                # C/F/I-centred orthorhombic, rhombohedral, monoclinic,
                # triclinic — cannot be tabulated statically. For those, the
                # point set is extracted from the loaded structure with
                # pymatgen (button below the selector) and cached here.
                _auto_pts = st.session_state.get("phonon_kpath_auto_points")
                if _auto_pts:
                    KPATH_BRAVAIS_LIBRARY[AUTO_SYSTEM_LABEL] = {
                        str(lbl): tuple(float(c) for c in coords)
                        for lbl, coords in _auto_pts.items()
                    }

                if "phonon_kpath_system" not in st.session_state:
                    st.session_state["phonon_kpath_system"] = "Tetragonal P"

                _system_options = list(KPATH_BRAVAIS_LIBRARY.keys())
                _cur_system = st.session_state["phonon_kpath_system"]
                if _cur_system not in _system_options:
                    _cur_system = "Tetragonal P"
                    st.session_state["phonon_kpath_system"] = _cur_system

                def _on_system_change():
                    # Crystal-system change: drop per-segment widget keys so the
                    # dropdowns refresh to the new system's label set.
                    for _k in [k for k in list(st.session_state.keys())
                               if k.startswith("kpath_w_")]:
                        del st.session_state[_k]

                st.selectbox(
                    "Crystal system / Bravais lattice",
                    options=_system_options,
                    key="phonon_kpath_system",
                    on_change=_on_system_change,
                    help="Selects which Setyawan-Curtarolo high-symmetry point "
                         "table is used to auto-fill fractional coordinates. "
                         "Same label → different coords across lattices "
                         "(e.g. tetragonal-P R = (0, ½, ½) ≠ cubic-P R = (½, ½, ½)).",
                )
                # ── Auto-detect the full point set from a loaded structure ────
                _avail_structs = list(st.session_state.get("structures", {}).keys())

                def _detect_kpoints_cb(struct_key):
                    structs = st.session_state.get("structures", {})
                    name = st.session_state.get(struct_key) or (
                        next(iter(structs)) if structs else None
                    )
                    if not name or name not in structs:
                        st.session_state["kpath_parse_msg"] = (
                            "error", "No structure loaded — upload one first.")
                        return
                    try:
                        from pymatgen.symmetry.bandstructure import HighSymmKpath
                        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
                        import warnings as _warnings

                        struct = structs[name]
                        if not hasattr(struct, "lattice"):
                            from pymatgen.io.ase import AseAtomsAdaptor
                            struct = AseAtomsAdaptor().get_structure(struct)

                        sga = SpacegroupAnalyzer(struct)
                        prim = sga.get_primitive_standard_structure()
                        with _warnings.catch_warnings():
                            _warnings.simplefilter("ignore")
                            kp = HighSymmKpath(prim)

                        pts = {
                            prettify_kpoint_label(lbl): tuple(float(c) for c in coords)
                            for lbl, coords in kp.kpath["kpoints"].items()
                        }
                        path_str = " | ".join(
                            "-".join(prettify_kpoint_label(l) for l in branch)
                            for branch in kp.kpath["path"]
                        )
                        st.session_state["phonon_kpath_auto_points"] = pts
                        st.session_state["phonon_kpath_auto_path"] = path_str
                        st.session_state["phonon_kpath_auto_info"] = (
                            f"{name} — {sga.get_space_group_symbol()} "
                            f"(#{sga.get_space_group_number()})"
                        )
                        st.session_state["phonon_kpath_system"] = AUTO_SYSTEM_LABEL
                        for _k in [k for k in list(st.session_state.keys())
                                   if k.startswith("kpath_w_")]:
                            del st.session_state[_k]
                        st.session_state["kpath_parse_msg"] = (
                            "success",
                            f"Loaded {len(pts)} high-symmetry point(s) from '{name}' "
                            f"({sga.get_space_group_symbol()}). "
                            f"Recommended path: {path_str}",
                        )
                    except Exception as exc:
                        st.session_state["kpath_parse_msg"] = (
                            "error", f"Could not detect high-symmetry points: {exc}")

                _det_cols = st.columns([3, 2])
                _struct_key = "kpath_detect_struct"
                if _avail_structs:
                    _det_cols[0].selectbox(
                        "Structure for auto-detection",
                        options=_avail_structs,
                        key=_struct_key,
                        label_visibility="collapsed",
                    )
                    _det_cols[1].button(
                        "🔍 Detect points from structure", key="kpath_detect_btn",
                        width='stretch', on_click=_detect_kpoints_cb, args=(_struct_key,),
                        help="Run pymatgen's HighSymmKpath on the selected structure "
                             "and load *all* of its high-symmetry labels — including "
                             "the parameter-dependent ones (P, Σ₁, Y₁, N, …) that "
                             "no static table can list, e.g. for body-centred "
                             "tetragonal.",
                    )
                else:
                    st.caption("_Load a structure to enable automatic "
                               "high-symmetry-point detection._")

                _cur_system = st.session_state["phonon_kpath_system"]
                HIGH_SYMMETRY_POINTS = KPATH_BRAVAIS_LIBRARY[_cur_system]
                LABEL_OPTIONS = list(HIGH_SYMMETRY_POINTS.keys()) + [CUSTOM_LABEL_SENTINEL]

                if _cur_system == AUTO_SYSTEM_LABEL:
                    _auto_info = st.session_state.get("phonon_kpath_auto_info", "")
                    _auto_path = st.session_state.get("phonon_kpath_auto_path", "")
                    st.caption(
                        f"Points detected from **{_auto_info}** — recommended "
                        f"path: `{_auto_path}` (`|` = discontinuity; type it as a "
                        f"space in the path string below)."
                    )

                # ── Rhombohedral groups: which cell the coordinates belong to ──
                # The distinction is not cosmetic. A manual k-path makes the run
                # pin primitive_matrix=None, so the q-points are read in the
                # basis of the cell that is actually loaded. These coordinates
                # only mean Γ-M-K-… if that cell is the hexagonal one.
                if _cur_system == TRIGR_SYSTEM:
                    st.caption(
                        "📐 These are the **hexagonal-setting** points, so load the "
                        "structure as its **hexagonal (triple) cell** — the one with "
                        "γ = 120°. That cell is 3× the primitive rhombohedral cell, "
                        "so you get 3× the phonon branches (zone-folded); that is "
                        "consistent and is what band structures of layered R-3m "
                        "materials are normally plotted against."
                    )
                    st.caption(
                        "If you would rather use the **primitive rhombohedral cell**, "
                        "these labels do not apply to it — press *🔍 Detect points "
                        "from structure* instead, which returns the RHL1/RHL2 set "
                        "(L, B, B₁, Z, X, Q, F, P, P₁) and its path "
                        "`Γ-L-B₁ | B-Z-Γ-X | Q-F-P₁-Z | L-P`."
                    )

                # ── BCT: cell-dependent η / ζ ─────────────────────────────────
                if _cur_system in (BCT1_SYSTEM, BCT2_SYSTEM):
                    def _on_bct_param_change():
                        # New a/c ⇒ new η/ζ ⇒ stale coordinates in the segment
                        # widgets; drop them so the editor re-reads the library.
                        for _k in [k for k in list(st.session_state.keys())
                                   if k.startswith("kpath_w_")]:
                            del st.session_state[_k]

                    _bct_cols = st.columns([1, 1, 2])
                    _bct_cols[0].number_input(
                        "a (Å) — conventional", min_value=0.1, max_value=100.0,
                        step=0.1, format="%.4f", key="phonon_kpath_bct_a",
                        on_change=_on_bct_param_change,
                        help="In-plane lattice parameter of the CONVENTIONAL "
                             "body-centred tetragonal cell (not the primitive one).",
                    )
                    _bct_cols[1].number_input(
                        "c (Å) — conventional", min_value=0.1, max_value=100.0,
                        step=0.1, format="%.4f", key="phonon_kpath_bct_c",
                        on_change=_on_bct_param_change,
                        help="Out-of-plane lattice parameter of the CONVENTIONAL "
                             "body-centred tetragonal cell.",
                    )
                    if _cur_system == BCT1_SYSTEM:
                        _bct_cols[2].markdown(
                            f"η = (1 + c²/a²)/4 = **{_bct_eta1:.5f}**  \n"
                            f"SC path: `Γ-X-M-Γ-Z-P-N-Z₁-M X-P`"
                        )
                    else:
                        _bct_cols[2].markdown(
                            f"η = (1 + a²/c²)/4 = **{_bct_eta2:.5f}**, "
                            f"ζ = a²/(2c²) = **{_bct_zeta:.5f}**  \n"
                            f"SC path: `Γ-X-Y-Σ-Γ-Z-Σ₁-N-P-Y₁-Z X-P`"
                        )

                    if _cur_system == BCT1_SYSTEM and _bct_c >= _bct_a:
                        st.warning(
                            f"c = {_bct_c:.3f} Å ≥ a = {_bct_a:.3f} Å — Setyawan-"
                            f"Curtarolo assigns this cell to **BCT2**, which has a "
                            f"different point set (Σ, Σ₁, Y, Y₁ instead of M, Z, Z₁)."
                        )
                    elif _cur_system == BCT2_SYSTEM and _bct_c <= _bct_a:
                        st.warning(
                            f"c = {_bct_c:.3f} Å ≤ a = {_bct_a:.3f} Å — Setyawan-"
                            f"Curtarolo assigns this cell to **BCT1**, which has a "
                            f"different point set (M, Z, Z₁ instead of Σ, Σ₁, Y, Y₁)."
                        )

                with st.expander(
                    f"📋 {_cur_system} — available high-symmetry points", expanded=False
                ):
                    _lib_rows = [
                        {"Label": lbl,
                         "kx": f"{c[0]:.4f}",
                         "ky": f"{c[1]:.4f}",
                         "kz": f"{c[2]:.4f}"}
                        for lbl, c in HIGH_SYMMETRY_POINTS.items()
                    ]
                    st.table(_lib_rows)
                    if _cur_system == "Other / Custom (free entry)":
                        st.caption(
                            "Only Γ is pre-defined for this system. Use "
                            "**Custom…** in each segment to enter labels and "
                            "fractional coordinates by hand."
                        )

                # ── Preset paths ──────────────────────────────────────────────
                # Each preset bundles a Bravais system + a segment list whose
                # coordinates match that system's library above.
                def _seg(s_lbl, s, e_lbl, e):
                    return {
                        "start_label": s_lbl,
                        "start_x": s[0], "start_y": s[1], "start_z": s[2],
                        "end_label": e_lbl,
                        "end_x": e[0], "end_y": e[1], "end_z": e[2],
                    }

                _HEX = KPATH_BRAVAIS_LIBRARY["Hexagonal"]
                _TET = KPATH_BRAVAIS_LIBRARY["Tetragonal P"]
                _CUB = KPATH_BRAVAIS_LIBRARY["Cubic P (simple cubic)"]
                _ORT = KPATH_BRAVAIS_LIBRARY["Orthorhombic P"]
                _BC1 = KPATH_BRAVAIS_LIBRARY[BCT1_SYSTEM]
                _BC2 = KPATH_BRAVAIS_LIBRARY[BCT2_SYSTEM]
                _TRG = KPATH_BRAVAIS_LIBRARY[TRIGR_SYSTEM]

                def _seg_chain(pts, labels):
                    """Segments along `labels`; a repeated-but-not-matching start
                    (i.e. a new branch) is simply expressed by the next segment
                    starting elsewhere, which the run code reads as a `|`."""
                    return [_seg(a, pts[a], b, pts[b])
                            for a, b in zip(labels[:-1], labels[1:])]

                KPATH_PRESETS = {
                    "Γ→M→K→Γ  (Hexagonal — phonon.materialscloud.io)": {
                        "system": "Hexagonal",
                        "segments": [
                            _seg("Γ", _HEX["Γ"], "M", _HEX["M"]),
                            _seg("M", _HEX["M"], "K", _HEX["K"]),
                            _seg("K", _HEX["K"], "Γ", _HEX["Γ"]),
                        ],
                    },
                    "Γ→X→M→Γ  (Tetragonal P)": {
                        "system": "Tetragonal P",
                        "segments": [
                            _seg("Γ", _TET["Γ"], "X", _TET["X"]),
                            _seg("X", _TET["X"], "M", _TET["M"]),
                            _seg("M", _TET["M"], "Γ", _TET["Γ"]),
                        ],
                    },
                    "Γ→X→M→Γ→R→X  (Cubic P)": {
                        "system": "Cubic P (simple cubic)",
                        "segments": [
                            _seg("Γ", _CUB["Γ"], "X", _CUB["X"]),
                            _seg("X", _CUB["X"], "M", _CUB["M"]),
                            _seg("M", _CUB["M"], "Γ", _CUB["Γ"]),
                            _seg("Γ", _CUB["Γ"], "R", _CUB["R"]),
                            _seg("R", _CUB["R"], "X", _CUB["X"]),
                        ],
                    },
                    "Γ→X→S→Y→Γ→Z  (Orthorhombic P)": {
                        "system": "Orthorhombic P",
                        "segments": [
                            _seg("Γ", _ORT["Γ"], "X", _ORT["X"]),
                            _seg("X", _ORT["X"], "S", _ORT["S"]),
                            _seg("S", _ORT["S"], "Y", _ORT["Y"]),
                            _seg("Y", _ORT["Y"], "Γ", _ORT["Γ"]),
                            _seg("Γ", _ORT["Γ"], "Z", _ORT["Z"]),
                        ],
                    },
                    "Γ→M→K→Γ→A→L→H→A  (Trigonal R — R-3m #166, hexagonal setting)": {
                        "system": TRIGR_SYSTEM,
                        "segments": _seg_chain(
                            _TRG, ["Γ", "M", "K", "Γ", "A", "L", "H", "A"]),
                    },
                    # The same path continued through its two discontinuous
                    # branches — the complete Setyawan-Curtarolo path for a
                    # hexagonal reciprocal basis.
                    "Γ→M→K→Γ→A→L→H→A ∣ L→M ∣ K→H  (Trigonal R, full SC path)": {
                        "system": TRIGR_SYSTEM,
                        "segments": (
                            _seg_chain(_TRG, ["Γ", "M", "K", "Γ", "A", "L", "H", "A"])
                            + _seg_chain(_TRG, ["L", "M"])
                            + _seg_chain(_TRG, ["K", "H"])
                        ),
                    },
                    # Full Setyawan-Curtarolo BCT paths, including the trailing
                    # X-P branch that sits behind a `|` discontinuity.
                    "BCT1 full path  (Γ→X→M→Γ→Z→P→N→Z₁→M ∣ X→P, c < a)": {
                        "system": BCT1_SYSTEM,
                        "segments": (
                            _seg_chain(_BC1, ["Γ", "X", "M", "Γ", "Z", "P", "N", "Z₁", "M"])
                            + _seg_chain(_BC1, ["X", "P"])
                        ),
                    },
                    "BCT2 full path  (Γ→X→Y→Σ→Γ→Z→Σ₁→N→P→Y₁→Z ∣ X→P, c > a)": {
                        "system": BCT2_SYSTEM,
                        "segments": (
                            _seg_chain(_BC2, ["Γ", "X", "Y", "Σ", "Γ", "Z", "Σ₁",
                                              "N", "P", "Y₁", "Z"])
                            + _seg_chain(_BC2, ["X", "P"])
                        ),
                    },
                }

                if "phonon_kpath_segments" not in st.session_state:
                    # Default to Γ→X→M→Γ (Tetragonal P, SC convention)
                    st.session_state["phonon_kpath_segments"] = [
                        dict(s) for s in KPATH_PRESETS["Γ→X→M→Γ  (Tetragonal P)"]["segments"]
                    ]

                def _clear_kpath_widget_keys():
                    """Drop all per-segment widget keys so the next render picks
                    up fresh values from the underlying segments list."""
                    for k in [k for k in list(st.session_state.keys())
                              if k.startswith("kpath_w_")]:
                        del st.session_state[k]

                def _on_label_change(idx, side):
                    sel_key = f"kpath_w_seg{idx}_{side}_sel"
                    sel = st.session_state.get(sel_key)
                    seg = st.session_state["phonon_kpath_segments"][idx]
                    if sel in HIGH_SYMMETRY_POINTS:
                        x, y, z = HIGH_SYMMETRY_POINTS[sel]
                        seg[f"{side}_label"] = sel
                        seg[f"{side}_x"] = x
                        seg[f"{side}_y"] = y
                        seg[f"{side}_z"] = z
                        st.session_state[f"kpath_w_seg{idx}_{side}_x"] = x
                        st.session_state[f"kpath_w_seg{idx}_{side}_y"] = y
                        st.session_state[f"kpath_w_seg{idx}_{side}_z"] = z

                def _on_custom_label_change(idx, side):
                    key = f"kpath_w_seg{idx}_{side}_custom_label"
                    val = (st.session_state.get(key, "") or "").strip()
                    if val:
                        st.session_state["phonon_kpath_segments"][idx][f"{side}_label"] = val

                def _on_coord_change(idx, side, axis):
                    key = f"kpath_w_seg{idx}_{side}_{axis}"
                    val = st.session_state.get(key, 0.0)
                    st.session_state["phonon_kpath_segments"][idx][f"{side}_{axis}"] = float(val)

                def _delete_segment(idx):
                    segs = st.session_state["phonon_kpath_segments"]
                    if 0 <= idx < len(segs):
                        del segs[idx]
                    _clear_kpath_widget_keys()

                def _add_segment():
                    segs = st.session_state["phonon_kpath_segments"]
                    if segs:
                        last = segs[-1]
                        new_start_label = last.get("end_label", "Γ")
                        new_start_x = float(last.get("end_x", 0.0))
                        new_start_y = float(last.get("end_y", 0.0))
                        new_start_z = float(last.get("end_z", 0.0))
                    else:
                        new_start_label = "Γ"
                        new_start_x = new_start_y = new_start_z = 0.0
                    segs.append({
                        "start_label": new_start_label,
                        "start_x": new_start_x,
                        "start_y": new_start_y,
                        "start_z": new_start_z,
                        "end_label": "Γ",
                        "end_x": 0.0, "end_y": 0.0, "end_z": 0.0,
                    })
                    # No need to clear widget keys: new segment uses a fresh idx
                    # that has no existing keys.

                def _clear_all_segments():
                    st.session_state["phonon_kpath_segments"] = []
                    _clear_kpath_widget_keys()

                # Preset / saved-path application happens inside on_click
                # callbacks. Streamlit forbids writing to a widget's bound
                # session_state key (here: 'phonon_kpath_system') from regular
                # script code after the widget has rendered — but callbacks run
                # before the next rerun re-instantiates the widget, so writes
                # there are allowed.
                def _apply_preset_cb(preset_dict):
                    st.session_state["phonon_kpath_segments"] = [
                        dict(s) for s in preset_dict["segments"]
                    ]
                    st.session_state["phonon_kpath_system"] = preset_dict["system"]
                    _clear_kpath_widget_keys()

                st.write("**Load a preset path:**")
                _preset_items = list(KPATH_PRESETS.items())
                _per_row = 3
                for _row_start in range(0, len(_preset_items), _per_row):
                    _row = _preset_items[_row_start:_row_start + _per_row]
                    preset_cols = st.columns(_per_row)
                    for col, (label, preset) in zip(preset_cols, _row):
                        btn_label = label.split("(")[0].strip()
                        col.button(
                            btn_label, key=f"preset_{label[:20]}", width='stretch',
                            on_click=_apply_preset_cb, args=(preset,),
                            help=label,
                        )

                # ── User-saved custom paths (persisted to CUSTOM_KPATHS_FILE) ─
                # Reload from disk every render so paths saved in earlier runs
                # (or by another tab) show up automatically.
                _saved_kpaths = load_custom_kpaths()

                st.write("**Your saved paths:**")
                if _saved_kpaths:
                    saved_cols = st.columns([4, 1.2, 1.2])
                    _sel_key = "kpath_saved_select"
                    saved_cols[0].selectbox(
                        "Saved path",
                        options=list(_saved_kpaths.keys()),
                        key=_sel_key,
                        label_visibility="collapsed",
                    )

                    # Load needs to touch the 'phonon_kpath_system' selectbox
                    # value — that's only allowed inside an on_click callback.
                    def _load_saved_cb(saved_kpaths, lib_keys, sel_key):
                        chosen = st.session_state.get(sel_key)
                        if not (chosen and chosen in saved_kpaths):
                            return
                        entry = saved_kpaths[chosen]
                        st.session_state["phonon_kpath_segments"] = [
                            dict(s) for s in entry["segments"]
                        ]
                        sys_to_restore = entry.get("system")
                        if sys_to_restore and sys_to_restore in lib_keys:
                            st.session_state["phonon_kpath_system"] = sys_to_restore
                        _clear_kpath_widget_keys()
                        st.session_state["kpath_parse_msg"] = (
                            "success", f"Loaded saved path '{chosen}'."
                        )

                    saved_cols[1].button(
                        "📂 Load", key="kpath_saved_load", width='stretch',
                        on_click=_load_saved_cb,
                        args=(_saved_kpaths, set(KPATH_BRAVAIS_LIBRARY.keys()), _sel_key),
                    )
                    if saved_cols[2].button(
                        "🗑️ Delete", key="kpath_saved_delete", width='stretch',
                        help="Permanently remove the selected saved path.",
                    ):
                        chosen = st.session_state.get(_sel_key)
                        if chosen and chosen in _saved_kpaths:
                            del _saved_kpaths[chosen]
                            ok, err = save_custom_kpaths(_saved_kpaths)
                            st.session_state["kpath_parse_msg"] = (
                                ("success", f"Deleted saved path '{chosen}'.")
                                if ok else ("error", f"Delete failed: {err}")
                            )
                            st.rerun()
                else:
                    st.caption(
                        "_No saved paths yet — define a path below and use "
                        "**Save current path** to keep it for future runs._"
                    )

                save_cols = st.columns([4, 1.5])
                save_cols[0].text_input(
                    "Save current path as",
                    key="kpath_save_name",
                    placeholder="e.g. My tetragonal path",
                    label_visibility="collapsed",
                )
                if save_cols[1].button(
                    "💾 Save current", key="kpath_save_btn", width='stretch',
                    help=f"Append the current segment list to "
                         f"{CUSTOM_KPATHS_FILE} (overwrites if the name exists).",
                ):
                    new_name = (st.session_state.get("kpath_save_name", "") or "").strip()
                    cur_segs = st.session_state.get("phonon_kpath_segments", [])
                    if not new_name:
                        st.session_state["kpath_parse_msg"] = (
                            "error", "Please enter a name for the saved path."
                        )
                    elif not cur_segs:
                        st.session_state["kpath_parse_msg"] = (
                            "error", "No segments to save — define a path first."
                        )
                    else:
                        # Store only the persisted fields plus the active
                        # lattice system, so loading the entry later restores
                        # the correct SC point library too.
                        _saved_kpaths[new_name] = {
                            "system": st.session_state.get("phonon_kpath_system"),
                            "segments": [
                                {
                                    "start_label": str(s.get("start_label", "?")),
                                    "start_x": float(s.get("start_x", 0.0)),
                                    "start_y": float(s.get("start_y", 0.0)),
                                    "start_z": float(s.get("start_z", 0.0)),
                                    "end_label": str(s.get("end_label", "?")),
                                    "end_x": float(s.get("end_x", 0.0)),
                                    "end_y": float(s.get("end_y", 0.0)),
                                    "end_z": float(s.get("end_z", 0.0)),
                                }
                                for s in cur_segs
                            ],
                        }
                        ok, err = save_custom_kpaths(_saved_kpaths)
                        if ok:
                            st.session_state["kpath_parse_msg"] = (
                                "success",
                                f"Saved path '{new_name}' → {CUSTOM_KPATHS_FILE}",
                            )
                        else:
                            st.session_state["kpath_parse_msg"] = (
                                "error", f"Could not write {CUSTOM_KPATHS_FILE}: {err}"
                            )
                    st.rerun()

                # ── Quick path-string parser ────────────────────────────────
                # Accepts compact notation like:
                #     Γ-X-M-Γ-Z-R-A-Z X-R M-A
                # where each whitespace-separated (or '|'-separated) group is a
                # continuous sub-path, and labels within a group are joined by
                # any of:  -  −  –  —  →  ->
                def _norm_label(lbl):
                    """Canonical form for matching typed labels against the
                    library: Γ/G/Gamma → Γ, Σ1/Sigma_1/Σ₁ → Σ1, case-folded."""
                    s = prettify_kpoint_label(lbl)
                    s = s.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
                    return s.replace("_", "").replace(" ", "").upper()

                def _resolve_label(lbl, hsp_dict):
                    if lbl in hsp_dict:
                        return lbl
                    target = _norm_label(lbl)
                    for key in hsp_dict:
                        if _norm_label(key) == target:
                            return key
                    return None

                def _parse_kpath_string(path_str, hsp_dict):
                    import re as _re
                    if not path_str or not path_str.strip():
                        return [], "Path string is empty."
                    # Treat '|' as a discontinuity separator like whitespace.
                    groups = path_str.replace("|", " ").split()
                    sep_re = _re.compile(r"\s*(?:->|→|−|–|—|-)\s*")
                    new_segs = []
                    unknown = []
                    for group in groups:
                        labels = [l.strip() for l in sep_re.split(group) if l.strip()]
                        if len(labels) < 2:
                            continue
                        for a, b in zip(labels[:-1], labels[1:]):
                            key_a = _resolve_label(a, hsp_dict)
                            key_b = _resolve_label(b, hsp_dict)
                            if key_a is None:
                                unknown.append(a)
                                continue
                            if key_b is None:
                                unknown.append(b)
                                continue
                            sx, sy, sz = hsp_dict[key_a]
                            ex, ey, ez = hsp_dict[key_b]
                            new_segs.append({
                                "start_label": key_a,
                                "start_x": sx, "start_y": sy, "start_z": sz,
                                "end_label": key_b,
                                "end_x": ex, "end_y": ey, "end_z": ez,
                            })
                    err = None
                    if unknown:
                        uniq = sorted(set(unknown))
                        err = (f"Unknown label(s) skipped: {uniq}. "
                               f"Known labels for {_cur_system}: "
                               f"{list(hsp_dict.keys())}. "
                               "Labels such as P, N, Σ₁ or Y₁ belong to "
                               "parameter-dependent lattices (body-centred "
                               "tetragonal, centred orthorhombic, rhombohedral, "
                               "monoclinic) whose coordinates depend on the cell "
                               "— press **🔍 Detect points from structure** above "
                               "to load the exact set for your structure, or use "
                               "the per-segment editor below with 'Custom…'.")
                    if not new_segs:
                        return [], err or "No valid segments parsed."
                    return new_segs, err

                st.write("**Quick-fill from a path string:**")
                st.caption(
                    "Type the full path using `-`, `−` or `→` between labels. "
                    "A space (or `|`) marks a **discontinuity**, e.g. "
                    "`Γ-X-M-Γ-Z-R-A-Z X-R M-A` ≡ "
                    "`Γ−X−M−Γ−Z−R−A−Z∣X−R∣M−A`. "
                    "Coordinates auto-fill from the high-symmetry library."
                )
                parse_cols = st.columns([6, 1.5])
                parse_cols[0].text_input(
                    "Path string",
                    key="kpath_parse_str",
                    placeholder="Γ-X-M-Γ-Z-R-A-Z X-R M-A",
                    label_visibility="collapsed",
                )
                if parse_cols[1].button(
                    "Apply path", key="kpath_parse_apply", width='stretch',
                    help="Parse the string above and replace the current segment list.",
                ):
                    parsed_segs, parse_err = _parse_kpath_string(
                        st.session_state.get("kpath_parse_str", ""),
                        HIGH_SYMMETRY_POINTS,
                    )
                    if parsed_segs:
                        st.session_state["phonon_kpath_segments"] = parsed_segs
                        _clear_kpath_widget_keys()
                        st.session_state["kpath_parse_msg"] = (
                            ("warning", parse_err) if parse_err
                            else ("success", f"Loaded {len(parsed_segs)} segment(s) from path string.")
                        )
                        st.rerun()
                    else:
                        st.session_state["kpath_parse_msg"] = (
                            "error", parse_err or "Failed to parse path string."
                        )
                        st.rerun()

                _parse_msg = st.session_state.pop("kpath_parse_msg", None)
                if _parse_msg:
                    _level, _text = _parse_msg
                    getattr(st, _level)(_text)

                # Path summary banner — render '|' at every discontinuity
                # (segment N+1's start label different from segment N's end label).
                segs_now = st.session_state["phonon_kpath_segments"]
                if segs_now:
                    _parts = [segs_now[0].get("start_label", "?")]
                    for _i, _s in enumerate(segs_now):
                        _s_lbl = _s.get("start_label", "?")
                        _e_lbl = _s.get("end_label", "?")
                        if _i > 0:
                            _prev_e = segs_now[_i - 1].get("end_label", "?")
                            if _prev_e != _s_lbl:
                                _parts.append(f"| {_s_lbl}")
                        _parts.append(f"→ {_e_lbl}")
                    path_display = " ".join(_parts)

                    st.markdown(
                        f"**Current path:** {path_display} "
                        f"&nbsp;&nbsp;_({len(segs_now)} segment"
                        f"{'s' if len(segs_now) != 1 else ''})_",
                        unsafe_allow_html=True,
                    )

                    # Highlight if a continuous Γ→M→K→Γ is active
                    # (for phonon.materialscloud.io users)
                    if path_display == "Γ → M → K → Γ":
                        st.success(
                            "✅ **Γ→M→K→Γ path active** — compatible with "
                            "[phonon.materialscloud.io](https://phonon.materialscloud.io). "
                            "Download `band.yaml` and upload it there directly."
                        )

                st.write("**Path segments:**")

                for i, seg in enumerate(st.session_state["phonon_kpath_segments"]):
                    with st.container(border=True):
                        # Header: segment number + delete button
                        hdr_cols = st.columns([8, 1])
                        hdr_cols[0].markdown(f"**Segment #{i + 1}**")
                        hdr_cols[1].button(
                            "🗑️", key=f"kpath_del_{i}",
                            on_click=_delete_segment, args=(i,),
                            help="Delete this segment")

                        # FROM / TO rows
                        for side, side_label in (("start", "From"), ("end", "To")):
                            row = st.columns([0.4, 1.4, 1.0, 1.0, 1.0])
                            row[0].markdown(
                                f"<div style='padding-top:1.9em;'><b>{side_label}</b></div>",
                                unsafe_allow_html=True,
                            )

                            cur_label = seg.get(f"{side}_label", "Γ")
                            is_standard = cur_label in HIGH_SYMMETRY_POINTS
                            sel_default = cur_label if is_standard else CUSTOM_LABEL_SENTINEL

                            sel_key = f"kpath_w_seg{i}_{side}_sel"
                            if sel_key not in st.session_state:
                                st.session_state[sel_key] = sel_default

                            with row[1]:
                                st.selectbox(
                                    f"{side_label} point",
                                    LABEL_OPTIONS,
                                    key=sel_key,
                                    on_change=_on_label_change,
                                    args=(i, side),
                                )
                                if st.session_state[sel_key] == CUSTOM_LABEL_SENTINEL:
                                    cust_key = f"kpath_w_seg{i}_{side}_custom_label"
                                    if cust_key not in st.session_state:
                                        st.session_state[cust_key] = (
                                            "" if is_standard else cur_label
                                        )
                                    st.text_input(
                                        "Custom label",
                                        key=cust_key,
                                        on_change=_on_custom_label_change,
                                        args=(i, side),
                                        placeholder="e.g. X1",
                                        label_visibility="collapsed",
                                    )

                            for axis_idx, axis in enumerate(("x", "y", "z")):
                                k = f"kpath_w_seg{i}_{side}_{axis}"
                                if k not in st.session_state:
                                    st.session_state[k] = float(seg.get(f"{side}_{axis}", 0.0))
                                row[2 + axis_idx].number_input(
                                    f"k{axis}",
                                    key=k,
                                    step=0.05,
                                    format="%.4f",
                                    on_change=_on_coord_change,
                                    args=(i, side, axis),
                                )

                # Add / clear buttons
                btn_cols = st.columns([2, 2, 5])
                btn_cols[0].button(
                    "➕ Add segment",
                    key="kpath_add_segment",
                    on_click=_add_segment,
                    width='stretch',
                    help="Append a new segment. The start point auto-fills from "
                         "the previous segment's endpoint.",
                )
                btn_cols[1].button(
                    "🧹 Clear all",
                    key="kpath_clear_all",
                    on_click=_clear_all_segments,
                    width='stretch',
                    help="Remove all segments (the automatic path will be used as fallback).",
                )

                # Build the manual_segs list for the calculator
                manual_segs = []
                for row in st.session_state["phonon_kpath_segments"]:
                    try:
                        manual_segs.append({
                            "start_label": str(row.get("start_label", "?")),
                            "start_coords": [float(row["start_x"]), float(row["start_y"]), float(row["start_z"])],
                            "end_label": str(row.get("end_label", "?")),
                            "end_coords": [float(row["end_x"]), float(row["end_y"]), float(row["end_z"])],
                        })
                    except (KeyError, TypeError, ValueError):
                        pass

                phonon_params["manual_kpath"] = manual_segs if manual_segs else None
                if not manual_segs:
                    st.warning("No valid segments defined — automatic path will be used as fallback.")

            st.write("### 📊 Density of States")
            col_dos1, col_dos2, col_dos3, col_dos4 = st.columns(4)
            with col_dos1:
                dos_nx = st.number_input("DOS mesh Nx", min_value=5, max_value=100, value=30, step=5)
            with col_dos2:
                dos_ny = st.number_input("DOS mesh Ny", min_value=5, max_value=100, value=30, step=5)
            with col_dos3:
                dos_nz = st.number_input("DOS mesh Nz", min_value=5, max_value=100, value=30, step=5)
            with col_dos4:
                styled_line_width = st.number_input(
                    "Line thickness (pt)",
                    min_value=0.2, max_value=6.0,
                    value=float(_pg('styled_line_width', 1.7)), step=0.1, format="%.1f",
                    help="Thickness of the curves in the combined phonon_bands_dos.png/.pdf "
                         "figure. Sets the dispersion curves directly; the DOS total and the "
                         "per-species partials scale with it, staying slightly thinner. "
                         "1.7 reproduces the default appearance. Does not affect "
                         "phonon_bands.png or phonon_dos.png.")
            phonon_params["dos_mesh"] = (int(dos_nx), int(dos_ny), int(dos_nz))
            phonon_params["styled_line_width"] = float(styled_line_width)

            st.write("### 🔧 Brief pre-optimisation")
            pre_relax = st.checkbox(
                "Perform brief geometry pre-optimisation before phonons", value=_pg('pre_relax', True),
                help="Reduces residual forces so force constants are cleaner. "
                     "Recommended unless the structure is already well-relaxed.")
            phonon_params["pre_relax"] = pre_relax

            if pre_relax:
                col_r1, col_r2, col_r3 = st.columns(3)
                _opt_opts = ["LBFGS", "FIRE", "FIRE2"]
                with col_r1:
                    phonon_params["pre_relax_optimizer"] = st.selectbox(
                        "Optimiser", options=_opt_opts,
                        index=_opt_opts.index(_pg('pre_relax_optimizer', 'LBFGS'))
                              if _pg('pre_relax_optimizer', 'LBFGS') in _opt_opts else 0,
                        help="LBFGS is faster for most systems; FIRE / FIRE2 (FIRE 2.0) can handle "
                             "highly disordered ones better")
                with col_r2:
                    phonon_params["pre_relax_fmax"] = st.number_input(
                        "Force convergence (eV/Å)",
                        min_value=0.0001, max_value=1.0, value=_pg('pre_relax_fmax', 0.01), step=0.001, format="%.4f",
                        help="Optimisation stops when max atomic force is below this value")
                with col_r3:
                    phonon_params["pre_relax_steps"] = st.number_input(
                        "Max steps",
                        min_value=1, max_value=2000, value=_pg('pre_relax_steps', 100), step=10,
                        help="Hard cap on optimisation steps — convergence may not be reached")

                col_sym1, col_sym2 = st.columns([2, 1])
                with col_sym1:
                    _fix_sym = st.checkbox(
                        "Fix symmetry during pre-optimisation (ASE FixSymmetry)",
                        value=_pg('pre_relax_fix_symmetry', False),
                        help="Applies ASE's `FixSymmetry` constraint so the space "
                             "group detected in the input structure is preserved "
                             "while the pre-relaxation runs. Useful when a nominally "
                             "high-symmetry cell would otherwise drift into a "
                             "slightly distorted one, which shows up as spurious "
                             "splittings or small imaginary modes in the phonon "
                             "spectrum.\n\n"
                             "The constraint is removed again before the "
                             "displacements are generated, so phonopy still sees a "
                             "plain structure and determines the symmetry itself.")
                    phonon_params["pre_relax_fix_symmetry"] = _fix_sym
                with col_sym2:
                    phonon_params["pre_relax_symprec"] = st.number_input(
                        "Symmetry tolerance (Å)",
                        min_value=1e-6, max_value=1.0,
                        value=_pg('pre_relax_symprec', 1e-2),
                        step=1e-3, format="%.6f",
                        disabled=not _fix_sym,
                        help="Distance tolerance used to detect the space group "
                             "that gets frozen (`FixSymmetry(atoms, symprec=…)`).\n\n"
                             "ASE's default is 0.01 Å — deliberately looser than "
                             "phonopy's 1e-5 Å — so that experimental or "
                             "slightly-off structures are still recognised as "
                             "symmetric. Increase to ~0.1 Å for noisy input "
                             "geometries; decrease only if a too-high symmetry is "
                             "being detected and locked in.")

                if _fix_sym:
                    # With FixSymmetry active the cell shape is already restricted to
                    # whatever the space group allows, so a separate "fix angles" mode
                    # is meaningless. Offer only positions-only or full relaxation, and
                    # use the standard cell filter (FixAnglesCellFilter bypasses
                    # FixSymmetry.adjust_cell and silently breaks the symmetry).
                    _SYM_LAT_LABELS = {
                        "Atomic positions only (symmetry preserved)": "none",
                        "Atoms + lattice parameters (symmetry preserved)": "full",
                    }
                    _sym_opts = list(_SYM_LAT_LABELS.keys())
                    _saved_sym_mode = _phonon_defaults.get('pre_relax_lattice_mode', 'none')
                    _sym_idx = 1 if _saved_sym_mode == "full" else 0
                    _sym_lat_label = st.selectbox(
                        "What to optimise",
                        options=_sym_opts,
                        index=_sym_idx,
                        help="Both options hold the detected space group fixed.\n\n"
                             "• **Atomic positions only** — the cell is untouched; "
                             "only the free Wyckoff parameters relax.\n\n"
                             "• **Atoms + lattice parameters** — the cell relaxes too, "
                             "but only in the ways the space group permits (e.g. for "
                             "a tetragonal cell a and b stay equal and all angles stay "
                             "at 90° automatically).\n\n"
                             "There is no separate 'fix angles' choice here: the "
                             "symmetry constraint already fixes every angle the space "
                             "group requires to be fixed.",
                        key="phonon_pre_relax_lattice_sym",
                    )
                    phonon_params["pre_relax_lattice_mode"] = _SYM_LAT_LABELS[_sym_lat_label]
                else:
                    _lat_opts = list(LATTICE_OPT_LABELS.keys())
                    _saved_lat_mode = _phonon_defaults.get('pre_relax_lattice_mode', 'none')
                    _saved_lat_idx = next(
                        (i for i, lbl in enumerate(_lat_opts)
                         if LATTICE_OPT_LABELS[lbl] == _saved_lat_mode), 0)
                    _phonon_lat_label = st.selectbox(
                        "What to optimise",
                        options=_lat_opts,
                        index=_saved_lat_idx,
                        help="Atomic positions only keeps the cell fixed. The lattice "
                             "options also relax the cell — either the a, b, c lengths "
                             "(angles fixed) or the full cell including angles.",
                        key="phonon_pre_relax_lattice",
                    )
                    phonon_params["pre_relax_lattice_mode"] = LATTICE_OPT_LABELS[_phonon_lat_label]

                if (phonon_params["pre_relax_lattice_mode"] != "none"
                        and not CELL_OPT_AVAILABLE):
                    st.warning(
                        "⚠️ Cell-optimisation filters are unavailable in this ASE "
                        "install — only atomic positions will be relaxed.")

                if _fix_sym:
                    _sym_struct = None
                    try:
                        _structs = st.session_state.get("structures", {})
                        if _structs:
                            _sym_atoms = next(iter(_structs.values()))
                            from ase.spacegroup.symmetrize import check_symmetry as _chk
                            if not hasattr(_sym_atoms, "get_positions"):
                                from pymatgen.io.ase import AseAtomsAdaptor
                                _sym_atoms = AseAtomsAdaptor().get_atoms(_sym_atoms)
                            _sym_struct = spg_label(_chk(
                                _sym_atoms,
                                symprec=float(phonon_params["pre_relax_symprec"]),
                                verbose=False))
                    except Exception:
                        _sym_struct = None
                    if _sym_struct:
                        st.caption(f"At this tolerance the first loaded structure is "
                                   f"detected as **{_sym_struct}** — this is what "
                                   f"would be held fixed.")


            st.write("### ⚖️ Stability tolerance")
            phonon_params["imaginary_mode_tol_mev"] = st.number_input(
                "Imaginary mode tolerance (meV)",
                min_value=-10.0, max_value=0.0, value=_pg('imaginary_mode_tol_mev', -0.1), step=0.05, format="%.2f",
                help="Modes more negative than this value are counted as genuinely imaginary. "
                     "Small negatives between this threshold and 0 are treated as numerical noise "
                     "and the structure is still reported as dynamically stable.")

            st.write("### 🔣 Mode symmetry at Γ (irreps)")
            calc_gamma_irreps = st.checkbox(
                "Assign irreducible representations to phonon modes at Γ",
                value=_pg('calc_gamma_irreps', False),
                help="When enabled, the standalone Python script will instantiate "
                     "`phonopy.phonon.irreps.IrReps(...)` directly on the dynamical "
                     "matrix and write two files into the per-structure results folder:\n\n"
                     "• `gamma_irreps.txt` — human-readable table (Mulliken symbols, "
                     "frequencies, degeneracies)\n"
                     "• `gamma_irreps.yaml` — machine-readable YAML with the same info\n\n"
                     "Frequencies in both files are written in the unit chosen above "
                     "under **Frequency units for saved plots** (THz, meV, or cm⁻¹).\n\n"
                     "The phonon calculation itself uses the structure exactly as "
                     "provided (phonopy's default tight symprec) — the tolerance below "
                     "is applied **only** when IrReps recognises the point group for "
                     "irrep labelling, so it can label modes of a slightly-distorted "
                     "tetragonal/hexagonal cell without changing the underlying force "
                     "constants.")
            phonon_params["calc_gamma_irreps"] = calc_gamma_irreps

            if calc_gamma_irreps:
                col_ir1, col_ir2 = st.columns(2)
                with col_ir1:
                    phonon_params["irreps_symprec"] = st.number_input(
                        "Irreps symmetry tolerance (Å)",
                        min_value=1e-7, max_value=1.0, value=1e-3, step=1e-4,
                        format="%.5f",
                        help="Loosened distance tolerance passed to `IrReps(symprec=...)` "
                             "in the standalone script — controls only how the point "
                             "group is recognised for irrep assignment.\n\n"
                             "The `Phonopy(...)` constructor keeps the default tight "
                             "1e-5 Å symprec, so the structure is used as-is for "
                             "displacements and force constants — no symmetry-driven "
                             "refinement happens.\n\n"
                             "Typical values: 1e-3 Å for clean MLIP geometries, 1e-2 – "
                             "0.1 Å for cells whose ideal symmetry was broken by "
                             "relaxation noise or anisotropic strain.")
                with col_ir2:
                    phonon_params["irreps_degeneracy_tolerance"] = st.number_input(
                        "Degeneracy tolerance (THz)",
                        min_value=1e-5, max_value=1e-1, value=1e-3, step=1e-4,
                        format="%.5f",
                        help="Modes whose frequencies differ by less than this are "
                             "treated as degenerate when matching them to point-group "
                             "irreps. Phonopy default is 1e-4 THz; 1e-3 THz is a more "
                             "forgiving value that handles small numerical noise from "
                             "MLIP gradients.")
            else:
                phonon_params["irreps_symprec"] = 1e-3
                phonon_params["irreps_degeneracy_tolerance"] = 1e-3

            with st.expander("📋 Full parameter summary", expanded=False):
                st.json({k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in phonon_params.items()
                         if k != "manual_kpath"})
                if phonon_params.get("manual_kpath"):
                    st.write(f"Manual k-path: {len(phonon_params['manual_kpath'])} segment(s)")

            _PHONON_PERSIST_KEYS = [
                'auto_supercell', 'target_supercell_length', 'displacement_distance',
                'temperature', 'use_auto_kpath', 'npoints_per_segment', 'kpath_convention',
                'plot_freq_unit', 'pre_relax', 'pre_relax_optimizer', 'pre_relax_fmax',
                'pre_relax_steps', 'pre_relax_lattice_mode',
                'pre_relax_fix_symmetry', 'pre_relax_symprec', 'imaginary_mode_tol_mev',
                'calc_gamma_irreps', 'resume_from_cache',
            ]
            if st.button("💾 Save Phonon Settings as Default", key="save_phonon_defaults",
                         disabled=ONLINE_MODE):
                persisted = {k: phonon_params[k] for k in _PHONON_PERSIST_KEYS if k in phonon_params}
                st.session_state.default_settings['phonon_calculation'] = persisted
                if save_default_settings(st.session_state.default_settings):
                    st.toast("✅ Phonon settings saved as default!")
                else:
                    st.toast("❌ Failed to save phonon settings")

        elif calc_type == "Elastic Properties":
            if not ELASTIC_AVAILABLE:
                st.error(
                    "⚠️ `ase.utils.eos` or `ase.build` not found. Elastic calculations require a full ASE installation.")
                st.stop()
            st.subheader("Elastic Properties Parameters")

            elastic_params['strain_magnitude'] = st.number_input(
                "Strain Magnitude (e.g., 0.01 for 1%)",
                min_value=0.001, max_value=0.1, value=0.01, step=0.001, format="%.3f"
            )
            elastic_params['density'] = None

            st.markdown("---")
            st.subheader("🔧 Pre-Optimization Before Elastic Calculation")

            elastic_params['pre_optimize'] = st.checkbox(
                "Perform geometry optimization before elastic calculation",
                value=True,
                help="Recommended: ensures residual forces are minimized before straining the cell."
            )
            if elastic_params['pre_optimize']:
                col_eo1, col_eo2, col_eo3 = st.columns(3)
                with col_eo1:
                    elastic_params['pre_opt_optimizer'] = st.selectbox(
                        "Optimizer",
                        ["LBFGS", "FIRE", "FIRE2", "BFGS", "BFGSLineSearch (QuasiNewton)",
                         "LBFGSLineSearch", "MDMin", "SciPyFminBFGS", "SciPyFminCG"],
                        index=0,
                        help="LBFGS is fast and reliable for most structures."
                    )
                with col_eo2:
                    elastic_params['pre_opt_fmax'] = st.number_input(
                        "Force convergence (eV/Å)",
                        min_value=0.0001, max_value=1.0, value=0.01,
                        step=0.001, format="%.4f",
                        help="Stop pre-optimization when max atomic force is below this value."
                    )
                with col_eo3:
                    elastic_params['pre_opt_steps'] = st.number_input(
                        "Max steps",
                        min_value=1, max_value=2000, value=400, step=50,
                        help="Hard cap on pre-optimization steps."
                    )

                _elastic_lat_label = st.selectbox(
                    "What to optimize",
                    options=list(LATTICE_OPT_LABELS.keys()),
                    index=0,
                    help="Atomic positions only keeps the cell fixed (the original "
                         "cell becomes the equilibrium reference for straining). The "
                         "lattice options also relax the cell first — either the "
                         "a, b, c lengths (angles fixed) or the full cell including "
                         "angles — so strains are applied around a fully relaxed cell.",
                    key="elastic_pre_opt_lattice",
                )
                elastic_params['pre_opt_lattice_mode'] = LATTICE_OPT_LABELS[_elastic_lat_label]

                if (elastic_params['pre_opt_lattice_mode'] != "none"
                        and not CELL_OPT_AVAILABLE):
                    st.warning(
                        "⚠️ Cell-optimization filters are unavailable in this ASE "
                        "install — only atomic positions will be relaxed.")

                st.info(
                    f"Pre-optimization: **{elastic_params['pre_opt_optimizer']}**, "
                    f"fmax = **{elastic_params['pre_opt_fmax']} eV/Å**, "
                    f"max **{elastic_params['pre_opt_steps']} steps**, "
                    f"relaxing **{_elastic_lat_label.lower()}**"
                )
            else:
                elastic_params['pre_opt_optimizer'] = 'LBFGS'
                elastic_params['pre_opt_fmax'] = 0.01
                elastic_params['pre_opt_steps'] = 0
                elastic_params['pre_opt_lattice_mode'] = 'none'
                st.warning(
                    "⚠️ Skipping pre-optimization. Make sure your structure is already well-relaxed, "
                    "otherwise elastic constants may be inaccurate."
                )

            st.markdown("---")
            st.subheader("🔬 Ionic Relaxation After Each Deformation")

            col_ion1, col_ion2 = st.columns([1, 2])

            with col_ion1:
                elastic_params['ionic_relax_after_strain'] = st.checkbox(
                    "Relax ionic positions after each strain",
                    value=True,
                    help=(
                        "After straining the cell, re-optimize atomic positions "
                        "before reading the stress. Critical for multi-atom and "
                        "low-symmetry (P1/triclinic) structures. Increases "
                        "computation time by ~(steps × 12 strains)."
                    )
                )

            if elastic_params['ionic_relax_after_strain']:
                with col_ion2:
                    col_r1, col_r2, col_r3 = st.columns(3)
                    with col_r1:
                        elastic_params['ionic_relax_fmax'] = st.number_input(
                            "Force convergence (eV/Å)",
                            min_value=0.0001, max_value=0.5,
                            value=0.01, step=0.001, format="%.4f",
                            help="Stop ionic relaxation when max force is below this"
                        )
                    with col_r2:
                        elastic_params['ionic_relax_steps'] = st.number_input(
                            "Max ionic relax steps",
                            min_value=1, max_value=500,
                            value=50, step=10,
                            help="Hard cap on steps per deformation"
                        )
                    with col_r3:
                        elastic_params['ionic_relax_optimizer'] = st.selectbox(
                            "Optimizer",
                            ["LBFGS", "FIRE", "FIRE2", "BFGS"],
                            index=0,
                            help="LBFGS is fastest for most cases"
                        )
                st.info(
                    f"ℹ️ Each of the 12 deformed structures (6 strains × ±δ) will be "
                    f"relaxed up to {elastic_params['ionic_relax_steps']} steps "
                    f"before stress is read. Recommended for multi-atom / P1 cells."
                )
            else:
                elastic_params['ionic_relax_fmax'] = 0.01
                elastic_params['ionic_relax_steps'] = 0
                elastic_params['ionic_relax_optimizer'] = 'LBFGS'
                st.warning(
                    "⚠️ Skipping ionic relaxation. Results may be inaccurate for "
                    "multi-atom or low-symmetry structures."
                )

            st.markdown("---")
            st.subheader("📐 Strain Sampling")

            use_multi_strain = st.checkbox(
                "Use multiple strain magnitudes + linear fit (recommended)",
                value=True,
                help=(
                    "Apply 4 strain magnitudes per component and fit stress vs strain "
                    "linearly. More accurate than "
                    "a single central difference."
                )
            )
            elastic_params['use_multi_strain'] = use_multi_strain

            if use_multi_strain:
                col_s1, col_s2 = st.columns(2)
                with col_s1:
                    max_delta = st.number_input(
                        "Max strain magnitude",
                        min_value=0.001, max_value=0.05,
                        value=0.01, step=0.001, format="%.3f",
                        help="Will use ±max and ±max/2, e.g. ±0.01 and ±0.005"
                    )
                    elastic_params['strain_magnitude'] = max_delta
                    # Current
                    elastic_params['strain_magnitudes'] = [
                        -max_delta, -max_delta / 2, 0.0, +max_delta / 2, +max_delta
                    ]
                with col_s2:
                    st.info(
                        f"Strain values: {-max_delta:.3f}, {-max_delta / 2:.4f}, 0.0000, "
                        f"{+max_delta / 2:.4f}, {+max_delta:.3f}\n\n"
                        f"Total deformed structures: 6 components × 5 magnitudes = **30**"
                    )
            else:
                elastic_params['strain_magnitudes'] = None  # signals central diff only
                st.info("Single central difference: 6 × 2 = 12 deformed structures")



            save_trajectory = True



    else:
        st.info("Upload structure files to begin")
with tab_st:
    if st.session_state.structures_locked:
        pass
    else:
        st.markdown(
                    """
                    <div style="
                      background-color: #e8f4fd;
                      border-left: 6px solid #2196f3;
                      padding: 15px;
                      border-radius: 8px;
                      font-family: Arial, sans-serif;
                      color: #0d47a1;
                      max-width: 800px;
                      margin: 10px 0;
                    ">
                      <strong>ℹ️ Info:</strong> Please upload at least one crystal structure file 
                      (<code>.cif</code>, <code>.poscar / .vasp / POSCAR</code>, <code>extended .xyz</code>, <code>.lmp</code>)..
                    </div>
                    """,
                    unsafe_allow_html=True
                )
    external_only = calc_type in [
        "Finite-T Elastic Properties",
        "NEB Calculation",
        "Virtual Tensile Test",
        "Ion Implantation",
        "Energy Grid Scan",
        "Selected postprocessing scripts",
    ]

    if external_only:
        # Per-type label for the script-generation button referenced in step 4.
        _generate_button_label = {
            "Molecular Dynamics":             "📝 Generate MD Python Script",
            "Finite-T Elastic Properties":    "📝 Generate Finite-T Elastic Python Script",
            "NEB Calculation":                "📝 Generate Standalone NEB Script",
            "Virtual Tensile Test":           "📝 Generate Tensile Test Python Script",
            "Ion Implantation":               "📝 Generate Ion Implantation Python Script",
            "Energy Grid Scan":               "📝 Generate Energy Grid Scan Script",
            "Selected postprocessing scripts":
                "📝 Generate XRD Trajectory Script / Generate Average Structure Script",
        }.get(calc_type, "📝 Generate Python Script")

        # Where in the first tab the user finds this calc type's panel.
        _section_hint = (
            "the **📝 Generate standalone script** tab inside the "
            f"**{calc_type}** panel"
            if calc_type in ("Energy Grid Scan", "Selected postprocessing scripts")
            else f"the **{calc_type}** section"
        )

        st.warning(
            f"⚠️ **{calc_type} cannot run inside this web interface.** "
            f"It must be executed as a standalone Python script in your terminal."
        )
        st.info(
            f"**How to run a {calc_type} calculation:**\n\n"
            f"1. Go to **📁 Structure Upload & Setup** (first tab)\n"
            f"2. Scroll down to {_section_hint}\n"
            f"3. Configure your parameters\n"
            f"4. Click **{_generate_button_label}**\n"
            f"5. Download the `.py` file, place your structures next to it, then run "
            f"`python your_script.py` in your terminal\n\n"
            f"💡 You can still use **👁️ Preview Core Code** below to inspect the calculation logic before generating."
        )

    # UMA is script-only for the whole app, whatever the calculation type is.
    if use_uma:
        st.info(
            f"`{selected_model}` is script-only. Configure the calculation as "
            f"usual, generate the script below, then run it in an environment "
            f"built from `requirements/requirements-uma.txt`. First run downloads the "
            f"checkpoint from [{uma_repo_id(model_size)}]"
            f"(https://huggingface.co/{uma_repo_id(model_size)}) — accept that "
            f"repo's licence first, or it returns 403."
        )

    if True:
        current_script_folder = os.getcwd()
        backup_folder = os.path.join(current_script_folder, "results_backup")
        if ONLINE_MODE:
            render_online_script_setup_info(selected_family, selected_model)
        else:
            st.info(
                f"💾 **Auto-backup**: Results (energies, lattice parameters, optimized structures) will be automatically saved to: `{backup_folder}`."
                "..")
        st.markdown("""
            <style>
            div.stButton > button[kind="primary"],
    div.stButton button[data-testid="stBaseButton-primary"] {
                background-color: #0099ff; color: white; font-size: 16px; font-weight: bold;
                padding: 0.5em 1em; border: none; border-radius: 5px; height: 3em; width: 100%;
            }
            div.stButton > button[kind="primary"]:active,
    div.stButton > button[kind="primary"]:focus,
    div.stButton button[data-testid="stBaseButton-primary"]:active,
    div.stButton button[data-testid="stBaseButton-primary"]:focus {
                background-color: #007acc !important; color: white !important; box-shadow: none !important;
            }

            div.stButton > button[kind="secondary"],
    div.stButton button[data-testid="stBaseButton-secondary"] {
                background-color: #dc3545; color: white; font-size: 16px; font-weight: bold;
                padding: 0.5em 1em; border: none; border-radius: 5px; height: 3em; width: 100%;
            }
            div.stButton > button[kind="secondary"]:active,
    div.stButton > button[kind="secondary"]:focus,
    div.stButton button[data-testid="stBaseButton-secondary"]:active,
    div.stButton button[data-testid="stBaseButton-secondary"]:focus {
                background-color: #c82333 !important; color: white !important; box-shadow: none !important;
            }

            div.stButton > button[kind="tertiary"],
    div.stButton button[data-testid="stBaseButton-tertiary"] {
                background-color: #6f42c1; color: white; font-size: 16px; font-weight: bold;
                padding: 0.5em 1em; border: none; border-radius: 5px; height: 3em; width: 100%;
            }
            div.stButton > button[kind="tertiary"]:active,
    div.stButton > button[kind="tertiary"]:focus,
    div.stButton button[data-testid="stBaseButton-tertiary"]:active,
    div.stButton button[data-testid="stBaseButton-tertiary"]:focus {
                background-color: #5a2d91 !important; color: white !important; box-shadow: none !important;
            }

            div[data-testid="stDataFrameContainer"] table td,
    div[data-testid="stDataFrame"] table td { font-size: 16px !important; }
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            [data-testid="stDecoration"] {display: none;}
            [data-testid="stToolbarActions"] {display: none;}
            [data-testid="stStatusWidget"] {display: none;}
            /* keep the sidebar open/close control usable */
            [data-testid="stSidebarCollapsedControl"] {visibility: visible !important; display: block !important;}
            [data-testid="collapsedControl"] {visibility: visible !important; display: block !important;}
    [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"]
        {visibility: visible !important; display: block !important;}
            </style>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            start_calc = st.button(
                "▶️ Start Batch Calculation"
                + (" (disabled in online version — compile locally)" if ONLINE_MODE else ""),
                type="primary",
                disabled=ONLINE_MODE or
                         external_only or
                         calc_type == "PET-MAD-DOS" or
                         use_uma or
                         not all_compatible or
                         st.session_state.calculation_running or
                         (calc_type != "NEB Calculation" and (
                                 len(st.session_state.structures) == 0 or not st.session_state.structures_locked)) or
                         (calc_type == "NEB Calculation" and (
                                 not st.session_state.get('neb_initial_structure') or
                                 not st.session_state.get('neb_final_structures'))),
            )

        with col2:
            but_script = st.button(
                "📝 Generate Python Script (automatically creates structures from the uploaded ones)"
                + (" — disabled online (no upload)" if ONLINE_MODE else ""),
                type="tertiary",
                # MD scripts come from the MD panel's own generator (first tab).
                disabled=ONLINE_MODE or external_only or calc_type == "Molecular Dynamics"
                         or len(st.session_state.structures) == 0,
            )

        with col3:
            but_local_script = st.button(
                "📂 Generate Python Script (Will use POSCAR/CIF files in the same folder where the script will be placed)",
                type="secondary",
                disabled=external_only or calc_type == "Molecular Dynamics",
            )
        if calc_type == "Molecular Dynamics":
            st.caption("📝 The standalone MD script is generated in the **Molecular Dynamics** "
                       "panel of the first tab (**Generate MD Python Script**).")

        if len(st.session_state.structures) > 0 and not st.session_state.structures_locked:
            st.warning("🔒 Please lock your structures before starting calculation to prevent accidental changes.")

        if st.button("👁️ Preview Core Code",
                     type="primary"):
            mace_cfg = st.session_state.get('mace_config', {})
            st.session_state.core_preview_code = generate_core_preview(
                calc_type=calc_type,
                selected_model=selected_model,
                model_size=model_size,
                device=device,
                dtype=dtype,
                thread_count=st.session_state.thread_count,
                optimization_params=optimization_params,
                phonon_params=phonon_params,
                elastic_params=elastic_params,
                md_params=md_params if calc_type == "Molecular Dynamics" else None,
                neb_params=neb_params if calc_type == "NEB Calculation" else None,
                tensile_params=tensile_params if calc_type == "Virtual Tensile Test" else None,
                finite_t_elastic_params=(finite_t_elastic_params
                                         if calc_type == "Finite-T Elastic Properties" else None),
                mace_head=mace_cfg.get('head'),
                mace_dispersion=mace_cfg.get('dispersion', False),
                mace_dispersion_xc=mace_cfg.get('dispersion_xc', 'pbe'),
                mace_enable_cueq=st.session_state.get('mace_config', {}).get('enable_cueq', False),
                sevennet_enable_cueq=st.session_state.get('sevennet_config', {}).get('enable_cueq', False),
                nequip_accel=st.session_state.get('nequip_config', {}).get('accel'),
                custom_mace_path=custom_mace_path if is_custom_mace else None,
                custom_upet_path=custom_upet_path if is_custom_upet else None,
                polar_settings=st.session_state.get('polar_settings'),
                custom_sevennet_path=custom_sevennet_path if is_custom_sevennet else None,
                custom_grace_path=custom_grace_path if is_custom_grace else None,
            )

        if st.session_state.get('core_preview_code'):
            with st.expander("👁️ Core Calculation Code Preview", expanded=True):
                st.caption(
                    "Minimal code reflecting your current settings — "
                    "copy into your own script or notebook. "
                    "Uses a placeholder input file."
                )
                st.code(st.session_state.core_preview_code, language='python')
                st.download_button(
                    label="💾 Download Snippet (.py)",
                    data=st.session_state.core_preview_code,
                    file_name=f"core_{calc_type.lower().replace(' ', '_')}.py",
                    mime="text/x-python",
                    key="download_core_preview",
                )

        if (but_script or but_local_script) and calc_type == "Birch-Murnaghan EOS":
            mace_config = st.session_state.get('mace_config', {})
            eos_script_content = generate_eos_script(
                eos_params,
                model_size=model_size,
                device=device,
                dtype=dtype,
                thread_count=st.session_state.get('thread_count', 4),
                selected_model_key=selected_model,
                mace_head=mace_config.get('head'),
                mace_dispersion=mace_config.get('dispersion', False),
                mace_dispersion_xc=mace_config.get('dispersion_xc', 'pbe'),
                mace_enable_cueq=st.session_state.get('mace_config', {}).get('enable_cueq', False),
                sevennet_enable_cueq=st.session_state.get('sevennet_config', {}).get('enable_cueq', False),
                nequip_accel=st.session_state.get('nequip_config', {}).get('accel'),
                custom_mace_path=custom_mace_path if is_custom_mace else None,
                custom_upet_path=custom_upet_path if is_custom_upet else None,
                polar_settings=st.session_state.get('polar_settings', {}),
                custom_sevennet_path=custom_sevennet_path if is_custom_sevennet else None,
                custom_grace_path=custom_grace_path if is_custom_grace else None,
            )
            st.download_button(
                label="💾 Download Birch–Murnaghan EOS Script",
                data=eos_script_content,
                file_name="run_birch_murnaghan_eos.py",
                mime="text/x-python",
                key="download_eos_generic_button",
                type='primary',
            )
            with st.expander("📋 Generated Birch–Murnaghan EOS Script", expanded=True):
                st.code(eos_script_content, language='python')
                st.info(
                    "**Usage:** place your structure files (`.cif`, `.vasp`, `POSCAR*`) "
                    "in the same folder as the script and run "
                    "`python run_birch_murnaghan_eos.py`. Per-structure results are "
                    "written to `eos_results/<basename>/`; with more than one structure "
                    "aggregate files (`eos_summary_all.csv`, `eos_statistics.txt` with "
                    "the average bulk modulus, and `bulk_modulus_by_structure.png`) are "
                    "written directly under `eos_results/`."
                )

        if (but_script or but_local_script) and calc_type == "PET-MAD-DOS":
            # Same script as the buttons below the PET-MAD-DOS settings; the first
            # button embeds the uploaded structures, the second uses local files.
            render_dos_script(
                generate_petmad_dos_script(
                    st.session_state.get('petmad_dos_params', {}),
                    thread_count=st.session_state.get('thread_count', 4),
                    structures=st.session_state.structures if but_script else None,
                ),
                embedded=bool(but_script),
            )

        if but_local_script and calc_type not in ("Birch-Murnaghan EOS", "PET-MAD-DOS"):
            substitutions_for_script = None
            ga_params_for_script = None

            if calc_type == "GA Structure Optimization":
                substitutions_for_script = st.session_state.get('substitutions', {})
                ga_params_for_script = st.session_state.get('ga_params', {})

                if not substitutions_for_script:
                    st.error("❌ No substitutions configured for GA optimization. Please configure substitutions first.")
                    st.stop()

                if not ga_params_for_script:
                    st.error("❌ No GA parameters configured. Please configure GA parameters first.")
                    st.stop()

            supercell_info = None
            if (hasattr(st.session_state, 'confirmed_supercell_structure') and
                    st.session_state.confirmed_supercell_structure and
                    hasattr(st.session_state, 'supercell_multipliers')):
                supercell_info = {
                    'enabled': True,
                    'multipliers': getattr(st.session_state, 'supercell_multipliers', [1, 1, 1])
                }

            thread_count = st.session_state.get('thread_count', 4)
            mace_config = st.session_state.get('mace_config', {})
            mace_head_for_script = mace_config.get('head')
            mace_dispersion_for_script = mace_config.get('dispersion', False)
            mace_dispersion_xc_for_script = mace_config.get('dispersion_xc', 'pbe')

            custom_mace_path_for_script = custom_mace_path if is_custom_mace else None
            if is_custom_mace and not custom_mace_path:
                st.info(
                    "ℹ️ No explicit MACE model path — the generated script will look for a "
                    "single `.model` file in its own folder at run time."
                )

            local_script_content = generate_python_script_local_files(
                calc_type=calc_type,
                model_size=model_size,
                device=device,
                dtype=dtype,
                optimization_params=optimization_params,
                phonon_params=phonon_params,
                elastic_params=elastic_params,
                calc_formation_energy=calculate_formation_energy_flag,
                selected_model_key=selected_model,
                substitutions=substitutions_for_script,
                ga_params=ga_params_for_script,
                supercell_info=supercell_info,
                thread_count=thread_count,
                mace_head=mace_head_for_script,
                mace_dispersion=mace_dispersion_for_script,
                mace_dispersion_xc=mace_dispersion_xc_for_script,
                mace_enable_cueq=st.session_state.get('mace_config', {}).get('enable_cueq', False),
                sevennet_enable_cueq=st.session_state.get('sevennet_config', {}).get('enable_cueq', False),
                nequip_accel=st.session_state.get('nequip_config', {}).get('accel'),
                custom_mace_path=custom_mace_path_for_script,
                custom_upet_path=custom_upet_path if is_custom_upet else None,
                polar_settings=st.session_state.get('polar_settings', {}),
                custom_sevennet_path=custom_sevennet_path if is_custom_sevennet else None,
                custom_grace_path=custom_grace_path if is_custom_grace else None,
            )

            local_script_key = f"local_script_{hash(local_script_content) % 10000}"

            if f"copied_{local_script_key}" not in st.session_state:
                st.session_state[f"copied_{local_script_key}"] = False

            st.download_button(
                label="💾 Download Local POSCAR Script",
                data=local_script_content,
                file_name="mace_local_calculation_script.py",
                mime="text/x-python",
                help="Download the Python script that reads local POSCAR files",
                type='primary'
            )

            with st.expander("📋 Generated Local POSCAR Script", expanded=True):
                st.code(local_script_content, language='python')

                st.info("""
                        **Usage Instructions:**
                        1. Save the script as `mace_local_calculation_script.py`
                        2. Place your POSCAR files in the same directory as the script
                        3. Install required packages: `pip install mace-torch ase pymatgen numpy pandas matplotlib`
                        4. Run: `python mace_local_calculation_script.py`

                        **Supported File Names:**
                        - Files starting with "POSCAR" or ending with ".vasp"
                        - Examples: `POSCAR`, `POSCAR_1`, `structure.vasp`, etc.

                        **Output Files:**
                        - `results_summary.txt` - Main results and energies
                        - `trajectory_*.xyz` - Optimization trajectories (if applicable)
                        - `optimized_structures/` - Final optimized structures (if applicable)
                        - `phonon_data_*.json` - Phonon results (if applicable)
                        - `elastic_data_*.json` - Elastic properties (if applicable)
                        - Various plots and visualizations
                        """)

        if but_script and calc_type not in ("Birch-Murnaghan EOS", "PET-MAD-DOS"):
            substitutions_for_script = None
            ga_params_for_script = None

            if calc_type == "GA Structure Optimization":
                substitutions_for_script = st.session_state.get('substitutions', {})
                ga_params_for_script = st.session_state.get('ga_params', {})

                if not substitutions_for_script:
                    st.error("❌ No substitutions configured for GA optimization. Please configure substitutions first.")
                    st.stop()

                if not ga_params_for_script:
                    st.error("❌ No GA parameters configured. Please configure GA parameters first.")
                    st.stop()

            supercell_info = None
            if (hasattr(st.session_state, 'confirmed_supercell_structure') and
                    st.session_state.confirmed_supercell_structure and
                    hasattr(st.session_state, 'supercell_multipliers')):
                supercell_info = {
                    'enabled': True,
                    'multipliers': getattr(st.session_state, 'supercell_multipliers', [1, 1, 1])
                }

            thread_count = st.session_state.get('thread_count', 4)

            mace_config = st.session_state.get('mace_config', {})
            mace_head_for_script = mace_config.get('head')
            mace_dispersion_for_script = mace_config.get('dispersion', False)
            mace_dispersion_xc_for_script = mace_config.get('dispersion_xc', 'pbe')

            script_content = generate_python_script(
                structures=st.session_state.structures,
                calc_type=calc_type,
                model_size=model_size,
                device=device,
                dtype=dtype,
                optimization_params=optimization_params,
                phonon_params=phonon_params,
                elastic_params=elastic_params,
                calc_formation_energy=calculate_formation_energy_flag,
                selected_model_key=selected_model,
                substitutions=substitutions_for_script,
                ga_params=ga_params_for_script,
                supercell_info=supercell_info,
                thread_count=thread_count,
                mace_head=mace_head_for_script,
                mace_dispersion=mace_dispersion_for_script,
                mace_dispersion_xc=mace_dispersion_xc_for_script,
                mace_enable_cueq=st.session_state.get('mace_config', {}).get('enable_cueq', False),
                sevennet_enable_cueq=st.session_state.get('sevennet_config', {}).get('enable_cueq', False),
                nequip_accel=st.session_state.get('nequip_config', {}).get('accel'),
                #custom_mace_path=custom_mace_path_for_script,
                custom_upet_path=custom_upet_path if is_custom_upet else None,
                polar_settings=st.session_state.get('polar_settings', {}),
                custom_sevennet_path=custom_sevennet_path if is_custom_sevennet else None,
                custom_grace_path=custom_grace_path if is_custom_grace else None,
            )

            script_key = f"script_{hash(script_content) % 10000}"

            if f"copied_{script_key}" not in st.session_state:
                st.session_state[f"copied_{script_key}"] = False

            st.download_button(
                label="💾 Download Script",
                data=script_content,
                file_name="mace_calculation_script.py",
                mime="text/x-python",
                help="Download the Python script file", type='primary'
            )

            with st.expander("📋 Generated Python Script", expanded=True):
                st.code(script_content, language='python')

                st.info("""
                        **Usage Instructions:**
                        1. Save the script as `mace_calculation_script.py`
                        2. Place your POSCAR files in the same directory
                        3. Install required packages: `pip install mace-torch ase pymatgen numpy`
                        4. Run: `python mace_calculation_script.py`

                        **Output Files:**
                        - `results_summary.txt` - Main results and energies
                        - `trajectory_*.xyz` - Optimization trajectories (if applicable)
                        - `optimized_structures/` - Final optimized structures (if applicable)
                        - `phonon_data_*.json` - Phonon results (if applicable)
                        - `elastic_data_*.json` - Elastic properties (if applicable)
                        """)
        if start_calc:
            st.session_state.calculation_running = True
            st.session_state.log_messages = []
            st.session_state.results = []
            st.session_state.current_structure_progress = {}
            st.session_state.current_optimization_info = {}
            st.session_state.optimization_steps = {}
            st.session_state.optimization_trajectories = {}
            st.session_state.stop_event.clear()
            st.session_state.last_update_time = 0

            current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_filename = f"results_{current_time}.txt"
            st.session_state.results_backup_file = os.path.join("results_backup", backup_filename)

            if calc_type == "GA Structure Optimization":
                if hasattr(st.session_state, 'ga_base_structure') and st.session_state.ga_base_structure:
                    first_structure_name = list(st.session_state.structures.keys())[0]
                    st.session_state.structures[first_structure_name] = st.session_state.ga_base_structure

            substitutions = st.session_state.get('substitutions', {})
            ga_params = st.session_state.get('ga_params', {})

            if calc_type == "NEB Calculation":
                structures_to_pass = {}
                neb_initial_to_pass = st.session_state.get('neb_initial_structure')
                neb_finals_to_pass = st.session_state.get('neb_final_structures', {})

                st.write(
                    f"DEBUG: Passing to thread - initial={neb_initial_to_pass is not None}, finals={len(neb_finals_to_pass)}")
            else:
                structures_to_pass = st.session_state.structures
                neb_initial_to_pass = None
                neb_finals_to_pass = None

            thread = threading.Thread(
                target=run_mace_calculation,
                args=(structures_to_pass, calc_type, model_size, device, optimization_params,
                      phonon_params, elastic_params, calculate_formation_energy_flag, st.session_state.log_queue,
                      st.session_state.stop_event, substitutions, ga_params, neb_initial_to_pass,
                      neb_finals_to_pass, mace_head, mace_dispersion, mace_dispersion_xc,
                      custom_upet_path,st.session_state.get('polar_settings', {}), eos_params,
                      custom_sevennet_path if is_custom_sevennet else None,
                      custom_grace_path if is_custom_grace else None,
                      custom_mace_path if is_custom_mace else None,
                      st.session_state.get('mace_config', {}).get('enable_cueq', False),
                      st.session_state.get('sevennet_config', {}).get('enable_cueq', False),
                      st.session_state.get('nequip_config', {}).get('accel'),),
                # A frozen copy: settings edited while MD runs do not leak into
                # the structures that are still queued.
                kwargs={'md_params': (copy.deepcopy(md_params)
                                      if calc_type == "Molecular Dynamics" else None),
                        'use_turbomace': bool(st.session_state.get('mace_config', {}).get('turbomace'))},
            )
            thread.start()
            st.rerun()

    else:
        st.info("**Upload** or **Lock** structure files to begin")
with st.sidebar:
    if MACE_IMPORT_METHOD == "mace_mp":
        st.info("Using mace_mp - models downloaded automatically")
with tab2:
    st.header("Calculation Console")

    if st.session_state.calculation_running:
        st.info("🔄 Calculation in progress...")

        if st.button("🛑 Stop Calculation (the current structure will still finish)", key="console_stop"):
            st.session_state.stop_event.set()

    has_new_messages = False
    message_count = 0
    max_messages_per_cycle = 10

    while not st.session_state.log_queue.empty() and message_count < max_messages_per_cycle:
        has_new_messages = True
        message_count += 1
        message = st.session_state.log_queue.get()

        if isinstance(message, dict):
            if message.get('type') == 'total_start_time':
                st.session_state.total_calculation_start_time = message['start_time']
            elif message.get('type') == 'structure_start_time':
                st.session_state.structure_start_times[message['structure']] = message['start_time']
            elif message.get('type') == 'structure_end_time':
                structure_name = message['structure']
                if structure_name in st.session_state.structure_start_times:
                    start_time = st.session_state.structure_start_times[structure_name]
                    duration = message['duration']

                    st.session_state.computation_times[structure_name] = {
                        'start_time': start_time,
                        'end_time': message['end_time'],
                        'duration': duration,
                        'calc_type': message['calc_type'],
                        'failed': message.get('failed', False),
                        'human_duration': format_duration(duration)
                    }
            if message.get('type') == 'progress':
                progress = message['current'] / message['total'] if message['total'] > 0 else 0
                st.session_state.current_structure_progress = {
                    'progress': progress,
                    'text': f"Processing: {message['name']} ({message['current'] + 1}/{message['total']})",
                    'current': message['current'],
                    'total': message['total'],
                    'name': message['name']
                }
            elif message.get('type') == 'opt_start':
                st.session_state.current_optimization_info = {
                    'structure': message['structure'],
                    'max_steps': message['max_steps'],
                    'current_step': 0,
                    'fmax': message['fmax'],
                    'ediff': message.get('ediff', 1e-4),
                    'optimization_type': message.get('optimization_type', 'Both atoms and cell'),
                    'stress_threshold': message.get('stress_threshold', 0.1),
                    'is_optimizing': True
                }
            elif message.get('type') == 'ga_combination_start':
                st.session_state.current_ga_combination = {
                    'combination_idx': message['combination_idx'],
                    'total_combinations': message['total_combinations'],
                    'combination_name': message['combination_name'],
                    'combination_substitutions': message['combination_substitutions']
                }
            elif message.get('type') == 'md_step':
                structure_name = message['structure']
                st.session_state.current_md_info = {
                    'structure': structure_name,
                    'step': message['step'],
                    'total_steps': message['total_steps'],
                    'progress': message['progress'],
                    'potential_energy': message['potential_energy'],
                    'kinetic_energy': message['kinetic_energy'],
                    'total_energy': message['total_energy'],
                    'temperature': message['temperature'],
                    'pressure': message.get('pressure'),
                    'avg_time_per_step': message.get('avg_time_per_step', 0),
                    'estimated_remaining_time': message.get('estimated_remaining_time'),
                    'elapsed_time': message.get('elapsed_time', 0)
                }
            elif message.get('type') == 'tensile_step':
                structure_name = message['structure']
                st.session_state.current_tensile_info = {
                    'structure': structure_name,
                    'step': message['step'],
                    'total_steps': message.get('total_steps', 0),
                    'strain_percent': message['strain_percent'],
                    'stress_GPa': message['stress_GPa'],
                    'temperature': message['temperature'],
                    'energy': message['energy'],
                    'avg_step_time': message.get('avg_step_time', 0),
                    'estimated_remaining_time': message.get('estimated_remaining_time'),
                    'elapsed_time': message.get('elapsed_time', 0)
                }
            elif message.get('type') == 'ga_progress':
                current_time = time.time()
                if current_time - st.session_state.last_ga_progress_update > 0.1:
                    st.session_state.ga_progress_info = {
                        'run_id': message['run_id'],
                        'generation': message['generation'],
                        'current_structure': message['current_structure'],
                        'total_structures': message['total_structures'],
                        'phase': message['phase']
                    }
                    st.session_state.last_ga_progress_update = current_time
            elif message.get('type') == 'reset_ga_progress':
                st.session_state.ga_progress_info = {}
                st.session_state.ga_structure_timings = []
                st.session_state.last_ga_progress_update = 0
            elif message.get('type') == 'ga_structure_timing':
                st.session_state.ga_structure_timings.append({
                    'run_id': message['run_id'],
                    'duration': message['duration'],
                    'energy': message['energy'],
                    'timestamp': time.time()
                })

                # Keep only recent timings (last 20 for averaging)
                if len(st.session_state.ga_structure_timings) > 20:
                    st.session_state.ga_structure_timings = st.session_state.ga_structure_timings[-20:]

            elif message.get('type') == 'opt_step':
                structure_name = message['structure']
                if structure_name not in st.session_state.optimization_steps:
                    st.session_state.optimization_steps[structure_name] = []
                st.session_state.optimization_steps[structure_name].append({
                    'step': message['step'],
                    'energy': message['energy'],
                    'max_force': message['max_force'],
                    'max_stress': message.get('max_stress', 0.0),
                    'energy_change': message.get('energy_change', 0)
                })
                if st.session_state.current_optimization_info.get('structure') == structure_name:
                    st.session_state.current_optimization_info.update({
                        'current_step': message['step'],
                        'current_energy': message['energy'],
                        'current_max_force': message['max_force'],
                        'current_max_stress': message.get('max_stress', 0.0),
                        'current_energy_change': message.get('energy_change', 0),
                        'avg_step_time': message.get('avg_step_time', 0),
                        'estimated_remaining_time': message.get('estimated_remaining_time'),
                        'total_estimated_time': message.get('total_estimated_time'),
                        'elapsed_time': message.get('elapsed_time', 0)
                    })
            elif message.get('type') == 'opt_complete':
                st.session_state.current_optimization_info = {}
            elif message.get('type') == 'trajectory_step':
                structure_name = message['structure']
                if structure_name not in st.session_state.optimization_trajectories:
                    st.session_state.optimization_trajectories[structure_name] = []
                st.session_state.optimization_trajectories[structure_name].append(message['trajectory_data'])
            elif message.get('type') == 'complete_trajectory':
                st.session_state.optimization_trajectories[message['structure']] = message['trajectory']
            elif message.get('type') == 'result':
                if message.get('md_results'):
                    md_data = message['md_results']
                    if md_data['success'] and md_data.get('trajectory_data'):
                        st.session_state.md_trajectories[message['name']] = md_data
                st.session_state.results.append(message)
                if st.session_state.results_backup_file:
                    append_to_backup_file(message, st.session_state.results_backup_file)
                    backup_dir = os.path.dirname(st.session_state.results_backup_file)
                    save_optimized_structure_backup(message, backup_dir)

        elif message == "CALCULATION_FINISHED":
            st.session_state.calculation_running = False
            st.session_state.current_structure_progress = {}
            st.session_state.current_optimization_info = {}
            st.success("✅ All calculations completed!")

            st.rerun()
        else:
            st.session_state.log_messages.append(str(message))

    if st.session_state.calculation_running and calc_type == "GA Structure Optimization":
        if st.session_state.ga_progress_info:
            ga_info = st.session_state.ga_progress_info
            ga_params = st.session_state.get('ga_params', {})

            current_run = ga_info['run_id'] + 1
            total_runs = ga_params.get('num_runs', 1)
            current_generation = ga_info['generation']
            max_generations = ga_params.get('max_generations', 100)
            current_structure = ga_info['current_structure']
            total_structures = ga_info['total_structures']

            # Show current combination info if available
            combination_info = ""
            if 'current_ga_combination' in st.session_state:
                combo_info = st.session_state.current_ga_combination
                combo_idx = combo_info['combination_idx']
                total_combos = combo_info['total_combinations']
                combo_name = combo_info['combination_name']
                combination_info = f" | Combination: {combo_name} ({combo_idx + 1}/{total_combos})"

            if len(st.session_state.ga_structure_timings) >= 5:
                recent_timings = st.session_state.ga_structure_timings[-5:]
                avg_time_per_structure = np.mean([t['duration'] for t in recent_timings])

                remaining_structures_this_gen = max(0, total_structures - current_structure)
                remaining_generations = max(0, max_generations - current_generation)
                remaining_runs = max(0, total_runs - current_run)

                remaining_time_this_gen = remaining_structures_this_gen * avg_time_per_structure
                remaining_time_this_run = remaining_generations * total_structures * avg_time_per_structure
                remaining_time_other_runs = remaining_runs * max_generations * total_structures * avg_time_per_structure

                total_remaining_time = remaining_time_this_gen + remaining_time_this_run + remaining_time_other_runs


                def format_time(seconds):
                    if seconds < 60:
                        return f"{seconds:.0f}s"
                    elif seconds < 3600:
                        return f"{seconds / 60:.1f}m"
                    else:
                        return f"{seconds / 3600:.1f}h"
            else:
                avg_time_per_structure = 0
                total_remaining_time = 0

            st.markdown("### 🧬 Genetic Algorithm Progress")

            phase_text = "Initialization" if ga_info['phase'] == 'initialization' else "Evolution"
            progress_text = f"Run {current_run}/{total_runs} | Gen {current_generation}/{max_generations} | Structure {current_structure}/{total_structures}{combination_info}"

            if total_runs > 0 and max_generations > 0 and total_structures > 0:
                total_structures_overall = total_runs * max_generations * total_structures
                completed_structures = ((current_run - 1) * max_generations * total_structures +
                                        current_generation * total_structures + current_structure)
                overall_progress = min(1.0, completed_structures / total_structures_overall)
            else:
                overall_progress = 0.0

            st.progress(overall_progress, text=progress_text)

            col_ga1, col_ga2, col_ga3 = st.columns(3)

            with col_ga1:
                st.metric("Run", f"{current_run}/{total_runs}")

            with col_ga2:
                st.metric("Generation", f"{current_generation}/{max_generations}")

            with col_ga3:
                if total_remaining_time > 0:
                    st.metric("Est. Remaining", format_time(total_remaining_time))
                else:
                    st.metric("Est. Remaining", "Calculating...")

            # Show current combination details if in sweep mode
            if 'current_ga_combination' in st.session_state:
                combo_info = st.session_state.current_ga_combination
                st.info(f"🎯 Current concentration: {combo_info['combination_name']}")

                # Show substitution details
                substitution_details = []
                for elem, sub_info in combo_info['combination_substitutions'].items():
                    conc_pct = sub_info['concentration'] * 100
                    new_elem = sub_info['new_element']
                    if new_elem == 'VACANCY':
                        substitution_details.append(f"{elem}: {100 - conc_pct:.1f}% → {conc_pct:.1f}% vacant")
                    else:
                        substitution_details.append(f"{elem}: {100 - conc_pct:.1f}% → {new_elem}: {conc_pct:.1f}%")

                if substitution_details:
                    st.caption(" | ".join(substitution_details))

    elif st.session_state.calculation_running:
        if st.session_state.current_structure_progress:
            progress_data = st.session_state.current_structure_progress
            st.progress(progress_data['progress'], text=progress_data['text'])

        if st.session_state.current_optimization_info and st.session_state.current_optimization_info.get(
                'is_optimizing'):
            opt_info = st.session_state.current_optimization_info

            opt_progress = min(1.0, opt_info.get('current_step', 0) / opt_info['max_steps']) if opt_info[
                                                                                                    'max_steps'] > 0 else 0
            opt_text = f"Optimizing {opt_info['structure']}: Step {opt_info.get('current_step', 0)}/{opt_info['max_steps']}"

            if 'current_energy' in opt_info:
                opt_text += f" | Energy: {opt_info['current_energy']:.6f} eV"

            if 'current_max_force' in opt_info:
                opt_text += f" | Max Force: {opt_info['current_max_force']:.4f} eV/Å"

            if 'current_max_stress' in opt_info:
                opt_text += f" | Max Stress: {opt_info['current_max_stress']:.4f} GPa"

            if 'estimated_remaining_time' in opt_info and opt_info['estimated_remaining_time']:
                remaining_time = opt_info['estimated_remaining_time']
                if remaining_time < 60:
                    time_str = f"{remaining_time:.0f}s"
                elif remaining_time < 3600:
                    time_str = f"{remaining_time / 60:.1f}m"
                else:
                    time_str = f"{remaining_time / 3600:.1f}h"
                opt_text += f" | Est. remaining: {time_str}"

            if 'current_energy_change' in opt_info:
                opt_text += f" | ΔE: {opt_info['current_energy_change']:.2e} eV"

            st.progress(opt_progress, text=opt_text)

            if 'current_step' in opt_info and opt_info['current_step'] > 0:
                opt_type = opt_info.get('optimization_type', 'both')

                if opt_type == "Atoms only (fixed cell)":
                    col1, col2, col3, col4, col5 = st.columns(5)
                elif opt_type == "Cell only (fixed atoms)":
                    col1, col2, col3, col4, col5 = st.columns(5)
                else:
                    col1, col2, col3, col4, col5, col6 = st.columns(6)

                with col1:
                    st.metric("Current Step", f"{opt_info['current_step']}/{opt_info['max_steps']}")

                with col2:
                    if 'current_energy' in opt_info:
                        st.metric("Energy (eV)", f"{opt_info['current_energy']:.6f}")

                if opt_type in ["Atoms only (fixed cell)", "Both atoms and cell"]:
                    with col3:
                        if 'current_max_force' in opt_info:
                            force_converged = opt_info['current_max_force'] < opt_info['fmax']
                            st.metric("Max Force (eV/Å)", f"{opt_info['current_max_force']:.4f}",
                                      delta="✅ Converged" if force_converged else "❌ Not converged")

                if opt_type in ["Cell only (fixed atoms)", "Both atoms and cell"]:
                    stress_col = col3 if opt_type == "Cell only (fixed atoms)" else col4
                    with stress_col:
                        if 'current_max_stress' in opt_info:
                            stress_threshold = opt_info.get('stress_threshold', 0.1)
                            stress_converged = opt_info['current_max_stress'] < stress_threshold
                            st.metric("Max Stress (GPa)", f"{opt_info['current_max_stress']:.4f}",
                                      delta="✅ Converged" if stress_converged else "❌ Not converged")

                time_col = col4 if opt_type == "Atoms only (fixed cell)" else (
                    col4 if opt_type == "Cell only (fixed atoms)" else col5)
                with time_col:
                    if 'avg_step_time' in opt_info and opt_info['avg_step_time'] > 0:
                        st.metric("Avg Time/Step", f"{opt_info['avg_step_time']:.1f}s")

                remaining_time_col = col5 if opt_type in ["Atoms only (fixed cell)",
                                                          "Cell only (fixed atoms)"] else col6
                with remaining_time_col:
                    if 'estimated_remaining_time' in opt_info and opt_info['estimated_remaining_time']:
                        remaining_time = opt_info['estimated_remaining_time']
                        if remaining_time < 60:
                            time_display = f"{remaining_time:.0f}s"
                        elif remaining_time < 3600:
                            time_display = f"{remaining_time / 60:.1f}m"
                        else:
                            time_display = f"{remaining_time / 3600:.1f}h"

                        if remaining_time < 300:  # < 5 minutes
                            delta_color = "< less than, ✅ Soon"
                        elif remaining_time < 1800:  # < 30 minutes
                            delta_color = "less than, 🟡 Medium"
                        else:
                            delta_color = "less than, 🔴 Long"

                        st.metric("Est. Remaining", time_display, delta=delta_color)

                energy_col = col5 if opt_type == "Cell only (fixed atoms)" else (
                    col5 if opt_type == "Atoms only (fixed cell)" else col6)

                if opt_type == "Both atoms and cell" and 'estimated_remaining_time' in opt_info:
                    if 'current_energy_change' in opt_info:
                        st.markdown("---")
                        col_energy = st.columns(1)[0]
                        with col_energy:
                            energy_converged = opt_info['current_energy_change'] < opt_info['ediff']
                            st.metric("ΔE (eV)", f"{opt_info['current_energy_change']:.2e}",
                                      delta="✅ Converged" if energy_converged else "❌ Not converged")
                            st.info('ΔE is not convergence criterion, it is shown only for control.')
                else:
                    with energy_col:
                        if 'current_energy_change' in opt_info:
                            energy_converged = opt_info['current_energy_change'] < opt_info['ediff']
                            st.metric("ΔE (eV)", f"{opt_info['current_energy_change']:.2e}",
                                      delta="✅ Converged" if energy_converged else "❌ Not converged")

        elif calc_type == "Molecular Dynamics" and st.session_state.get('current_md_info'):
            md_info = st.session_state.current_md_info

            progress = md_info.get('progress', 0)
            progress_text = f"MD Simulation {md_info['structure']}: Step {md_info['step']}/{md_info['total_steps']}"

            st.progress(progress, text=progress_text)

            # Display MD metrics
            col_md1, col_md2, col_md3, col_md4 = st.columns(4)

            with col_md1:
                st.metric("Current Step", f"{md_info['step']}/{md_info['total_steps']}")

            with col_md2:
                st.metric("Temperature (K)", f"{md_info['temperature']:.1f}")

            with col_md3:
                st.metric("Total Energy (eV)", f"{md_info['total_energy']:.6f}")

            with col_md4:
                if md_info.get('pressure') is not None:
                    st.metric("Pressure (GPa)", f"{md_info['pressure']:.2f}")
                else:
                    st.metric("Kinetic Energy (eV)", f"{md_info['kinetic_energy']:.6f}")

            # Time estimates
            if md_info.get('estimated_remaining_time'):
                remaining_time = md_info['estimated_remaining_time']
                if remaining_time < 60:
                    time_str = f"{remaining_time:.0f}s"
                elif remaining_time < 3600:
                    time_str = f"{remaining_time / 60:.1f}m"
                else:
                    time_str = f"{remaining_time / 3600:.1f}h"
                st.info(f"Estimated remaining time: {time_str}")
        elif calc_type == "Virtual Tensile Test" and st.session_state.get('current_tensile_info'):
            tensile_info = st.session_state.current_tensile_info

            strain_percent = tensile_info['strain_percent']
            stress = tensile_info['stress_GPa']
            current_step = tensile_info['step']
            total_steps = tensile_info.get('total_steps', 0)

            if total_steps > 0:
                progress_value = min(1.0, current_step / total_steps)
                progress_text = (f"Tensile Test {tensile_info['structure']}: "
                                 f"Step {current_step:,}/{total_steps:,} | "
                                 f"Strain {strain_percent:.2f}%, Stress {stress:.2f} GPa")
            else:
                progress_value = min(1.0, strain_percent / 10.0)
                progress_text = f"Tensile Test {tensile_info['structure']}: Strain {strain_percent:.2f}%, Stress {stress:.2f} GPa"

            st.progress(progress_value, text=progress_text)

            col_t1, col_t2, col_t3, col_t4, col_t5, col_t6 = st.columns(6)

            with col_t1:
                if total_steps > 0:
                    st.metric("Step", f"{current_step:,}/{total_steps:,}")
                else:
                    st.metric("Strain", f"{strain_percent:.2f}%")

            with col_t2:
                st.metric("Strain", f"{strain_percent:.2f}%")

            with col_t3:
                st.metric("Stress", f"{stress:.2f} GPa")

            with col_t4:
                st.metric("Temperature", f"{tensile_info['temperature']:.1f} K")

            with col_t5:
                if tensile_info.get('avg_step_time', 0) > 0:
                    st.metric("Avg Time/Step", f"{tensile_info['avg_step_time']:.2f}s")

            with col_t6:
                if tensile_info.get('estimated_remaining_time'):
                    remaining = tensile_info['estimated_remaining_time']
                    if remaining < 60:
                        time_display = f"{remaining:.0f}s"
                    elif remaining < 3600:
                        time_display = f"{remaining / 60:.1f}m"
                    else:
                        time_display = f"{remaining / 3600:.1f}h"
                    st.metric("Est. Remaining", time_display)
    if st.session_state.log_messages:
        render_calculation_log(st.session_state.log_messages)

    if has_new_messages and st.session_state.calculation_running:
        time.sleep(0.5)
        st.rerun()


def get_atomic_concentrations_from_structure(structure):
    element_counts = {}
    total_atoms = len(structure)

    for site in structure:
        element = site.specie.symbol
        element_counts[element] = element_counts.get(element, 0) + 1

    concentrations = {}
    for element, count in element_counts.items():
        concentrations[element] = (count / total_atoms) * 100

    return concentrations


def render_md_results_tab(results):
    """Results of in-app Molecular Dynamics runs: summary, plots, downloads."""
    st.header("Molecular Dynamics Results")
    md_list = [r for r in results
               if r.get('calc_type') == 'Molecular Dynamics' and r.get('md_results')]
    if not md_list:
        st.info("No molecular dynamics results yet. Choose **Molecular Dynamics** as the "
                "calculation type and start the calculation.")
        return

    names = [r['name'] for r in md_list]
    sel = (st.selectbox("Structure", names, key="md_results_structure")
           if len(names) > 1 else names[0])
    res = next(r for r in md_list if r['name'] == sel)
    md = res['md_results']
    mp = md['md_params']
    ens = mp['ensemble']

    if md.get('stopped'):
        st.warning("⏹️ This run was stopped before the end; the results cover the "
                   "frames recorded up to that point.")
    pre_traj = md.get('pre_npt_trajectory_data') or []
    if pre_traj:
        st.caption(f"Preceded by an NPT pre-equilibration ({mp['pre_npt'].get('ensemble')}, "
                   f"{mp['pre_npt'].get('n_steps')} steps).")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Steps run", f"{md['total_steps_run']:,}")
    c2.metric("Simulated time (ps)", f"{md['simulation_time_ps']:.3f}")
    c3.metric("Final T (K)", f"{md['final_temperature']:.1f}")
    c4.metric("Final E_pot (eV)", f"{md['final_energy']:.4f}")
    c5.metric("Final P (GPa)",
              f"{md['final_pressure']:.3f}" if md.get('final_pressure') is not None else "—")
    st.caption(f"{ens} · T = {mp['temperature']} K · Δt = {mp['timestep']} fs · "
               f"wall time {md['elapsed_time_seconds']:.1f} s · frames stored every "
               f"{mp.get('traj_interval', 100)} steps")

    traj = md.get('trajectory_data') or []
    if len(traj) < 2:
        st.info("Fewer than two trajectory frames were stored, so there is nothing to "
                "plot. Lower the trajectory save interval for shorter runs.")
    else:
        fig_main, fig_p, fig_cons = create_md_analysis_plots(traj, mp)
        for i, fig in enumerate((fig_main, fig_p, fig_cons)):
            if fig is not None:
                st.plotly_chart(fig, width="stretch", key=f"md_fig_{sel}_{i}")
        if "NPT" in ens:
            fig_npt = create_npt_analysis_plots(traj, mp)
            if fig_npt is not None:
                st.plotly_chart(fig_npt, width="stretch", key=f"md_fig_npt_{sel}")
    if len(pre_traj) >= 2:
        with st.expander("NPT pre-equilibration stage"):
            pre_fig = create_npt_analysis_plots(pre_traj, mp)
            if pre_fig is not None:
                st.plotly_chart(pre_fig, width="stretch", key=f"md_fig_pre_{sel}")

    base = os.path.splitext(sel)[0]
    d1, d2, d3 = st.columns(3)
    if traj:
        xyz = create_md_trajectory_xyz(traj, sel, mp, md.get('symbols'))
        d1.download_button("📥 Trajectory (.xyz)", xyz, file_name=f"md_{base}.xyz",
                           mime="text/plain", key=f"md_dl_xyz_{sel}")
    export_src = dict(md, md_params={k: v for k, v in mp.items() if k != 'fairchem_key'})
    summary = export_md_results(export_src, sel)
    if summary:
        d2.download_button("📥 Summary (.json)", summary, file_name=f"md_{base}_summary.json",
                           mime="application/json", key=f"md_dl_json_{sel}")
    try:
        from io import StringIO
        buf = StringIO()
        write(buf, md['final_atoms'], format='vasp', direct=True)
        d3.download_button("📥 Final structure (POSCAR)", buf.getvalue(),
                           file_name=f"md_{base}_final.vasp", mime="text/plain",
                           key=f"md_dl_poscar_{sel}")
    except Exception as e:
        d3.caption(f"Final structure not available: {e}")


with tab3:
    st.header("Results & Analysis")
    if st.session_state.results:
        results_tab1, results_tab2, results_tab3, results_tab4, results_tab_eos, results_tab6, results_NEB, results_MD, results_tab5, = st.tabs(["📊 Energies",
                                                                                                       "🔧 Geometry Optimization Details",
                                                                                                       "Elastic properties",
                                                                                                       "Phonons",
                                                                                                       "📈 Birch-Murnaghan EOS",

                                                                                                       "🧬 GA Optimization",
                                                                                                       "NEB Calculations",
                                                                                                       "🌡️ Molecular Dynamics",
                                                                                                       "⏱️ Computation times"])
    else:
        st.info("Please start some calculation first.")

    if st.session_state.results:

        with results_MD:
            render_md_results_tab(st.session_state.results)

        with results_NEB:
            st.header("NEB Calculation Results")

            neb_results_list = [r for r in st.session_state.results if
                                r['calc_type'] == 'NEB Calculation' and r.get('neb_results')]

            if neb_results_list:
                st.subheader("Diffusion Barrier Analysis")

                all_neb_results = {r['name']: r['neb_results'] for r in neb_results_list
                                   if r['neb_results']['success']}

                coord_type = st.radio(
                    "Reaction coordinate:",
                    ["Image Index", "Structural Distance"],
                    horizontal=True,
                    help="Display as image numbers or cumulative distance along the path"
                )

                use_distance = (coord_type == "Structural Distance")

                if len(all_neb_results) > 1:
                    plot_option = st.radio(
                        "Display mode:",
                        ["Combined Plot", "Individual Plots"],
                        horizontal=True,
                        key="neb_plot_option"
                    )

                    if plot_option == "Combined Plot":
                        fig_combined = create_combined_neb_plot(all_neb_results, use_distance=use_distance)
                        st.plotly_chart(fig_combined, width='stretch')
                    else:
                        for name, neb_result in all_neb_results.items():
                            with st.expander(f"{name}", expanded=True):
                                display_neb_results(neb_result, name, use_distance=use_distance)
                else:
                    for result in neb_results_list:
                        if result['neb_results']['success']:
                            display_neb_results(result['neb_results'], result['name'], use_distance=use_distance)

                st.subheader("Download Options")

                col_download_all = st.columns(1)[0]

                for result in neb_results_list:
                    if result['neb_results']['success']:
                        with st.expander(f"{result['name']}"):
                            col_d1, col_d2 = st.columns(2)

                            with col_d1:
                                xyz_content = create_neb_trajectory_xyz(
                                    result['neb_results']['trajectory_data'],
                                    result['name']
                                )
                                st.download_button(
                                    label="Download NEB Trajectory (XYZ)",
                                    data=xyz_content,
                                    file_name=f"neb_{result['name'].replace('.', '_')}.xyz",
                                    mime="text/plain",
                                    key=f"neb_xyz_{result['name']}",
                                    type='primary'
                                )

                            with col_d2:
                                json_content = export_neb_results(result['neb_results'], result['name'])
                                st.download_button(
                                    label="Download NEB Data (JSON)",
                                    data=json_content,
                                    file_name=f"neb_data_{result['name'].replace('.', '_')}.json",
                                    mime="application/json",
                                    key=f"neb_json_{result['name']}",
                                    type='primary'
                                )
            else:
                st.info("No NEB results available. Results will appear after NEB calculations complete.")

                st.markdown("""
                **What you'll see here after NEB calculations:**

                - Energy profiles showing the minimum energy path
                - Forward and reverse diffusion barriers (in eV and kJ/mol)
                - Transition state location
                - Downloadable trajectory files in XYZ format
                - Detailed energy data for each image
                - Combined plots for multiple NEB calculations
                """)

        with results_tab6:
            ga_results_list = [r for r in st.session_state.results if
                               r['calc_type'] == 'GA Structure Optimization' and r.get('ga_results')]

            if ga_results_list:
                st.subheader("🧬 Genetic Algorithm Optimization Results")

                if len(ga_results_list) == 1:
                    selected_ga = ga_results_list[0]
                else:
                    ga_names = [r['name'] for r in ga_results_list]
                    selected_name = st.selectbox("Select GA run:", ga_names, key="ga_selector")
                    selected_ga = next(r for r in ga_results_list if r['name'] == selected_name)

                display_ga_results(selected_ga['ga_results'])

                if selected_ga['name'] in st.session_state.structures:
                    original_structure = st.session_state.structures[selected_ga['name']]
                    optimized_structure = selected_ga['ga_results']['best_structure']

                    st.subheader("📊 Structure Comparison")

                    col_comp1, col_comp2 = st.columns(2)

                    with col_comp1:
                        st.write("**Original Structure:**")
                        st.write(f"Composition: {original_structure.composition.reduced_formula}")
                        st.write(f"Total atoms: {len(original_structure)}")

                        orig_composition = {}
                        for site in original_structure:
                            element = site.specie.symbol
                            orig_composition[element] = orig_composition.get(element, 0) + 1

                        for element, count in orig_composition.items():
                            percentage = (count / len(original_structure)) * 100
                            st.write(f"• {element}: {count} atoms ({percentage:.1f}%)")

                    with col_comp2:
                        st.write("**Optimized Structure:**")
                        st.write(f"Composition: {optimized_structure.composition.reduced_formula}")
                        st.write(f"Total atoms: {len(optimized_structure)}")
                        st.write(f"**Energy: {selected_ga['ga_results']['best_energy']:.6f} eV**")

                        opt_composition = {}
                        for site in optimized_structure:
                            element = site.specie.symbol
                            opt_composition[element] = opt_composition.get(element, 0) + 1

                        for element, count in opt_composition.items():
                            percentage = (count / len(optimized_structure)) * 100
                            st.write(f"• {element}: {count} atoms ({percentage:.1f}%)")
            else:
                st.info("No GA optimization results found. Results will appear here after GA calculations complete.")

        with results_tab5:
            st.subheader("⏱️ Computation Time Analysis")

            if st.session_state.computation_times:
                timing_data = []
                total_successful_time = 0
                total_failed_time = 0

                for structure_name, timing_info in st.session_state.computation_times.items():
                    status = "❌ Failed" if timing_info.get('failed', False) else "✅ Success"

                    timing_data.append({
                        'Structure': structure_name,
                        'Calculation Type': timing_info['calc_type'],
                        'Duration': timing_info['human_duration'],
                        'Duration (seconds)': f"{timing_info['duration']:.2f}",
                        'Status': status,
                        'Start Time': time.strftime('%H:%M:%S', time.localtime(timing_info['start_time'])),
                        'End Time': time.strftime('%H:%M:%S', time.localtime(timing_info['end_time']))
                    })

                    if timing_info.get('failed', False):
                        total_failed_time += timing_info['duration']
                    else:
                        total_successful_time += timing_info['duration']

                col_stats1, col_stats2, col_stats3, col_stats4 = st.columns(4)

                with col_stats1:
                    st.metric("Total Structures", len(st.session_state.computation_times))

                with col_stats2:
                    successful_count = len(
                        [t for t in st.session_state.computation_times.values() if not t.get('failed', False)])
                    st.metric("Successful", successful_count)

                with col_stats3:
                    total_time = total_successful_time + total_failed_time
                    st.metric("Total Time", format_duration(total_time))

                with col_stats4:
                    if len(st.session_state.computation_times) > 0:
                        avg_time = total_time / len(st.session_state.computation_times)
                        st.metric("Average per Structure", format_duration(avg_time))

                st.subheader("Detailed Timing Information")
                df_timing = pd.DataFrame(timing_data)

                df_timing_sorted = df_timing.sort_values('Duration (seconds)', ascending=False)
                st.dataframe(df_timing_sorted, width='stretch', hide_index=True)

                if len(timing_data) > 1:
                    st.subheader("📊 Timing Visualizations")

                    col_viz1, col_viz2 = st.columns(2)

                    with col_viz1:
                        structures = [d['Structure'] for d in timing_data]
                        durations = [float(d['Duration (seconds)']) for d in timing_data]
                        statuses = [d['Status'] for d in timing_data]

                        colors = ['green' if '✅' in status else 'red' for status in statuses]

                        fig_timing = go.Figure(data=go.Bar(
                            x=structures,
                            y=durations,
                            marker_color=colors,
                            text=[format_duration(d) for d in durations],
                            textposition='auto',
                            hovertemplate='<b>%{x}</b><br>Duration: %{text}<br>Status: %{customdata}<extra></extra>',
                            customdata=statuses
                        ))

                        fig_timing.update_layout(
                            title=dict(text="Computation Time by Structure", font=dict(size=24)),
                            xaxis_title="Structure",
                            yaxis_title="Time (seconds)",
                            height=750,
                            font=dict(size=16),
                            xaxis=dict(
                                tickangle=45,
                                title_font=dict(size=18),
                                tickfont=dict(size=14)
                            ),
                            yaxis=dict(
                                title_font=dict(size=18),
                                tickfont=dict(size=14)
                            )
                        )

                        st.plotly_chart(fig_timing, width='stretch')

                    with col_viz2:
                        calc_types = {}
                        for timing_info in st.session_state.computation_times.values():
                            calc_type = timing_info['calc_type']
                            if calc_type not in calc_types:
                                calc_types[calc_type] = 0
                            calc_types[calc_type] += timing_info['duration']

                        if len(calc_types) > 1:
                            fig_pie = go.Figure(data=go.Pie(
                                labels=list(calc_types.keys()),
                                values=list(calc_types.values()),
                                textinfo='label+percent',
                                textposition='auto',
                                hovertemplate='<b>%{label}</b><br>Time: %{customdata}<br>Percentage: %{percent}<extra></extra>',
                                customdata=[format_duration(v) for v in calc_types.values()]
                            ))

                            fig_pie.update_layout(
                                title=dict(text="Time Distribution by Calculation Type", font=dict(size=20)),
                                height=400,
                                font=dict(size=16)
                            )

                            st.plotly_chart(fig_pie, width='stretch')
                        else:
                            calc_type = list(calc_types.keys())[0]
                            total_time = list(calc_types.values())[0]

                            st.markdown(f"""
                            <div style="text-align: center; padding: 40px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; margin: 20px 0;">
                                <h2 style="color: white; margin: 0; font-size: 2em;">All Calculations: {calc_type}</h2>
                                <h1 style="color: white; margin: 10px 0; font-size: 3em;">{format_duration(total_time)}</h1>
                            </div>
                            """, unsafe_allow_html=True)

                st.subheader("🎯 Performance Insights")

                if len(timing_data) > 1:
                    fastest = min(timing_data, key=lambda x: float(x['Duration (seconds)']))
                    slowest = max(timing_data, key=lambda x: float(x['Duration (seconds)']))

                    col_insight1, col_insight2 = st.columns(2)

                    with col_insight1:
                        st.markdown(f"""
                        **🏃 Fastest Calculation**
                        - Structure: {fastest['Structure']}
                        - Time: {fastest['Duration']}
                        - Type: {fastest['Calculation Type']}
                        """)

                    with col_insight2:
                        st.markdown(f"""
                        **🐌 Slowest Calculation**
                        - Structure: {slowest['Structure']}
                        - Time: {slowest['Duration']}
                        - Type: {slowest['Calculation Type']}
                        """)



            else:
                st.info("⏱️ Computation timing data will appear here after calculations complete.")

                if st.session_state.calculation_running:
                    if st.session_state.total_calculation_start_time:
                        current_time = time.time()
                        elapsed = current_time - st.session_state.total_calculation_start_time
                        st.metric("Current Session Time", format_duration(elapsed))

                    if st.session_state.structure_start_times:
                        st.write("**Structures in Progress:**")
                        current_time = time.time()
                        for structure_name, start_time in st.session_state.structure_start_times.items():
                            if structure_name not in st.session_state.computation_times:
                                elapsed = current_time - start_time
                                st.write(f"• {structure_name}: {format_duration(elapsed)} (running)")
                else:
                    st.markdown("""
                    **What you'll see here:**

                    📊 **Timing Statistics**: Total time, average per structure, success rate

                    📈 **Visualizations**: Bar charts, pie charts, and timeline views

                    🏃 **Performance Insights**: Fastest/slowest calculations and efficiency metrics

                    📥 **Export Options**: Download timing data as CSV or detailed JSON reports

                    ⏱️ **Real-time Tracking**: Live timing updates during calculations
                    """)
        with results_tab1:

            all_elements = get_all_elements_from_results(st.session_state.results)

            results_data = []
            for r in st.session_state.results:
                if r['energy'] is not None:
                    if r['calc_type'] == 'Geometry Optimization' and 'convergence_status' in r:
                        status = r['convergence_status']
                    elif r['calc_type'] in ["Phonon Calculation", "Elastic Properties"]:
                        if (r.get('phonon_results') and not r['phonon_results']['success']) or \
                                (r.get('elastic_results') and not r['elastic_results']['success']):
                            status = 'Failed (Sub-calc)'
                        else:
                            status = 'Success'
                    else:
                        status = 'Success'
                elif r.get('mdp_results') is not None:
                    # MACE-MDP gives no energy by design; it succeeded or not on its own.
                    status = 'Success' if r['mdp_results'].get('success') else 'Failed'
                else:
                    status = 'Failed'

                row_data = {
                    'Structure': r['name'],
                    'Energy (eV)': (r['energy'] if r['energy'] is not None
                                    else ('N/A (MACE-MDP)' if r.get('mdp_results') is not None
                                          else 'Error')),
                    'Formation Energy (eV/atom)': f"{r.get('formation_energy'):.6f}" if r.get(
                        'formation_energy') is not None else 'N/A',
                    'Calculation Type': r['calc_type'],
                    'Status': status,
                    'Error': r.get('error', '')
                }

                if 'structure' in r and r['structure'] and r['energy'] is not None:
                    concentrations = get_atomic_concentrations(r['structure'])
                    for element in all_elements:
                        concentration = concentrations.get(element, 0)
                        row_data[f'{element} (%)'] = f"{concentration:.1f}" if concentration > 0 else "0.0"
                else:
                    for element in all_elements:
                        row_data[f'{element} (%)'] = "N/A"

                results_data.append(row_data)

            df_results = pd.DataFrame(results_data)

            successful_results = [r for r in st.session_state.results if r['energy'] is not None]

            if successful_results:
                st.subheader("Energy Comparison")

                energies = [r['energy'] for r in successful_results]
                formation_energies = [r.get('formation_energy') for r in successful_results]
                names = [r['name'] for r in successful_results]

                has_formation_energies = any(fe is not None for fe in formation_energies)

                if has_formation_energies:
                    col_energy1, col_energy2 = st.columns(2)
                else:
                    col_energy1 = st.container()

                with col_energy1:
                    fig = go.Figure()

                    min_energy_idx = energies.index(min(energies))
                    colors = ['#28A745' if i == min_energy_idx else 'steelblue' for i in range(len(energies))]

                    fig.add_trace(go.Bar(
                        x=names,
                        y=energies,
                        name='Total Energy',
                        marker_color=colors,
                        hovertemplate='<b>%{x}</b><br>Energy: %{y:.6f} eV<extra></extra>'
                    ))

                    fig.update_layout(
                        title=dict(text="Total Energy Comparison", font=dict(size=24)),
                        xaxis_title="Structure",
                        yaxis_title="Energy (eV)",
                        height=750,
                        font=dict(size=20),
                        hoverlabel=dict(
                            bgcolor="white",
                            bordercolor="black",
                            font_size=20,
                            font_family="Arial"
                        ),
                        xaxis=dict(
                            tickangle=45,
                            title_font=dict(size=20),
                            tickfont=dict(size=20)
                        ),
                        yaxis=dict(
                            title_font=dict(size=20),
                            tickfont=dict(size=20)
                        ),
                        legend=dict(
                            font=dict(size=20)
                        )
                    )

                    st.plotly_chart(fig, width='stretch', key=f"energy_plot_{len(successful_results)}")

                if has_formation_energies:
                    with col_energy2:
                        valid_formation_data = [(name, fe) for name, fe in zip(names, formation_energies) if
                                                fe is not None]
                        if valid_formation_data:
                            valid_names, valid_formation_energies = zip(*valid_formation_data)
                            min_formation_idx = valid_formation_energies.index(min(valid_formation_energies))
                            formation_colors = ['#28A745' if i == min_formation_idx else 'orange' for i in
                                                range(len(valid_formation_energies))]

                            fig_form = go.Figure()
                            fig_form.add_trace(go.Bar(
                                x=valid_names,
                                y=valid_formation_energies,
                                name='Formation Energy',
                                marker_color=formation_colors,
                                hovertemplate='<b>%{x}</b><br>Formation Energy: %{y:.6f} eV/atom<extra></extra>'
                            ))

                            fig_form.update_layout(
                                title=dict(text="Formation Energy per Atom", font=dict(size=24)),
                                xaxis_title="Structure",
                                yaxis_title="Formation Energy (eV/atom)",
                                height=750,
                                font=dict(size=20),
                                hoverlabel=dict(
                                    bgcolor="white",
                                    bordercolor="black",
                                    font_size=20,
                                    font_family="Arial"
                                ),
                                xaxis=dict(
                                    tickangle=45,
                                    title_font=dict(size=20),
                                    tickfont=dict(size=20)
                                ),
                                yaxis=dict(
                                    title_font=dict(size=20),
                                    tickfont=dict(size=20)
                                ),
                                legend=dict(
                                    font=dict(size=20)
                                )
                            )

                            st.plotly_chart(fig_form, width='stretch',
                                            key=f"formation_plot_{len(valid_formation_data)}")

                if len(successful_results) > 1:
                    st.subheader("Relative Energies")
                    min_energy = min(energies)
                    relative_energies = [(e - min_energy) * 1000 for e in energies]

                    min_relative_idx = relative_energies.index(min(relative_energies))

                    relative_colors = ['#28A745' if i == min_relative_idx else 'orange' for i in
                                       range(len(relative_energies))]

                    fig_rel = go.Figure()
                    fig_rel.add_trace(go.Bar(
                        x=names,
                        y=relative_energies,
                        name='Relative Energy',
                        marker_color=relative_colors,
                        hovertemplate='<b>%{x}</b><br>Relative Energy: %{y:.3f} meV<extra></extra>'
                    ))

                    fig_rel.update_layout(
                        title=dict(text="Relative Energies (meV)", font=dict(size=24)),
                        xaxis_title="Structure",
                        yaxis_title="Relative Energy (meV)",
                        height=750,
                        font=dict(size=20),
                        hoverlabel=dict(
                            bgcolor="white",
                            bordercolor="black",
                            font_size=20,
                            font_family="Arial"
                        ),
                        xaxis=dict(
                            tickangle=45,
                            title_font=dict(size=20),
                            tickfont=dict(size=20)
                        ),
                        yaxis=dict(
                            title_font=dict(size=20),
                            tickfont=dict(size=20)
                        ),
                        legend=dict(
                            font=dict(size=20)
                        )
                    )

                    st.plotly_chart(fig_rel, width='stretch', key=f"relative_plot_{len(successful_results)}")

            st.subheader("Detailed Results")
            st.dataframe(df_results, width='stretch', key=f"results_table_{len(st.session_state.results)}")

            if len(successful_results) <= 8 and successful_results:
                st.subheader("Structure Overview Cards")
                sorted_results = sorted(successful_results, key=lambda x: (
                    x.get('formation_energy') if x.get('formation_energy') is not None
                    else x['energy'] if x['energy'] is not None
                    else float('inf')
                ))

                cols = st.columns(min(len(sorted_results), 4))

                for i, result in enumerate(sorted_results):
                    with cols[i % 4]:
                        n_results = len(sorted_results)
                        if n_results == 1:
                            color = "#4ECDC4"
                        else:
                            ratio = i / (n_results - 1)

                            if ratio == 0:
                                color = "#0066CC"  # Pure blue for lowest energy
                            elif ratio == 1:
                                color = "#666666"  # Grey for highest energy
                            else:
                                # Interpolate between blue and grey
                                blue_r, blue_g, blue_b = 0, 102, 204  # #0066CC
                                grey_r, grey_g, grey_b = 102, 102, 102  # #666666

                                red_component = int(blue_r + (grey_r - blue_r) * ratio)
                                green_component = int(blue_g + (grey_g - blue_g) * ratio)
                                blue_component = int(blue_b + (grey_b - blue_b) * ratio)

                                color = f"#{red_component:02x}{green_component:02x}{blue_component:02x}"

                        if 'structure' in result and result['structure']:
                            composition = result['structure'].composition.reduced_formula
                            concentrations = get_atomic_concentrations_from_structure(result['structure'])
                            conc_text = ", ".join([f"{elem}: {conc:.1f}%" for elem, conc in concentrations.items()])
                        else:
                            composition = "Unknown"
                            conc_text = "N/A"

                        total_energy = f"{result['energy']:.3f}" if result['energy'] is not None else "Error"
                        formation_energy = f"{result.get('formation_energy'):.3f}" if result.get(
                            'formation_energy') is not None else "N/A"

                        if n_results > 1:
                            if i == 0:
                                rank_indicator = "🥇 Lowest Energy"
                            elif i == n_results - 1:
                                rank_indicator = "⚫ Highest Energy"
                            else:
                                rank_indicator = f"#{i + 1}"
                        else:
                            rank_indicator = ""

                        st.markdown(f"""
                        <div style="
                            background: linear-gradient(135deg, {color}, {color}CC);
                            padding: 20px;
                            border-radius: 15px;
                            text-align: center;
                            margin: 10px 0;
                            box-shadow: 0 6px 12px rgba(0,0,0,0.15);
                            border: 2px solid rgba(255,255,255,0.2);
                            height: 280px;
                            display: flex;
                            flex-direction: column;
                            justify-content: center;
                            color: white;
                        ">
                            <div style="
                                font-size: 1.4em;
                                margin: 0 0 5px 0;
                                text-shadow: 1px 1px 2px rgba(0,0,0,0.4);
                                font-weight: bold;
                                line-height: 1.2;
                            ">{result['name']}</div>
                            <div style="
                                font-size: 1.3em;
                                margin: 0 0 12px 0;
                                text-shadow: 1px 1px 2px rgba(0,0,0,0.4);
                                opacity: 0.9;
                                font-weight: bold;
                            ">{conc_text}</div>
                            <div style="
                                font-size: 1.6em;
                                margin: 8px 0;
                                text-shadow: 2px 2px 4px rgba(0,0,0,0.4);
                                font-weight: bold;
                            ">Total Energy<br><span style="font-size: 0.9em; opacity: 0.9;">{total_energy} eV</span></div>
                            <div style="
                                font-size: 1.4em;
                                margin: 8px 0;
                                text-shadow: 2px 2px 4px rgba(0,0,0,0.4);
                                font-weight: bold;
                            ">Formation Energy<br><span style="font-size: 0.9em; opacity: 0.9;">{formation_energy} eV/atom</span></div>
                        </div>
                        """, unsafe_allow_html=True)

            if successful_results:
                csv_data = df_results.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results (CSV)",
                    data=csv_data,
                    file_name="mace_batch_results.csv",
                    mime="text/csv",
                    key=f"download_csv_{len(successful_results)}", type='primary'
                )

                optimized_structures = [r for r in successful_results if r['calc_type'] == 'Geometry Optimization']
            orb_confidence_results = [r for r in st.session_state.results if
                                      r.get('orb_confidence') and r['orb_confidence'].get('success')]

            if orb_confidence_results:
                st.subheader("🎯 ORB-v3 Confidence Analysis")

                if len(orb_confidence_results) == 1:
                    selected_conf = orb_confidence_results[0]
                else:
                    conf_names = [r['name'] for r in orb_confidence_results]
                    selected_name = st.selectbox("Select structure for confidence analysis:",
                                                 conf_names, key="conf_selector")
                    selected_conf = next(r for r in orb_confidence_results if r['name'] == selected_name)

                conf_data = selected_conf['orb_confidence']

                col_conf1, col_conf2, col_conf3, col_conf4 = st.columns(4)

                with col_conf1:
                    st.metric("Confidence Score", f"{conf_data['confidence_score']:.4f}")
                with col_conf2:
                    st.metric("Mean Predicted MAE", f"{conf_data['mean_predicted_mae']:.4f} Å")
                with col_conf3:
                    st.metric("Max Predicted MAE", f"{conf_data['max_predicted_mae']:.4f} Å")
                with col_conf4:
                    n_uncertain = len(conf_data['high_uncertainty_atoms'])
                    total_atoms = len(conf_data['per_atom_predicted_mae'])
                    st.metric("High Uncertainty Atoms", f"{n_uncertain}/{total_atoms}")


                fig_uncertainty = go.Figure()
                fig_uncertainty.add_trace(go.Bar(
                    y=conf_data['per_atom_predicted_mae'],
                    marker_color=['red' if mae > 0.1 else 'orange' if mae > 0.05 else 'green'
                                  for mae in conf_data['per_atom_predicted_mae']],
                    marker_line_color='black',
                    marker_line_width=1.5,
                    name='Predicted Force MAE',
                    hovertemplate='<b>Atom %{x}</b><br>Predicted MAE: %{y:.4f} Å<extra></extra>'
                ))

                fig_uncertainty.add_hline(
                    y=0.1,
                    line_dash="dash",
                    line_color="red",
                    line_width=2,
                    annotation_text="High Uncertainty Threshold (0.1 Å)",
                    annotation_font_size=16
                )

                fig_uncertainty.update_layout(
                    title=dict(text="Per-Atom Predicted Force Error (MAE)", font=dict(size=26)),  # INCREASED from 24
                    xaxis_title="Atom Index",
                    yaxis_title="Predicted MAE (Å)",
                    height=600,
                    font=dict(size=20),
                    xaxis=dict(
                        tickfont=dict(size=18),
                        title_font=dict(size=22)
                    ),
                    yaxis=dict(
                        tickfont=dict(size=18),
                        title_font=dict(size=22)
                    ),
                    hoverlabel=dict(
                        bgcolor="white",
                        font_size=20,
                        font_family="Arial",
                        bordercolor="black"
                    )
                )
                st.plotly_chart(fig_uncertainty, width='stretch')

                confidence = conf_data['confidence_score']
                if confidence > 0.9:
                    st.success("✅ High confidence - predictions are very reliable")
                elif confidence > 0.7:
                    st.info("ℹ️ Good confidence - predictions generally reliable")
                elif confidence > 0.5:
                    st.warning("⚠️ Moderate confidence - use with caution")
                else:
                    st.error("❌ Low confidence - predictions may be unreliable")

                if conf_data['high_uncertainty_atoms']:
                    with st.expander(f"⚠️ High Uncertainty Atoms ({len(conf_data['high_uncertainty_atoms'])} atoms)"):
                        uncertain_data = []
                        for idx in conf_data['high_uncertainty_atoms']:
                            uncertain_data.append({
                                'Atom Index': idx,
                                'Predicted MAE (Å)': f"{conf_data['per_atom_predicted_mae'][idx]:.4f}"
                            })
                        df_uncertain = pd.DataFrame(uncertain_data)
                        st.dataframe(df_uncertain, width='stretch', hide_index=True)
                st.markdown("---")

                with st.expander("📚 Understanding ORB-v3 Confidence Predictions", expanded=False):
                    st.markdown("""
                            ### What is the Confidence Head?

                            ORB-v3 models include a **trained confidence classifier** that predicts how accurate the force 
                            predictions are likely to be. This classifier was trained to predict the **Mean Absolute Error (MAE)** 
                            between predicted and true forces on the training data.

                            ### How It Works

                            - The confidence head outputs **50 bins** representing force error magnitudes from **0 to 0.4 Å**
                            - Each atom gets a predicted MAE bin based on how uncertain the model is about that atom's forces
                            - The classifier learned these patterns during training by comparing its force predictions to DFT reference data

                            ### What is MAE?

                            **Mean Absolute Error (MAE)** measures the average magnitude of errors in predictions:
                            - It calculates the absolute difference between predicted and actual force values
                            - Lower MAE = more accurate predictions
                            - MAE is expressed in the same units as forces (eV/Å)

                            **Example:** If the predicted force on an atom is 0.15 eV/Å but the true force is 0.20 eV/Å, 
                            the absolute error is 0.05 eV/Å.

                            ### Interpretation Guidelines

                            The **Predicted MAE per atom** tells you how much error to expect in the force predictions:

                            | Predicted MAE | Confidence Level | Interpretation |
                            |---------------|------------------|----------------|
                            | **< 0.05 Å** | Very High (Green) | Forces are highly reliable, suitable for all applications |
                            | **0.05 - 0.1 Å** | Good (Yellow) | Forces are generally reliable for most calculations |
                            | **0.1 - 0.2 Å** | Moderate (Orange) | Use with caution, verify important results |
                            | **> 0.2 Å** | Low (Red) | High uncertainty, predictions may be unreliable |

                            ### Confidence Score

                            The **overall confidence score (0-1)** is derived from the mean predicted MAE:
                            - **> 0.9**: Very high confidence - predictions are trustworthy
                            - **0.7 - 0.9**: Good confidence - predictions generally reliable
                            - **0.5 - 0.7**: Moderate confidence - consider validation
                            - **< 0.5**: Low confidence - results should be verified

                            ### When to Pay Attention

                            High uncertainty (high predicted MAE) often occurs when:
                            - Atoms are in unusual chemical environments
                            - The structure is outside the model's training distribution
                            - There are strong electronic effects or complex bonding
                            - The system has defects, surfaces, or interfaces

                            ### Practical Use

                            Use confidence predictions to:
                            - **Identify problematic atoms** that may need special attention
                            - **Validate results** by checking high-uncertainty regions with higher-level calculations
                            - **Guide active learning** by selecting uncertain structures for additional DFT calculations
                            - **Filter predictions** by rejecting low-confidence results in high-stakes applications

                            ### Reference

                            For more details, see the [ORB models documentation](https://github.com/orbital-materials/orb-models)
                            and the paper: *"Orb-v3: atomistic simulation at scale"* (arXiv:2504.06231)
                            """)
            # ── OrbMol-v2 per-atom latent charges ─────────────────────────────
            orbmol_charge_results = [
                r for r in st.session_state.results
                if r.get('orbmol_results') and r['orbmol_results'].get('success')
            ]

            if orbmol_charge_results:
                st.markdown("---")
                st.subheader("⚡ OrbMol Per-Atom Latent Charges")

                if len(orbmol_charge_results) == 1:
                    _sel_orbmol = orbmol_charge_results[0]
                else:
                    _orbmol_names = [r['name'] for r in orbmol_charge_results]
                    _oname = st.selectbox(
                        "Select structure for charge analysis:",
                        _orbmol_names, key="orbmol_charges_sel")
                    _sel_orbmol = next(r for r in orbmol_charge_results if r['name'] == _oname)

                om_data = _sel_orbmol['orbmol_results']
                om_charges = np.array(om_data['charges'], dtype=float)

                _struct_for_symbols = _sel_orbmol.get('structure')
                try:
                    _symbols = [str(s.specie.symbol) for s in _struct_for_symbols.sites]
                except Exception:
                    _symbols = [f"atom{i}" for i in range(len(om_charges))]

                col_om1, col_om2, col_om3 = st.columns(3)
                with col_om1:
                    st.metric("Min charge (e)", f"{om_data['charge_min']:.4f}")
                with col_om2:
                    st.metric("Max charge (e)", f"{om_data['charge_max']:.4f}")
                with col_om3:
                    st.metric("Sum charge (e)", f"{om_data['charge_sum']:.4f}")

                fig_om = go.Figure()
                _xlabels = [f"{i}: {sym}" for i, sym in enumerate(_symbols)]
                _colors = ['#d62728' if c > 0 else '#1f77b4' for c in om_charges]
                fig_om.add_trace(go.Bar(
                    x=list(range(len(om_charges))),
                    y=om_charges,
                    marker_color=_colors,
                    marker_line_color='black',
                    marker_line_width=1.2,
                    text=[s for s in _symbols],
                    textposition='outside',
                    hovertemplate='<b>Atom %{x} (%{text})</b><br>Charge: %{y:.4f} e<extra></extra>',
                ))
                fig_om.add_hline(y=0.0, line_dash="dash", line_color="grey", line_width=1)
                fig_om.update_layout(
                    title=dict(text="Per-Atom Latent Charge (e)", font=dict(size=22)),
                    xaxis_title="Atom Index",
                    yaxis_title="Charge (e)",
                    height=520,
                    font=dict(size=16),
                    hoverlabel=dict(bgcolor="white", font_size=16, bordercolor="black"),
                )
                st.plotly_chart(fig_om, width='stretch')

                _df_om = pd.DataFrame({
                    "Atom Index": list(range(len(om_charges))),
                    "Element": _symbols,
                    "Latent Charge (e)": [f"{c:.4f}" for c in om_charges],
                })
                with st.expander("Per-atom table", expanded=False):
                    st.dataframe(_df_om, width='stretch', hide_index=True)

                st.caption(
                    "ℹ️ OrbMol-v2 predicts per-atom *latent* charges from a `LatentChargeHead` "
                    "(constrained to sum to the total system charge). These are **emergent** from "
                    "energy/force optimisation — the model never saw per-atom charge labels during "
                    "training, so treat the values qualitatively."
                )

            # ── MACE-MDP: dipole & polarizability ─────────────────────────────
            mdp_result_list = [
                r for r in st.session_state.results
                if r.get('mdp_results') and r['mdp_results'].get('success')
            ]
            if mdp_result_list:
                render_mdp_results(mdp_result_list)

            # ── MACE-POLAR-1 results ──────────────────────────────────────────
            polar_result_list = [
                r for r in st.session_state.results
                if r.get('polar_results') and r['polar_results'].get('success')
            ]

            if polar_result_list:
                st.markdown("---")

                if len(polar_result_list) == 1:
                    _sel_polar = polar_result_list[0]
                else:
                    _polar_names = [r['name'] for r in polar_result_list]
                    _pname = st.selectbox("Select structure for polar analysis:",
                                          _polar_names, key="polar_sel")
                    _sel_polar = next(r for r in polar_result_list if r['name'] == _pname)

                pd_data = _sel_polar['polar_results']
                _ps = st.session_state.get('polar_settings', {})
                _charge = _ps.get('charge', 0)
                _spin = _ps.get('spin', 1)
                _efield = _ps.get('external_field', [0., 0., 0.])

                # ── Standard CPK/Jmol element colors ──────────────────────────
                CPK = {
                    'H': '#FFFFFF', 'He': '#D9FFFF', 'Li': '#CC80FF', 'Be': '#C2FF00',
                    'B': '#FFB5B5', 'C': '#909090', 'N': '#3050F8', 'O': '#FF0D0D',
                    'F': '#90E050', 'Ne': '#B3E3F5', 'Na': '#AB5CF2', 'Mg': '#8AFF00',
                    'Al': '#BFA6A6', 'Si': '#F0C8A0', 'P': '#FF8000', 'S': '#FFFF30',
                    'Cl': '#1FF01F', 'Ar': '#80D1E3', 'K': '#8F40D4', 'Ca': '#3DFF00',
                    'Sc': '#E6E6E6', 'Ti': '#BFC2C7', 'V': '#A6A6AB', 'Cr': '#8A99C7',
                    'Mn': '#9C7AC7', 'Fe': '#E06633', 'Co': '#F090A0', 'Ni': '#50D050',
                    'Cu': '#C88033', 'Zn': '#7D80B0', 'Ga': '#C28F8F', 'Ge': '#668F8F',
                    'As': '#BD80E3', 'Se': '#FFA100', 'Br': '#A62929', 'Kr': '#5CB8D1',
                    'Rb': '#702EB0', 'Sr': '#00FF00', 'Y': '#94FFFF', 'Zr': '#94E0E0',
                    'Nb': '#73C2C9', 'Mo': '#54B5B5', 'Tc': '#3B9E9E', 'Ru': '#248F8F',
                    'Rh': '#0A7D8C', 'Pd': '#6C6C6C', 'Ag': '#C0C0C0', 'Cd': '#FFD98F',
                    'In': '#A67573', 'Sn': '#668080', 'Sb': '#9E63B5', 'Te': '#D47A00',
                    'I': '#940094', 'Xe': '#429EB0', 'Cs': '#57178F', 'Ba': '#00C900',
                    'La': '#70D4FF', 'Ce': '#FFFFC7', 'Pr': '#D9FFC7', 'Nd': '#C7FFC7',
                    'Hf': '#4DC2FF', 'Ta': '#4DA6FF', 'W': '#2194D6', 'Re': '#267DAB',
                    'Os': '#266696', 'Ir': '#175487', 'Pt': '#D0D0E0', 'Au': '#FFD123',
                    'Hg': '#B8B8D0', 'Tl': '#A6544D', 'Pb': '#575961', 'Bi': '#9E4FB5',
                    'U': '#008FFF', 'Th': '#00BAFF',
                }
                DEFAULT_CPK = '#FF69B4'


                def cpk(sym):
                    return CPK.get(sym, DEFAULT_CPK)


                def text_color_for_bg(hex_color):
                    """Return black or white depending on background luminance."""
                    try:
                        rgb = tuple(int(hex_color.lstrip('#')[k:k + 2], 16) for k in (0, 2, 4))
                        lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                        return '#000000' if lum > 140 else '#ffffff'
                    except Exception:
                        return '#000000'


                COEFF_FULL = {
                    0: "c0 — Monopole (net atomic charge, l=0)",
                    1: "c1 — Atomic dipole component 1 (l=1)",
                    2: "c2 — Atomic dipole component 2 (l=1)",
                    3: "c3 — Atomic dipole component 3 (l=1)",
                }
                COEFF_SHORT = {0: "c0\nMonopole", 1: "c1\nDipole py",
                               2: "c2\nDipole pz", 3: "c3\nDipole px"}
                COEFF_BAR = {0: "c0 — Monopole (charge)",
                             1: "c1 — Dipole py",
                             2: "c2 — Dipole pz",
                             3: "c3 — Dipole px"}

                # ── Pre-compute values safely ──────────────────────────────────
                _has_dipole = pd_data.get('dipole') is not None
                _has_charges = pd_data.get('charges') is not None
                _has_rho = pd_data.get('density_coefficients') is not None
                _has_spin_rho = pd_data.get('spin_charge_density') is not None

                if _has_dipole:
                    _mu = np.array(pd_data['dipole'], dtype=float)
                    _mu_norm = float(np.linalg.norm(_mu))
                    _mu_D = _mu_norm * 4.803

                if _has_charges:
                    _charges = np.array(pd_data['charges'], dtype=float)
                    _n_atoms = len(_charges)
                else:
                    _n_atoms = 0

                _structure = _sel_polar.get('structure')
                if _structure is not None and _n_atoms > 0:
                    try:
                        _symbols = [site.specie.symbol for site in _structure]
                    except Exception:
                        _symbols = [str(i) for i in range(_n_atoms)]
                elif _n_atoms > 0:
                    _symbols = [str(i) for i in range(_n_atoms)]
                else:
                    _symbols = []

                _atom_labels = [f"{s}{i}" for i, s in enumerate(_symbols)]

                # ── Header ─────────────────────────────────────────────────────
                st.markdown(f"""
                            <div style="background:linear-gradient(135deg,#0d1b6e,#1565c0);
                                padding:20px 28px;border-radius:14px;margin-bottom:18px;
                                box-shadow:0 4px 14px rgba(0,0,0,0.25);">
                                <h2 style="color:white;margin:0 0 4px 0;font-size:26px;">
                                    ⚡ MACE-POLAR-1 Electrostatic Analysis
                                </h2>
                                <p style="color:#90caf9;margin:0;font-size:15px;">
                                    {_sel_polar['name']} &nbsp;·&nbsp;
                                    Charge = {_charge} e &nbsp;·&nbsp; Spin (2S+1) = {_spin}
                                    &nbsp;·&nbsp; E-field = {_efield} V/Å
                                </p>
                            </div>""", unsafe_allow_html=True)

                # ── Summary metric cards ───────────────────────────────────────
                sc1, sc2, sc3, sc4 = st.columns(4)
                sc1.metric("Dipole |μ|",
                           f"{_mu_D:.4f} D" if _has_dipole else "N/A",
                           f"{_mu_norm:.4f} eÅ" if _has_dipole else "")
                sc2.metric("Net charge (sum)",
                           f"{float(_charges.sum()):.4f} e" if _has_charges else "N/A",
                           help="Sum of all partial charges — should equal total system charge")
                sc3.metric("Charge range",
                           f"{float(_charges.min()):.3f} → {float(_charges.max()):.3f} e"
                           if _has_charges else "N/A")
                sc4.metric("Spin density",
                           "Yes ✅" if _has_spin_rho else "No (singlet)",
                           f"2S+1 = {_spin}")

                st.markdown("<br>", unsafe_allow_html=True)

                # ══════════════════════════════════════════════════════════════
                # SECTION 1 — Dipole moment
                # ══════════════════════════════════════════════════════════════
                if _has_dipole:
                    st.markdown("## 🔵 Dipole Moment")
                    st.caption(
                        "Electric charge separation of the whole unit cell / molecule. "
                        "Large |μ| → strongly polar system. "
                        "Red bar = negative component · Blue bar = positive component."
                    )

                    col_dip_info, col_dip_plot = st.columns([1, 2])

                    with col_dip_info:
                        st.markdown(f"""
                                    <div style="border:1px solid #ccc;padding:18px;border-radius:10px;">
                                        <b style="font-size:17px;">Vector components</b>
                                        <table style="width:100%;margin-top:10px;font-size:16px;">
                                        <tr>
                                            <td>μx</td>
                                            <td style="text-align:right"><b>{float(_mu[0]):.4f} eÅ</b></td>
                                        </tr>
                                        <tr>
                                            <td>μy</td>
                                            <td style="text-align:right"><b>{float(_mu[1]):.4f} eÅ</b></td>
                                        </tr>
                                        <tr>
                                            <td>μz</td>
                                            <td style="text-align:right"><b>{float(_mu[2]):.4f} eÅ</b></td>
                                        </tr>
                                        </table>
                                        <hr style="margin:10px 0;">
                                        <div style="font-size:18px;">
                                            <b>|μ| = {_mu_norm:.4f} eÅ</b><br>
                                            <b>|μ| = {_mu_D:.4f} D</b>
                                        </div>
                                        <div style="font-size:13px;margin-top:8px;opacity:0.7;">
                                            1 eÅ = 4.803 Debye
                                        </div>
                                    </div>""", unsafe_allow_html=True)

                    with col_dip_plot:
                        _comp_vals = [float(_mu[0]), float(_mu[1]), float(_mu[2])]
                        _comp_colors = ['#d32f2f' if v < 0 else '#1565c0' for v in _comp_vals]

                        fig_dip = go.Figure()
                        fig_dip.add_trace(go.Bar(
                            x=['μx', 'μy', 'μz'],
                            y=_comp_vals,
                            marker_color=_comp_colors,
                            marker_line_color='rgba(0,0,0,0.3)',
                            marker_line_width=1.5,
                            text=[f"{v:.4f} eÅ<br>({v * 4.803:.4f} D)"
                                  for v in _comp_vals],
                            textposition='outside',  # always readable regardless of bar color
                            textfont=dict(size=15),  # no color → inherits Plotly theme
                            width=0.45,
                            hovertemplate='<b>%{x}</b><br>%{y:.5f} eÅ<extra></extra>'
                        ))
                        fig_dip.add_hline(y=0, line_width=1.5, line_color='gray')
                        fig_dip.update_layout(
                            title=dict(
                                text=f"|μ| = {_mu_norm:.4f} eÅ = {_mu_D:.4f} D",
                                font=dict(size=22)
                            ),
                            yaxis_title="Dipole component (eÅ)",
                            xaxis_title="Cartesian component",
                            height=420,
                            font=dict(size=18),
                            xaxis=dict(tickfont=dict(size=22), title_font=dict(size=20)),
                            yaxis=dict(tickfont=dict(size=18), title_font=dict(size=20)),
                            showlegend=False,
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)',
                            hoverlabel=dict(font_size=18),
                        )
                        st.plotly_chart(fig_dip, width='stretch')

                # ══════════════════════════════════════════════════════════════
                # SECTION 2 — Per-atom partial charges
                # ══════════════════════════════════════════════════════════════
                if _has_charges:
                    st.markdown("## 🔴 Per-Atom Partial Charges")
                    st.caption(
                        "Negative = electron-rich atom · Positive = electron-deficient · "
                        "Net sum should equal the total system charge. "
                        "Colours follow the standard CPK/Jmol convention."
                    )

                    col_bar_ch, col_dot_ch = st.columns([2, 1])

                    with col_bar_ch:
                        fig_ch = go.Figure()
                        for _sym in list(dict.fromkeys(_symbols)):
                            _idx = [i for i, s in enumerate(_symbols) if s == _sym]
                            _c = cpk(_sym)
                            fig_ch.add_trace(go.Bar(
                                x=[_atom_labels[i] for i in _idx],
                                y=[float(_charges[i]) for i in _idx],
                                name=_sym,
                                marker_color=_c,
                                marker_line_color='rgba(0,0,0,0.35)',
                                marker_line_width=1.5,
                                text=[f"{float(_charges[i]):.3f}" for i in _idx],
                                textposition='outside',
                                textfont=dict(size=15),
                                hovertemplate=(
                                    f'<b>%{{x}}</b> ({_sym})<br>'
                                    'Charge: %{y:.4f} e<extra></extra>'
                                )
                            ))

                        fig_ch.add_hline(y=0, line_width=1.5, line_color='gray')
                        fig_ch.update_layout(
                            title=dict(text="Per-Atom Partial Charges (CPK colours)",
                                       font=dict(size=22)),
                            xaxis_title="Atom",
                            yaxis_title="Partial charge (e)",
                            height=460,
                            barmode='overlay',
                            font=dict(size=18),
                            xaxis=dict(tickangle=45, tickfont=dict(size=18),
                                       title_font=dict(size=20)),
                            yaxis=dict(tickfont=dict(size=18), title_font=dict(size=20)),
                            legend=dict(font=dict(size=18),
                                        title=dict(text="Element", font=dict(size=18))),
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)',
                            hoverlabel=dict(font_size=18),
                        )
                        st.plotly_chart(fig_ch, width='stretch')

                    with col_dot_ch:
                        # Dot/strip chart — works correctly even for 1 atom per element
                        fig_strip = go.Figure()
                        for _sym in list(dict.fromkeys(_symbols)):
                            _idx = [i for i, s in enumerate(_symbols) if s == _sym]
                            _c = cpk(_sym)
                            _border = text_color_for_bg(_c)
                            fig_strip.add_trace(go.Scatter(
                                x=[float(_charges[i]) for i in _idx],
                                y=[_sym] * len(_idx),
                                mode='markers+text',
                                name=_sym,
                                marker=dict(
                                    color=_c,
                                    size=20,
                                    line=dict(color=_border, width=1.5),
                                    symbol='circle',
                                ),
                                text=[f"{float(_charges[i]):.3f}" for i in _idx],
                                textposition='middle right',
                                textfont=dict(size=14),
                                hovertemplate=(
                                    f'<b>%{{y}}</b><br>'
                                    'Charge: %{x:.4f} e<extra></extra>'
                                ),
                            ))

                        fig_strip.add_vline(x=0, line_width=1.5, line_color='gray',
                                            line_dash='dash')
                        fig_strip.update_layout(
                            title=dict(text="Charge per Element", font=dict(size=20)),
                            xaxis=dict(title="Partial charge (e)",
                                       tickfont=dict(size=15), title_font=dict(size=18),
                                       zeroline=False),
                            yaxis=dict(title="Element",
                                       tickfont=dict(size=16), title_font=dict(size=18)),
                            height=460,
                            font=dict(size=15),
                            showlegend=False,
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)',
                            hoverlabel=dict(font_size=16),
                        )
                        st.plotly_chart(fig_strip, width='stretch')

                    with st.expander("📋 Full per-atom charge table"):
                        st.dataframe(pd.DataFrame({
                            'Index': range(_n_atoms),
                            'Element': _symbols,
                            'Charge (e)': [f"{q:.6f}" for q in _charges],
                        }), width='stretch', hide_index=True)

                    st.download_button(
                        "📥 Download charges (CSV)",
                        data=pd.DataFrame({
                            'index': range(_n_atoms),
                            'element': _symbols,
                            'charge_e': _charges.tolist(),
                        }).to_csv(index=False),
                        file_name=f"charges_{_sel_polar['name'].replace('.', '_')}.csv",
                        mime="text/csv", key="dl_polar_charges_v2", type="primary"
                    )

                # ══════════════════════════════════════════════════════════════
                # SECTION 3 — Electron Density Multipole Coefficients
                # shape: n_atoms × n_coeff
                # ══════════════════════════════════════════════════════════════
                if _has_rho:
                    st.markdown("## 🟡 Electron Density Multipole Coefficients")
                    st.caption(
                        "Per-atom Gaussian-type orbital (GTO) expansion coefficients for "
                        "the electron density. The GTO basis consists of one **s-type** "
                        "function (l=0) and three **p-type** functions (l=1):"
                    )
                    st.info(
                        "**c0** = Monopole charge (confirmed = 'charges' output, l=0)\n\n"
                        "**c1, c2, c3** = Atomic dipole components (l=1 p-type GTOs). "
                    )

                    _rho = np.array(pd_data['density_coefficients'], dtype=float)
                    n_coeff = _rho.shape[1]

                    coeff_labels_short = [COEFF_SHORT.get(i, f"c{i}")
                                          for i in range(n_coeff)]
                    coeff_labels_axis = [f"c{i}" for i in range(n_coeff)]
                    coeff_hover = [[COEFF_FULL.get(j, f"c{j}")
                                    for j in range(n_coeff)]
                                   for _ in range(_n_atoms)]
                    bar_names = [COEFF_BAR.get(i, f"c{i}") for i in range(n_coeff)]

                    col_rho1, col_rho2 = st.columns(2)

                    with col_rho1:
                        fig_rho_heat = go.Figure(data=go.Heatmap(
                            z=_rho,
                            x=coeff_labels_axis,
                            y=_atom_labels,
                            colorscale='RdBu_r',
                            zmid=0,
                            text=[[f"{_rho[i, j]:.4f}" for j in range(n_coeff)]
                                  for i in range(_n_atoms)],
                            texttemplate="%{text}",
                            textfont=dict(size=13),
                            customdata=coeff_hover,
                            hovertemplate=(
                                'Atom: %{y}<br>'
                                '%{customdata}<br>'
                                'Value: %{z:.5f}<extra></extra>'
                            ),
                            colorbar=dict(title="Value",
                                          title_font=dict(size=16),
                                          tickfont=dict(size=14))
                        ))
                        fig_rho_heat.update_layout(
                            title=dict(text="Density Coefficient Heatmap (atoms × coeff)",
                                       font=dict(size=20)),
                            xaxis=dict(
                                title="Coefficient",
                                tickvals=list(range(n_coeff)),
                                ticktext=coeff_labels_axis,
                                tickfont=dict(size=16), title_font=dict(size=18)
                            ),
                            yaxis=dict(title="Atom",
                                       tickfont=dict(size=16), title_font=dict(size=18)),
                            height=max(320, 60 * _n_atoms + 120),
                            font=dict(size=16),
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)',
                        )
                        st.plotly_chart(fig_rho_heat, width='stretch')

                    with col_rho2:
                        fig_rho_bar = go.Figure()
                        for ci in range(n_coeff):
                            fig_rho_bar.add_trace(go.Bar(
                                name=bar_names[ci],
                                x=_atom_labels,
                                y=_rho[:, ci].tolist(),
                                hovertemplate=(
                                    f'<b>%{{x}}</b><br>'
                                    f'{bar_names[ci]}: %{{y:.5f}}<extra></extra>'
                                )
                            ))
                        fig_rho_bar.add_hline(y=0, line_width=1, line_color='gray')
                        fig_rho_bar.update_layout(
                            title=dict(text="Coefficients per Atom (grouped)",
                                       font=dict(size=20)),
                            xaxis=dict(title="Atom", tickangle=45,
                                       tickfont=dict(size=16), title_font=dict(size=18)),
                            yaxis=dict(title="Coefficient value",
                                       tickfont=dict(size=16), title_font=dict(size=18)),
                            barmode='group',
                            height=max(320, 60 * _n_atoms + 120),
                            font=dict(size=16),
                            legend=dict(font=dict(size=14)),
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)',
                            hoverlabel=dict(font_size=16),
                        )
                        st.plotly_chart(fig_rho_bar, width='stretch')

                # ══════════════════════════════════════════════════════════════
                # SECTION 4 — Spin-Resolved Charge Density
                # shape: n_atoms × 2 (spin channels) × n_coeff
                # ══════════════════════════════════════════════════════════════
                if _has_spin_rho:
                    st.markdown("## 🟣 Spin-Resolved Charge Density")
                    st.caption(
                        "Same GTO coefficients as above (c0 monopole, c1 dipole py, "
                        "c2 dipole pz, c3 dipole px) but decomposed into the "
                        "spin-↑ and spin-↓ electron channels. "
                        "**Spin polarisation** = spin-↑ monopole − spin-↓ monopole per atom."
                    )

                    _rho_spin = np.array(pd_data['spin_charge_density'], dtype=float)
                    # shape: (n_atoms, 2, n_coeff)
                    _spin_up = _rho_spin[:, 0, :]  # (n_atoms, n_coeff)
                    _spin_down = _rho_spin[:, 1, :]
                    _up_mono = _spin_up[:, 0]
                    _down_mono = _spin_down[:, 0]
                    _polariz = _up_mono - _down_mono

                    col_sp1, col_sp2 = st.columns(2)

                    with col_sp1:
                        fig_sp_bar = go.Figure()
                        fig_sp_bar.add_trace(go.Bar(
                            name='Spin ↑ (up) — c0 monopole',
                            x=_atom_labels,
                            y=_up_mono.tolist(),
                            marker_color='#d32f2f',
                            marker_line_color='rgba(0,0,0,0.3)',
                            marker_line_width=1,
                            text=[f"{v:.3f}" for v in _up_mono],
                            textposition='outside',
                            textfont=dict(size=14),
                            hovertemplate='<b>%{x}</b><br>↑ charge: %{y:.4f} e<extra></extra>'
                        ))
                        fig_sp_bar.add_trace(go.Bar(
                            name='Spin ↓ (down) — c0 monopole',
                            x=_atom_labels,
                            y=_down_mono.tolist(),
                            marker_color='#1565c0',
                            marker_line_color='rgba(0,0,0,0.3)',
                            marker_line_width=1,
                            text=[f"{v:.3f}" for v in _down_mono],
                            textposition='outside',
                            textfont=dict(size=14),
                            hovertemplate='<b>%{x}</b><br>↓ charge: %{y:.4f} e<extra></extra>'
                        ))
                        fig_sp_bar.add_hline(y=0, line_width=1, line_color='gray')
                        fig_sp_bar.update_layout(
                            title=dict(text="Spin-↑ vs Spin-↓ Monopole Charge per Atom",
                                       font=dict(size=20)),
                            xaxis=dict(title="Atom", tickangle=45,
                                       tickfont=dict(size=16), title_font=dict(size=18)),
                            yaxis=dict(title="Monopole charge (e)",
                                       tickfont=dict(size=16), title_font=dict(size=18)),
                            barmode='group',
                            height=420,
                            font=dict(size=16),
                            legend=dict(font=dict(size=14)),
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)',
                            hoverlabel=dict(font_size=16),
                        )
                        st.plotly_chart(fig_sp_bar, width='stretch')

                    with col_sp2:
                        _pol_colors = ['#d32f2f' if p > 0 else '#1565c0' for p in _polariz]
                        fig_pol = go.Figure()
                        fig_pol.add_trace(go.Bar(
                            x=_atom_labels,
                            y=_polariz.tolist(),
                            marker_color=_pol_colors,
                            marker_line_color='rgba(0,0,0,0.3)',
                            marker_line_width=1,
                            text=[f"{p:+.3f}" for p in _polariz],
                            textposition='outside',
                            textfont=dict(size=15),
                            hovertemplate=(
                                '<b>%{x}</b><br>'
                                'Polarisation (↑−↓): %{y:+.4f} e<extra></extra>'
                            )
                        ))
                        fig_pol.add_hline(y=0, line_width=1.5, line_color='gray')
                        fig_pol.update_layout(
                            title=dict(text="Spin Polarisation per Atom  (↑ − ↓)",
                                       font=dict(size=20)),
                            xaxis=dict(title="Atom", tickangle=45,
                                       tickfont=dict(size=16), title_font=dict(size=18)),
                            yaxis=dict(title="Spin polarisation (e)",
                                       tickfont=dict(size=16), title_font=dict(size=18)),
                            height=420,
                            font=dict(size=16),
                            showlegend=False,
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)',
                            hoverlabel=dict(font_size=16),
                        )
                        st.plotly_chart(fig_pol, width='stretch')

                    # ── Full spin coefficient heatmaps ─────────────────────────
                    with st.expander("📊 Full spin coefficient heatmaps (all c0–c3 per channel)"):
                        _n_coeff_sp = _spin_up.shape[1]
                        _sp_coeff_axis = [f"c{i}" for i in range(_n_coeff_sp)]
                        _sp_hover = [[COEFF_FULL.get(j, f"c{j}")
                                      for j in range(_n_coeff_sp)]
                                     for _ in range(_n_atoms)]

                        ht1, ht2 = st.columns(2)
                        for _data, _title, _col in [
                            (_spin_up, "Spin ↑ coefficients", ht1),
                            (_spin_down, "Spin ↓ coefficients", ht2),
                        ]:
                            with _col:
                                fig_ht = go.Figure(data=go.Heatmap(
                                    z=_data,
                                    x=_sp_coeff_axis,
                                    y=_atom_labels,
                                    colorscale='RdBu_r',
                                    zmid=0,
                                    text=[[f"{_data[i, j]:.4f}"
                                           for j in range(_n_coeff_sp)]
                                          for i in range(_n_atoms)],
                                    texttemplate="%{text}",
                                    textfont=dict(size=12),
                                    customdata=_sp_hover,
                                    hovertemplate=(
                                        'Atom: %{y}<br>'
                                        '%{customdata}<br>'
                                        'Value: %{z:.5f}<extra></extra>'
                                    ),
                                    colorbar=dict(title="Value",
                                                  title_font=dict(size=14),
                                                  tickfont=dict(size=13))
                                ))
                                fig_ht.update_layout(
                                    title=dict(text=_title, font=dict(size=18)),
                                    xaxis=dict(title="Coefficient",
                                               tickvals=list(range(_n_coeff_sp)),
                                               ticktext=_sp_coeff_axis,
                                               tickfont=dict(size=14),
                                               title_font=dict(size=16)),
                                    yaxis=dict(title="Atom",
                                               tickfont=dict(size=14),
                                               title_font=dict(size=16)),
                                    height=max(280, 50 * _n_atoms + 120),
                                    font=dict(size=14),
                                    plot_bgcolor='rgba(0,0,0,0)',
                                    paper_bgcolor='rgba(0,0,0,0)',
                                )
                                st.plotly_chart(fig_ht, width='stretch')

                # ── Full JSON download ─────────────────────────────────────────
                st.markdown("---")
                _export = {
                    'structure': _sel_polar['name'],
                    'energy_eV': _sel_polar['energy'],
                    'charge_input': _charge,
                    'spin_input': _spin,
                    'efield_input': _efield,
                    'polar_results': pd_data,
                }
                st.download_button(
                    "📥 Download complete polar outputs (JSON)",
                    data=json.dumps(_export, indent=2),
                    file_name=f"polar_{_sel_polar['name'].replace('.', '_')}.json",
                    mime="application/json",
                    key="dl_polar_json_v2", type="primary",
                )
        phonon_results = [r for r in st.session_state.results if
                          r.get('phonon_results') and r['phonon_results'].get('success')]
        elastic_results = [r for r in st.session_state.results if
                           r.get('elastic_results') and r['elastic_results'].get('success')]
        with results_tab4:
            if phonon_results:
                render_phonon_results_tab(
                    phonon_results,
                    add_entropy_vs_temperature_plot=add_entropy_vs_temperature_plot,
                )

        with results_tab_eos:
            render_eos_results(st.session_state.results)

        with results_tab3:
            if elastic_results:
                st.subheader("🔧 Elastic Properties")

                if len(elastic_results) == 1:
                    selected_elastic = elastic_results[0]
                    st.write(f"**Structure:** {selected_elastic['name']}")
                else:
                    elastic_names = [r['name'] for r in elastic_results]
                    selected_name = st.selectbox("Select structure for elastic analysis:", elastic_names,
                                                 key="elastic_selector")
                    selected_elastic = next(r for r in elastic_results if r['name'] == selected_name)

                elastic_data = selected_elastic['elastic_results']
                col_el1, col_el2 = st.columns([1, 1])
                with col_el1:
                    st.write("**Elastic Tensor (GPa)**")

                    elastic_tensor = np.array(elastic_data['elastic_tensor'])

                    fig_tensor = go.Figure(data=go.Heatmap(
                        z=elastic_tensor,
                        x=['11', '22', '33', '23', '13', '12'],
                        y=['11', '22', '33', '23', '13', '12'],
                        colorscale='RdBu_r',
                        colorbar=dict(
                            title="C_ij (GPa)",
                            title_font=dict(size=18),
                            tickfont=dict(size=18)
                        ),
                        text=[[f"{(round(val, 1) + 0.0):.1f}" for val in row] for row in elastic_tensor],
                        texttemplate="%{text}",
                        textfont={"size": 20},
                        hovertemplate='C<sub>%{y}%{x}</sub> = %{z:.2f} GPa<extra></extra>'
                    ))

                    fig_tensor.update_layout(
                        title="Elastic Tensor C<sub>ij</sub>",
                        xaxis_title="j",
                        yaxis_title="i",
                        height=400,
                        xaxis=dict(
                            type='category',
                            tickvals=['11', '22', '33', '23', '13', '12'],
                            ticktext=['11', '22', '33', '23', '13', '12'],
                            tickfont=dict(size=16),
                            title_font=dict(size=18)
                        ),
                        yaxis=dict(
                            type='category',
                            tickvals=['11', '22', '33', '23', '13', '12'],
                            ticktext=['11', '22', '33', '23', '13', '12'],
                            autorange='reversed',
                            tickfont=dict(size=16),
                            title_font=dict(size=18)
                        ),
                        hoverlabel=dict(
                            bgcolor="white",
                            bordercolor="black",
                            font_size=16,
                            font_family="Arial"
                        ),
                    )

                    st.plotly_chart(fig_tensor, width='stretch')

                with col_el2:
                    st.write("**Elastic Moduli Comparison**")

                    bulk_data = elastic_data['bulk_modulus']
                    shear_data = elastic_data['shear_modulus']

                    moduli_comparison = {
                        'Method': ['Voigt', 'Reuss', 'Hill'],
                        'Bulk Modulus (GPa)': [
                            bulk_data['voigt'],
                            bulk_data['reuss'] if bulk_data['reuss'] else 'N/A',
                            bulk_data['hill'] if bulk_data['hill'] else 'N/A'
                        ],
                        'Shear Modulus (GPa)': [
                            shear_data['voigt'],
                            shear_data['reuss'] if shear_data['reuss'] else 'N/A',
                            shear_data['hill'] if shear_data['hill'] else 'N/A'
                        ]
                    }

                    df_moduli = pd.DataFrame(moduli_comparison)
                    st.dataframe(df_moduli, width='stretch', hide_index=True)

                    properties = ['Bulk Modulus', 'Shear Modulus', "Young's Modulus"]
                    values = [
                        bulk_data['hill'] if bulk_data['hill'] is not None else bulk_data['voigt'],
                        shear_data['hill'] if shear_data['hill'] is not None else shear_data['voigt'],
                        elastic_data['youngs_modulus']
                    ]

                    fig_moduli = go.Figure(data=go.Bar(
                        x=properties,
                        y=values,
                        marker_color=['steelblue', 'orange', 'green'],
                        text=[f"{v:.1f}" for v in values],
                        textposition='auto'
                    ))

                    fig_moduli.update_layout(
                        title="Key Elastic Moduli",
                        title_font_size=22,
                        yaxis_title="Modulus (GPa)",
                        font_size=22,
                        height=300,
                        showlegend=False
                    )
                    fig_moduli.update_layout(
                        title="Key Elastic Moduli",
                        title_font_size=24,
                        yaxis_title="Modulus (GPa)",
                        font_size=16,
                        xaxis=dict(
                            tickfont=dict(size=20),
                            title_font=dict(size=22)
                        ),
                        yaxis=dict(
                            tickfont=dict(size=20),
                            title_font=dict(size=22)
                        ),
                        height=300,
                        showlegend=False
                    )

                    st.plotly_chart(fig_moduli, width='stretch')

                st.write("**Detailed Elastic Properties**")

                display_format = st.radio("Display format:", ["Table", "Cards"], horizontal=True, index=1)

                elastic_properties = [
                    {
                        'name': 'Bulk Modulus',
                        'value': elastic_data['bulk_modulus']['hill'] if elastic_data['bulk_modulus'][
                                                                             'hill'] is not None else
                        elastic_data['bulk_modulus']['voigt'],
                        'unit': 'GPa',
                        'format': '.1f'
                    },
                    {
                        'name': 'Shear Modulus',
                        'value': elastic_data['shear_modulus']['hill'] if elastic_data['shear_modulus'][
                                                                              'hill'] is not None else
                        elastic_data['shear_modulus']['voigt'],
                        'unit': 'GPa',
                        'format': '.1f'
                    },
                    {
                        'name': "Young's Modulus",
                        'value': elastic_data['youngs_modulus'],
                        'unit': 'GPa',
                        'format': '.1f'
                    },
                    {
                        'name': "Poisson's Ratio",
                        'value': elastic_data['poisson_ratio'],
                        'unit': '',
                        'format': '.3f'
                    },
                    {
                        'name': 'Density',
                        'value': elastic_data['density'],
                        'unit': 'g/cm³',
                        'format': '.3f'
                    },
                    {
                        'name': 'Longitudinal Velocity',
                        'value': elastic_data['wave_velocities']['longitudinal'],
                        'unit': 'm/s',
                        'format': '.0f'
                    },
                    {
                        'name': 'Transverse Velocity',
                        'value': elastic_data['wave_velocities']['transverse'],
                        'unit': 'm/s',
                        'format': '.0f'
                    },
                    {
                        'name': 'Average Velocity',
                        'value': elastic_data['wave_velocities']['average'],
                        'unit': 'm/s',
                        'format': '.0f'
                    },
                    {
                        'name': 'Debye Temperature',
                        'value': elastic_data['debye_temperature'],
                        'unit': 'K',
                        'format': '.1f'
                    },
                    {
                        'name': 'Strain Magnitude',
                        'value': elastic_data['strain_magnitude'] * 100,
                        'unit': '%',
                        'format': '.1f'
                    }
                ]

                property_colors = [
                    "#2E4057",  # Dark Blue-Gray - Bulk Modulus
                    "#4A6741",  # Dark Forest Green - Shear Modulus
                    "#6B73FF",  # Purple-Blue - Young's Modulus
                    "#FF8C00",  # Dark Orange - Poisson's Ratio
                    "#4ECDC4",  # Teal - Density
                    "#45B7D1",  # Blue - Longitudinal Velocity
                    "#96CEB4",  # Green - Transverse Velocity
                    "#FECA57",  # Yellow - Average Velocity
                    "#DDA0DD",  # Plum - Debye Temperature
                    "#FF6B6B"  # Red - Strain Magnitude
                ]

                if display_format == "Cards":
                    cols = st.columns(4)
                    for i, prop in enumerate(elastic_properties):
                        with cols[i % 4]:
                            color = property_colors[i % len(property_colors)]
                            formatted_value = f"{prop['value']:{prop['format']}}"

                            st.markdown(f"""
                            <div style="
                                background: linear-gradient(135deg, {color}, {color}CC);
                                padding: 20px;
                                border-radius: 15px;
                                text-align: center;
                                margin: 10px 0;
                                box-shadow: 0 6px 12px rgba(0,0,0,0.15);
                                border: 2px solid rgba(255,255,255,0.2);
                                height: 160px;
                                display: flex;
                                flex-direction: column;
                                justify-content: center;
                            ">
                                <h3 style="
                                    color: white;
                                    font-size: 1.2em;
                                    margin: 0 0 5px 0;
                                    text-shadow: 1px 1px 2px rgba(0,0,0,0.4);
                                    font-weight: bold;
                                    line-height: 1.2;
                                ">{prop['name']}</h3>
                                <h1 style="
                                    color: white;
                                    font-size: 2.5em;
                                    margin: 0;
                                    text-shadow: 2px 2px 4px rgba(0,0,0,0.4);
                                    font-weight: bold;
                                ">{formatted_value} <span style="font-size: 0.6em; opacity: 0.9;">{prop['unit']}</span></h1>
                            </div>
                            """, unsafe_allow_html=True)

                else:
                    elastic_summary = {
                        'Property': [
                            'Bulk Modulus (GPa)',
                            'Shear Modulus (GPa)',
                            "Young's Modulus (GPa)",
                            "Poisson's Ratio",
                            'Density (g/cm³)',
                            'Longitudinal wave velocity (m/s)',
                            'Transverse wave velocity (m/s)',
                            'Average wave velocity (m/s)',
                            'Debye temperature (K)',
                            'Strain magnitude used (%)'
                        ],
                        'Value': [
                            f"{elastic_data['bulk_modulus']['hill'] if elastic_data['bulk_modulus']['hill'] is not None else elastic_data['bulk_modulus']['voigt']:.1f}",
                            f"{elastic_data['shear_modulus']['hill'] if elastic_data['shear_modulus']['hill'] is not None else elastic_data['shear_modulus']['voigt']:.1f}",
                            f"{elastic_data['youngs_modulus']:.1f}",
                            f"{elastic_data['poisson_ratio']:.3f}",
                            f"{elastic_data['density']:.3f}",
                            f"{elastic_data['wave_velocities']['longitudinal']:.0f}",
                            f"{elastic_data['wave_velocities']['transverse']:.0f}",
                            f"{elastic_data['wave_velocities']['average']:.0f}",
                            f"{elastic_data['debye_temperature']:.1f}",
                            f"{elastic_data['strain_magnitude'] * 100:.1f}"
                        ]
                    }

                    df_elastic_summary = pd.DataFrame(elastic_summary)
                    st.dataframe(df_elastic_summary, width='stretch', hide_index=True)

                st.write("**Mechanical Stability Analysis**")

                stability = elastic_data['mechanical_stability']
                if stability.get('mechanically_stable', False):
                    st.success("✅ Crystal is mechanically stable")
                else:
                    st.error("❌ Crystal may be mechanically unstable")
                    st.warning("Check the elastic tensor eigenvalues and Born stability criteria")
                with st.expander("Detailed Stability Criteria"):
                    stability_details = []
                    for criterion, value in stability.items():
                        if criterion != 'mechanically_stable' and isinstance(value, bool):
                            status = "✅ Pass" if value else "❌ Fail"
                            stability_details.append({
                                'Criterion': criterion.replace('_', ' ').title(),
                                'Status': status
                            })

                    if stability_details:
                        df_stability = pd.DataFrame(stability_details)
                        st.dataframe(df_stability, width='stretch', hide_index=True)
                if bulk_data['reuss'] and shear_data['reuss'] and shear_data['reuss'] != 0 and bulk_data['reuss'] != 0:
                    A_U = 5 * (shear_data['voigt'] / shear_data['reuss']) + (
                            bulk_data['voigt'] / bulk_data['reuss']) - 6

                    elastic_tensor = np.array(elastic_data['elastic_tensor'])
                    if abs(elastic_tensor[0, 0] - elastic_tensor[1, 1]) < 10:
                        denominator = (elastic_tensor[0, 0] - elastic_tensor[0, 1])
                        if denominator != 0:
                            A_Z = 2 * elastic_tensor[3, 3] / denominator
                            st.write("**Elastic Anisotropy**")
                            anisotropy_data = {
                                'Index': ['Universal Anisotropy (A_U)', 'Zener Anisotropy (A_Z)'],
                                'Value': [f"{A_U:.3f}", f"{A_Z:.3f}"],
                                'Interpretation': [
                                    "Isotropic" if abs(A_U) < 0.1 else "Anisotropic",
                                    "Isotropic" if abs(A_Z - 1) < 0.1 else "Anisotropic"
                                ]
                            }
                            df_anisotropy = pd.DataFrame(anisotropy_data)
                            st.dataframe(df_anisotropy, width='stretch', hide_index=True)
                        else:
                            st.warning("Cannot calculate Zener anisotropy (C11 - C12 is zero).")

                elastic_export_data = create_elastic_data_export(elastic_data, selected_elastic['name'])
                if elastic_export_data:
                    elastic_json = json.dumps(elastic_export_data, indent=2)
                    st.download_button(
                        label="📥 Download Elastic Data (JSON)",
                        data=elastic_json,
                        file_name=f"elastic_data_{selected_elastic['name'].replace('.', '_')}.json",
                        mime="application/json", type='primary'
                    )
            else:
                st.info(
                    "No completed calculations of elastic properties found. Results will appear here after this type of calculation is finish.")




        with results_tab2:
            with results_tab2:
                geom_subtab1, geom_subtab2 = st.tabs([
                    "📐 Geometry Optimization Details",
                    "📏 RMSCD Analysis"
                ])


                geometry_results = [r for r in st.session_state.results if
                                    r['calc_type'] == 'Geometry Optimization' and r['energy'] is not None]

                if geometry_results:
                    with geom_subtab1:
                        st.subheader("Geometry Optimization Details")
                        st.info(f"Found {len(geometry_results)} completed geometry optimizations")
                        st.subheader("📐 Lattice Parameters Comparison")

                        # Get all unique elements across all structures
                        all_elements = set()
                        for result in geometry_results:
                            initial_structure = st.session_state.structures.get(result['name'])
                            final_structure = result['structure']

                            if initial_structure:
                                for site in initial_structure:
                                    all_elements.add(site.specie.symbol)
                            if final_structure:
                                for site in final_structure:
                                    all_elements.add(site.specie.symbol)

                        all_elements = sorted(list(all_elements))  # Sort alphabetically

                        lattice_data = []
                        for result in geometry_results:
                            try:
                                initial_structure = st.session_state.structures.get(result['name'])
                                final_structure = result['structure']

                                if initial_structure and final_structure:
                                    initial_lattice = initial_structure.lattice
                                    final_lattice = final_structure.lattice

                                    a_change = ((final_lattice.a - initial_lattice.a) / initial_lattice.a) * 100
                                    b_change = ((final_lattice.b - initial_lattice.b) / initial_lattice.b) * 100
                                    c_change = ((final_lattice.c - initial_lattice.c) / initial_lattice.c) * 100

                                    alpha_change = final_lattice.alpha - initial_lattice.alpha
                                    beta_change = final_lattice.beta - initial_lattice.beta
                                    gamma_change = final_lattice.gamma - initial_lattice.gamma

                                    volume_change = ((
                                                                 final_lattice.volume - initial_lattice.volume) / initial_lattice.volume) * 100

                                    # Calculate element concentrations for final structure
                                    final_element_counts = {}
                                    total_atoms = len(final_structure)

                                    for site in final_structure:
                                        element = site.specie.symbol
                                        final_element_counts[element] = final_element_counts.get(element, 0) + 1

                                    # Create the basic lattice data row
                                    row_data = {
                                        'Structure': result['name'],
                                        'Initial a (Å)': f"{initial_lattice.a:.4f}",
                                        'Final a (Å)': f"{final_lattice.a:.4f}",
                                        'Δa (%)': f"{a_change:+.2f}",
                                        'Initial b (Å)': f"{initial_lattice.b:.4f}",
                                        'Final b (Å)': f"{final_lattice.b:.4f}",
                                        'Δb (%)': f"{b_change:+.2f}",
                                        'Initial c (Å)': f"{initial_lattice.c:.4f}",
                                        'Final c (Å)': f"{final_lattice.c:.4f}",
                                        'Δc (%)': f"{c_change:+.2f}",
                                        'Initial α (°)': f"{initial_lattice.alpha:.2f}",
                                        'Final α (°)': f"{final_lattice.alpha:.2f}",
                                        'Δα (°)': f"{alpha_change:+.2f}",
                                        'Initial β (°)': f"{initial_lattice.beta:.2f}",
                                        'Final β (°)': f"{final_lattice.beta:.2f}",
                                        'Δβ (°)': f"{beta_change:+.2f}",
                                        'Initial γ (°)': f"{initial_lattice.gamma:.2f}",
                                        'Final γ (°)': f"{final_lattice.gamma:.2f}",
                                        'Δγ (°)': f"{gamma_change:+.2f}",
                                        'Initial Vol (Å³)': f"{initial_lattice.volume:.2f}",
                                        'Final Vol (Å³)': f"{final_lattice.volume:.2f}",
                                        'ΔVol (%)': f"{volume_change:+.2f}",
                                        'Convergence': result.get('convergence_status', 'Unknown')
                                    }

                                    # Add element concentration columns
                                    for element in all_elements:
                                        count = final_element_counts.get(element, 0)
                                        concentration = (count / total_atoms) * 100 if total_atoms > 0 else 0
                                        row_data[f'{element} (%)'] = f"{concentration:.1f}"

                                    lattice_data.append(row_data)

                            except Exception as e:
                                st.warning(f"Could not process lattice data for {result['name']}: {str(e)}")

                        if lattice_data:
                            df_lattice = pd.DataFrame(lattice_data)

                            st.dataframe(df_lattice, width='stretch', hide_index=True)


                            lattice_csv = df_lattice.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Lattice Parameters with Concentrations (CSV)",
                                data=lattice_csv,
                                file_name="lattice_parameters_with_concentrations.csv",
                                mime="text/csv",
                                type='primary'
                            )

                        if len(lattice_data) >= 1:
                            st.subheader("📊 Lattice Parameter Changes")

                            col_vis1, col_vis2 = st.columns(2)

                            with col_vis1:
                                structures = [data['Structure'] for data in lattice_data]
                                a_changes = [float(data['Δa (%)'].replace('+', '')) for data in lattice_data]
                                b_changes = [float(data['Δb (%)'].replace('+', '')) for data in lattice_data]
                                c_changes = [float(data['Δc (%)'].replace('+', '')) for data in lattice_data]

                                fig_lattice = go.Figure()
                                fig_lattice.add_trace(go.Bar(name='Δa (%)', x=structures, y=a_changes, marker_color='red'))
                                fig_lattice.add_trace(
                                    go.Bar(name='Δb (%)', x=structures, y=b_changes, marker_color='green'))
                                fig_lattice.add_trace(go.Bar(name='Δc (%)', x=structures, y=c_changes, marker_color='blue'))

                                fig_lattice.update_layout(
                                    title=dict(text="Lattice Parameter Changes (%)", font=dict(size=24)),
                                    xaxis_title="Structure",
                                    yaxis_title="Change (%)",
                                    barmode='group',
                                    height=750,
                                    font=dict(size=20),
                                    hoverlabel=dict(
                                        bgcolor="white",
                                        bordercolor="black",
                                        font_size=20,
                                        font_family="Arial"
                                    ),
                                    xaxis=dict(
                                        tickangle=45,
                                        title_font=dict(size=20),
                                        tickfont=dict(size=20)
                                    ),
                                    yaxis=dict(
                                        title_font=dict(size=20),
                                        tickfont=dict(size=20)
                                    ),
                                    legend=dict(
                                        font=dict(size=20)
                                    )
                                )

                                st.plotly_chart(fig_lattice, width='stretch')

                            with col_vis2:
                                volume_changes = [float(data['ΔVol (%)'].replace('+', '')) for data in lattice_data]

                                fig_volume = go.Figure()
                                fig_volume.add_trace(go.Bar(
                                    x=structures,
                                    y=volume_changes,
                                    marker_color=['green' if v < 0 else 'red' for v in volume_changes],
                                    text=[f"{v:+.2f}%" for v in volume_changes],
                                    textposition='auto',
                                    textfont=dict(size=16)
                                ))

                                fig_volume.update_layout(
                                    title=dict(text="Volume Changes (%)", font=dict(size=24)),
                                    xaxis_title="Structure",
                                    yaxis_title="Volume Change (%)",
                                    height=750,
                                    font=dict(size=20),
                                    hoverlabel=dict(
                                        bgcolor="white",
                                        bordercolor="black",
                                        font_size=20,
                                        font_family="Arial"
                                    ),
                                    xaxis=dict(
                                        tickangle=45,
                                        title_font=dict(size=20),
                                        tickfont=dict(size=20)
                                    ),
                                    yaxis=dict(
                                        title_font=dict(size=20),
                                        tickfont=dict(size=20)
                                    )
                                )

                                st.plotly_chart(fig_volume, width='stretch')
                    with geom_subtab2:
                        rmscd_results_list = [
                            r for r in geometry_results
                            if r.get('rmscd_results') and r['rmscd_results'].get('success')
                        ]

                        if rmscd_results_list:
                            st.subheader("R.M.S. Cartesian Displacement (RMSCD)")
                            st.caption(
                                "van de Streek & Neumann, *Acta Cryst.* **B66**, 544–558 (2010), Eq. 3 — "
                                "measures how much the structure moved during optimization. "
                                "**< 0.10 Å**: excellent · **< 0.25 Å**: correct · **> 0.25 Å**: suspicious"
                            )

                            h_mode = st.radio(
                                "Atoms included in RMSCD:",
                                ["Without H atoms",
                                 "With H atoms (all atoms)"],
                                index=0,
                                horizontal=True,
                            )
                            use_with_h = (h_mode.startswith("With H"))
                            data_key = 'with_h' if use_with_h else 'without_h'

                            rmscd_summary = []
                            for r in rmscd_results_list:
                                rd = r['rmscd_results']
                                sub = rd.get(data_key)
                                if sub is None:
                                    continue
                                rmscd_summary.append({
                                    'Structure': r['name'],
                                    'RMSCD (Å)': f"{sub['rmscd_A']:.4f}",
                                    'Max disp. (Å)': f"{sub['max_displacement_A']:.4f}",
                                    'Mean disp. (Å)': f"{sub['mean_displacement_A']:.4f}",
                                    'Atoms used': sub['n_atoms'],
                                    'H atoms': f"{'included' if use_with_h else 'excluded'} "
                                               f"({rd['n_h_atoms']})",
                                    'Quality': sub['quality'],
                                    'Interpretation': sub['interpretation'],
                                })
                            if rmscd_summary:
                                st.dataframe(pd.DataFrame(rmscd_summary), width='stretch', hide_index=True)

                            # ── Comparison bar chart (all structures) ─────────────────────────
                            if len(rmscd_results_list) > 1:
                                quality_colors = {
                                    'excellent': '#28A745',
                                    'good': '#17A2B8',
                                    'moderate': '#FFC107',
                                    'poor': '#DC3545',
                                }
                                valid = [r for r in rmscd_results_list if r['rmscd_results'].get(data_key)]
                                rmscd_vals = [r['rmscd_results'][data_key]['rmscd_A'] for r in valid]
                                rmscd_names = [r['name'] for r in valid]
                                bar_colors = [
                                    quality_colors.get(r['rmscd_results'][data_key]['quality'], 'steelblue')
                                    for r in valid
                                ]

                                fig_rmscd = go.Figure(data=go.Bar(
                                    x=rmscd_names,
                                    y=rmscd_vals,
                                    marker_color=bar_colors,
                                    text=[f"{v:.4f} Å" for v in rmscd_vals],
                                    textposition='auto',
                                    textfont=dict(size=16),
                                    hovertemplate='<b>%{x}</b><br>RMSCD: %{y:.4f} Å<extra></extra>'
                                ))
                                fig_rmscd.add_hline(
                                    y=0.25, line_dash="dash", line_color="orange", line_width=2,
                                    annotation_text="0.25 Å — suspicious threshold",
                                    annotation_font_size=16, annotation_font_color="orange"
                                )
                                fig_rmscd.add_hline(
                                    y=0.10, line_dash="dot", line_color="green", line_width=1.5,
                                    annotation_text="0.10 Å — excellent",
                                    annotation_font_size=16, annotation_font_color="green"
                                )
                                fig_rmscd.update_layout(
                                    title=dict(
                                        text=f"RMSCD Comparison — {'with' if use_with_h else 'without'} H atoms "
                                             f"(van de Streek & Neumann 2010)",
                                        font=dict(size=22)
                                    ),
                                    xaxis_title="Structure",
                                    yaxis_title="RMSCD (Å)",
                                    height=500,
                                    font=dict(size=18),
                                    xaxis=dict(tickangle=45, tickfont=dict(size=16), title_font=dict(size=20)),
                                    yaxis=dict(tickfont=dict(size=16), title_font=dict(size=20)),
                                    hoverlabel=dict(bgcolor="white", bordercolor="black",
                                                    font_size=18, font_family="Arial"),
                                )
                                st.plotly_chart(fig_rmscd, width='stretch')

                            # ── Per-structure expanders ───────────────────────────────────────
                            for r in rmscd_results_list:
                                rd = r['rmscd_results']
                                sub = rd.get(data_key)
                                if sub is None:
                                    continue

                                with st.expander(
                                        f"📋 Per-atom displacements: {r['name']} "
                                        f"(RMSCD = {sub['rmscd_A']:.4f} Å — {sub['quality']}, "
                                        f"{'with' if use_with_h else 'without'} H)"
                                ):
                                    st.info(sub['interpretation'])

                                    # Quick side-by-side metric comparison
                                    col_woh, col_wh = st.columns(2)
                                    with col_woh:
                                        s = rd.get('without_h')
                                        if s:
                                            st.metric(
                                                "RMSCD without H (paper convention)",
                                                f"{s['rmscd_A']:.4f} Å",
                                                help="Excludes H atoms per van de Streek & Neumann (2010)"
                                            )
                                    with col_wh:
                                        s = rd.get('with_h')
                                        if s:
                                            st.metric(
                                                "RMSCD with H (all atoms)",
                                                f"{s['rmscd_A']:.4f} Å",
                                                help="Includes all atoms including H"
                                            )

                                    df_per_atom = pd.DataFrame([
                                        {
                                            'Atom index': a['atom_index'],
                                            'Element': a['element'],
                                            'Displacement (Å)': f"{a['displacement_A']:.4f}"
                                        }
                                        for a in sub['per_atom_sorted']
                                    ])
                                    st.dataframe(df_per_atom, width='stretch', hide_index=True)

                                    disp_vals = [a['displacement_A'] for a in sub['per_atom_sorted']]
                                    atom_labels = [
                                        f"{a['element']}{a['atom_index']}"
                                        for a in sub['per_atom_sorted']
                                    ]
                                    # CPK/Jmol element colors
                                    CPK_COLORS = {
                                        'H': '#8a8a8a', 'He': '#5cb8c4', 'Li': '#8c3fc7', 'Be': '#6ea800',
                                        'B': '#d4601a', 'C': '#404040', 'N': '#2a3fd4', 'O': '#cc0000',
                                        'F': '#4caa10', 'Ne': '#3a8fa8', 'Na': '#7a3fd4', 'Mg': '#4a9900',
                                        'Al': '#7a6060', 'Si': '#b08050', 'P': '#cc6000', 'S': '#b8a000',
                                        'Cl': '#0db80d', 'Ar': '#3a90a8', 'K': '#6a2aaa', 'Ca': '#00b800',
                                        'Sc': '#7a7a7a', 'Ti': '#6a7a8a', 'V': '#6a6a80', 'Cr': '#4a5a90',
                                        'Mn': '#6a4a9a', 'Fe': '#b84010', 'Co': '#c0506a', 'Ni': '#208020',
                                        'Cu': '#a06010', 'Zn': '#505080', 'Ga': '#8a5050', 'Ge': '#406060',
                                        'As': '#8040c0', 'Se': '#cc7000', 'Br': '#801010', 'Kr': '#2a7a90',
                                        'Rb': '#501890', 'Sr': '#008800', 'Y': '#3a9090', 'Zr': '#3a8080',
                                        'Nb': '#308090', 'Mo': '#207070', 'Tc': '#106060', 'Ru': '#107070',
                                        'Rh': '#006878', 'Pd': '#005070', 'Ag': '#707070', 'Cd': '#cc9000',
                                        'In': '#704040', 'Sn': '#305060', 'Sb': '#6a3a8a', 'Te': '#a05800',
                                        'I': '#700070', 'Xe': '#207080', 'Cs': '#380f70', 'Ba': '#008800',
                                        'La': '#2090c0', 'Ce': '#c0b800', 'Pr': '#80b800', 'Nd': '#70a800',
                                        'Pm': '#609800', 'Sm': '#508800', 'Eu': '#307a60', 'Gd': '#207060',
                                        'Tb': '#106060', 'Dy': '#005050', 'Ho': '#007050', 'Er': '#006840',
                                        'Tm': '#005a30', 'Yb': '#004c20', 'Lu': '#004010', 'Hf': '#1080c0',
                                        'Ta': '#1070c0', 'W': '#1070a0', 'Re': '#105a80', 'Os': '#104a70',
                                        'Ir': '#0a3860', 'Pt': '#707080', 'Au': '#c09000', 'Hg': '#606070',
                                        'Tl': '#7a3830', 'Pb': '#383a40', 'Bi': '#6a2880', 'Po': '#804000',
                                        'At': '#503028', 'Rn': '#205060', 'Fr': '#280040', 'Ra': '#005000',
                                        'Ac': '#2060c0', 'Th': '#0080c0', 'Pa': '#0070c0', 'U': '#0060cc',
                                        'Np': '#0058cc', 'Pu': '#0048cc', 'Am': '#3030c0', 'Cm': '#5030b0',
                                    }
                                    DEFAULT_COLOR = '#CCCCCC'

                                    atom_colors = [
                                        CPK_COLORS.get(a['element'], DEFAULT_COLOR)
                                        for a in sub['per_atom_sorted']
                                    ]
                                    fig_pa = go.Figure(data=go.Bar(
                                        x=atom_labels,
                                        y=disp_vals,
                                        marker_color=atom_colors,
                                        text=[f"{v:.4f}" for v in disp_vals],
                                        textposition='auto',
                                        textfont=dict(size=16),
                                        hovertemplate=(
                                            '<b style="font-size:18px">%{x}</b><br>'
                                            '<span style="font-size:16px">Displacement: %{y:.4f} Å</span>'
                                            '<extra></extra>'
                                        )
                                    ))
                                    fig_pa.add_hline(
                                        y=0.25, line_dash="dash", line_color="orange", line_width=2,
                                        annotation_text="0.25 Å — suspicious threshold",
                                        annotation_font_size=16, annotation_font_color="orange"
                                    )
                                    fig_pa.add_hline(
                                        y=0.10, line_dash="dot", line_color="green", line_width=1.5,
                                        annotation_text="0.10 Å — excellent",
                                        annotation_font_size=16, annotation_font_color="green"
                                    )
                                    fig_pa.update_layout(
                                        title=dict(
                                            text=(
                                                f"Per-atom Cartesian displacements — {r['name']} "
                                                f"({'with' if use_with_h else 'without'} H)"
                                            ),
                                            font=dict(size=24),
                                        ),
                                        xaxis_title="Atom",
                                        yaxis_title="Cartesian displacement (Å)",
                                        height=550,
                                        font=dict(size=18),
                                        xaxis=dict(tickangle=45, tickfont=dict(size=16), title_font=dict(size=20)),
                                        yaxis=dict(tickfont=dict(size=16), title_font=dict(size=20)),
                                        hoverlabel=dict(bgcolor="white", bordercolor="black",
                                                        font_size=18, font_family="Arial"),
                                    )
                                    st.plotly_chart(fig_pa, width='stretch')

                                    # Download initial structure as CIF
                                    st.markdown("**📥 Download initial structure used for RMSCD comparison:**")
                                    try:
                                        initial_structure = st.session_state.structures.get(r['name'])
                                        if initial_structure is not None:
                                            cif_content = structure_to_cif(
                                                initial_structure, symprec=None)
                                            base_name = r['name'].rsplit('.', 1)[0] if '.' in r['name'] else r['name']
                                            cif_filename = f"{base_name}_initial_for_RMSCD.cif"
                                            st.download_button(
                                                label="📥 Download Initial Structure (CIF, original atom order)",
                                                data=cif_content,
                                                file_name=cif_filename,
                                                mime="chemical/x-cif",
                                                key=f"download_initial_cif_{r['name']}",
                                                help=(
                                                    "Structure as uploaded, in the exact atom order used as "
                                                    "the RMSCD reference. Saved as P1 (symprec=None) to "
                                                    "preserve atom ordering."
                                                ),
                                                type="primary"
                                            )
                                        else:
                                            st.warning("Initial structure not found in session state.")
                                    except Exception as _cif_err:
                                        st.error(f"Could not generate CIF: {_cif_err}")

                                    st.caption(rd['reference'])
                    st.subheader("📁 Download Optimized Structures")

                    col_download1, col_download2 = st.columns([2, 1])

                    with col_download1:
                        st.write("Download individual optimized POSCAR files:")

                        for result in geometry_results:
                            with st.expander(f"📁 {result['name']} - {result.get('convergence_status', 'Unknown')}",
                                             expanded=False):
                                convergence_status = result.get('convergence_status', '')
                                convergence_icon = "✅" if convergence_status and "CONVERGED" in convergence_status else "⚠️"

                                col_info, col_options = st.columns([1, 2])

                                with col_info:
                                    st.write(
                                        f"{convergence_icon} **Status:** {result.get('convergence_status', 'Unknown')}")
                                    if 'structure' in result and result['structure']:
                                        st.write(
                                            f"**Formula:** {result['structure'].composition.reduced_formula}")
                                        st.write(f"**Atoms:** {len(result['structure'])}")

                                with col_options:
                                    if 'structure' in result and result['structure']:
                                        # Format selector
                                        output_format = st.selectbox(
                                            "Output format:",
                                            ["POSCAR", "CIF", "LAMMPS", "XYZ"],
                                            key=f"format_{result['name']}",
                                            index=0
                                        )

                                        # Show format-specific options
                                        if output_format == "POSCAR":
                                            use_fractional = st.checkbox(
                                                "Fractional coordinates",
                                                value=True,
                                                key=f"poscar_frac_{result['name']}"
                                            )
                                            use_selective = st.checkbox(
                                                "Selective dynamics (all free)",
                                                value=False,
                                                key=f"poscar_sel_{result['name']}"
                                            )

                                        elif output_format == "LAMMPS":
                                            lmp_style = st.selectbox(
                                                "Atom style:",
                                                ["atomic", "charge", "full"],
                                                index=0,
                                                key=f"lmp_style_{result['name']}"
                                            )
                                            lmp_units = st.selectbox(
                                                "Units:",
                                                ["metal", "real", "si"],
                                                index=0,
                                                key=f"lmp_units_{result['name']}"
                                            )
                                            lmp_masses = st.checkbox(
                                                "Include masses",
                                                value=True,
                                                key=f"lmp_masses_{result['name']}"
                                            )
                                            lmp_skew = st.checkbox(
                                                "Force triclinic",
                                                value=False,
                                                key=f"lmp_skew_{result['name']}"
                                            )

                                        elif output_format == "CIF":
                                            cif_symprec = st.number_input(
                                                "Symmetry precision:",
                                                value=0.1,
                                                min_value=0.001,
                                                max_value=1.0,
                                                step=0.001,
                                                format="%.3f",
                                                key=f"cif_symprec_{result['name']}"
                                            )

                                        # Generate button
                                        if st.button(f"📥 Download {output_format}",
                                                     key=f"download_btn_{result['name']}_{output_format}",
                                                     type="primary"):
                                            try:
                                                base_name = result['name'].split('.')[0]
                                                structure = result['structure']

                                                if output_format == "POSCAR":
                                                    from pymatgen.io.ase import AseAtomsAdaptor
                                                    from ase.io import write
                                                    from ase.constraints import FixAtoms
                                                    from io import StringIO

                                                    # Convert to ASE
                                                    new_struct = Structure(structure.lattice, [], [])
                                                    for site in structure:
                                                        new_struct.append(
                                                            species=site.species,
                                                            coords=site.frac_coords,
                                                            coords_are_cartesian=False,
                                                        )

                                                    ase_structure = AseAtomsAdaptor.get_atoms(
                                                        new_struct)

                                                    if use_selective:
                                                        constraint = FixAtoms(
                                                            indices=[])  # All atoms free
                                                        ase_structure.set_constraint(constraint)

                                                    out = StringIO()
                                                    preserve_order = st.session_state.default_settings.get(
                                                        'geometry_optimization', {}
                                                    ).get('preserve_atom_order', False)
                                                    write(out, ase_structure, format="vasp",
                                                          direct=use_fractional, sort=(not preserve_order))
                                                    file_content = out.getvalue()
                                                    file_extension = ".vasp"
                                                    mime_type = "text/plain"

                                                elif output_format == "CIF":
                                                    from pymatgen.io.cif import CifWriter

                                                    new_struct = Structure(structure.lattice, [], [])
                                                    for site in structure:
                                                        species_dict = {}
                                                        for element, occupancy in site.species.items():
                                                            species_dict[element] = float(occupancy)
                                                        new_struct.append(
                                                            species=species_dict,
                                                            coords=site.frac_coords,
                                                            coords_are_cartesian=False,
                                                        )
                                                    preserve_order = st.session_state.default_settings.get(
                                                        'geometry_optimization', {}
                                                    ).get('preserve_atom_order', False)

                                                    effective_symprec = None if preserve_order else cif_symprec
                                                    file_content = structure_to_cif(
                                                        new_struct, symprec=effective_symprec)
                                                    file_extension = ".cif"
                                                    mime_type = "chemical/x-cif"

                                                elif output_format == "LAMMPS":
                                                    from pymatgen.io.ase import AseAtomsAdaptor
                                                    from ase.io import write
                                                    from io import StringIO

                                                    new_struct = Structure(structure.lattice, [], [])
                                                    for site in structure:
                                                        new_struct.append(
                                                            species=site.species,
                                                            coords=site.frac_coords,
                                                            coords_are_cartesian=False,
                                                        )

                                                    ase_structure = AseAtomsAdaptor.get_atoms(
                                                        new_struct)
                                                    out = StringIO()
                                                    write(
                                                        out, ase_structure, format="lammps-data",
                                                        atom_style=lmp_style, units=lmp_units,
                                                        masses=lmp_masses, force_skew=lmp_skew
                                                    )
                                                    file_content = out.getvalue()
                                                    file_extension = ".lmp"
                                                    mime_type = "text/plain"

                                                elif output_format == "XYZ":
                                                    xyz_lines = []
                                                    xyz_lines.append(str(len(structure)))

                                                    lattice_matrix = structure.lattice.matrix
                                                    lattice_string = " ".join(
                                                        [f"{x:.6f}" for row in lattice_matrix for x in row])

                                                    comment_line = f'Lattice="{lattice_string}" Properties=species:S:1:pos:R:3'
                                                    xyz_lines.append(comment_line)

                                                    for site in structure:
                                                        if site.is_ordered:
                                                            element = site.specie.symbol
                                                        else:
                                                            element = max(site.species.items(), key=lambda x: x[1])[
                                                                0].symbol

                                                        cart_coords = structure.lattice.get_cartesian_coords(
                                                            site.frac_coords)
                                                        xyz_lines.append(
                                                            f"{element} {cart_coords[0]:.6f} {cart_coords[1]:.6f} {cart_coords[2]:.6f}")

                                                    file_content = "\n".join(xyz_lines)
                                                    file_extension = ".xyz"
                                                    mime_type = "chemical/x-xyz"
                                                filename = f"optimized_{base_name}{file_extension}"
                                                st.download_button(
                                                    label=f"📥 Download {output_format} File",
                                                    data=file_content,
                                                    file_name=filename,
                                                    mime=mime_type,
                                                    key=f"final_download_{result['name']}_{output_format}",
                                                    type="secondary"
                                                )

                                            except Exception as e:
                                                st.error(f"Error generating {output_format}: {str(e)}")

                    with col_download2:
                        if len(geometry_results) > 1:
                            st.write("**Bulk Download Options:**")

                            bulk_formats = st.multiselect(
                                "Select formats:",
                                ["POSCAR", "CIF", "LAMMPS", "XYZ"],
                                default=["POSCAR"],
                                key="bulk_format_selector"
                            )

                            if "POSCAR" in bulk_formats:
                                st.write("**VASP POSCAR Options:**")
                                bulk_vasp_fractional = st.checkbox("Fractional coordinates", value=True,
                                                                   key="bulk_vasp_frac")
                                bulk_vasp_selective = st.checkbox("Selective dynamics (all free)", value=False,
                                                                  key="bulk_vasp_sel")

                            if "LAMMPS" in bulk_formats:
                                st.write("**LAMMPS Options:**")
                                bulk_lmp_style = st.selectbox("Atom style:", ["atomic", "charge", "full"], index=0,
                                                              key="bulk_lmp_style")
                                bulk_lmp_units = st.selectbox("Units:", ["metal", "real", "si"], index=0,
                                                              key="bulk_lmp_units")
                                bulk_lmp_masses = st.checkbox("Include masses", value=True, key="bulk_lmp_masses")
                                bulk_lmp_skew = st.checkbox("Force triclinic", value=False, key="bulk_lmp_skew")

                            if bulk_formats and st.button("📦 Generate ZIP", type="primary", key="generate_bulk_zip"):
                                try:
                                    zip_buffer = io.BytesIO()
                                    with zipfile.ZipFile(zip_buffer, 'w') as zip_file:
                                        for result in geometry_results:
                                            if 'structure' in result and result['structure']:
                                                base_name = result['name'].split('.')[0]
                                                structure = result['structure']

                                                for fmt in bulk_formats:
                                                    try:
                                                        if fmt == "POSCAR":
                                                            from pymatgen.io.ase import AseAtomsAdaptor
                                                            from ase.io import write
                                                            from ase.constraints import FixAtoms
                                                            from io import StringIO

                                                            # Convert to ASE
                                                            new_struct = Structure(structure.lattice, [], [])
                                                            for site in structure:
                                                                new_struct.append(
                                                                    species=site.species,
                                                                    coords=site.frac_coords,
                                                                    coords_are_cartesian=False,
                                                                )

                                                            ase_structure = AseAtomsAdaptor.get_atoms(new_struct)

                                                            if bulk_vasp_selective:
                                                                constraint = FixAtoms(indices=[])  # All atoms free
                                                                ase_structure.set_constraint(constraint)

                                                            out = StringIO()
                                                            preserve_order = st.session_state.default_settings.get(
                                                                'geometry_optimization', {}
                                                            ).get('preserve_atom_order', False)
                                                            write(out, ase_structure, format="vasp",
                                                                  direct=bulk_vasp_fractional,
                                                                  sort=(not preserve_order))
                                                            file_content = out.getvalue()
                                                            filename = f"POSCAR/{base_name}_POSCAR.vasp"

                                                        elif fmt == "CIF":
                                                            from pymatgen.io.cif import CifWriter

                                                            new_struct = Structure(structure.lattice, [], [])
                                                            for site in structure:
                                                                species_dict = {}
                                                                for element, occupancy in site.species.items():
                                                                    species_dict[element] = float(occupancy)
                                                                new_struct.append(
                                                                    species=species_dict,
                                                                    coords=site.frac_coords,
                                                                    coords_are_cartesian=False,
                                                                )
                                                            file_content = structure_to_cif(new_struct, symprec=0.1)
                                                            filename = f"CIF/{base_name}.cif"

                                                        elif fmt == "LAMMPS":
                                                            from pymatgen.io.ase import AseAtomsAdaptor
                                                            from ase.io import write
                                                            from io import StringIO

                                                            new_struct = Structure(structure.lattice, [], [])
                                                            for site in structure:
                                                                new_struct.append(
                                                                    species=site.species,
                                                                    coords=site.frac_coords,
                                                                    coords_are_cartesian=False,
                                                                )

                                                            ase_structure = AseAtomsAdaptor.get_atoms(new_struct)
                                                            out = StringIO()
                                                            write(
                                                                out, ase_structure, format="lammps-data",
                                                                atom_style=bulk_lmp_style, units=bulk_lmp_units,
                                                                masses=bulk_lmp_masses, force_skew=bulk_lmp_skew
                                                            )
                                                            file_content = out.getvalue()
                                                            filename = f"LAMMPS/{base_name}.lmp"

                                                        elif fmt == "XYZ":
                                                            xyz_lines = []
                                                            xyz_lines.append(str(len(structure)))

                                                            lattice_matrix = structure.lattice.matrix
                                                            lattice_string = " ".join(
                                                                [f"{x:.6f}" for row in lattice_matrix for x in row])

                                                            comment_line = f'Lattice="{lattice_string}" Properties=species:S:1:pos:R:3'
                                                            xyz_lines.append(comment_line)

                                                            for site in structure:
                                                                if site.is_ordered:
                                                                    element = site.specie.symbol
                                                                else:
                                                                    element = \
                                                                    max(site.species.items(), key=lambda x: x[1])[
                                                                        0].symbol

                                                                cart_coords = structure.lattice.get_cartesian_coords(
                                                                    site.frac_coords)
                                                                xyz_lines.append(
                                                                    f"{element} {cart_coords[0]:.6f} {cart_coords[1]:.6f} {cart_coords[2]:.6f}")

                                                            file_content = "\n".join(xyz_lines)
                                                            filename = f"XYZ/{base_name}.xyz"

                                                        zip_file.writestr(filename, file_content)

                                                    except Exception as e:
                                                        st.warning(f"Failed to convert {base_name} to {fmt}: {str(e)}")
                                                        continue

                                        # Add README
                                        readme_content = f"""Optimized Structures Package
                    =============================

                    This package contains {len(geometry_results)} optimized structures in the following formats:
                    {', '.join(bulk_formats)}

                    Structure Information:
                    """
                                        for result in geometry_results:
                                            readme_content += f"- {result['name']}: {result.get('convergence_status', 'Unknown status')}\n"

                                        readme_content += f"""
                    Generation Settings:
                    - VASP POSCAR: {'Fractional' if bulk_vasp_fractional else 'Cartesian'} coordinates"""
                                        if "POSCAR" in bulk_formats and bulk_vasp_selective:
                                            readme_content += ", Selective dynamics (all free)"
                                        if "LAMMPS" in bulk_formats:
                                            readme_content += f"""
                    - LAMMPS: {bulk_lmp_style} style, {bulk_lmp_units} units"""
                                            if bulk_lmp_masses:
                                                readme_content += ", with masses"
                                            if bulk_lmp_skew:
                                                readme_content += ", triclinic forced"

                                        readme_content += f"""

                    Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
                    """

                                        zip_file.writestr("README.txt", readme_content)

                                    st.download_button(
                                        label=f"📦 Download All ({', '.join(bulk_formats)})",
                                        data=zip_buffer.getvalue(),
                                        file_name="optimized_structures.zip",
                                        mime="application/zip",
                                        type='primary',
                                        key="download_bulk_zip_final"
                                    )

                                    st.success(f"✅ ZIP package created with {len(bulk_formats)} format(s)")

                                except Exception as e:
                                    st.error(f"Error creating ZIP package: {str(e)}")

                    st.subheader("📈 Optimization Summary")

                    summary_data = []
                    for result in geometry_results:
                        initial_structure = st.session_state.structures.get(result['name'])
                        final_structure = result['structure']

                        if initial_structure and final_structure:
                            volume_change = ((
                                                     final_structure.lattice.volume - initial_structure.lattice.volume) / initial_structure.lattice.volume) * 100

                            summary_data.append({
                                'Structure': result['name'],
                                'Convergence Status': result.get('convergence_status', 'Unknown'),
                                'Final Energy (eV)': f"{result['energy']:.6f}",
                                'Volume Change (%)': f"{volume_change:+.2f}",
                                'Formula': final_structure.composition.reduced_formula
                            })

                    if summary_data:
                        df_summary = pd.DataFrame(summary_data)
                        st.dataframe(df_summary, width='stretch', hide_index=True)

                #else:
                #    st.info(
                #        "No completed geometry optimizations found. Results will appear here after geometry optimization calculations finish.")



        with results_tab3:
            if len(elastic_results) > 1:
                st.subheader("🔧 Elastic Properties Comparison")

                elastic_comparison_data = []
                for result in elastic_results:
                    elastic_data = result['elastic_results']
                    bulk = elastic_data['bulk_modulus']
                    shear = elastic_data['shear_modulus']

                    row = {
                        'Structure': result['name'],
                        'Bulk Modulus (GPa)': f"{bulk['hill'] if bulk['hill'] is not None else bulk['voigt']:.1f}",
                        'Shear Modulus (GPa)': f"{shear['hill'] if shear['hill'] is not None else shear['voigt']:.1f}",
                        "Young's Modulus (GPa)": f"{elastic_data['youngs_modulus']:.1f}",
                        "Poisson's Ratio": f"{elastic_data['poisson_ratio']:.3f}",
                        'Density (g/cm³)': f"{elastic_data['density']:.3f}",
                        'Debye Temperature (K)': f"{elastic_data['debye_temperature']:.1f}",
                        'Mechanically Stable': "✅" if elastic_data['mechanical_stability'].get('mechanically_stable',
                                                                                               False) else "❌"
                    }

                    elastic_comparison_data.append(row)

                df_elastic_compare = pd.DataFrame(elastic_comparison_data)
                st.dataframe(df_elastic_compare, width='stretch', hide_index=True)

                st.subheader("📊 Elastic Constants Comparison")
                all_elements_elastic = set()
                for result in elastic_results:
                    structure_result = next((r for r in st.session_state.results if r['name'] == result['name']), None)
                    if structure_result and 'structure' in structure_result and structure_result['structure']:
                        for site in structure_result['structure']:
                            all_elements_elastic.add(site.specie.symbol)
                all_elements_elastic = sorted(list(all_elements_elastic))
                elastic_constants_data = []
                for result in elastic_results:
                    elastic_data = result['elastic_results']
                    elastic_tensor = np.array(elastic_data['elastic_tensor'])
                    structure_result = next((r for r in st.session_state.results if r['name'] == result['name']), None)

                    row = {
                        'Structure': result['name'],
                        'C11 (GPa)': f"{elastic_tensor[0, 0]:.1f}",
                        'C22 (GPa)': f"{elastic_tensor[1, 1]:.1f}",
                        'C33 (GPa)': f"{elastic_tensor[2, 2]:.1f}",
                        'C44 (GPa)': f"{elastic_tensor[3, 3]:.1f}",
                        'C55 (GPa)': f"{elastic_tensor[4, 4]:.1f}",
                        'C66 (GPa)': f"{elastic_tensor[5, 5]:.1f}",
                    }

                    if structure_result and 'structure' in structure_result and structure_result['structure']:
                        concentrations = get_atomic_concentrations_from_structure(structure_result['structure'])
                        for element in all_elements_elastic:
                            concentration = concentrations.get(element, 0)
                            row[f'{element} (%)'] = f"{concentration:.1f}" if concentration > 0 else "0.0"
                    else:
                        for element in all_elements_elastic:
                            row[f'{element} (%)'] = "N/A"

                    elastic_constants_data.append(row)

                df_elastic_constants = pd.DataFrame(elastic_constants_data)
                st.dataframe(df_elastic_constants, width='stretch', hide_index=True)

                if len(elastic_comparison_data) > 1:
                    structures = [r['name'] for r in elastic_results]

                    col_el_comp1, col_el_comp2 = st.columns(2)

                    with col_el_comp1:
                        bulk_values = []
                        shear_values = []

                        for result in elastic_results:
                            elastic_data = result['elastic_results']
                            bulk = elastic_data['bulk_modulus']
                            shear = elastic_data['shear_modulus']
                            bulk_values.append(bulk['hill'] if bulk['hill'] is not None else bulk['voigt'])
                            shear_values.append(shear['hill'] if shear['hill'] is not None else shear['voigt'])

                        fig_moduli_comp = go.Figure()

                        fig_moduli_comp.add_trace(go.Bar(
                            name='Bulk Modulus',
                            x=structures,
                            y=bulk_values,
                            marker_color='steelblue'
                        ))

                        fig_moduli_comp.add_trace(go.Bar(
                            name='Shear Modulus',
                            x=structures,
                            y=shear_values,
                            marker_color='orange'
                        ))

                        fig_moduli_comp.update_layout(
                            title=dict(text="Bulk vs Shear Modulus", font=dict(size=24)),
                            xaxis_title="Structure",
                            yaxis_title="Modulus (GPa)",
                            height=650,
                            barmode='group',
                            font=dict(size=20),
                            hoverlabel=dict(
                                bgcolor="white",
                                bordercolor="black",
                                font_size=20,
                                font_family="Arial"
                            ),
                            xaxis=dict(
                                tickangle=45,
                                title_font=dict(size=20),
                                tickfont=dict(size=20)
                            ),
                            yaxis=dict(
                                title_font=dict(size=20),
                                tickfont=dict(size=20)
                            ),
                            legend=dict(
                                font=dict(size=20)
                            )
                        )

                        st.plotly_chart(fig_moduli_comp, width='stretch')

                    with col_el_comp2:
                        density_values = [r['elastic_results']['density'] for r in elastic_results]

                        fig_density = go.Figure(data=go.Bar(
                            x=structures,
                            y=density_values,
                            marker_color='purple',
                            text=[f"{d:.2f}" for d in density_values],
                            textposition='auto'
                        ))

                        fig_density.update_layout(
                            title=dict(text="Density Comparison", font=dict(size=24)),
                            xaxis_title="Structure",
                            yaxis_title="Density (g/cm³)",
                            height=650,
                            font=dict(size=20),
                            hoverlabel=dict(
                                bgcolor="white",
                                bordercolor="black",
                                font_size=20,
                                font_family="Arial"
                            ),
                            xaxis=dict(
                                tickangle=45,
                                title_font=dict(size=20),
                                tickfont=dict(size=20)
                            ),
                            yaxis=dict(
                                title_font=dict(size=20),
                                tickfont=dict(size=20)
                            )
                        )

                        st.plotly_chart(fig_density, width='stretch')
    elif st.session_state.calculation_running:
        st.info("🔄 Calculations in progress... Results will appear here as each structure completes.")

        if st.session_state.current_structure_progress:
            progress_data = st.session_state.current_structure_progress
            st.progress(progress_data['progress'], text=f"Overall Progress: {progress_data['text']}")

        if st.session_state.current_optimization_info and st.session_state.current_optimization_info.get(
                'is_optimizing'):
            st.info(f"🔧 Currently optimizing: {st.session_state.current_optimization_info['structure']}")

    else:
        st.info("Results will appear here after calculations complete")

with tab4:
    st.header("Optimization Trajectories")

    if st.session_state.optimization_trajectories:
        st.info(
            "📋 Download XYZ trajectory files for each optimized structure. Files include lattice parameters, energies, and forces for each optimization step.")

        trajectory_summary = []
        for structure_name, trajectory in st.session_state.optimization_trajectories.items():
            if trajectory:
                initial_energy = trajectory[0]['energy']
                final_energy = trajectory[-1]['energy']
                energy_change = final_energy - initial_energy
                max_force_final = trajectory[-1]['max_force']
                n_steps = len(trajectory)

                trajectory_summary.append({
                    'Structure': structure_name,
                    'Steps': n_steps,
                    'Initial Energy (eV)': f"{initial_energy:.6f}",
                    'Final Energy (eV)': f"{final_energy:.6f}",
                    'Energy Change (eV)': f"{energy_change:.6f}",
                    'Final Max Force (eV/Å)': f"{max_force_final:.4f}"
                })

        if trajectory_summary:
            df_trajectories = pd.DataFrame(trajectory_summary)
            st.subheader("Trajectory Summary")
            st.dataframe(df_trajectories, width='stretch')

            st.subheader("Download Individual Trajectories")

            for structure_name, trajectory in st.session_state.optimization_trajectories.items():
                if trajectory:
                    col1, col2, col3 = st.columns([2, 1, 1])

                    with col1:
                        st.write(f"**{structure_name}**")
                        st.write(f"  • {len(trajectory)} optimization steps")
                        st.write(f"  • Energy change: {trajectory[-1]['energy'] - trajectory[0]['energy']:.6f} eV")

                    with col2:
                        xyz_content = create_xyz_content(trajectory, structure_name)
                        filename = f"trajectory_{structure_name.replace('.', '_')}.xyz"

                        st.download_button(
                            label="📥 Download XYZ",
                            data=xyz_content,
                            file_name=filename,
                            mime="text/plain",
                            key=f"download_{structure_name}",
                            help="Extended XYZ format with lattice parameters, energies, and forces", type='primary'
                        )

                    with col3:
                        if len(trajectory) > 1:
                            steps = [step['step'] for step in trajectory]
                            energies = [step['energy'] for step in trajectory]
                            max_forces = [step['max_force'] for step in trajectory]

                            from plotly.subplots import make_subplots

                            fig_traj = make_subplots(
                                rows=1, cols=2,
                                subplot_titles=('Energy vs Step', 'Max Force vs Step'),
                                specs=[[{"secondary_y": False}, {"secondary_y": False}]]
                            )

                            fig_traj.add_trace(
                                go.Scatter(
                                    x=steps,
                                    y=energies,
                                    mode='lines+markers',
                                    name='Energy',
                                    line=dict(width=2, color='blue'),
                                    marker=dict(size=4)
                                ),
                                row=1, col=1
                            )

                            fig_traj.add_trace(
                                go.Scatter(
                                    x=steps,
                                    y=max_forces,
                                    mode='lines+markers',
                                    name='Max Force',
                                    line=dict(width=2, color='red'),
                                    marker=dict(size=4)
                                ),
                                row=1, col=2
                            )

                            fig_traj.update_layout(
                                height=250,
                                margin=dict(l=40, r=20, t=40, b=40),
                                showlegend=False
                            )

                            fig_traj.update_xaxes(title_text="Optimization Step", row=1, col=1)
                            fig_traj.update_xaxes(title_text="Optimization Step", row=1, col=2)
                            fig_traj.update_yaxes(title_text="Energy (eV)", row=1, col=1)
                            fig_traj.update_yaxes(title_text="Max Force (eV/Å)", row=1, col=2)

                            st.plotly_chart(fig_traj, width='stretch', key=f"plot_{structure_name}")

            if len(st.session_state.optimization_trajectories) > 1:
                st.subheader("Download All Trajectories")

                zip_buffer = io.BytesIO()
                with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                    for structure_name, trajectory in st.session_state.optimization_trajectories.items():
                        if trajectory:
                            xyz_content = create_xyz_content(trajectory, structure_name)
                            filename = f"trajectory_{structure_name.replace('.', '_')}.xyz"
                            zip_file.writestr(filename, xyz_content)

                st.download_button(
                    label="📦 Download All Trajectories (ZIP)",
                    data=zip_buffer.getvalue(),
                    file_name="optimization_trajectories.zip",
                    mime="application/zip",
                    help="ZIP file containing all optimization trajectories in XYZ format", type='primary'
                )

        # with st.expander("📖 XYZ File Format Information"):
        #    st.markdown("""
        #    **Extended XYZ Format with Lattice Parameters:**#
        #
        #    Each XYZ file contains all optimization steps with:
        #    - **Line 1**: Number of atoms
        #    - **Line 2**: Comment line with:
        #      - Step number
        #      - Energy (eV)
        #      - Maximum force (eV/Å)
        #      - Lattice parameters (a, b, c, α, β, γ)
        #      - Properties specification
        #    - **Lines 3+**: Atomic coordinates and forces
        #      - Format: `Symbol X Y Z Fx Fy Fz`
        #
        #    **Example:**
        #    ```
        #    8
        #    Step 1 | Energy=-123.456789 eV | Max_Force=0.1234 eV/A | Lattice="5.123456 5.123456 5.123456 90.00 90.00 90.00" | Properties=species:S:1:pos:R:3:forces:R:3
        #    Ti  0.000000  0.000000  0.000000  0.001234 -0.002345  0.000123
        #    O   1.234567  1.234567  1.234567 -0.001234  0.002345 -0.000123
        #    ...
        #    ```
        #
        #    This format can be read by visualization software like OVITO, VMD, or ASE for trajectory analysis.
        #    """)

    else:
        st.info("🔄 Optimization trajectories will appear here after geometry optimization calculations complete.")
        st.markdown("""
        **Features:**
        - Download individual XYZ trajectory files for each structure
        - Files include lattice parameters, energies, and forces for each step
        - Energy vs. step plots for quick visualization
        - Bulk download option for multiple structures
        - Compatible with visualization software (OVITO, VMD, ASE)
        """)


if st.session_state.calculation_running:
    time.sleep(2)
    st.rerun()
