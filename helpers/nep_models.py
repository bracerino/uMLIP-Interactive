"""NEP (neuroevolution potential) support, evaluated by GPUMD.

NEP models are plain ``nep.txt`` files run by GPUMD (https://gpumd.org), a
standalone CUDA program, not a Python package. All GPUMD handling lives in
``helpers/nep_runtime.py``, which the app imports and which is pasted verbatim
into every generated script, so the app and the scripts run the same code.

How each workflow runs with a NEP model
---------------------------------------
* Molecular dynamics: natively in GPUMD (one ``run.in``; NVE / NVT / NPT,
  optional NPT pre-equilibration). Both the in-app run and the standalone
  script (``generate_gpumd_md_script``).
* Geometry optimization: natively in GPUMD (``minimize fire``) for atoms-only,
  full-cell and hydrostatic relaxations at zero pressure
  (``generate_gpumd_relax_script``). Other settings (fixed angles,
  tetragonal, external pressure, FixSymmetry, cell-only, selective dynamics)
  use the regular ASE script with GPUMD forces.
* Everything else (energies, phonons, elastic constants, EOS, NEB, GA, energy
  grid, tensile test, finite-T elastic): the regular scripts, with
  ``GPUMDNEPCalculator`` as the ASE calculator. Each evaluation is one GPUMD
  single point (~0.3 s start-up + model loading; ~1.5 s for NEP89).
  Workflows that run MD steps from Python (tensile test, finite-T elastic)
  pay that start-up per MD step.

NEP models run only in GPUMD. There is no CPU / torch fallback: when GPUMD is
missing or fails, the calculation stops with an error.
"""

import os
import re

NEP_FAMILY_NAME = "NEP (GPUMD)"
NEP_MODEL_PREFIX = "nep:"
NEP_CUSTOM = "nep:custom"

_GPUMD_RAW = "https://raw.githubusercontent.com/brucefan1983/GPUMD/master/potentials/nep/"

# model id -> (file name, download URL, description)
NEP_PRETRAINED = {
    "nep89": ("nep89_20250409.txt", _GPUMD_RAW + "nep89_20250409/nep89_20250409.txt",
              "NEP89: inorganic and organic materials, 89 elements (H-Pu)"),
    "unep-v1": ("Song-2024-UNEP-v1-AgAlAuCrCuMgMoNiPbPdPtTaTiVWZr.txt",
                _GPUMD_RAW + "Song-2024-UNEP-v1-AgAlAuCrCuMgMoNiPbPdPtTaTiVWZr.txt",
                "UNEP-v1: 16 metals and their alloys"),
    "c-2024": ("C_2024_NEP4.txt", _GPUMD_RAW + "C_2024_NEP4.txt",
               "General-purpose carbon"),
    "c-2022": ("C_2022_NEP4.txt", _GPUMD_RAW + "C_2022_NEP4.txt",
               "Amorphous carbon"),
    "si-4body": ("Si_2022_NEP4_4body.txt", _GPUMD_RAW + "Si_2022_NEP4_4body.txt",
                 "Silicon (4-body descriptor)"),
    "si-3body": ("Si_2022_NEP4_3body.txt", _GPUMD_RAW + "Si_2022_NEP4_3body.txt",
                 "Silicon (3-body descriptor)"),
    "si-5body": ("Si_2022_NEP4_5body.txt", _GPUMD_RAW + "Si_2022_NEP4_5body.txt",
                 "Silicon (5-body descriptor)"),
}

NEP_MODELS = {
    "NEP89 (2025-04-09) - 89 elements, inorganic + organic ⭐": "nep:nep89",
    "UNEP-v1 (Song 2024) - Ag Al Au Cr Cu Mg Mo Ni Pb Pd Pt Ta Ti V W Zr": "nep:unep-v1",
    "Carbon NEP4 (Fan 2024) - general-purpose C": "nep:c-2024",
    "Carbon NEP4 (Fan 2022) - amorphous C": "nep:c-2022",
    "Silicon NEP4 4-body (2022)": "nep:si-4body",
    "Silicon NEP4 3-body (2022)": "nep:si-3body",
    "Silicon NEP4 5-body (2022)": "nep:si-5body",
    "Custom NEP Model (local nep.txt) 🔧": NEP_CUSTOM,
}

NEP_ENV_SETUP = {
    "pip": "pip install ase==3.29.0 pymatgen==2025.10.7 phonopy==2.40.0 numpy pandas matplotlib",
    "note": (
        "NEP models run in **GPUMD**, a standalone CUDA program (no torch needed): "
        "`git clone https://github.com/brucefan1983/GPUMD && cd GPUMD/src && make gpumd` "
        "(set `-arch=sm_XX` in the makefile for your GPU), then put `gpumd` on PATH or "
        "`export GPUMD_COMMAND=/path/to/gpumd`. Pretrained models download on first use to "
        "~/.cache/nep_models (NEP_HOME overrides). NEP runs only in GPUMD (no CPU fallback)."
    ),
}

NEP_DEFAULTS = {"custom_path": "", "gpumd_command": "", "native_relax": True}
_ACTIVE_NEP_SETTINGS = None

_RUNTIME_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nep_runtime.py")
_MD_SECTION_MARKER = "#  MD run.in construction"


# ----------------------------------------------------------------------
#  Selection / settings
# ----------------------------------------------------------------------
def set_active_nep_settings(settings):
    """Remember the sidebar's NEP settings for every script generator."""
    global _ACTIVE_NEP_SETTINGS
    _ACTIVE_NEP_SETTINGS = dict(settings) if settings else None


def get_active_nep_settings(settings=None):
    merged = dict(NEP_DEFAULTS)
    if _ACTIVE_NEP_SETTINGS:
        merged.update(_ACTIVE_NEP_SETTINGS)
    if settings:
        merged.update(settings)
    return merged


def is_nep_model(selected_model_key=None, model_size=None):
    if isinstance(model_size, str) and model_size.startswith(NEP_MODEL_PREFIX):
        return True
    return isinstance(selected_model_key, str) and selected_model_key in NEP_MODELS


def nep_model_id(model_size):
    return str(model_size)[len(NEP_MODEL_PREFIX):]


def nep_is_custom(model_size):
    return str(model_size) == NEP_CUSTOM


def nep_cache_dir():
    return os.environ.get("NEP_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "nep_models")


def runtime_source(include_md=True):
    """The runtime module's text, optionally only up to the MD section."""
    with open(_RUNTIME_PATH, "r", encoding="utf-8") as fh:
        src = fh.read()
    if not include_md:
        cut = src.find(_MD_SECTION_MARKER)
        if cut > 0:
            # Back up to the start of the comment banner above the marker.
            cut = src.rfind("# ---", 0, cut)
            src = src[:cut].rstrip() + "\n# ======================== end of NEP / GPUMD runtime ========================\n"
    return src


def _runtime_module():
    from helpers import nep_runtime
    return nep_runtime


# ----------------------------------------------------------------------
#  Model file resolution (app side)
# ----------------------------------------------------------------------
def resolve_nep_model_path(model_size, settings=None, log=None):
    """Local path of the selected NEP model; downloads a pretrained one into
    the cache on first use."""
    log = log or (lambda _m: None)
    s = get_active_nep_settings(settings)
    if nep_is_custom(model_size):
        path = (s.get("custom_path") or "").strip()
        if not path:
            raise ValueError("Set the path to your nep.txt in the sidebar "
                             "(Custom NEP Model) to run it inside the app.")
        path = os.path.expanduser(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"NEP model not found: {path}")
        return os.path.abspath(path)
    fname, url, _ = NEP_PRETRAINED[nep_model_id(model_size)]
    cache = nep_cache_dir()
    path = os.path.join(cache, fname)
    if not os.path.isfile(path):
        import urllib.request
        os.makedirs(cache, exist_ok=True)
        log(f"   Downloading {fname} -> {cache}")
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


def build_nep_calculator(model_size, settings=None, log=None):
    """ASE calculator for a live in-app run."""
    log = log or (lambda _m: None)
    s = get_active_nep_settings(settings)
    rt = _runtime_module()
    path = resolve_nep_model_path(model_size, s, log)
    info = rt.nep_model_info(path)
    log(f"   Model: {os.path.basename(path)} | {len(info['elements'])} elements | "
        f"cutoff {info['rc_radial']}/{info['rc_angular']} Å")
    argv = rt.resolve_gpumd_command(s.get("gpumd_command"))   # raises if GPUMD is missing
    log(f"   GPUMD: {' '.join(argv)}; one GPUMD run per evaluation")
    return rt.make_nep_calculator(path, command=s.get("gpumd_command") or None)


# ----------------------------------------------------------------------
#  Code generation (script side)
# ----------------------------------------------------------------------
def nep_model_resolution_code(model_size, settings=None, var="NEP_MODEL_PATH"):
    """Code that puts the NEP model's path into ``var``.

    Pretrained: next to the script, else the cache, else download.
    Custom: the explicit path typed in the app, else a single nep*.txt file
    next to the script (so the script + model can be moved to another machine).
    """
    s = get_active_nep_settings(settings)
    if nep_is_custom(model_size):
        explicit = (s.get("custom_path") or "").strip()
        return f'''import os as _os, glob as _glob
def _find_nep_model():
    explicit = r"{explicit}".strip()
    if explicit:
        explicit = _os.path.expanduser(explicit)
        if _os.path.isfile(explicit):
            print("📁 Using explicit NEP model path: " + explicit)
            return _os.path.abspath(explicit)
        print("⚠️ NEP model not found at " + explicit + "; looking next to the script")
    script_dir = _os.path.dirname(_os.path.abspath(__file__))
    found = []
    for cand in sorted(_glob.glob(_os.path.join(script_dir, "*.txt"))):
        try:
            with open(cand) as fh:
                if fh.readline().split()[0].lower().startswith("nep"):
                    found.append(cand)
        except (OSError, IndexError):
            pass
    if not found:
        raise FileNotFoundError(
            "No NEP model (a .txt file whose first line starts with 'nep') found next to "
            "this script (" + script_dir + "). Put your nep.txt there, or set its path in "
            "the app before generating the script.")
    if len(found) > 1:
        print("⚠️ Several NEP model files found; using " + _os.path.basename(found[0]))
    print("📁 Auto-discovered NEP model: " + found[0])
    return found[0]
{var} = _find_nep_model()
'''
    fname, url, desc = NEP_PRETRAINED[nep_model_id(model_size)]
    return f'''import os as _os
def _find_nep_model():
    fname = "{fname}"   # {desc}
    url = "{url}"
    script_dir = _os.path.dirname(_os.path.abspath(__file__))
    local = _os.path.join(script_dir, fname)
    if _os.path.isfile(local):
        print("📁 NEP model next to the script: " + local)
        return local
    cache = _os.environ.get("NEP_HOME") or _os.path.join(_os.path.expanduser("~"), ".cache", "nep_models")
    cached = _os.path.join(cache, fname)
    if not _os.path.isfile(cached):
        import urllib.request
        _os.makedirs(cache, exist_ok=True)
        print("⬇️ Downloading " + fname + " -> " + cache)
        urllib.request.urlretrieve(url, cached + ".part")
        _os.replace(cached + ".part", cached)
    print("📁 NEP model: " + cached)
    return cached
{var} = _find_nep_model()
'''


def _gpumd_command_literal(settings):
    cmd = (get_active_nep_settings(settings).get("gpumd_command") or "").strip()
    return repr(cmd or None)


def generate_nep_calculator_code(model_size, indent="", settings=None, embed_runtime=True):
    """The `calculator = ...` block of a generated script: the GPUMD runtime
    (calculator part), the model lookup, and the calculator itself.

    embed_runtime=False (the on-screen core-code preview) imports the runtime
    instead of pasting its ~400 lines; None: the script already has the full
    runtime at module level (scripts that also run MD in GPUMD).
    """
    s = get_active_nep_settings(settings)
    if embed_runtime is None:
        body = "# (GPUMD runtime defined at module level above)\n"
    elif embed_runtime:
        body = runtime_source(include_md=False) + "\n"
    else:
        body = ("# GPUMD runtime: helpers/nep_runtime.py of uMLIP-Interactive (pasted in full\n"
                "# into the generated scripts).\n"
                "from helpers.nep_runtime import (make_nep_calculator, nep_model_info,\n"
                "                                 resolve_gpumd_command)\n")
    body += nep_model_resolution_code(model_size, s)
    body += f'''
# GPUMD executable: the path below, else $GPUMD_COMMAND, else `gpumd` on PATH.
GPUMD_COMMAND = {_gpumd_command_literal(s)}
# NEP runs only in GPUMD: no CPU fallback, the script stops if GPUMD is unavailable.
print("🔧 Initializing NEP calculator (GPUMD)...")
_nep_info = nep_model_info(NEP_MODEL_PATH)
print(f"🎯 NEP model: {{_os.path.basename(NEP_MODEL_PATH)}} | "
      f"{{len(_nep_info['elements'])}} elements | cutoff {{_nep_info['rc_radial']}}/{{_nep_info['rc_angular']}} Å")
try:
    calculator = make_nep_calculator(NEP_MODEL_PATH, command=GPUMD_COMMAND)
    print("✅ NEP via GPUMD: " + " ".join(resolve_gpumd_command(GPUMD_COMMAND))
          + " (one GPUMD run per energy/force evaluation)")
except Exception as e:
    print(f"❌ NEP/GPUMD initialization failed: {{e}}")
    raise
'''
    return "\n".join(indent + line if line.strip() else "" for line in body.splitlines()) + "\n"


# ----------------------------------------------------------------------
#  MD-driven workflows: their MD steps run inside GPUMD
# ----------------------------------------------------------------------
_TENSILE_OVERRIDES = '''
# --- NEP: every MD stage of the tensile test runs inside GPUMD ----------------
# The dynamics builders of this script are replaced by GPUMD ones: each
# equilibration / strain increment is a single GPUMD run (GPUMDDynamics replays
# the frames to the loggers afterwards), not one GPUMD call per MD step.
def _nep_tensile_md_params():
    p = tensile_params
    thermostat = str(p.get('nvt_thermostat', 'Langevin'))
    ensemble = ('NVE' if thermostat.startswith('NVE') else
                'NVT-Berendsen' if thermostat == 'Berendsen' else
                'NVT-Nose-Hoover' if thermostat == 'Nose-Hoover' else 'NVT-Langevin')
    return dict(ensemble=ensemble, temperature=float(p['temperature']),
                friction=float(p.get('friction', 0.02)),
                taut=float(p.get('thermostat_taut', 100.0)),
                taup=float(p.get('barostat_taup', 1000.0)),
                bulk_modulus=float(p.get('bulk_modulus', 140.0) or 140.0),
                target_pressure_gpa=0.0)


def _nep_build_nvt_dynamics(atoms, timestep_ase, grip_indices=None):
    # Grip atoms carry a FixAtoms constraint -> a fixed GPUMD group.
    return GPUMDDynamics(atoms, tensile_params['timestep'], _nep_tensile_md_params())


# --- The strain ramp itself in GPUMD ('deform'), many increments per GPUMD run ---
# GPUMD stretches the box at a constant rate so that it has exactly the length
# of increment i at the end of increment i, as the Python loop prescribes; the
# loop's own strain step is then skipped (the ramp already applied it).
# Settings GPUMD's deform cannot reproduce exactly (relaxation between strain
# steps, the Masked MTK barostat, a non-orthogonal cell) keep the per-increment
# procedure: one GPUMD run per increment.
_nep_ramp = {"decided": False, "ramp": None}
_nep_ase_apply_strain = apply_strain


def _nep_strain_params(direction_index):
    p = _nep_tensile_md_params()
    if tensile_params['use_npt_transverse'] and not tensile_params.get('use_boundary_grips', False):
        keep = [i != direction_index for i in range(3)]
        if tensile_params.get('transverse_barostat', 'Inhomogeneous Berendsen') == 'Masked MTK':
            p.update(ensemble='NPT (MTK Full)', pressure_coupling_type='axis_selective',
                     mtk_mask_a=keep[0], mtk_mask_b=keep[1], mtk_mask_c=keep[2])
        else:
            p.update(ensemble='NPT (Berendsen)', pressure_coupling_type='anisotropic',
                     berendsen_mask_a=keep[0], berendsen_mask_b=keep[1], berendsen_mask_c=keep[2])
    return p


def _nep_get_ramp(atoms, direction_index):
    if _nep_ramp["decided"]:
        return _nep_ramp["ramp"]
    _nep_ramp["decided"] = True
    p = tensile_params
    params = _nep_strain_params(direction_index)
    reason = None
    if p.get('relax_between_strain') and int(p.get('relax_steps', 0)) > 0:
        reason = "relaxation between strain steps is on"
    else:
        reason = GPUMDStrainRamp.unsupported_reason(atoms, direction_index, params)
    if reason:
        print(f"  ⚡ NEP: strain applied per increment, one GPUMD run each ({reason}).")
        return None
    n = int(p['md_steps_per_increment'])
    dstrain = (p['strain_rate'] / 100.0) * (n * p['timestep'] / 1000.0)
    recenter = None
    if p.get('use_boundary_grips', False) and p.get('boundary_grip_symmetric', True):
        left, right, _, _ = identify_grip_atoms(atoms, direction_index,
                                                p.get('boundary_grip_fraction', 0.08))
        recenter = (left, right)
    _nep_ramp["ramp"] = GPUMDStrainRamp(atoms, p['timestep'], direction_index, n, dstrain,
                                        p['max_strain'] / 100.0, params,
                                        recenter_groups=recenter)
    print("  ⚡ NEP: the strain ramp runs inside GPUMD (deform at a constant rate, many "
          "increments per GPUMD run; same box length as the stepwise loop at the end of "
          "every increment).")
    return _nep_ramp["ramp"]


def _nep_apply_strain(atoms, direction_index, strain_value):
    if _nep_get_ramp(atoms, direction_index) is not None:
        return      # GPUMD's deform applies the strain during the MD of this increment
    _nep_ase_apply_strain(atoms, direction_index, strain_value)


def _nep_build_strain_dynamics(atoms, timestep_ase, direction_index, grip_indices=None):
    ramp = _nep_ramp["ramp"]
    if ramp is not None and int(tensile_params.get('relax_steps', 0) if
                                tensile_params.get('relax_between_strain') else 0) == 0:
        return ramp.segment()
    # Per increment: grips -> NVT/NVE (as in the Python builder); transverse NPT
    # -> the strained axis held, the other two at 0 GPa.
    return GPUMDDynamics(atoms, tensile_params['timestep'], _nep_strain_params(direction_index))


def _nep_npt_berendsen(atoms, timestep=None, temperature_K=300.0, pressure_au=0.0,
                       taut=100.0 * units.fs, taup=1000.0 * units.fs,
                       compressibility_au=None, **_ignored):
    """The isotropic NPT equilibration (ASE's NPTBerendsen) as a GPUMD run:
    npt_ber iso for an orthogonal cell, npt_mttk iso otherwise (GPUMD's
    isotropic Berendsen needs an orthogonal box)."""
    cell = atoms.cell.array
    orthogonal = all(abs(cell[i, j]) < 1e-6 for i in range(3) for j in range(3) if i != j)
    bulk = (1.0 / (compressibility_au * units.GPa)) if compressibility_au else 140.0
    p = dict(temperature=float(temperature_K), target_pressure_gpa=float(pressure_au) / units.GPa,
             taut=float(taut) / units.fs, taup=float(taup) / units.fs, bulk_modulus=bulk,
             ensemble="NPT (Berendsen)" if orthogonal else "NPT (MTK Isotropic)",
             pressure_coupling_type="isotropic")
    return GPUMDDynamics(atoms, float(timestep) / units.fs, p)


globals()['build_nvt_dynamics'] = _nep_build_nvt_dynamics
globals()['build_strain_dynamics'] = _nep_build_strain_dynamics
globals()['NPTBerendsen'] = _nep_npt_berendsen
globals()['apply_strain'] = _nep_apply_strain
# The loggers see the replayed steps instantly; report GPUMD's real time per step.
ConsoleMDLogger.step_time_source = staticmethod(lambda: GPUMDDynamics.last_step_seconds)
print("⚡ NEP: MD stages run inside GPUMD (one GPUMD run per stage / strain increment)")
'''

_FINITE_T_OVERRIDES = '''
# --- NEP: every MD run of the workflow runs inside GPUMD ---------------------
# The NVT / NPT builders and the 0 K relaxation of this script are replaced by
# GPUMD ones: each NPT pre-equilibration and each strain-state run (or
# convergence segment) is a single GPUMD run; the stress samples are replayed
# from GPUMD's frames, so the analysis below is unchanged.
def _nep_build_nvt(atoms, temperature_K, timestep_ase, rng):
    thermostat = finite_t_params.get("nvt_thermostat", "Langevin")
    ensemble = {"Berendsen": "NVT-Berendsen", "Nose-Hoover": "NVT-Nose-Hoover"}.get(
        thermostat, "NVT-Langevin")
    return GPUMDDynamics(atoms, finite_t_params["timestep"], dict(
        ensemble=ensemble, temperature=float(temperature_K),
        friction=float(finite_t_params.get("friction", 0.02)),
        taut=float(finite_t_params.get("thermostat_taut", 100.0))))


def _nep_build_npt(atoms, temperature_K, pressure_au, timestep_ase, rng):
    barostat = finite_t_params.get("npt_barostat", "Berendsen (isotropic)")
    p = dict(temperature=float(temperature_K),
             target_pressure_gpa=float(pressure_au) / units.GPa,
             taut=float(finite_t_params.get("npt_ttime", 100.0)),
             taup=float(finite_t_params.get("npt_ptime", 1000.0)),
             bulk_modulus=float(finite_t_params.get("npt_bulk_modulus", 140.0) or 140.0))
    if barostat.startswith("Nose-Hoover"):
        p.update(ensemble="NPT (MTK Full)", pressure_coupling_type="full_anisotropic")
    elif barostat.startswith("Berendsen (anisotropic)"):
        p.update(ensemble="NPT (Berendsen)", pressure_coupling_type="anisotropic")
    else:
        p.update(ensemble="NPT (Berendsen)", pressure_coupling_type="isotropic")
    return GPUMDDynamics(atoms, finite_t_params["timestep"], p)


_nep_ase_relax_structure = relax_structure


def _nep_relax_structure(atoms):
    """0 K relaxation with GPUMD's FIRE minimizer (atoms, or atoms + full cell
    at zero pressure: what the ASE version does with its cell filter)."""
    if not finite_t_params.get("pre_optimize", True):
        return atoms
    if atoms.constraints:
        return _nep_ase_relax_structure(atoms)
    fmax = float(finite_t_params.get("pre_opt_fmax", 0.01))
    steps = int(finite_t_params.get("pre_opt_steps", 300))
    relax_cell = bool(finite_t_params.get("pre_opt_relax_cell", True))
    print("\\n--- 0 K relaxation in GPUMD (FIRE, fmax = %.4f eV/A, max %d steps, %s) ---"
          % (fmax, steps, "atoms + cell" if relax_cell else "atoms only"))
    calc = atoms.calc
    res = gpumd_relax(atoms, calc.model_filename, fmax=fmax, max_steps=steps,
                      box_change=relax_cell, command=calc.command)
    relaxed = res["atoms"]
    atoms.set_cell(relaxed.cell.array, scale_atoms=False)
    atoms.positions = relaxed.positions
    print("  Done in %d steps: fmax = %.5f eV/A, residual pressure = %.3f GPa, V = %.3f A^3"
          % (res["steps"], res["max_force"], res["pressure"], atoms.get_volume()))
    if not res["converged"]:
        print("  \\u26a0\\ufe0f  WARNING: 0 K relaxation did not converge to the requested fmax.")
    return atoms


globals()['build_nvt'] = _nep_build_nvt
globals()['build_npt'] = _nep_build_npt
globals()['relax_structure'] = _nep_relax_structure
print("⚡ NEP: MD runs and the 0 K relaxation run inside GPUMD (one GPUMD run each)")
'''

NEP_MD_OVERRIDES = {"tensile": _TENSILE_OVERRIDES, "finite_t": _FINITE_T_OVERRIDES}


# ----------------------------------------------------------------------
#  torch is optional in NEP scripts
# ----------------------------------------------------------------------
_NEP_MARKER = "GPUMDNEPCalculator"
_TORCH_FALLBACK = '''# The NEP model is evaluated ONLY by GPUMD; nothing here computes with torch.
# The script's shared boilerplate still has a few torch housekeeping lines
# (torch.set_num_threads, default dtype), so when torch is not installed they
# are made no-ops instead of crashing the import.
import sys as _sys_nep
try:
    import torch  # noqa: F401
except ImportError:
    import types as _types_nep

    class _NoTorch:
        def __call__(self, *args, **kwargs):
            return self

        def __getattr__(self, name):
            return self

        def __bool__(self):
            return False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _NoTorchModule(_types_nep.ModuleType):
        float32 = "float32"
        float64 = "float64"

        def __getattr__(self, name):
            return _NoTorch()

    _sys_nep.modules["torch"] = _NoTorchModule("torch")

'''


def add_nep_torch_fallback(code):
    """Make ``import torch`` optional in a NEP script; others pass through."""
    if _NEP_MARKER not in code or "_NoTorchModule" in code:
        return code
    import ast
    lines = code.splitlines(keepends=True)
    at = 1 if lines and lines[0].startswith("#!") else 0
    try:
        tree = ast.parse(code)
        for stmt in tree.body:
            is_doc = (stmt is tree.body[0] and isinstance(stmt, ast.Expr)
                      and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str))
            is_future = isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"
            if not (is_doc or is_future):
                break
            at = stmt.end_lineno
    except SyntaxError:
        pass
    return "".join(lines[:at] + [_TORCH_FALLBACK] + lines[at:])


# ----------------------------------------------------------------------
#  Native GPUMD scripts
# ----------------------------------------------------------------------
def nep_native_relax_supported(optimization_params):
    """(ok, reason): can GPUMD's own minimizer do this geometry optimization?

    GPUMD's FIRE minimizer relaxes the atoms, optionally with the full cell
    (all 6 components) or only isotropically, always to zero pressure.
    """
    p = optimization_params or {}
    opt_type = p.get("optimization_type", "Both atoms and cell")
    if opt_type == "Cell only (fixed atoms)":
        return False, "cell-only relaxation"
    if p.get("fix_symmetry"):
        return False, "FixSymmetry"
    if opt_type == "Both atoms and cell":
        if float(p.get("pressure", 0.0) or 0.0) != 0.0:
            return False, "an external pressure"
        if not p.get("hydrostatic_strain"):
            cc = p.get("cell_constraint") or ""
            if cc != "Full cell (lattice + angles)":
                return False, f"the cell constraint '{cc}'"
    return True, ""


def _md_params_literal(md_params):
    import pprint
    keep = {k: v for k, v in md_params.items()
            if k not in ("use_fairchem", "fairchem_key", "fairchem_model_name", "fairchem_task")}
    return pprint.pformat(keep, indent=4, width=100, sort_dicts=False)


_STRUCTURE_LOADER = '''
STRUCTURE_PATTERNS = ["*.cif", "*.vasp", "*.poscar", "POSCAR*", "CONTCAR*", "*.xyz", "*.extxyz", "*.lmp"]


def find_structures(folder="."):
    """Structure files next to the script (same patterns as the other scripts).
    Files this script writes itself are skipped."""
    import glob
    files = []
    for pat in STRUCTURE_PATTERNS:
        files.extend(glob.glob(os.path.join(folder, pat)))
    skip = ("model.xyz", "movie.xyz", "restart.xyz", "relaxed.xyz", "sp.xyz")
    return sorted({f for f in files if os.path.basename(f) not in skip})


def load_structure(path):
    from ase.io import read
    name = os.path.basename(path).lower()
    if name.endswith(".lmp"):
        return read(path, format="lammps-data", atom_style="atomic")
    if name.startswith(("poscar", "contcar")) or name.endswith((".vasp", ".poscar")):
        return read(path, format="vasp")
    return read(path)
'''


def generate_gpumd_md_script(md_params, model_size, settings=None):
    """Standalone MD script that runs the whole trajectory inside GPUMD.

    Outputs match the ASE MD script, so the temperature / pressure sweep
    driver works unchanged: md_results/md_<name>.xyz, md_<name>_data.csv,
    md_<name>_final.vasp (+ run.in and raw GPUMD files in md_results/gpumd_<name>/).
    """
    s = get_active_nep_settings(settings)
    resolution = nep_model_resolution_code(model_size, s)
    return f'''#!/usr/bin/env python3
"""
Molecular dynamics with a NEP model, run natively by GPUMD.
Generated by uMLIP-Interactive.

Every structure file next to this script gets its own GPUMD job in
md_results/gpumd_<name>/ (run.in, model.xyz, thermo.out, movie.xyz, gpumd.log).
The results are converted to the same files the ASE MD scripts write:
  md_results/md_<name>.xyz          trajectory (extended XYZ)
  md_results/md_<name>_data.csv     time, cell, energies, T, P
  md_results/md_<name>_final.vasp   last structure
  md_results/md_<name>_plots.png    T / E / P / V vs time

Requirements: GPUMD (https://gpumd.org) built for your GPU and on PATH
(or GPUMD_COMMAND), plus  pip install ase numpy matplotlib
Run:  python run_md_simulation.py
"""
import os
import sys
import time
import numpy as np
from ase.io import write

{runtime_source(include_md=True)}

md_params = {_md_params_literal(md_params)}

# ============================================================
#  SWEEP ANCHOR — used by run_sweep.sh to inject a swept value.
#  Do NOT change the format of the two lines that end with
#  "# SWEEP_TEMPERATURE" / "# SWEEP_PRESSURE_GPA".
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

# GPUMD executable: the path below, else $GPUMD_COMMAND, else `gpumd` on PATH.
GPUMD_COMMAND = {_gpumd_command_literal(s)}

{resolution}
{_STRUCTURE_LOADER}

def make_plots(records, out_png, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed: no plots)")
        return
    t = [r["time_ps"] for r in records]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax[0, 0].plot(t, [r["temperature"] for r in records]); ax[0, 0].set_ylabel("T (K)")
    ax[0, 1].plot(t, [r["potential_energy"] for r in records], label="Epot")
    ax[0, 1].plot(t, [r["total_energy"] for r in records], label="Etot")
    ax[0, 1].set_ylabel("Energy (eV)"); ax[0, 1].legend()
    ax[1, 0].plot(t, [r["pressure"] for r in records]); ax[1, 0].set_ylabel("P (GPa)")
    ax[1, 1].plot(t, [r["volume"] for r in records]); ax[1, 1].set_ylabel("Volume (Å³)")
    for a in ax.flat:
        a.set_xlabel("Time (ps)")
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def run_one(path):
    basename = os.path.splitext(os.path.basename(path))[0]
    atoms = load_structure(path)
    out_dir = "md_results"
    work = os.path.join(out_dir, f"gpumd_{{basename}}")
    prefix = os.path.join(out_dir, f"md_{{basename}}")
    print(f"\\n{{'=' * 60}}\\n🌡️  {{basename}}: {{len(atoms)}} atoms, {{md_params['ensemble']}}, "
          f"T = {{md_params['temperature']}} K, {{md_params['n_steps']}} steps x {{md_params['timestep']}} fs")
    res = gpumd_md(atoms, NEP_MODEL_PATH, md_params, work, command=GPUMD_COMMAND, log=print)
    recs = [r for r in res["records"] if r["stage"] == "production"]
    pre = [r for r in res["records"] if r["stage"] == "pre_npt"]
    if pre:
        write_md_csv(pre, prefix + "_preNPT_data.csv")
    write_md_csv(recs, prefix + "_data.csv")
    frames = res["frames"]
    for i, fr in enumerate(frames):
        fr.info["step"] = (i + 1) * int(md_params.get("traj_interval", 10))
    if frames:
        write(prefix + ".xyz", frames, format="extxyz")
    write(prefix + "_final.vasp", res["final_atoms"], format="vasp", direct=True)
    if recs:
        make_plots(recs, prefix + "_plots.png", f"{{basename}} — {{md_params['ensemble']}} (GPUMD)")
        tail = recs[len(recs) // 2:]
        print(f"  ✅ Done in {{res['elapsed']:.1f}} s. Mean over 2nd half: "
              f"T = {{np.mean([r['temperature'] for r in tail]):.1f}} K, "
              f"P = {{np.mean([r['pressure'] for r in tail]):.3f}} GPa, "
              f"V = {{np.mean([r['volume'] for r in tail]):.3f}} Å³")
    return res


def main():
    os.makedirs("md_results", exist_ok=True)
    structures = find_structures(".")
    if not structures:
        print("❌ No structure files (.cif, .vasp, POSCAR, .xyz, .lmp) next to this script.")
        sys.exit(1)
    print(f"Found {{len(structures)}} structure(s): {{', '.join(os.path.basename(s) for s in structures)}}")
    t0 = time.time()
    failed = []
    for path in structures:
        try:
            run_one(path)
        except Exception as e:
            print(f"❌ {{os.path.basename(path)}} failed: {{e}}")
            failed.append(path)
    print(f"\\n🏁 All done in {{time.time() - t0:.1f}} s"
          + (f" ({{len(failed)}} failed)" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
'''


def generate_gpumd_relax_script(optimization_params, model_size, settings=None,
                                structures=None):
    """Standalone geometry optimization run by GPUMD's FIRE minimizer.

    structures: optional {name: pymatgen Structure}; embedded in the script
    (used instead of the structure files next to it).
    """
    s = get_active_nep_settings(settings)
    embedded = {}
    for name, struct in (structures or {}).items():
        if hasattr(struct, "to"):
            base = name.rsplit(".", 1)[0] if "." in name else name
            embedded[base] = struct.to(fmt="poscar")
    p = optimization_params or {}
    opt_type = p.get("optimization_type", "Both atoms and cell")
    box = opt_type == "Both atoms and cell"
    hydro = bool(box and p.get("hydrostatic_strain"))
    fmax = float(p.get("fmax", 0.01))
    steps = int(p.get("max_steps", 800))
    mode = ("atoms + cell (hydrostatic)" if hydro else "atoms + full cell") if box else "atoms only"
    return f'''#!/usr/bin/env python3
"""
Geometry optimization with a NEP model, run natively by GPUMD (FIRE).
Generated by uMLIP-Interactive.

Mode: {mode}; fmax = {fmax} eV/Å; at most {steps} steps; zero target pressure.

Every structure file next to this script is relaxed in its own GPUMD job
(optimized_structures/gpumd_<name>/). Results:
  optimized_structures/<name>_optimized.vasp   relaxed structure (POSCAR)
  optimized_structures/<name>_optimized.xyz    relaxed structure (extended XYZ)
  optimization_results.csv                     energies, forces, cells

Requirements: GPUMD (https://gpumd.org) on PATH (or GPUMD_COMMAND), plus
pip install ase numpy pandas
"""
import os
import sys
import time
import numpy as np
from ase.io import write

{runtime_source(include_md=True)}

# Structures embedded by the app (empty: use the structure files next to this script).
EMBEDDED_STRUCTURES = {embedded!r}

FMAX = {fmax}
MAX_STEPS = {steps}
BOX_CHANGE = {box}
HYDROSTATIC = {hydro}

# GPUMD executable: the path below, else $GPUMD_COMMAND, else `gpumd` on PATH.
GPUMD_COMMAND = {_gpumd_command_literal(s)}

{nep_model_resolution_code(model_size, s)}
{_STRUCTURE_LOADER}

def main():
    out_dir = "optimized_structures"
    os.makedirs(out_dir, exist_ok=True)
    structures = list(EMBEDDED_STRUCTURES) or find_structures(".")
    if not structures:
        print("❌ No structure files (.cif, .vasp, POSCAR, .xyz, .lmp) next to this script.")
        sys.exit(1)
    rows = []
    t_all = time.time()
    for path in structures:
        if path in EMBEDDED_STRUCTURES:
            import io
            from ase.io import read
            name = path
            atoms = read(io.StringIO(EMBEDDED_STRUCTURES[path]), format="vasp")
        else:
            name = os.path.splitext(os.path.basename(path))[0]
            atoms = load_structure(path)
        a0, b0, c0, al0, be0, ga0 = atoms.cell.cellpar()
        v0 = atoms.get_volume() if all(atoms.pbc) else float("nan")
        print(f"\\n{{'=' * 60}}\\n🔧 {{name}}: {{len(atoms)}} atoms")
        t0 = time.time()
        try:
            res = gpumd_relax(atoms, NEP_MODEL_PATH, fmax=FMAX, max_steps=MAX_STEPS,
                              box_change=BOX_CHANGE, hydrostatic=HYDROSTATIC,
                              workdir=os.path.join(out_dir, f"gpumd_{{name}}"),
                              command=GPUMD_COMMAND)
        except Exception as e:
            print(f"❌ {{name}} failed: {{e}}")
            rows.append({{"structure": name, "status": f"failed: {{e}}"}})
            continue
        relaxed = res["atoms"]
        for step, e, f, p in res["history"]:
            print(f"   step {{step:5d}}: E = {{e:.6f}} eV, f_max = {{f:.5f}} eV/Å"
                  + (f", P = {{p:.4f}} GPa" if p is not None else ""))
        write(os.path.join(out_dir, f"{{name}}_optimized.vasp"), relaxed, format="vasp", direct=True)
        write(os.path.join(out_dir, f"{{name}}_optimized.xyz"), relaxed, format="extxyz")
        a, b, c, al, be, ga = relaxed.cell.cellpar()
        v = relaxed.get_volume() if all(relaxed.pbc) else float("nan")
        status = "converged" if res["converged"] else "NOT converged (max steps)"
        print(f"  {{'✅' if res['converged'] else '⚠️'}} {{status}} in {{res['steps']}} steps, "
              f"{{time.time() - t0:.1f}} s: E = {{res['energy']:.6f}} eV "
              f"({{res['energy'] / len(relaxed):.6f}} eV/atom), max force = {{res['max_force']:.5f}} eV/Å, "
              f"P = {{res['pressure']:.4f}} GPa")
        if BOX_CHANGE:
            print(f"     a = {{a0:.4f}} -> {{a:.4f}}, b = {{b0:.4f}} -> {{b:.4f}}, c = {{c0:.4f}} -> {{c:.4f}} Å, "
                  f"V = {{v0:.3f}} -> {{v:.3f}} Å³")
        rows.append({{
            "structure": name, "status": status, "steps": res["steps"], "n_atoms": len(relaxed),
            "energy_eV": res["energy"], "energy_per_atom_eV": res["energy"] / len(relaxed),
            "max_force_eV_A": res["max_force"], "pressure_GPa": res["pressure"],
            "a_A": a, "b_A": b, "c_A": c, "alpha_deg": al, "beta_deg": be, "gamma_deg": ga,
            "volume_A3": v, "initial_volume_A3": v0,
            "time_s": time.time() - t0,
        }})
    try:
        import pandas as pd
        pd.DataFrame(rows).to_csv("optimization_results.csv", index=False)
    except ImportError:
        import csv
        keys = sorted({{k for r in rows for k in r}})
        with open("optimization_results.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(f"\\n🏁 {{len(rows)}} structure(s) in {{time.time() - t_all:.1f}} s -> optimization_results.csv")


if __name__ == "__main__":
    main()
'''


# ----------------------------------------------------------------------
#  In-app MD (native GPUMD)
# ----------------------------------------------------------------------
def run_gpumd_md_in_app(atoms, model_size, md_params, log_queue, structure_name,
                        stop_event=None, workdir_root=None, settings=None):
    """In-app MD for a NEP model: the whole run inside GPUMD, with live
    progress in the calculation log. Returns the same dict layout as
    helpers.MD_settings.run_md_simulation."""
    import time
    import traceback
    import numpy as np
    rt = _runtime_module()
    log = log_queue.put
    s = get_active_nep_settings(settings)
    try:
        if md_params.get('use_fairchem'):
            raise ValueError("The Fairchem (UMA) override cannot be combined with a NEP model.")
        path = resolve_nep_model_path(model_size, s, log)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", structure_name)
        root = workdir_root or os.path.join(os.getcwd(), "results_backup", "gpumd_md")
        workdir = os.path.join(root, f"{safe}_{time.strftime('%Y%m%d_%H%M%S')}")
        log(f"Starting GPUMD MD for {structure_name} ({md_params['ensemble']}, "
            f"{md_params['n_steps']} steps)")

        def _progress(step, total, row, elapsed):
            remaining = (total - step) * elapsed / step if step else 0.0
            log_queue.put({
                'type': 'md_step', 'structure': structure_name,
                'step': step, 'total_steps': total,
                'progress': min(1.0, step / total) if total else 1.0,
                'potential_energy': float(row[2]), 'kinetic_energy': float(row[1]),
                'total_energy': float(row[1] + row[2]), 'temperature': float(row[0]),
                'pressure': float(np.mean(row[3:6])),
                'elapsed_time': elapsed, 'estimated_remaining_time': remaining,
                'avg_time_per_step': elapsed / step if step else 0.0,
            })

        res = rt.gpumd_md(atoms, path, md_params, workdir,
                          command=s.get("gpumd_command") or None, log=log,
                          stop_event=stop_event, progress=_progress)
        log(f"  GPUMD files: {workdir}")
        frames = res["frames"]
        traj_iv = max(1, int(md_params.get("traj_interval", 10)))
        total_mass = float(atoms.get_masses().sum())
        _keys = ("step", "time_ps", "potential_energy", "kinetic_energy",
                 "total_energy", "temperature", "pressure", "volume")

        def _entry(rec, positions, velocities, cell):
            d = {k: rec[k] for k in _keys}
            d.update({"positions": positions, "velocities": velocities,
                      "cell": np.array(cell), "mass": total_mass, "max_force": 0.0})
            return d

        def _traj(stage):
            """Like the ASE logger: one entry per saved trajectory frame, with
            the thermo row of that step (or the nearest one before it)."""
            recs = [r for r in res["records"] if r["stage"] == stage]
            if not recs:
                return []
            zeros = np.zeros((len(atoms), 3))
            if stage != "production" or not frames:
                # No coordinates saved for this stage: thermo rows only.
                return [_entry(r, atoms.get_positions(), zeros, r["cell"]) for r in recs]
            out, j = [], 0
            for i, fr in enumerate(frames):
                step = (i + 1) * traj_iv
                while j + 1 < len(recs) and recs[j + 1]["step"] <= step:
                    j += 1
                vel = fr.get_velocities()
                out.append(_entry(dict(recs[j], step=step,
                                       time_ps=step * md_params["timestep"] / 1000.0),
                                  fr.positions.copy(),
                                  zeros if vel is None else vel.copy(),
                                  fr.cell.array))
            return out

        final = res["final_atoms"]
        prod = [r for r in res["records"] if r["stage"] == "production"]
        last = prod[-1] if prod else (res["records"][-1] if res["records"] else None)
        steps_run = last["step"] if prod else 0
        final_energy = last["potential_energy"] if last else float("nan")
        from ase import units
        from ase.calculators.singlepoint import SinglePointCalculator
        if last:
            final.calc = SinglePointCalculator(
                final, energy=final_energy, free_energy=final_energy,
                stress=-np.array(last["stress_voigt_gpa"]) * units.GPa)
        return {
            'success': True,
            'stopped': res["stopped"],
            'trajectory_data': _traj("production"),
            'pre_npt_trajectory_data': _traj("pre_npt"),
            'symbols': final.get_chemical_symbols(),
            'final_atoms': final,
            'final_energy': final_energy,
            'final_temperature': last["temperature"] if last else None,
            'final_pressure': last["pressure"] if last else None,
            'total_steps_run': steps_run,
            'simulation_time_ps': steps_run * md_params['timestep'] / 1000.0,
            'elapsed_time_seconds': res["elapsed"],
            'md_params': md_params,
            'gpumd_run_in': res["run_in"],
            'gpumd_workdir': workdir,
        }
    except Exception as e:
        log(f"❌ GPUMD MD failed for {structure_name}: {e}")
        log(f"Traceback: {traceback.format_exc()}")
        return {'success': False, 'error': str(e), 'traceback': traceback.format_exc()}
