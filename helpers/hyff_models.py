"""HyFF (Tencent Hunyuan, Hyra) support.

HyFF ships its own ASE calculator:

    from hyff.calculator import HyFFCalculator
    atoms.calc = HyFFCalculator("mat-pro", engine="eager", device="cuda")

https://github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyff
(Apache-2.0). Weights download on first use from the repository's GitHub
release into ~/.cache/hyff/checkpoints (HYFF_HOME overrides the location).

Engine
------
The calculator's default engine on a GPU ("auto" -> "fast") compiles a CUDA
engine per system, and a process may hold at most two of them. Every workflow
in this app walks through many distinct structures (several input files,
phonon displacements, elastic strains, EOS points, GA candidates), so the
eager engine is always used here. That is the engine HyFF's own docs
recommend for screening many structures and for finite-difference phonons.
For long production MD on one system, HyFF's own `hyff md` is much faster.

Precision
---------
The eager engine runs in FP32 whatever the app's dtype setting says.

Charge / spin
-------------
The molecular models (OMol25) take the total charge and spin multiplicity
2S+1. They are set in the sidebar and passed as the calculator defaults;
atoms.info["charge"] / ["multiplicity"] still override them per structure.
The materials models are trained on neutral bulk data and use 0 / 1.
"""

HYFF_FAMILY_NAME = "HyFF (Tencent Hunyuan)"
HYFF_MODEL_PREFIX = "hyff:"

# The stored value is "hyff:<HyFF model name>".
HYFF_MODELS = {
    # --- Materials (OMat24 + MPtrj + sAlex + MDR phonons; H-Pu) ---
    "HyFF Mat-Pro V1.5 - Materials, 24.4M, H-Pu ⭐": f"{HYFF_MODEL_PREFIX}mat-pro",
    "HyFF Mat-Flash V1.5 - Materials, 3.0M, fastest": f"{HYFF_MODEL_PREFIX}mat-flash",
    "HyFF Mat-Pro-OMat - Materials, OMat24-only stage-1 checkpoint": f"{HYFF_MODEL_PREFIX}mat-pro-omat",
    "HyFF Mat-Flash-OMat - Materials, OMat24-only stage-1 checkpoint": f"{HYFF_MODEL_PREFIX}mat-flash-omat",
    # --- Molecules (OMol25; H-Bi; charge + spin) ---
    "HyFF Mol-Pro V1.5 - Molecules (OMol25), 24.4M ⭐": f"{HYFF_MODEL_PREFIX}mol-pro",
    "HyFF Mol-Flash V1.5 - Molecules (OMol25), 3.7M": f"{HYFF_MODEL_PREFIX}mol-flash",
    "HyFF Presto V1 - Molecules (OMol25), 2.3M": f"{HYFF_MODEL_PREFIX}presto",
    "HyFF Vivace V1 - Molecules (OMol25), 6.7M": f"{HYFF_MODEL_PREFIX}vivace",
    "HyFF Moderato V1 - Molecules (OMol25), 35M": f"{HYFF_MODEL_PREFIX}moderato",
    "HyFF Andante V1 - Molecules (OMol25), 175M, 0.7 GB download": f"{HYFF_MODEL_PREFIX}andante",
    "HyFF Largo V1 - Molecules (OMol25), 1.2B, 4.8 GB download": f"{HYFF_MODEL_PREFIX}largo",
}

_MATERIALS_MODELS = {"mat-pro", "mat-flash", "mat-pro-omat", "mat-flash-omat"}

# The versions HyFF's constraints.txt pins, except numpy: their numpy 1.26.4
# cannot be combined with matscipy 1.2.0 (numpy >= 2), so -c is not used.
HYFF_PIP = ('pip install "hyff[ase] @ git+https://github.com/Tencent-Hunyuan/Hyra-results.git'
            '#subdirectory=AI4Science/hyff" torch==2.7.1 triton==3.3.1 safetensors==0.6.2 '
            'warp-lang==1.10.1 nvalchemi-toolkit-ops==0.3.1')

HYFF_ENV_SETUP = {
    "pip": (f"{HYFF_PIP} ase==3.29.0 pymatgen==2026.10.24 pymatgen-core==2026.12.3 "
            "matscipy==1.2.0 phonopy==2.41.0 pandas matplotlib"),
    "note": (
        "HyFF needs an environment of its own (Linux, Python ≥ 3.12, torch ≥ 2.7, "
        "triton, warp-lang 1.10.1, nvalchemi-toolkit-ops 0.3.1) — locally, "
        "`pip install -r requirements/requirements-hyff.txt`. It installs from GitHub (no PyPI "
        "release). Weights download on first use to ~/.cache/hyff/checkpoints. "
        "CPU works; GPU runs were only tested by the authors on NVIDIA H20. "
        "Apache-2.0."
    ),
}

HYFF_DEFAULTS = {"charge": 0, "multiplicity": 1}
_ACTIVE_HYFF_SETTINGS = None


def set_active_hyff_settings(settings):
    """Remember the sidebar's charge / multiplicity for every script generator."""
    global _ACTIVE_HYFF_SETTINGS
    _ACTIVE_HYFF_SETTINGS = dict(settings) if settings else None


def get_active_hyff_settings(settings=None):
    merged = dict(HYFF_DEFAULTS)
    if _ACTIVE_HYFF_SETTINGS:
        merged.update(_ACTIVE_HYFF_SETTINGS)
    if settings:
        merged.update(settings)
    return merged


def is_hyff_model(selected_model_key=None, model_size=None):
    if isinstance(model_size, str) and model_size.startswith(HYFF_MODEL_PREFIX):
        return True
    return isinstance(selected_model_key, str) and selected_model_key in HYFF_MODELS


def hyff_model_name(model_size):
    """'hyff:mat-pro' -> 'mat-pro'."""
    return str(model_size)[len(HYFF_MODEL_PREFIX):] if str(model_size).startswith(
        HYFF_MODEL_PREFIX) else str(model_size)


def hyff_is_molecular(model_size):
    """True for the OMol25 models, which take a total charge and spin."""
    return hyff_model_name(model_size) not in _MATERIALS_MODELS


def _charge_spin(model_size, settings=None):
    if not hyff_is_molecular(model_size):
        return 0, 1
    s = get_active_hyff_settings(settings)
    return int(s["charge"]), int(s["multiplicity"])


def build_hyff_calculator(model_size, device="cpu", settings=None, log=None):
    """The ASE calculator for a live in-app run (eager engine, see module doc)."""
    log = log or (lambda _msg: None)
    from hyff.calculator import HyFFCalculator

    name = hyff_model_name(model_size)
    charge, mult = _charge_spin(model_size, settings)
    log(f"   Model: {name} | engine: eager (FP32) | device: {device}")
    if hyff_is_molecular(model_size):
        log(f"   Charge: {charge} | multiplicity: {mult}")
    return HyFFCalculator(name, charge=charge, multiplicity=mult,
                          engine="eager", device=device)


def generate_hyff_calculator_code(model_size, device="cpu", indent="", settings=None):
    """Return the `calculator = ...` block for a generated standalone script."""
    name = hyff_model_name(model_size)
    charge, mult = _charge_spin(model_size, settings)
    lines = [
        'print("🔧 Initializing HyFF (Tencent Hunyuan) calculator...")',
        f'print("🎯 Model:   {name}  (engine: eager, FP32)")',
        f'print("💻 Device:  {device}")',
    ]
    if hyff_is_molecular(model_size):
        lines.append(f'print("⚡ Charge: {charge} | multiplicity: {mult}")')
    lines += [
        '# Weights download on first use to ~/.cache/hyff/checkpoints.',
        '# The eager engine handles any number of distinct structures; the default',
        '# "fast" engine compiles per system and allows at most two per process.',
        'try:',
        '    from hyff.calculator import HyFFCalculator',
        'except ImportError as _hyff_ie:',
        '    print(f"❌ HyFF is not installed: {_hyff_ie}")',
        f"    print('   {HYFF_PIP}')",
        '    raise',
        'try:',
        f'    calculator = HyFFCalculator("{name}", charge={charge}, multiplicity={mult},',
        f'                                engine="eager", device="{device}")',
        f'    print("✅ HyFF {name} initialized on {device}")',
        'except Exception as e:',
        f'    print(f"❌ HyFF initialization failed on {device}: {{e}}")',
        '    raise',
    ]
    # Trailing newline on purpose: some templates (NEB) splice this block straight
    # in front of the next statement, so the last line is terminated here.
    return "\n".join(indent + line if line else "" for line in lines) + "\n"
