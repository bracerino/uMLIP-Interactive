"""TurboMACE engine for MACE models (sidebar option "TurboMACE engine").

TurboMACE (https://github.com/SMTG-Bham/TurboMACE, arXiv:2612.15932) evaluates
trained mace-torch models with its own C++/CUDA engine: same model, same
results, several times faster. A mace-torch model is converted once to a
.tmace program; after that TurboMACE's ASE calculator replaces mace-torch.

How it is wired in
------------------
Every generator builds the usual mace-torch calculator first (foundation,
custom, multi-head, D3 ...). When the option is on, one line is appended to
that calculator block:

    calculator = turbomace_from_mace(calculator)

which swaps the mace-torch part for TurboMACE:
  * the model is converted from the loaded weights and cached in
    ~/.cache/turbomace/ (TURBOMACE_CACHE overrides) under a hash of the
    weights, so every model, custom model and fp32/fp64 weight set gets its
    own file and the conversion runs only once;
  * device and precision follow the mace-torch calculator that was actually
    built (cuda/cpu, float32/float64), so a CPU fallback stays consistent;
  * the selected head of a multi-head model is kept;
  * a D3 correction (SumCalculator of MACE + TorchDFTD3) stays as it is, only
    the MACE part is replaced.

The same source (TURBOMACE_SRC) is embedded in generated scripts and executed
for in-app runs, so both behave identically.

Not offered for MACE-POLAR-1 / uMOF-POLAR, MACE-MDP and MACE-OMOL: they rely
on charge / spin / field inputs or outputs that the app passes through
mace-torch.
"""

TURBOMACE_PIP = 'pip install "turbomace[export,cuda12]"'
TURBOMACE_REQUIREMENTS = "requirements/requirements-mace-turbomace.txt"

TURBOMACE_SRC = r'''
def turbomace_from_mace(calculator):
    """Replace the mace-torch part of `calculator` by TurboMACE (same model)."""
    import os, hashlib
    from ase.calculators.mixing import SumCalculator
    try:
        import turbomace as _tm
        from turbomace.ase import TurboMACECalculator
        from turbomace.export import export_model
    except ImportError as _e:
        raise ImportError(
            f"TurboMACE is not installed ({_e}). Install it with: "
            'pip install "turbomace[export,cuda12]"  '
            "(see requirements/requirements-mace-turbomace.txt)") from _e

    parts = list(calculator.mixer.calcs) if isinstance(calculator, SumCalculator) else [calculator]
    idx = next((i for i, c in enumerate(parts)
                if hasattr(c, "models") and hasattr(c, "available_heads")), None)
    if idx is None:
        raise ValueError("TurboMACE: no mace-torch calculator found to convert.")
    mace_calc = parts[idx]
    if len(mace_calc.models) != 1:
        raise ValueError("TurboMACE: MACE committees are not supported.")
    model = mace_calc.models[0]

    dev = str(getattr(mace_calc, "device", "cpu"))
    device = "cuda" if dev.startswith("cuda") else ("metal" if dev.startswith("mps") else "cpu")
    param = next(model.parameters())
    precision = "fp64" if "64" in str(param.dtype) else "fp32"
    heads = list(getattr(mace_calc, "available_heads", []) or [])
    head = getattr(mace_calc, "head", None) if len(heads) > 1 else None

    # Cache name: hash of the weights (covers custom models and fp32/fp64 weights).
    h = hashlib.sha256()
    for name, t in model.state_dict().items():
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    cache_dir = os.path.expanduser(os.environ.get("TURBOMACE_CACHE", "~/.cache/turbomace"))
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"mace-{h.hexdigest()[:20]}.tmace")

    if os.path.isfile(path):
        print(f"TurboMACE: using the converted model {path}")
    else:
        print("TurboMACE: converting the MACE model (one time only, can take a few minutes)...")
        program = export_model(model)            # all heads; moves this copy to the CPU
        tmp = f"{path}.{os.getpid()}.tmp"
        program.save(tmp)
        os.replace(tmp, path)
        print(f"TurboMACE: saved {path}")

    turbo = TurboMACECalculator(_tm.load(path, device=device, precision=precision, head=head))
    print(f"TurboMACE engine active: device={device}, precision={precision}"
          + (f", head={head}" if head else ""))
    del mace_calc, model
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    if len(parts) == 1:
        return turbo
    parts[idx] = turbo
    return SumCalculator(parts)
'''

_ACTIVE = None


def set_active_turbomace(settings):
    """Sidebar: {'enabled': True, 'model_key': <selected model>} or None."""
    global _ACTIVE
    _ACTIVE = dict(settings) if settings else None


def turbomace_active(selected_model):
    """True when the sidebar switched TurboMACE on for this (MACE) model."""
    return bool(_ACTIVE and _ACTIVE.get("enabled")
                and _ACTIVE.get("model_key") == selected_model)


def turbomace_hook_code(indent=""):
    """The block appended after a generated mace-torch calculator block."""
    lines = ["", "# --- TurboMACE engine: same MACE model, faster evaluation ---"]
    lines += TURBOMACE_SRC.strip("\n").split("\n")
    lines += ["calculator = turbomace_from_mace(calculator)", ""]
    return "\n".join(indent + l if l.strip() else "" for l in lines)


def _block_indent(code):
    for line in code.split("\n"):
        if line.strip():
            return line[:len(line) - len(line.lstrip())]
    return ""


def add_turbomace(code, selected_model, indent=None):
    """Append the TurboMACE hook to a calculator block when it is active."""
    if not turbomace_active(selected_model) or not code:
        return code
    ind = _block_indent(code) if indent is None else indent
    return code.rstrip("\n") + "\n" + turbomace_hook_code(ind) + "\n"


def turbomace_from_mace(calculator):
    """In-app runs: the same function the generated scripts embed."""
    ns = {}
    exec(TURBOMACE_SRC, ns)
    return ns["turbomace_from_mace"](calculator)
