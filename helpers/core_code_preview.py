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
from helpers.nep_models import is_nep_model, generate_nep_calculator_code
from helpers.umof_models import (
    is_umof_model, generate_umof_calculator_code,
)
from helpers.uma_models import (
    is_uma_model, generate_uma_calculator_code, get_active_uma_settings,
    uma_checkpoint_name,
)
from helpers.sevennet_dispersion import sevennet_d3_preview
from helpers.custom_model_paths import (
    mace_model_resolution_code, is_custom_mace_model,
    mace_cueq_preamble, mace_cueq_arg,
    sevennet_cueq_preamble, sevennet_cueq_arg,
    nequip_accel_preamble, nequip_accel_apply_code,
)


def generate_core_preview(calc_type, selected_model, model_size, device, dtype,
                          thread_count=4,
                          optimization_params=None, phonon_params=None,
                          elastic_params=None, md_params=None,
                          neb_params=None, tensile_params=None,
                          finite_t_elastic_params=None,
                          mace_head=None,
                          mace_dispersion=False, mace_dispersion_xc="pbe",
                          custom_mace_path=None, custom_upet_path=None,
                          polar_settings=None, custom_sevennet_path=None,
                          custom_grace_path=None, mace_enable_cueq=False,
                          sevennet_enable_cueq=False, nequip_accel=None):

    use_fairchem = False
    if md_params and md_params.get('use_fairchem', False):
        use_fairchem = True

    if use_fairchem:
        calc_snippet = _fairchem_calculator_snippet(md_params, device)
        effective_model_label = f"Fairchem/UMA: {md_params.get('fairchem_model_name', 'uma-s-1p1')}"
    else:
        calc_snippet = _calculator_snippet(
            selected_model, model_size, device, dtype,
            mace_head, mace_dispersion, mace_dispersion_xc,
            custom_mace_path, custom_upet_path,
            polar_settings=polar_settings,
            custom_sevennet_path=custom_sevennet_path,
            custom_grace_path=custom_grace_path,
            mace_enable_cueq=mace_enable_cueq,
            sevennet_enable_cueq=sevennet_enable_cueq,
            nequip_accel=nequip_accel,
        )
        effective_model_label = selected_model or model_size

    if calc_type == "Energy Only":
        body = _energy_only()
    elif calc_type == "Geometry Optimization":
        body = _geometry_optimization(optimization_params or {})
    elif calc_type == "Phonon Calculation":
        body = _phonon(phonon_params or {})
    elif calc_type == "Elastic Properties":
        body = _elastic(elastic_params or {})
    elif calc_type == "Molecular Dynamics":
        body = _molecular_dynamics(md_params or {})
    elif calc_type == "Virtual Tensile Test":
        body = _tensile(tensile_params or {})
    elif calc_type == "Finite-T Elastic Properties":
        body = _finite_t_elastic(finite_t_elastic_params or {})
    elif calc_type == "NEB Calculation":
        body = _neb(neb_params or {})
    elif calc_type == "GA Structure Optimization":
        body = _ga()
    else:
        body = _energy_only()

    return (
        f"# ── Core code: {calc_type} ──\n"
        f"#\n"
        f"# Model : {effective_model_label}\n"
        f"# Device: {device}  |  Precision: {dtype}\n"
        f"# Threads: {thread_count}\n"
        f"# ─────────────────────────────────────────────\n\n"
        f"import os\n"
        f"import numpy as np\n"
        f"from ase.io import read, write\n"
        f"from ase import Atoms, units\n\n"
        f"# Thread configuration\n"
        f"os.environ['OMP_NUM_THREADS'] = '{thread_count}'\n"
        f"import torch\n"
        f"torch.set_num_threads({thread_count})\n\n"
        f"# 1) Load your structure (any ASE-readable format)\n"
        f"atoms = read(\"your_structure.cif\")   # .vasp / POSCAR / .xyz / …\n\n"
        f"# 2) Set up calculator\n"
        f"{calc_snippet}\n"
        f"atoms.calc = calculator\n\n"
        f"# 3) Run calculation\n"
        f"{body}"
    )


def _fairchem_calculator_snippet(md_params, device):
    model_name = md_params.get('fairchem_model_name', 'uma-s-1p1')
    task = md_params.get('fairchem_task', 'omat')
    key = md_params.get('fairchem_key', '')
    lines = [
        "from fairchem.core import pretrained_mlip, FAIRChemCalculator",
    ]
    if key:
        lines += [
            "",
            f"os.environ['HF_TOKEN'] = \"{key}\"",
        ]
    lines += [
        "",
        f"predictor = pretrained_mlip.get_predict_unit(\"{model_name}\", device=\"{device}\")",
        f"calculator = FAIRChemCalculator(predictor, task_name=\"{task}\")",
    ]
    return "\n".join(lines)


def _calculator_snippet_base(selected_model, model_size, device, dtype,
                        mace_head, mace_dispersion, mace_dispersion_xc,
                        custom_mace_path, custom_upet_path,
                        polar_settings=None, custom_sevennet_path=None,
                        custom_grace_path=None, mace_enable_cueq=False,
                        sevennet_enable_cueq=False, nequip_accel=None):

    # cuEquivariance (MACE + CUDA only).
    _cq_pre = mace_cueq_preamble(mace_enable_cueq, device)
    _cq_kw = mace_cueq_arg(mace_enable_cueq, device)
    # SevenNet tensor product accelerator (SevenNet + CUDA only).
    _7net_pre = sevennet_cueq_preamble(sevennet_enable_cueq, device)
    _7net_arg = sevennet_cueq_arg(sevennet_enable_cueq, device)
    _7net = f", {_7net_arg}" if _7net_arg else ""
    # NequIP / Allegro kernel modifier (CUDA only).
    _nq_pre = nequip_accel_preamble(nequip_accel, device)
    _nq_apply = nequip_accel_apply_code(nequip_accel, device, model_var="model")

    if is_qe_model(selected_model, model_size):
        # Quantum ESPRESSO: external DFT binary, no MLIP setup applies.
        return generate_qe_calculator_code(get_active_qe_settings(), indent="")

    if is_uma_model(selected_model, model_size):
        # UMA: fairchem predict unit + task name. The preview is only ever
        # read on screen, so the access token is left out of it — the real
        # generated script is where it belongs.
        _uma = get_active_uma_settings()
        _uma["model_id"] = uma_checkpoint_name(model_size)
        _uma["device"] = device
        _uma["embed_token"] = False
        return generate_uma_calculator_code(_uma, indent="")

    if is_dpa_model(selected_model, model_size):
        return generate_dpa_calculator_code(model_size, device=device, indent="")

    if is_alignn_model(selected_model, model_size):
        return generate_alignn_calculator_code(model_size, device=device, indent="")

    if is_prophet_model(selected_model, model_size):
        return generate_prophet_calculator_code(model_size, device=device, indent="")

    if is_hyff_model(selected_model, model_size):
        return generate_hyff_calculator_code(model_size, device=device, indent="")

    if is_nep_model(selected_model, model_size):
        return generate_nep_calculator_code(model_size, indent="", embed_runtime=False)

    if is_umof_model(selected_model, model_size):
        return generate_umof_calculator_code(model_size, device=device, dtype=dtype,
                                             indent="", enable_cueq=mace_enable_cueq)

    if str(model_size).startswith("polar-"):
        # MACE-POLAR-1 foundation models; mace_mp does not know these names.
        return ("from mace.calculators import mace_polar\n"
                f'calculator = mace_polar(model="{model_size}", device="{device}", '
                f'default_dtype="{dtype}")')

    if is_custom_mace_model(model_size=model_size, selected_model_key=selected_model,
                            custom_mace_path=custom_mace_path):
        # Explicit path, or a *.model file sitting next to the generated script.
        args = ['model=_mace_model_path']
        if mace_head:
            args.append(f'head="{mace_head}"')
        if mace_dispersion:
            args += [f'dispersion=True', f'dispersion_xc="{mace_dispersion_xc}"']
        args += [f'default_dtype="{dtype}"', f'device="{device}"']
        if _cq_kw:
            args.append(_cq_kw)
        return (mace_model_resolution_code(custom_mace_path) + _cq_pre
                + "from mace.calculators import mace_mp\ncalculator = mace_mp(\n    "
                + ",\n    ".join(args) + "\n)")

    if model_size.startswith("upet:"):
        if model_size == "upet:custom":
            path = custom_upet_path or "/path/to/model.ckpt"
            base = (
                f'from upet.calculator import UPETCalculator\n'
                f'calculator = UPETCalculator(checkpoint_path="{path}", device="{device}")'
            )
        else:
            parts = model_size.split(":")
            name = parts[1]
            version = parts[2] if len(parts) > 2 else "latest"
            base = (
                f'from upet.calculator import UPETCalculator\n'
                f'calculator = UPETCalculator(model="{name}", version="{version}", device="{device}")'
            )
        if mace_dispersion:
            base += (
                f'\n\nfrom torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator\n'
                f'from ase.calculators.mixing import SumCalculator\n'
                f'dft_d3 = TorchDFTD3Calculator(device="{device}", xc="{mace_dispersion_xc}", damping="bj")\n'
                f'calculator = SumCalculator([calculator, dft_d3])'
            )
        return base

    if "GRACE" in (selected_model or "") and (model_size == "grace:custom" or custom_grace_path):
        # Local / fine-tuned GRACE saved-model dir: explicit path, or auto-discovered.
        if custom_grace_path:
            dir_line = f'model_dir = r"{custom_grace_path}"'
        else:
            dir_line = (
                '_c = lambda d: os.path.exists(os.path.join(d, "saved_model.pb")) and os.path.isdir(os.path.join(d, "variables"))\n'
                '_d = [os.path.dirname(p) for p in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "**", "saved_model.pb"), recursive=True)]\n'
                '_d = [d for d in _d if _c(d)]  # a GRACE model is a FOLDER with saved_model.pb + variables/\n'
                'model_dir = sorted(_d)[0]'
            )
        return (
            f'import os, glob\n'
            f'from tensorpotential.calculator import TPCalculator\n'
            f'{dir_line}\n'
            f'calculator = TPCalculator(model=model_dir)'
        )

    if "GRACE" in (selected_model or ""):
        return (
            f'from tensorpotential.calculator.foundation_models import grace_fm\n'
            f'calculator = grace_fm("{model_size}")'
        )

    if (selected_model or "").startswith(("Allegro", "NequIP")):
        return (
            f'{_nq_pre}'
            f'from nequip.model.saved_models.load_utils import load_saved_model\n'
            f'from nequip.integrations.ase import NequIPCalculator\n'
            f'from nequip.integrations.utils import basic_transforms, handle_chemical_species_map\n'
            f'model = load_saved_model("{model_size}")\n'
            f'{_nq_apply}'
            f'model.eval()\n'
            f'md = model.metadata\n'
            f'types = md["type_names"]\n'
            f'calculator = NequIPCalculator(\n'
            f'    model=model, device="{device}",\n'
            f'    transforms=basic_transforms(\n'
            f'        md, float(md["r_max"]), types,\n'
            f'        handle_chemical_species_map(True, types),\n'
            f'        neighborlist_backend="matscipy",\n'
            f'    ),\n'
            f')'
        )

    if "Nequix" in (selected_model or ""):
        # use_kernel=False keeps this runnable without the OpenEquivariance extra.
        return (
            f'from nequix.calculator import NequixCalculator\n'
            f'calculator = NequixCalculator("{model_size}", use_kernel=False)'
        )

    if "CHGNet" in (selected_model or ""):
        ver = model_size.split("-")[1] if "-" in model_size else "0.3.0"
        return (
            f'torch.set_default_dtype(torch.float32)\n'
            f'from chgnet.model.model import CHGNet\n'
            f'from chgnet.model.dynamics import CHGNetCalculator\n'
            f'chgnet = CHGNet.load(model_name="{ver}", use_device="{device}")\n'
            f'calculator = CHGNetCalculator(model=chgnet, use_device="{device}")'
        )

    if "SevenNet" in (selected_model or "") and (model_size == "7net:custom" or custom_sevennet_path):
        # Custom / fine-tuned SevenNet checkpoint (.pth): explicit path, or a
        # *.pth auto-discovered next to the generated script.
        if custom_sevennet_path:
            model_expr = f'model=r"{custom_sevennet_path}"'
        else:
            model_expr = (
                'model=sorted(glob.glob(os.path.join('
                'os.path.dirname(os.path.abspath(__file__)), "*.pth")))[0]'
            )
        return (
            f'import os, glob\n'
            f'torch.serialization.add_safe_globals([slice])\n'
            f'from sevenn.calculator import SevenNetCalculator\n'
            f'{_7net_pre}'
            f'calculator = SevenNetCalculator({model_expr}, device="{device}"{_7net})'
        + sevennet_d3_preview(device)
        )

    if "SevenNet" in (selected_model or ""):
        if model_size.startswith("7net-omni-"):
            modal = model_size.split("7net-omni-")[1]
            return (
                f'torch.serialization.add_safe_globals([slice])\n'
                f'from sevenn.calculator import SevenNetCalculator\n'
                f'{_7net_pre}'
                f'calculator = SevenNetCalculator(model="7net-omni", modal="{modal}", device="{device}"{_7net})'
            + sevennet_d3_preview(device)
            )
        if model_size == "7net-mf-ompa-mpa":
            return (
                f'from sevenn.calculator import SevenNetCalculator\n'
                f'{_7net_pre}'
                f'calculator = SevenNetCalculator(model="7net-mf-ompa", modal="mpa", device="{device}"{_7net})'
            + sevennet_d3_preview(device)
            )
        if model_size == "7net-mf-ompa-omat24":
            return (
                f'from sevenn.calculator import SevenNetCalculator\n'
                f'{_7net_pre}'
                f'calculator = SevenNetCalculator(model="7net-mf-ompa", modal="omat24", device="{device}"{_7net})'
            + sevennet_d3_preview(device)
            )
        return (
            f'from sevenn.calculator import SevenNetCalculator\n'
            f'{_7net_pre}'
            f'calculator = SevenNetCalculator(model="{model_size}", device="{device}"{_7net})'
        + sevennet_d3_preview(device)
        )

    if "MatterSim" in (selected_model or ""):
        path = "MatterSim-v1.0.0-5M.pth" if "5m" in model_size else "MatterSim-v1.0.0-1M.pth"
        return (
            f'from mattersim.forcefield import MatterSimCalculator\n'
            f'calculator = MatterSimCalculator(load_path="{path}", device="{device}")'
        )

    if "ORB" in (selected_model or ""):
        prec = "float32-high" if dtype == "float32" else "float32-highest"
        is_orbmol = isinstance(model_size, str) and model_size.lower().startswith("orbmol")
        lines = [
            "from orb_models.forcefield import pretrained",
            "try:",
            "    # orb-models v0.7.0+",
            "    from orb_models.forcefield.inference.calculator import ORBCalculator",
            "except ImportError:",
            "    # legacy location (older orb-models)",
            "    from orb_models.forcefield.calculator import ORBCalculator",
            "",
            f'orbff = pretrained.{model_size}(device="{device}", precision="{prec}")',
            "# orb-models v0.7.0+ returns (model, atoms_adapter); older returns the model only",
            "if isinstance(orbff, tuple):",
            "    orbff, _atoms_adapter = orbff",
            "else:",
            "    _atoms_adapter = None",
        ]
        if is_orbmol and model_size == "orbmol_v2":
            lines.append("orbff.enable_stress()   # OrbMol-v2 supports stress prediction")
        lines += [
            "if _atoms_adapter is not None:",
            f'    calculator = ORBCalculator(orbff, _atoms_adapter, device="{device}")',
            "else:",
            f'    calculator = ORBCalculator(orbff, device="{device}")',
        ]
        if is_orbmol:
            ps = polar_settings or {}
            try:
                charge = int(ps.get('charge', 0))
            except (TypeError, ValueError):
                charge = 0
            try:
                spin = int(ps.get('spin', 1))
            except (TypeError, ValueError):
                spin = 1
            lines += [
                "",
                "# OrbMol is a molecular model: it needs the total charge and spin",
                "# multiplicity of the system, set on atoms.info before any calculation.",
                f"atoms.info['charge'] = {charge}   # net charge (integer)",
                f"atoms.info['spin'] = {spin}   # spin multiplicity (2S+1)",
            ]
        return "\n".join(lines)

    if "OFF" in (selected_model or ""):
        return (
            f'from mace.calculators import mace_off\n'
            + _cq_pre
            + f'calculator = mace_off(model="{model_size}", default_dtype="{dtype}", device="{device}"'
            + (f", {_cq_kw})" if _cq_kw else ")")
        )

    if isinstance(model_size, str) and model_size.startswith("http"):
        args = [f'model="{model_size}"']
        if mace_head:
            args.append(f'head="{mace_head}"')
        if mace_dispersion:
            args += ['dispersion=True', f'dispersion_xc="{mace_dispersion_xc}"']
        args += [f'default_dtype="{dtype}"', f'device="{device}"']
        if _cq_kw:
            args.append(_cq_kw)
        return (_cq_pre + "from mace.calculators import mace_mp\ncalculator = mace_mp(\n    "
                + ",\n    ".join(args) + "\n)")

    args = [f'model="{model_size}"']
    if mace_dispersion:
        args += ['dispersion=True', f'dispersion_xc="{mace_dispersion_xc}"']
    args += [f'default_dtype="{dtype}"', f'device="{device}"']
    if _cq_kw:
        args.append(_cq_kw)
    return (_cq_pre + "from mace.calculators import mace_mp\ncalculator = mace_mp(\n    "
            + ",\n    ".join(args) + "\n)")


def _energy_only():
    return (
        "energy = atoms.get_potential_energy()\n"
        "forces = atoms.get_forces()\n"
        "stress = atoms.get_stress(voigt=True)\n\n"
        "print(f\"Energy:    {energy:.6f} eV\")\n"
        "print(f\"E/atom:    {energy / len(atoms):.6f} eV\")\n"
        "print(f\"Max force: {np.max(np.linalg.norm(forces, axis=1)):.4f} eV/Å\")\n"
    )


def _geometry_optimization(p):
    optimizer_name  = p.get('optimizer', 'BFGS')
    fmax            = p.get('fmax', 0.05)
    ediff           = p.get('ediff', 1e-4)
    max_steps       = p.get('max_steps', 200)
    opt_type        = p.get('optimization_type', 'Both atoms and cell')
    cell_constraint = p.get('cell_constraint', 'Lattice parameters only (fix angles)')
    pressure        = p.get('pressure', 0.0)
    hydrostatic     = p.get('hydrostatic_strain', False)
    optimize_lat    = p.get('optimize_lattice', {'a': True, 'b': True, 'c': True})
    fix_symmetry    = p.get('fix_symmetry', False)
    force_div       = p.get('force_divergence_threshold', 500)
    is_tetragonal   = (cell_constraint == "Tetragonal (a=b, optimize a and c)")

    opt_class = {
        'BFGS': 'BFGS', 'LBFGS': 'LBFGS', 'FIRE': 'FIRE', 'FIRE2': 'FIRE2',
        'BFGSLineSearch (QuasiNewton)': 'BFGSLineSearch',
        'LBFGSLineSearch': 'LBFGSLineSearch',
        'GoodOldQuasiNewton': 'GoodOldQuasiNewton',
        'MDMin': 'MDMin', 'GPMin': 'GPMin',
        'SciPyFminBFGS': 'SciPyFminBFGS',
        'SciPyFminCG': 'SciPyFminCG',
    }.get(optimizer_name, 'BFGS')

    if opt_class in ('SciPyFminBFGS', 'SciPyFminCG'):
        opt_import = f"from ase.optimize.sciopt import {opt_class}"
    else:
        opt_import = f"from ase.optimize import {opt_class}"

    lines = [opt_import]

    if fix_symmetry:
        lines += [
            "from ase.constraints import FixSymmetry",
            "from ase.spacegroup.symmetrize import check_symmetry",
            "",
            "spg = check_symmetry(atoms, symprec=1e-2, verbose=False)",
            "print(f\"Space group: {spg.get('international','?')} (#{spg.get('number','?')})\")",
            "existing = list(atoms.constraints) if atoms.constraints else []",
            "atoms.set_constraint(existing + [FixSymmetry(atoms)])",
        ]

    pressure_eV = pressure * 0.00624150913

    if opt_type == "Atoms only (fixed cell)":
        lines += ["", "opt_target = atoms"]
    elif opt_type == "Cell only (fixed atoms)":
        lines += [
            "",
            "from ase.constraints import FixAtoms",
            "existing = list(atoms.constraints) if atoms.constraints else []",
            "atoms.set_constraint(existing + [FixAtoms(indices=list(range(len(atoms))))])",
        ]
        lines += _cell_filter_lines(cell_constraint, pressure_eV, hydrostatic,
                                     optimize_lat, is_tetragonal)
    else:
        lines += [""]
        lines += _cell_filter_lines(cell_constraint, pressure_eV, hydrostatic,
                                     optimize_lat, is_tetragonal)

    if is_tetragonal and opt_type != "Atoms only (fixed cell)":
        lines += [
            "",
            "def enforce_tetragonal():",
            "    cell = atoms.get_cell().array.copy()",
            "    a_len = np.linalg.norm(cell[0])",
            "    b_len = np.linalg.norm(cell[1])",
            "    avg = (a_len + b_len) / 2.0",
            "    cell[0] = cell[0] / a_len * avg",
            "    cell[1] = cell[1] / b_len * avg",
            "    atoms.set_cell(cell, scale_atoms=True)",
            "    return a_len, b_len, avg",
        ]

    gpmin_extra = ", update_hyperparams=True" if opt_class == "GPMin" else ""
    lines += ["", f"opt = {opt_class}(opt_target, logfile=\"opt.log\"{gpmin_extra})"]

    if is_tetragonal and opt_type != "Atoms only (fixed cell)":
        lines += [
            "",
            f"fmax_crit    = {fmax}",
            f"ediff_crit   = {ediff}",
            f"stress_crit  = 0.1",
            f"max_steps    = {max_steps}",
            f"force_div_th = {force_div}",
            f"prev_energy  = None",
            "",
            "for step in range(max_steps):",
            "    opt.run(fmax=fmax_crit, steps=1)",
            "    old_a, old_b, new_ab = enforce_tetragonal()",
            "",
            "    cur = opt_target.atoms if hasattr(opt_target, 'atoms') else opt_target",
            "    forces   = cur.get_forces()",
            "    max_f    = float(np.max(np.linalg.norm(forces, axis=1)))",
            "    energy   = cur.get_potential_energy()",
            "",
            "    if max_f > force_div_th:",
            "        print(f\"Force divergence: {max_f:.2f} eV/Å\")",
            "        break",
            "",
            "    try:",
            "        max_s = float(np.max(np.abs(cur.get_stress(voigt=True))))",
            "    except Exception:",
            "        max_s = 0.0",
            "",
            "    dE = abs(energy - prev_energy) if prev_energy is not None else float('inf')",
            "    prev_energy = energy",
            "",
        ]
        if opt_type == "Cell only (fixed atoms)":
            lines.append("    converged = (max_s < stress_crit) and (dE < ediff_crit)")
        else:
            lines.append("    converged = (max_f < fmax_crit) and (max_s < stress_crit) and (dE < ediff_crit)")
        lines += [
            "",
            "    print(f\"Step {step+1}: E={energy:.6f} eV, F_max={max_f:.4f}, \"",
            "          f\"stress_max={max_s:.4f} GPa, dE={dE:.2e}, a=b={new_ab:.4f} Å\")",
            "",
            "    if converged:",
            "        print(\"Converged!\")",
            "        break",
        ]
    else:
        fmax_run = "0.1" if opt_type == "Cell only (fixed atoms)" else str(fmax)
        lines += [
            "",
            f"force_div_threshold = {force_div}",
            f"for _ in opt.irun(fmax={fmax_run}, steps={max_steps}):",
            f"    f_max = np.max(np.linalg.norm(atoms.get_forces(), axis=1))",
            f"    if f_max > force_div_threshold:",
            f"        print(f\"Force divergence: {{f_max:.2f}} eV/Å — stopping\")",
            f"        break",
        ]

    lines += [
        "",
        "final_atoms = opt_target.atoms if hasattr(opt_target, 'atoms') else opt_target",
        "energy    = final_atoms.get_potential_energy()",
        "max_force = np.max(np.linalg.norm(final_atoms.get_forces(), axis=1))",
        "print(f\"Final energy: {energy:.6f} eV\")",
        "print(f\"Final F_max:  {max_force:.4f} eV/Å\")",
        "write(\"optimized_POSCAR.vasp\", final_atoms, format=\"vasp\", direct=True)",
    ]

    return "\n".join(lines) + "\n"


def _cell_filter_lines(cell_constraint, pressure_eV, hydrostatic, optimize_lat, is_tetragonal):
    lines = []
    if is_tetragonal:
        lines += [
            "from ase.filters import UnitCellFilter",
            "opt_target = UnitCellFilter(atoms, mask=[True,True,True,False,False,False]"
            + (f", scalar_pressure={pressure_eV}" if pressure_eV else "")
            + ")",
        ]
    elif cell_constraint == "Full cell (lattice + angles)":
        lines += ["from ase.filters import FrechetCellFilter"]
        args = []
        if pressure_eV:
            args.append(f"scalar_pressure={pressure_eV}")
        if hydrostatic:
            args.append("hydrostatic_strain=True")
        arg_str = ", ".join(args)
        lines.append(f"opt_target = FrechetCellFilter(atoms, {arg_str})" if arg_str
                     else "opt_target = FrechetCellFilter(atoms)")
    elif hydrostatic:
        # Uniform (hydrostatic) scaling preserves all angles for any cell.
        lines += ["from ase.filters import UnitCellFilter"]
        args = ["hydrostatic_strain=True"]
        if pressure_eV:
            args.append(f"scalar_pressure={pressure_eV}")
        lines.append(f"opt_target = UnitCellFilter(atoms, {', '.join(args)})")
    else:
        # Fix angles: scale a, b, c lengths with directions frozen (correct for
        # non-orthogonal cells too). FixAnglesCellFilter is defined in the
        # downloaded script.
        axis_mask = (optimize_lat.get('a', True), optimize_lat.get('b', True),
                     optimize_lat.get('c', True))
        args = [f"axis_mask={axis_mask}"]
        if pressure_eV:
            args.append(f"scalar_pressure={pressure_eV}")
        lines.append(f"opt_target = FixAnglesCellFilter(atoms, {', '.join(args)})")
    return lines


def _phonon(p):
    auto_sc         = p.get('auto_supercell', True)
    target_len      = p.get('target_supercell_length', 15.0)
    max_mult        = p.get('max_supercell_multiplier', 4)
    max_atoms       = p.get('max_supercell_atoms', 800)
    sc              = p.get('supercell_size', (2, 2, 2))
    delta           = p.get('displacement_distance', p.get('delta', 0.01))
    npts            = p.get('npoints_per_segment', p.get('npoints', 101))
    use_auto_kpath  = p.get('use_auto_kpath', True)
    kpath_conv      = p.get('kpath_convention', 'setyawan_curtarolo')
    manual_kpath    = p.get('manual_kpath') or []
    dos_mesh        = list(p.get('dos_mesh', (30, 30, 30)))
    pre_relax       = p.get('pre_relax', True)
    pre_relax_opt   = p.get('pre_relax_optimizer', 'LBFGS')
    pre_relax_fmax  = p.get('pre_relax_fmax', 0.01)
    pre_relax_steps = p.get('pre_relax_steps', 100)
    imag_tol        = p.get('imaginary_mode_tol_mev', -0.1)
    calc_irreps     = bool(p.get('calc_gamma_irreps', False))
    irreps_tol      = float(p.get('irreps_degeneracy_tolerance', 1e-3))
    irreps_symprec  = float(p.get('irreps_symprec', 1e-3))
    _UNIT_FACTORS   = {"THz": 1.0, "meV": 4.136, "cm-1": 33.35641}
    _UNIT_LABELS    = {"THz": "THz", "meV": "meV", "cm-1": "cm-1"}
    _plot_unit_key  = str(p.get('plot_freq_unit', 'meV'))
    if _plot_unit_key not in _UNIT_FACTORS:
        _plot_unit_key = 'meV'
    plot_unit_factor = _UNIT_FACTORS[_plot_unit_key]
    plot_unit_label  = _UNIT_LABELS[_plot_unit_key]

    lines = [
        "from phonopy import Phonopy",
        "from phonopy.structure.atoms import PhonopyAtoms",
        "from pymatgen.io.ase import AseAtomsAdaptor",
    ]

    if pre_relax:
        lines += [
            "",
            f"from ase.optimize import {pre_relax_opt}",
        ]
        if p.get('pre_relax_fix_symmetry', False):
            _symprec = float(p.get('pre_relax_symprec', 1e-2))
            lines += [
                "from ase.constraints import FixSymmetry",
                f"atoms.set_constraint(FixSymmetry(atoms, symprec={_symprec:g}))",
            ]
        lines += [
            f"pre_opt = {pre_relax_opt}(atoms, logfile=None)",
            f"pre_opt.run(fmax={pre_relax_fmax}, steps={pre_relax_steps})",
        ]
        if p.get('pre_relax_fix_symmetry', False):
            lines += [
                "atoms.set_constraint()   # release before generating displacements",
            ]

    lines += ["", "pmg = AseAtomsAdaptor().get_structure(atoms)"]

    if auto_sc:
        lines += [
            "",
            "a, b, c = pmg.lattice.abc",
            f"na = max(1, min({max_mult}, int(np.ceil({target_len} / a))))",
            f"nb = max(1, min({max_mult}, int(np.ceil({target_len} / b))))",
            f"nc = max(1, min({max_mult}, int(np.ceil({target_len} / c))))",
            "if len(atoms) > 50:",
            "    na, nb, nc = max(1, na-1), max(1, nb-1), max(1, nc-1)",
            f"if len(atoms) * na * nb * nc > {max_atoms}:",
            "    na = nb = nc = 1",
            "sc_matrix = [[na,0,0],[0,nb,0],[0,0,nc]]",
        ]
    else:
        lines += ["", f"sc_matrix = [[{sc[0]},0,0],[0,{sc[1]},0],[0,0,{sc[2]}]]"]

    lines += [
        "",
        "ph_atoms = PhonopyAtoms(",
        "    symbols=[str(s.specie) for s in pmg],",
        "    scaled_positions=pmg.frac_coords,",
        "    cell=pmg.lattice.matrix,",
        ")",
        "# Phonopy(...) uses its default tight symprec (1e-5 Å) → structure is",
        "# used as-is, no symmetry-driven displacement reduction or refinement.",
        "phonon = Phonopy(ph_atoms, supercell_matrix=sc_matrix, primitive_matrix=\"auto\")",
        f"phonon.generate_displacements(distance={delta})",
        "",
        "forces = []",
        "for i, sc in enumerate(phonon.supercells_with_displacements):",
        "    sc_atoms = Atoms(symbols=sc.symbols, positions=sc.positions,",
        "                     cell=sc.cell, pbc=True)",
        "    sc_atoms.calc = calculator",
        "    forces.append(sc_atoms.get_forces())",
        "",
        "phonon.forces = forces",
        "phonon.produce_force_constants()",
    ]

    if use_auto_kpath:
        _CONV_MAP = {
            "setyawan_curtarolo": "Setyawan-Curtarolo",
            "hinuma": "SeeK-path (Hinuma)",
            "latimer_munro": "Latimer-Munro",
        }
        conv_label = _CONV_MAP.get(kpath_conv, kpath_conv)
        lines += [
            "",
            "from pymatgen.symmetry.bandstructure import HighSymmKpath",
            "from pymatgen.symmetry.analyzer import SpacegroupAnalyzer",
            "import warnings",
            "",
            "prim = phonon.primitive",
            "pmg_prim = AseAtomsAdaptor().get_structure(",
            "    Atoms(symbols=prim.symbols, scaled_positions=prim.scaled_positions,",
            "          cell=prim.cell, pbc=True))",
            "sga = SpacegroupAnalyzer(pmg_prim)",
            "with warnings.catch_warnings():",
            "    warnings.simplefilter('ignore')",
            f"    kpath_obj = HighSymmKpath(pmg_prim, path_type=\"{kpath_conv}\")",
            "",
            "path_segs    = kpath_obj.kpath['path']",
            "kpoints_dict = kpath_obj.kpath['kpoints']",
            f"npts = {npts}",
            "bands = []",
            "# One band per *branch* of the path: pymatgen splits the path at",
            "# discontinuities (the '|' in Γ-X-M-Γ-Z-R-A-Z|X-R|M-A), and each",
            "# branch must stay a separate path so is_band_connection=True does",
            "# not connect bands across the jump.",
            "for seg in path_segs:",
            "    branch = []",
            "    for i in range(len(seg) - 1):",
            "        start = np.array(kpoints_dict[seg[i]])",
            "        end   = np.array(kpoints_dict[seg[i+1]])",
            "        pts   = [start + t/(npts-1) * (end - start) for t in range(npts)]",
            "        branch += pts",
            "    bands.append(branch)",
        ]
    else:
        # Manual k-path — emit the actual segments the user defined in the UI,
        # including their labels (used below for the Γ-frequencies file).
        # Falls back to a Γ→X→M→Γ stub only if the user has no segments yet.
        if manual_kpath:
            seg_reprs = []
            label_pairs = []
            for seg in manual_kpath:
                s = seg.get("start_coords", [0.0, 0.0, 0.0])
                e = seg.get("end_coords",   [0.0, 0.0, 0.0])
                s_lbl = seg.get("start_label", "?")
                e_lbl = seg.get("end_label",   "?")
                seg_reprs.append(
                    f"    ({list(map(float, s))}, {list(map(float, e))}),  # {s_lbl} → {e_lbl}"
                )
                label_pairs.append((s_lbl, e_lbl))
            # Build summary string. When segment i+1's start label differs
            # from segment i's end label, that's a discontinuity → render '|'.
            _summary_parts = [label_pairs[0][0]]
            for _i, (_s_lbl, _e_lbl) in enumerate(label_pairs):
                if _i > 0 and label_pairs[_i - 1][1] != _s_lbl:
                    _summary_parts.append(f"| {_s_lbl}")
                _summary_parts.append(f"→ {_e_lbl}")
            path_summary = " ".join(_summary_parts)
            lines += [
                "",
                f"# Manual k-path ({len(manual_kpath)} segment"
                f"{'s' if len(manual_kpath) != 1 else ''}): {path_summary}",
                f"npts = {npts}",
                "segments = [",
                *seg_reprs,
                "]",
                "bands = []",
                "for start, end in segments:",
                "    s, e = np.array(start), np.array(end)",
                "    bands.append([s + t/(npts-1) * (e - s) for t in range(npts)])",
            ]
        else:
            lines += [
                "",
                "# Manual k-path placeholder (no segments defined in the UI yet).",
                f"npts = {npts}",
                "segments = [([0,0,0],[0.5,0,0]), ([0.5,0,0],[0.5,0.5,0]), ([0.5,0.5,0],[0,0,0])]",
                "bands = []",
                "for start, end in segments:",
                "    s, e = np.array(start), np.array(end)",
                "    bands.append([s + t/(npts-1) * (e - s) for t in range(npts)])",
            ]

    lines += [
        "",
        "phonon.run_band_structure(bands, is_band_connection=True, with_eigenvectors=True)",
        "phonon.write_yaml_band_structure(filename=\"band.yaml\")",
        "",
        f"phonon.run_mesh({dos_mesh}, with_eigenvectors=False)",
        "phonon.run_total_dos()",
        "",
        "phonon.run_thermal_properties(t_step=10, t_max=1500, t_min=0)",
        "",
        "import phonopy.units as pu",
        "bd = phonon.get_band_structure_dict()",
        "freqs_meV = np.concatenate([np.array(s) for s in bd['frequencies']]) * pu.THzToEv * 1000",
        f"n_imag = int(np.sum(freqs_meV < {imag_tol}))",
        "print(f\"Imaginary modes: {n_imag}\")",
        "print(\"Dynamically stable\" if n_imag == 0 else \"Imaginary modes detected!\")",
        "",
        "# Save all phonon frequencies at the first Γ (zone-center) k-point",
        "import pandas as pd",
        "freq_first_path_thz = np.asarray(bd['frequencies'][0])  # (n_kpts, n_bands), THz",
        "kpts_first_path     = np.asarray(bands[0])              # fractional reciprocal coords",
        "gamma_hits = np.where(np.linalg.norm(kpts_first_path, axis=1) < 1e-8)[0]",
        "if len(gamma_hits) > 0:",
        "    gi = int(gamma_hits[0])",
        "    f_thz = freq_first_path_thz[gi]",
        "    pd.DataFrame({",
        "        'mode_index':     np.arange(1, len(f_thz) + 1),",
        "        'frequency_THz':  f_thz,",
        "        'frequency_meV':  f_thz * 4.136,",
        "        'frequency_cm-1': f_thz * 33.35641,",
        "    }).to_csv('gamma_point_frequencies.csv', index=False)",
        "    print(f'Γ-point frequencies saved → gamma_point_frequencies.csv ({len(f_thz)} modes)')",
        "else:",
        "    print('No Γ (k=0) point along the path — gamma file not written')",
    ]

    if calc_irreps:
        lines += [
            "",
            "# Optional: assign irreducible representations to Γ-point modes.",
            "# IrReps is instantiated DIRECTLY so a looser `symprec` can be used",
            "# only for point-group recognition — the dynamical matrix above was",
            "# built with phonopy's tight default symprec, so the structure / force",
            f"# constants stay untouched. Output frequencies are in {plot_unit_label}",
            "# (controlled by the 'Frequency units for saved plots' selector).",
            "import io, os, contextlib",
            "from phonopy.phonon.irreps import IrReps",
            "ir = IrReps(",
            "    phonon.dynamical_matrix,",
            "    [0.0, 0.0, 0.0],",
            f"    factor=phonon.unit_conversion_factor * {plot_unit_factor:g},   "
            f"# THz → {plot_unit_label}",
            f"    symprec={irreps_symprec:g},                # loose symmetry tol for irrep labels",
            f"    degeneracy_tolerance={irreps_tol * plot_unit_factor:g},    "
            f"# {irreps_tol:g} THz → {plot_unit_label}",
            ")",
            "ir.run()",
            "",
            "# The readable table the script actually writes: one row per irrep,",
            "# frequency in THz / meV / cm-1, plus the Gamma = ... decomposition.",
            "for lbl, ds in zip(ir._ir_labels, ir.band_indices):",
            f"    f_thz = ir._freqs[ds[0]] / {plot_unit_factor:g}",
            "    print(f'{ds[0]+1:>3}  {lbl or \"?\":<5} deg={len(ds)}  "
            "{f_thz:9.4f} THz  {f_thz*4.136:9.4f} meV  {f_thz*33.35641:9.3f} cm-1')",
            "# -> gamma_irreps_table.txt and gamma_irreps.csv",
            "",
            "buf = io.StringIO()",
            "with contextlib.redirect_stdout(buf):",
            "    ir.show(show_irreps=True)",
            f"open('gamma_irreps.txt', 'w').write("
            f"'# Frequencies in {plot_unit_label}\\n' + buf.getvalue())",
            "ir.write_yaml(show_irreps=True)  # writes irreps.yaml in cwd",
            "if os.path.exists('irreps.yaml'):",
            "    os.replace('irreps.yaml', 'gamma_irreps.yaml')",
            f"print('Γ-point irreps saved → gamma_irreps_table.txt (readable), "
            f"gamma_irreps.csv, gamma_irreps.txt / .yaml (full character tables)')",
        ]

    return "\n".join(lines) + "\n"


def _elastic(p):
    strain_mag    = p.get('strain_magnitude', 0.01)
    multi         = p.get('use_multi_strain', True)
    ionic         = p.get('ionic_relax_after_strain', True)
    ionic_fmax    = p.get('ionic_relax_fmax', 0.01)
    ionic_steps   = p.get('ionic_relax_steps', 50)
    ionic_opt     = p.get('ionic_relax_optimizer', 'LBFGS')
    pre_opt       = p.get('pre_optimize', True)
    pre_opt_steps = p.get('pre_opt_steps', 400)
    pre_opt_fmax  = p.get('pre_opt_fmax', 0.01)
    pre_opt_optim = p.get('pre_opt_optimizer', 'LBFGS')

    if multi:
        strains_repr = f"[-{strain_mag}, -{strain_mag}/2, 0.0, {strain_mag}/2, {strain_mag}]"
    else:
        strains_repr = f"[-{strain_mag}, {strain_mag}]"

    lines = []
    if pre_opt and pre_opt_steps > 0:
        lines += [
            f"from ase.optimize import {pre_opt_optim}",
            f"pre = {pre_opt_optim}(atoms, logfile=None)",
            f"pre.run(fmax={pre_opt_fmax}, steps={pre_opt_steps})",
            "",
        ]

    lines += [
        "eV_to_GPa = 160.21766208",
        f"strains = {strains_repr}",
        "original_cell = atoms.get_cell().copy()",
        "original_pos  = atoms.get_positions().copy()",
        "",
        "def voigt_strain(idx, d):",
        "    e = np.zeros((3, 3))",
        "    pairs = [(0,0),(1,1),(2,2),(1,2),(0,2),(0,1)]",
        "    i, j = pairs[idx]",
        "    e[i, j] = d / (2 if idx >= 3 else 1)",
        "    if idx >= 3: e[j, i] = d / 2",
        "    return e",
        "",
        "C = np.zeros((6, 6))",
        "for j in range(6):",
        "    sigma_list = []",
        "    for d in strains:",
        "        T = np.eye(3) + voigt_strain(j, d)",
        "        atoms.set_cell(T @ original_cell.T, scale_atoms=False)",
        "        atoms.set_positions((T @ original_pos.T).T)",
        "        atoms.calc = calculator",
    ]
    if ionic:
        lines += [
            "",
            f"        from ase.optimize import {ionic_opt}",
            f"        ion_opt = {ionic_opt}(atoms, logfile=None)",
            f"        ion_opt.run(fmax={ionic_fmax}, steps={ionic_steps})",
            "        atoms.calc = calculator",
        ]
    lines += [
        "",
        "        sigma_list.append(atoms.get_stress(voigt=True))",
        "        atoms.set_cell(original_cell, scale_atoms=False)",
        "        atoms.set_positions(original_pos)",
        "        atoms.calc = calculator",
        "",
    ]
    if multi:
        lines += [
            "    for i in range(6):",
            "        slope, _ = np.polyfit(strains, [s[i] for s in sigma_list], 1)",
            "        C[i, j] = slope * eV_to_GPa",
        ]
    else:
        lines += [
            "    for i in range(6):",
            "        C[i, j] = (sigma_list[1][i] - sigma_list[0][i]) / (strains[1] - strains[0]) * eV_to_GPa",
        ]
    lines += [
        "",
        "C = (C + C.T) / 2",
        "",
        "K = (C[0,0]+C[1,1]+C[2,2] + 2*(C[0,1]+C[0,2]+C[1,2])) / 9",
        "G = (C[0,0]+C[1,1]+C[2,2] - C[0,1]-C[0,2]-C[1,2]",
        "     + 3*(C[3,3]+C[4,4]+C[5,5])) / 15",
        "E_mod = 9*K*G / (3*K + G)",
        "nu = (3*K - 2*G) / (2*(3*K + G))",
        "",
        "print(f\"Bulk  modulus (Voigt): {K:.1f} GPa\")",
        "print(f\"Shear modulus (Voigt): {G:.1f} GPa\")",
        "print(f\"Young's modulus:       {E_mod:.1f} GPa\")",
        "print(f\"Poisson's ratio:       {nu:.3f}\")",
        "print(f\"Mechanically stable:   {bool(np.all(np.linalg.eigvals(C) > 0))}\")",
    ]
    return "\n".join(lines) + "\n"


def _molecular_dynamics(p):
    ensemble        = p.get('ensemble', 'NVT-Langevin')
    temperature     = p.get('temperature', 300)
    timestep        = p.get('timestep', 1.0)
    n_steps         = p.get('n_steps', 10000)
    friction        = p.get('friction', 0.02)
    taut            = p.get('taut', 100.0)
    taup            = p.get('taup', p.get('pressure_damping_time', 1000.0))
    target_p        = p.get('target_pressure_gpa', 0.0)
    bulk_mod        = p.get('bulk_modulus', 140.0)
    log_interval    = p.get('log_interval', 10)
    traj_interval   = p.get('traj_interval', 100)
    remove_com      = p.get('remove_com_motion', True)
    coupling_type   = p.get('pressure_coupling_type', 'isotropic')
    fix_angles      = p.get('fix_angles', True)
    px              = p.get('pressure_x', target_p)
    py              = p.get('pressure_y', target_p)
    pz              = p.get('pressure_z', target_p)
    couple_x        = p.get('couple_x', True)
    couple_y        = p.get('couple_y', True)
    couple_z        = p.get('couple_z', True)
    berendsen_mask  = (
        int(p.get('berendsen_mask_a', True)),
        int(p.get('berendsen_mask_b', True)),
        int(p.get('berendsen_mask_c', True)),
    )

    is_npt = "NPT" in ensemble

    lines = [
        "from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary",
        "",
        f"MaxwellBoltzmannDistribution(atoms, temperature_K={temperature})",
    ]
    if remove_com:
        lines.append("Stationary(atoms)")

    lines += ["", f"dt = {timestep} * units.fs"]

    if ensemble == "NVE":
        lines += [
            "from ase.md import VelocityVerlet",
            "",
            "dyn = VelocityVerlet(atoms, timestep=dt)",
        ]

    elif ensemble == "NVT-Langevin":
        lines += [
            "from ase.md import Langevin",
            "",
            f"dyn = Langevin(atoms, timestep=dt,",
            f"               temperature_K={temperature},",
            f"               friction={friction} / units.fs)",
        ]

    elif ensemble == "NVT-Berendsen":
        lines += [
            "from ase.md.nvtberendsen import NVTBerendsen",
            "",
            f"dyn = NVTBerendsen(atoms, timestep=dt,",
            f"                   temperature_K={temperature},",
            f"                   taut={taut} * units.fs)",
        ]

    elif ensemble == "NPT (Berendsen)":
        if coupling_type == 'anisotropic':
            # ASE's Berendsen barostat couples each lattice vector to the SAME
            # target pressure but relaxes their lengths independently (angles
            # fixed). The mask selects which axes are coupled; it does not
            # support different target pressures per axis.
            lines += [
                "from ase.md.nptberendsen import Inhomogeneous_NPTBerendsen",
                "",
                f"compressibility_au = 1.0 / ({bulk_mod} * units.GPa)",
                f"pressure_au = {target_p} * units.GPa",
                f"mask = {berendsen_mask}  # couple (a, b, c) axes",
                "",
                f"dyn = Inhomogeneous_NPTBerendsen(atoms, timestep=dt,",
                f"                                 temperature_K={temperature},",
                f"                                 pressure_au=pressure_au,",
                f"                                 taut={taut} * units.fs,",
                f"                                 taup={taup} * units.fs,",
                f"                                 compressibility_au=compressibility_au,",
                f"                                 mask=mask)",
            ]
        else:
            lines += [
                "from ase.md.nptberendsen import NPTBerendsen",
                "",
                f"compressibility_au = 1.0 / ({bulk_mod} * units.GPa)",
                f"pressure_au = {target_p} * units.GPa",
                "",
                f"dyn = NPTBerendsen(atoms, timestep=dt,",
                f"                   temperature_K={temperature},",
                f"                   pressure_au=pressure_au,",
                f"                   taut={taut} * units.fs,",
                f"                   taup={taup} * units.fs,",
                f"                   compressibility_au=compressibility_au)",
            ]

    elif ensemble == "NPT (Nose-Hoover)":
        lines += [
            "from ase.md.npt import NPT as NPTNoseHoover",
            "",
            f"ttime_fs = {taut} * units.fs",
            f"taup_fs  = {taup} * units.fs",
            f"pfactor  = (taup_fs**2) * {bulk_mod} * units.GPa",
        ]
        if coupling_type == 'anisotropic':
            lines += [
                f"externalstress = np.array([{px}, {py}, {pz}, 0.0, 0.0, 0.0]) * units.GPa",
            ]
            if fix_angles:
                lines.append("mask = np.diag([1, 1, 1])")
            else:
                lines.append("mask = None")
        elif coupling_type == 'directional':
            lines += [
                f"externalstress = {target_p} * units.GPa",
            ]
            if fix_angles:
                lines.append(f"mask = np.diag([{int(couple_x)}, {int(couple_y)}, {int(couple_z)}])")
            else:
                lines.append(f"mask = [{int(couple_x)}, {int(couple_y)}, {int(couple_z)}]")
        else:
            lines.append(f"externalstress = {target_p} * units.GPa")
            if fix_angles:
                lines.append("mask = np.diag([1, 1, 1])")
            else:
                lines.append("mask = None")
        lines += [
            "",
            f"dyn = NPTNoseHoover(atoms, timestep=dt,",
            f"                    temperature_K={temperature},",
            f"                    externalstress=externalstress,",
            f"                    ttime=ttime_fs,",
            f"                    pfactor=pfactor,",
            f"                    mask=mask)",
        ]

    elif ensemble == "NPT (MTK Isotropic)":
        lines += [
            "from ase.md.nose_hoover_chain import IsotropicMTKNPT",
            "",
            f"dyn = IsotropicMTKNPT(atoms, timestep=dt,",
            f"                      temperature_K={temperature},",
            f"                      pressure_au={target_p} * units.GPa,",
            f"                      tdamp={taut} * units.fs,",
            f"                      pdamp={taup} * units.fs)",
        ]

    elif ensemble == "NPT (MTK Full)":
        if coupling_type == "axis_selective":
            mask_a = p.get('mtk_mask_a', True)
            mask_b = p.get('mtk_mask_b', True)
            mask_c = p.get('mtk_mask_c', True)
            lines += [
                "from ase.md.nose_hoover_chain import MaskedMTKNPT",
                "",
                "# Per-axis mask: True = axis can fluctuate independently, False = fixed",
                f"mask = ({mask_a}, {mask_b}, {mask_c})",
                "",
                f"dyn = MaskedMTKNPT(atoms, timestep=dt,",
                f"                   temperature_K={temperature},",
                f"                   pressure_au={target_p} * units.GPa,",
                f"                   tdamp={taut} * units.fs,",
                f"                   pdamp={taup} * units.fs,",
                f"                   mask=mask)",
            ]
        else:
            lines += [
                "from ase.md.nose_hoover_chain import MTKNPT",
                "",
                f"dyn = MTKNPT(atoms, timestep=dt,",
                f"             temperature_K={temperature},",
                f"             pressure_au={target_p} * units.GPa,",
                f"             tdamp={taut} * units.fs,",
                f"             pdamp={taup} * units.fs)",
            ]

    elif ensemble == "NPT (BAOAB Langevin)":
        coupling_type = p.get('pressure_coupling_type', 'isotropic')
        hydrostatic = (coupling_type == 'isotropic')
        rng_seed = p.get('rng_seed', None)

        lines += [
            "from ase.md.langevinbaoab import LangevinBAOAB",
            "",
            "# Pressure → stress (BAOAB uses physicist convention: stress = -pressure)",
            f"externalstress = -{target_p} * units.GPa",
            "",
            "# UI friction (1/fs) → T_tau (time constant in ASE time units)",
            f"T_tau = (1.0 / {friction}) * units.fs",
            f"P_tau = {taup} * units.fs",
            "",
            "# Workaround for ASE bug: pass an explicit Generator",
            f"rng = np.random.default_rng({rng_seed!r})",
            "",
            f"dyn = LangevinBAOAB(atoms, timestep=dt,",
            f"                    temperature_K={temperature},",
            f"                    externalstress=externalstress,",
            f"                    hydrostatic={hydrostatic},",
            f"                    T_tau=T_tau,",
            f"                    P_tau=P_tau,",
            f"                    rng=rng)",
        ]

    elif "Melchionna" in ensemble:
        lines += [
            "from ase.md.melchionna import MelchionnaNPT",
            "",
            f"ttime_fs = {taut} * units.fs",
            f"taup_fs  = {taup} * units.fs",
            f"pfactor  = (taup_fs**2) * {bulk_mod} * units.GPa",
            f"externalstress = -{target_p} * units.GPa",
            "",
            f"dyn = MelchionnaNPT(atoms, timestep=dt,",
            f"                    temperature_K={temperature},",
            f"                    externalstress=externalstress,",
            f"                    ttime=ttime_fs,",
            f"                    pfactor=pfactor)",
        ]

    elif ensemble == "NVT":
        lines += [
            "from ase.md import Langevin",
            f"dyn = Langevin(atoms, timestep=dt, temperature_K={temperature},",
            f"               friction={friction} / units.fs)",
        ]
    elif ensemble == "NPT":
        lines += [
            "from ase.md.nptberendsen import NPTBerendsen",
            f"compressibility_au = 1.0 / ({bulk_mod} * units.GPa)",
            f"dyn = NPTBerendsen(atoms, timestep=dt, temperature_K={temperature},",
            f"                   pressure_au={target_p} * 1e9 * units.Pascal,",
            f"                   taut={taut} * units.fs, taup={taup} * units.fs,",
            f"                   compressibility_au=compressibility_au)",
        ]
    else:
        lines += [f"raise ValueError(\"Unknown ensemble: {ensemble}\")"]

    total_time_ps = n_steps * timestep / 1000.0
    lines += [
        "",
        f"traj_file = open(\"md_trajectory.xyz\", \"w\")",
        f"csv_file  = open(\"md_data.csv\", \"w\")",
    ]

    if is_npt:
        lines.append(
            "csv_file.write(\"step,time_ps,E_pot_eV,E_kin_eV,E_tot_eV,T_K,P_GPa,"
            "a_A,b_A,c_A,alpha_deg,beta_deg,gamma_deg,volume_A3\\n\")"
        )
    else:
        lines.append(
            "csv_file.write(\"step,time_ps,E_pot_eV,E_kin_eV,E_tot_eV,T_K\\n\")"
        )

    lines += [
        "",
        f"for step in range({n_steps}):",
        f"    dyn.run(1)",
        "",
        f"    if step % {log_interval} == 0:",
        f"        T  = atoms.get_temperature()",
        f"        E  = atoms.get_potential_energy()",
        f"        Ek = atoms.get_kinetic_energy()",
        f"        time_ps = step * {timestep} / 1000.0",
    ]

    if is_npt:
        lines += [
            f"        stress = atoms.get_stress(voigt=True)",
            f"        P = -np.mean(stress[:3]) / units.GPa",
            f"        cell_params = atoms.get_cell().cellpar()",
            f"        vol = atoms.get_volume()",
            f"        print(f\"Step {{step}}: E_pot={{E:.4f}} eV, E_kin={{Ek:.4f}} eV, "
            f"T={{T:.1f}} K, P={{P:.2f}} GPa\")",
            f"        csv_file.write(",
            f"            f\"{{step}},{{time_ps:.4f}},{{E:.6f}},{{Ek:.6f}},{{E+Ek:.6f}},{{T:.2f}},{{P:.4f}},\"",
            f"            f\"{{cell_params[0]:.5f}},{{cell_params[1]:.5f}},{{cell_params[2]:.5f}},\"",
            f"            f\"{{cell_params[3]:.3f}},{{cell_params[4]:.3f}},{{cell_params[5]:.3f}},\"",
            f"            f\"{{vol:.4f}}\\n\"",
            f"        )",
        ]
    else:
        lines += [
            f"        print(f\"Step {{step}}: E_pot={{E:.4f}} eV, E_kin={{Ek:.4f}} eV, T={{T:.1f}} K\")",
            f"        csv_file.write(f\"{{step}},{{time_ps:.4f}},{{E:.6f}},{{Ek:.6f}},{{E+Ek:.6f}},{{T:.2f}}\\n\")",
        ]

    lines += [
        "",
        f"    if step % {traj_interval} == 0:",
        f"        positions = atoms.get_positions()",
        f"        forces    = atoms.get_forces()",
        f"        symbols   = atoms.get_chemical_symbols()",
        f"        n         = len(atoms)",
        f"        energy    = atoms.get_potential_energy()",
        f"        temp      = atoms.get_temperature()",
        f"        cell      = atoms.get_cell()",
        f"        lat_str   = \" \".join(f\"{{x:.8f}}\" for x in cell.array.flatten())",
        f"        time_fs   = step * {timestep}",
        f"",
        f"        traj_file.write(f\"{{n}}\\n\")",
        f"        traj_file.write(",
        f"            f'Step={{step}} Time={{time_fs:.3f}}fs Energy={{energy:.6f}}eV '",
        f"            f'Temp={{temp:.2f}}K Lattice=\"{{lat_str}}\" '",
        f"            f'Properties=species:S:1:pos:R:3:forces:R:3\\n'",
        f"        )",
        f"        for i in range(n):",
        f"            traj_file.write(",
        f"                f\"{{symbols[i]}} {{positions[i,0]:15.8f}} {{positions[i,1]:15.8f}} {{positions[i,2]:15.8f}} \"",
        f"                f\"{{forces[i,0]:15.8f}} {{forces[i,1]:15.8f}} {{forces[i,2]:15.8f}}\\n\"",
        f"            )",
        f"        traj_file.flush()",
    ]

    lines += [
        "",
        "traj_file.close()",
        "csv_file.close()",
        "write(\"final_md_structure.vasp\", atoms, format=\"vasp\")",
        "print(f\"Trajectory saved: md_trajectory.xyz\")",
        "print(f\"Data log saved:   md_data.csv\")",
        "print(f\"Final structure:  final_md_structure.vasp\")",
    ]

    return "\n".join(lines) + "\n"


def _tensile(p):
    direction     = p.get('strain_direction', 0)
    strain_rate   = p.get('strain_rate', 0.1)
    max_strain    = p.get('max_strain', 10.0)
    temperature   = p.get('temperature', 300)
    timestep      = p.get('timestep', 1.0)
    friction      = p.get('friction', 0.01)
    eq_steps      = p.get('equilibration_steps', 200)
    sample_int    = p.get('sample_interval', 10)
    relax_between = p.get('relax_between_strain', False)
    relax_steps   = p.get('relax_steps', 100)

    dir_label = ['x', 'y', 'z'][direction]

    lines = [
        "from ase.md.langevin import Langevin",
        "from ase.md.velocitydistribution import MaxwellBoltzmannDistribution",
        "",
        f"MaxwellBoltzmannDistribution(atoms, temperature_K={temperature})",
        f"dyn = Langevin(atoms, timestep={timestep} * units.fs,",
        f"               temperature_K={temperature}, friction={friction} / units.fs)",
        "",
        f"dyn.run({eq_steps})",
        "",
        f"cell0 = atoms.get_cell().copy()",
        f"strain_increment = {strain_rate / 100} * {timestep} * 1e-3",
        f"total_md_steps = int({max_strain / 100} / strain_increment)",
        "",
        "stresses, strains = [], []",
        "for step in range(total_md_steps):",
        "    cell = atoms.get_cell().copy()",
        f"    cell[{direction}] *= (1 + strain_increment)",
        "    atoms.set_cell(cell, scale_atoms=True)",
        "    atoms.calc = calculator",
        f"    dyn.run({sample_int})",
    ]
    if relax_between:
        lines += [
            "",
            f"    from ase.optimize import LBFGS",
            f"    opt = LBFGS(atoms, logfile=None)",
            f"    opt.run(fmax=0.05, steps={relax_steps})",
            f"    atoms.calc = calculator",
        ]
    lines += [
        "",
        f"    strain_pct = (np.linalg.norm(atoms.get_cell()[{direction}]) /",
        f"                  np.linalg.norm(cell0[{direction}]) - 1) * 100",
        f"    stress_GPa = atoms.get_stress(voigt=True)[{direction}] * (-160.21766208)",
        "    stresses.append(stress_GPa)",
        "    strains.append(strain_pct)",
        f"    if step % 50 == 0:",
        f"        print(f\"Strain {{strain_pct:.2f}}%: stress = {{stress_GPa:.2f}} GPa\")",
    ]
    return "\n".join(lines) + "\n"


def _neb(p):
    n_images  = p.get('n_images', 7)
    fmax      = p.get('fmax', 0.05)
    max_steps = p.get('max_steps', 200)
    climb     = p.get('climb', True)
    optimizer = p.get('optimizer', 'FIRE')
    spring_k  = p.get('spring_constant', 0.1)
    method    = p.get('method', 'aseneb')
    pre_relax = p.get('pre_relax_endpoints', True)
    pre_fmax  = p.get('pre_relax_fmax', 0.02)
    pre_steps = p.get('pre_relax_steps', 100)

    lines = [
        "from ase.neb import NEB",
        f"from ase.optimize import {optimizer}",
        "",
        "initial = read(\"POSCAR_initial\")",
        "final   = read(\"POSCAR_final\")",
        "initial.calc = calculator",
        "final.calc   = calculator",
    ]
    if pre_relax:
        lines += [
            "",
            "from ase.optimize import LBFGS",
            f"LBFGS(initial, logfile=None).run(fmax={pre_fmax}, steps={pre_steps})",
            f"LBFGS(final,   logfile=None).run(fmax={pre_fmax}, steps={pre_steps})",
        ]
    lines += [
        "",
        f"images = [initial.copy() for _ in range({n_images} + 2)]",
        "images[-1] = final.copy()",
        "",
        f"neb = NEB(images, climb={climb}, k={spring_k}, method=\"{method}\")",
        "neb.interpolate()",
        "",
        "for img in images[1:-1]:",
        "    img.calc = calculator",
        "",
        f"opt = {optimizer}(neb, logfile=\"neb.log\")",
        f"opt.run(fmax={fmax}, steps={max_steps})",
        "",
        "energies = [img.get_potential_energy() for img in images]",
        "barrier_fwd = max(energies) - energies[0]",
        "barrier_rev = max(energies) - energies[-1]",
        "print(f\"Forward barrier: {barrier_fwd:.4f} eV\")",
        "print(f\"Reverse barrier: {barrier_rev:.4f} eV\")",
    ]
    return "\n".join(lines) + "\n"


def _ga():
    return (
        "# GA Structure Optimisation — core loop outline\n"
        "#\n"
        "# The full GA implementation involves ~500 lines.\n"
        "# Use 'Generate Python Script' for the complete, runnable version.\n"
        "#\n"
        "# Core algorithm:\n"
        "#   population = [random_substitution_pattern(base_structure)\n"
        "#                 for _ in range(pop_size)]\n"
        "#   for generation in range(max_generations):\n"
        "#       fitness = [calc_energy(ind, calculator) for ind in population]\n"
        "#       elite   = select_best(population, fitness, ratio=0.1)\n"
        "#       offspring = []\n"
        "#       while len(offspring) < pop_size - len(elite):\n"
        "#           p1, p2 = tournament_select(population, fitness)\n"
        "#           child  = crossover(p1, p2)\n"
        "#           child  = mutate(child)\n"
        "#           offspring.append(child)\n"
        "#       population = elite + offspring\n"
        "#   best = min(population, key=lambda ind: calc_energy(ind, calculator))\n"
    )


def _finite_t_elastic(p):
    temperatures  = p.get('temperature_list') or [300.0]
    pressure      = p.get('pressure_GPa', 0.0)
    timestep      = p.get('timestep', 1.0)
    delta         = p.get('strain_magnitude', 0.01)
    multi         = p.get('use_multi_strain', False)
    components    = p.get('strain_components', [0, 1, 2, 3, 4, 5])
    use_npt       = p.get('use_npt_equilibration', True)
    npt_eq        = p.get('npt_equilibration_steps', 5000)
    npt_prod      = p.get('npt_production_steps', 5000)
    npt_taup      = p.get('npt_ptime', 1000.0)
    bulk_guess    = p.get('npt_bulk_modulus', 140.0)
    thermostat    = p.get('nvt_thermostat', 'Langevin')
    friction      = p.get('friction', 0.02)
    taut          = p.get('thermostat_taut', 100.0)
    nvt_eq        = p.get('nvt_equilibration_steps', 2000)
    nvt_prod      = p.get('nvt_production_steps', 8000)
    sample_int    = p.get('sample_interval', 10)
    kinetic       = p.get('include_kinetic_stress', True)
    adaptive      = p.get('use_convergence_check', False)
    check_ps      = p.get('convergence_interval_ps', 1.0)
    tol_GPa       = p.get('convergence_tol_GPa', 5.0)
    tol_pct       = p.get('convergence_tol_percent', 2.0)
    n_consec      = p.get('convergence_consecutive', 2)
    seg_steps     = max(1, int(round(check_ps * 1000.0 / timestep)))

    if multi:
        strains_repr = f"[-{delta}, -{delta}/2, {delta}/2, {delta}]"
    else:
        strains_repr = f"[-{delta}, {delta}]"

    if thermostat == 'Berendsen':
        nvt_lines = [
            "    from ase.md.nvtberendsen import NVTBerendsen",
            f"    return NVTBerendsen(atoms, timestep={timestep} * units.fs,",
            f"                        temperature_K=T, taut={taut} * units.fs)",
        ]
    elif thermostat == 'Nose-Hoover':
        nvt_lines = [
            "    from ase.md.nose_hoover_chain import NoseHooverChainNVT",
            f"    return NoseHooverChainNVT(atoms, timestep={timestep} * units.fs,",
            f"                              temperature_K=T, tdamp={taut} * units.fs)",
        ]
    else:
        nvt_lines = [
            "    from ase.md.langevin import Langevin",
            f"    return Langevin(atoms, timestep={timestep} * units.fs,",
            f"                    temperature_K=T, friction={friction} / units.fs)",
        ]

    lines = [
        "from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary",
        "from ase.md.nptberendsen import NPTBerendsen",
        "",
        "eV_to_GPa = 160.21766208",
        f"temperatures = {[float(t) for t in temperatures]}",
        f"strains      = {strains_repr}",
        "components   = [0, 1, 2, 3, 4, 5]      # Voigt indices that get strained"
        + (f"   # symmetry reduces this to {list(components)}"
           if len(components) < 6 else ""),
        "",
        "def voigt_strain(j, d):",
        "    e = np.zeros((3, 3))",
        "    pairs = [(0,0),(1,1),(2,2),(1,2),(0,2),(0,1)]",
        "    a, b = pairs[j]",
        "    e[a, b] = e[b, a] = d / (2 if j >= 3 else 1)   # engineering shear",
        "    return e",
        "",
        "def build_nvt(atoms, T):",
    ] + nvt_lines + [
        "",
        "# The thermodynamic stress is the virial plus the kinetic (ideal-gas) term.",
        "def stress_voigt(atoms):",
        f"    return atoms.get_stress(voigt=True, include_ideal_gas={bool(kinetic)})",
        "",
    ]

    if use_npt:
        lines += [
            "# 1) NPT pre-equilibration -> thermally expanded reference cell",
            "def reference_cell_at(T):",
            "    hot = atoms.copy(); hot.calc = calculator",
            "    MaxwellBoltzmannDistribution(hot, temperature_K=T); Stationary(hot)",
            f"    dyn = NPTBerendsen(hot, timestep={timestep} * units.fs, temperature_K=T,",
            f"                       pressure_au={pressure} * units.GPa,",
            f"                       taut={taut} * units.fs, taup={npt_taup} * units.fs,",
            f"                       compressibility_au=1.0 / ({bulk_guess} * units.GPa))",
            f"    dyn.run({npt_eq})                      # discarded burn-in",
            "    cells = []",
            "    dyn.attach(lambda: cells.append(np.array(hot.get_cell()[:])), interval=%d)" % sample_int,
            f"    dyn.run({npt_prod})",
            "    ref_cell = np.mean(cells, axis=0)      # time-averaged cell",
            "    hot.set_cell(ref_cell, scale_atoms=True)",
            "    return ref_cell, hot",
            "",
        ]
    else:
        lines += [
            "# 1) NPT pre-equilibration disabled: the input cell is the reference",
            "def reference_cell_at(T):",
            "    hot = atoms.copy(); hot.calc = calculator",
            "    return np.array(hot.get_cell()[:]), hot",
            "",
        ]

    if not adaptive:
        lines += [
            "# 2) strain the reference cell, run NVT, average the stress",
            "for T in temperatures:",
            "    ref_cell, hot = reference_cell_at(T)",
            "    C = np.zeros((6, 6))",
            "    for j in components:",
            "        sigma_of_delta = []",
            "        for d in strains:",
            "            a = hot.copy(); a.calc = calculator",
            "            F = np.eye(3) + voigt_strain(j, d)",
            "            a.set_cell(np.dot(F, ref_cell.T).T, scale_atoms=True)",
            "            MaxwellBoltzmannDistribution(a, temperature_K=T); Stationary(a)",
            "            dyn = build_nvt(a, T)",
            f"            dyn.run({nvt_eq})                  # discarded burn-in",
            "            samples = []",
            f"            dyn.attach(lambda a=a, s=samples: s.append(stress_voigt(a)), interval={sample_int})",
            f"            dyn.run({nvt_prod})",
            "            sigma_of_delta.append(np.mean(samples, axis=0) * eV_to_GPa)",
            "",
            "        # C_ij = d<sigma_i>/d eps_j",
            "        sigma_of_delta = np.array(sigma_of_delta)",
            "        for i in range(6):",
            "            C[i, j] = np.polyfit(strains, sigma_of_delta[:, i], 1)[0]",
            "",
            "    C = (C + C.T) / 2                          # symmetrise",
        ]
    else:
        lines += [
            "# 2) adaptive production: every strain state is advanced together in",
            f"#    {seg_steps}-step ({check_ps:g} ps) segments, C_ij is re-fitted after each",
            f"#    one and the runs stop after {n_consec} check(s) within {tol_GPa:g} GPa / {tol_pct:g} %.",
            "def tensor_from(samples_of_state):",
            "    C = np.zeros((6, 6))",
            "    for j in components:",
            "        sigma = np.array([np.mean(samples_of_state[(j, d)], axis=0) * eV_to_GPa",
            "                          for d in strains])",
            "        for i in range(6):",
            "            C[i, j] = np.polyfit(strains, sigma[:, i], 1)[0]",
            "    return (C + C.T) / 2",
            "",
            "for T in temperatures:",
            "    ref_cell, hot = reference_cell_at(T)",
            "    runs, samples_of_state = {}, {}",
            "    for j in components:",
            "        for d in strains:",
            "            a = hot.copy(); a.calc = calculator",
            "            F = np.eye(3) + voigt_strain(j, d)",
            "            a.set_cell(np.dot(F, ref_cell.T).T, scale_atoms=True)",
            "            MaxwellBoltzmannDistribution(a, temperature_K=T); Stationary(a)",
            "            dyn = build_nvt(a, T)",
            f"            dyn.run({nvt_eq})              # discarded burn-in, per strain",
            "            s = samples_of_state[(j, d)] = []",
            f"            dyn.attach(lambda a=a, s=s: s.append(stress_voigt(a)), interval={sample_int})",
            "            runs[(j, d)] = dyn",
            "",
            "    previous, streak, done = None, 0, 0",
            f"    while done < {nvt_prod}:                 # the production cap",
            f"        step = min({seg_steps}, {nvt_prod} - done)",
            "        for dyn in runs.values():          # one segment for every strain state",
            "            dyn.run(step)",
            "        done += step",
            "        C = tensor_from(samples_of_state)",
            "        if previous is not None:",
            "            change = np.abs(C - previous)",
            f"            ok = change.max() < {tol_GPa:g}      # (or the relative test, see the script)",
            "            streak = streak + 1 if ok else 0",
            f"            if streak >= {n_consec}:",
            "                break                      # converged - stop every strain state",
            "        previous = C",
            "",
        ]

    lines += [
        "    K = (C[0,0] + C[1,1] + C[2,2] + 2*(C[0,1] + C[0,2] + C[1,2])) / 9",
        "    G = (C[0,0] + C[1,1] + C[2,2] - C[0,1] - C[0,2] - C[1,2]",
        "         + 3*(C[3,3] + C[4,4] + C[5,5])) / 15",
        "    print(f\"T = {T} K: C11 = {C[0,0]:.1f}, C12 = {C[0,1]:.1f}, \"",
        "          f\"C44 = {C[3,3]:.1f}, K_Voigt = {K:.1f}, G_Voigt = {G:.1f} GPa\")",
        "",
        "# The generated standalone script adds block-averaged error bars, the",
        "# symmetry-reduced tensor assembly, Reuss/Hill averages, Born stability,",
        "# the Debye temperature and the C_ij(T) plots.",
    ]
    return "\n".join(lines)


def _calculator_snippet(*args, **kwargs):
    """_calculator_snippet_base + the TurboMACE engine hook (sidebar option)."""
    import inspect
    from helpers.turbomace_engine import add_turbomace
    code = _calculator_snippet_base(*args, **kwargs)
    bound = inspect.signature(_calculator_snippet_base).bind(*args, **kwargs)
    return add_turbomace(code, bound.arguments.get("selected_model"))
