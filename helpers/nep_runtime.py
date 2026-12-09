# ======================================================================
#  NEP / GPUMD runtime
#  (stdlib + numpy + ASE only: this block is pasted verbatim into the
#   standalone scripts the app generates for NEP models)
# ======================================================================
#
# NEP models are evaluated by GPUMD (https://gpumd.org), a standalone CUDA
# program. GPUMD reads `run.in` + `model.xyz` from its working directory and
# writes thermo.out / *.xyz there. This runtime offers three entry points:
#
#   GPUMDNEPCalculator  - an ASE calculator; every energy/force/stress call is
#                         one GPUMD single point (ensemble nve, time_step 0,
#                         run 1). Lets every ASE workflow (phonons, elastic,
#                         EOS, NEB, ...) use the NEP model through GPUMD.
#   gpumd_md            - a whole MD run (optionally with an NPT
#                         pre-equilibration stage) executed natively by GPUMD.
#   gpumd_relax         - a native GPUMD FIRE minimization (atoms, or atoms +
#                         full cell, or atoms + hydrostatic cell).
#
# GPUMD conventions used below (checked against GPUMD 4.x / 5.x):
#   * thermo.out row: T K U Pxx Pyy Pzz Pyz Pxz Pxy ax ay az bx by bz cx cy cz
#     (pressures in GPa, positive = compressive; ASE stress = -pressure)
#   * thermostat / barostat coupling constants are given in time steps (>= 1)
#   * MTTK pperiod must be >= 200 time steps
#   * velocities in model.xyz are in A/fs
import os as _nep_os
import re as _nep_re
import shlex as _nep_shlex
import shutil as _nep_shutil
import subprocess as _nep_subprocess
import tempfile as _nep_tempfile
import time as _nep_time

import numpy as _nep_np
from ase import Atoms as _NepAtoms
from ase import units as _nep_units
from ase.calculators.calculator import Calculator as _NepCalculatorBase
from ase.calculators.calculator import all_changes as _nep_all_changes

GPUMD_THERMO_COLUMNS = ["T", "K", "U", "Pxx", "Pyy", "Pzz", "Pyz", "Pxz", "Pxy",
                        "ax", "ay", "az", "bx", "by", "bz", "cx", "cy", "cz"]


# ----------------------------------------------------------------------
#  NEP model file / GPUMD executable
# ----------------------------------------------------------------------
def nep_model_info(path):
    """Elements and cutoffs from a nep.txt header (classic and v1 formats).

    Classic:   'nep4 2 Pb Te'            ... 'cutoff 8 4 ...'
    format v1: 'nep 1 C' / 'format_version 1' / 'model nep' / 'cutoff 7 4 ...'
    """
    if not _nep_os.path.isfile(path):
        raise FileNotFoundError(f"NEP model file not found: {path}")
    elements, rc_r, rc_a, header = None, None, None, ""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            tok = line.split()
            if not tok:
                continue
            if elements is None:
                header = line.strip()
                if not tok[0].lower().startswith("nep") or len(tok) < 3:
                    raise ValueError(f"{path} does not look like a NEP model "
                                     f"(first line: {header[:60]!r})")
                n = int(tok[1])
                elements = tok[2:2 + n]
            elif tok[0].lower() == "cutoff" and len(tok) >= 3:
                rc_r, rc_a = float(tok[1]), float(tok[2])
                break
            if i > 50:
                break
    if elements is None:
        raise ValueError(f"Could not read the element list of {path}")
    return {"elements": elements, "rc_radial": rc_r, "rc_angular": rc_a,
            "header": header}


def resolve_gpumd_command(command=None):
    """The GPUMD command as an argv list.

    Order: explicit argument, $GPUMD_COMMAND, `gpumd` on PATH. The command may
    contain a launcher, e.g. "CUDA_VISIBLE_DEVICES=1 gpumd" is not supported,
    but "/opt/GPUMD/src/gpumd" or "srun -n1 gpumd" are.
    """
    cmd = (command or "").strip() or _nep_os.environ.get("GPUMD_COMMAND", "").strip() or "gpumd"
    argv = _nep_shlex.split(cmd)
    exe = _nep_os.path.expanduser(argv[0])
    # GPUMD runs inside its work directory, so a relative path is made absolute.
    if _nep_os.sep in exe and _nep_os.path.isfile(exe) and _nep_os.access(exe, _nep_os.X_OK):
        found = _nep_os.path.abspath(exe)
    else:
        found = _nep_shutil.which(exe)
    if found:
        argv[0] = found
    else:
        raise FileNotFoundError(
            f"GPUMD executable '{exe}' not found. Build GPUMD (https://gpumd.org: "
            "git clone https://github.com/brucefan1983/GPUMD && cd GPUMD/src && make gpumd), "
            "then put it on PATH, or set the GPUMD_COMMAND environment variable "
            "(e.g. export GPUMD_COMMAND=/path/to/GPUMD/src/gpumd).")
    return argv


# ----------------------------------------------------------------------
#  model.xyz writer / GPUMD xyz + thermo.out readers
# ----------------------------------------------------------------------
def _gpumd_cell(atoms, margin):
    """Cell + pbc for GPUMD. Non-periodic directions without a usable cell
    vector get an orthogonal vacuum box (GPUMD always needs a lattice)."""
    cell = _nep_np.array(atoms.cell.array, dtype=float)
    pbc = [bool(p) for p in atoms.pbc]
    pos = atoms.get_positions()
    shift = _nep_np.zeros(3)
    for k in range(3):
        if _nep_np.linalg.norm(cell[k]) < 1e-6:
            if pbc[k]:
                raise ValueError(f"Periodic direction {k} has a zero cell vector.")
            lo, hi = (pos[:, k].min(), pos[:, k].max()) if len(pos) else (0.0, 0.0)
            cell[k] = 0.0
            cell[k, k] = (hi - lo) + 2.0 * margin
            shift[k] = margin - lo
    return cell, pbc, shift


def write_gpumd_model_xyz(path, atoms, velocities="zero", margin=10.0):
    """Write GPUMD's model.xyz.

    velocities: "zero"  -> vel column of zeros (single points / minimization),
                "atoms" -> the ASE velocities of `atoms` (converted to A/fs),
                None    -> no vel column (GPUMD's `velocity` keyword sets them).
    """
    cell, pbc, shift = _gpumd_cell(atoms, margin)
    # GPUMD treats any nonzero off-diagonal entry as a triclinic box (and then
    # refuses e.g. its isotropic barostat): round-off from a relaxation such as
    # 1e-8 A is written as an exact zero.
    cell = _nep_np.where(_nep_np.abs(cell) < 1e-6, 0.0, cell)
    pos = atoms.get_positions() + shift
    symbols = atoms.get_chemical_symbols()
    masses = atoms.get_masses()
    props = "species:S:1:pos:R:3:mass:R:1"
    vel = None
    if velocities == "zero":
        vel = _nep_np.zeros((len(atoms), 3))
    elif velocities == "atoms":
        vel = atoms.get_velocities()
        vel = _nep_np.zeros((len(atoms), 3)) if vel is None else vel * _nep_units.fs  # -> A/fs
    if vel is not None:
        props += ":vel:R:3"
    lattice = " ".join(f"{x:.10f}" for x in cell.reshape(-1))
    pbc_s = " ".join("T" if p else "F" for p in pbc)
    with open(path, "w") as fh:
        fh.write(f"{len(atoms)}\n")
        fh.write(f'pbc="{pbc_s}" lattice="{lattice}" properties={props}\n')
        for i in range(len(atoms)):
            line = (f"{symbols[i]} {pos[i, 0]:.10f} {pos[i, 1]:.10f} {pos[i, 2]:.10f} "
                    f"{masses[i]:.6f}")
            if vel is not None:
                line += f" {vel[i, 0]:.10e} {vel[i, 1]:.10e} {vel[i, 2]:.10e}"
            fh.write(line + "\n")
    return shift


_NEP_KV_RE = _nep_re.compile(r'(\w+)\s*=\s*("([^"]*)"|\S+)')


def read_gpumd_xyz(path, index=None, keep=None):
    """Read GPUMD's extended-xyz output (dump_xyz, restart.xyz, model.xyz).

    Parsed by hand: GPUMD writes stress/virial with the pressure sign, which
    ASE's extxyz reader would take as an ASE stress. Returns a list of Atoms
    (or one Atoms when index is an int). Forces go to atoms.arrays['forces'],
    the frame energy to atoms.info['energy'].
    """
    frames = []
    with open(path, "r") as fh:
        lines = fh.readlines()
    i = 0
    iframe = -1
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        iframe += 1
        if keep is not None and iframe not in keep:      # skipped unparsed
            frames.append(None)
            i += 2 + n
            continue
        kv = {m.group(1).lower(): (m.group(3) if m.group(3) is not None else m.group(2))
              for m in _NEP_KV_RE.finditer(lines[i + 1])}
        props = kv.get("properties", "species:S:1:pos:R:3").split(":")
        cols, c = {}, 0
        for j in range(0, len(props) - 2, 3):
            name, width = props[j].lower(), int(props[j + 2])
            cols[name] = (c, c + width)
            c += width
        # One split of the whole block, one vectorised float conversion (a
        # per-line Python loop takes seconds for 10^4-atom frames).
        if n:
            tok = _nep_np.array(" ".join(lines[i + 2:i + 2 + n]).split(), dtype=object)
            tok = tok.reshape(n, -1)
            symbols = tok[:, 0].tolist()
            num = tok[:, 1:].astype(float)
        else:
            symbols, num = [], _nep_np.zeros((0, c))

        def _col(name):
            a, b = cols[name]
            return num[:, a - 1:b - 1]

        cell = _nep_np.array([float(x) for x in kv["lattice"].split()]).reshape(3, 3)
        pbc = [s.upper() == "T" for s in kv.get("pbc", "T T T").split()]
        # Unwrapped positions (dump_xyz ... unwrapped_position) when present:
        # ASE MD never wraps atoms back into the cell, so continuations and
        # displacement analyses need them.
        pos = _col("unwrapped_position") if "unwrapped_position" in cols else _col("pos")
        at = _NepAtoms(symbols=symbols, positions=pos, cell=cell, pbc=pbc)
        if "forces" in cols or "force" in cols:
            at.arrays["forces"] = _col("forces" if "forces" in cols else "force").copy()
        if "energy_atom" in cols:      # dump_xyz ... potential
            at.arrays["energies"] = _col("energy_atom")[:, 0].copy()
        if "vel" in cols or "velocity" in cols:
            at.set_velocities(_col("vel" if "vel" in cols else "velocity") / _nep_units.fs)
        for key in ("energy", "time"):
            if key in kv:
                try:
                    at.info[key] = float(kv[key])
                except ValueError:
                    pass
        # Total virial (eV, 3x3, virial part only: no kinetic term).
        if "virial" in kv:
            try:
                at.info["gpumd_virial"] = _nep_np.array(
                    [float(x) for x in kv["virial"].split()]).reshape(3, 3)
            except ValueError:
                pass
        frames.append(at)
        i += 2 + n
    if index is None:
        return frames
    return frames[index]


def _restore_frame(at, original, shift):
    """Undo the vacuum padding of write_gpumd_model_xyz for non-periodic
    directions that had no cell vector (molecules): shift back, zero cell."""
    if not _nep_np.any(shift):
        return at
    at.positions = at.positions - shift
    cell = at.cell.array.copy()
    for k in range(3):
        if not original.pbc[k] and _nep_np.linalg.norm(original.cell.array[k]) < 1e-6:
            cell[k] = 0.0
    at.set_cell(cell, scale_atoms=False)
    return at


def read_gpumd_thermo(path):
    """thermo.out -> (column names, 2-D array). Handles the commented header of
    recent GPUMD versions and the bare 18-column file of older ones."""
    names, rows = None, []
    with open(path, "r") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if s[1:].strip().lower().startswith("columns"):
                    names = s[1:].split()[1:]
                continue
            rows.append([float(x) for x in s.split()])
    data = _nep_np.array(rows, dtype=float) if rows else _nep_np.zeros((0, 18))
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] != 18:
        raise ValueError(f"{path}: expected 18 columns, found {data.shape[1]} "
                         "(this GPUMD version is not supported, use GPUMD >= 3.9)")
    return GPUMD_THERMO_COLUMNS, data


def thermo_row_cell(row):
    return _nep_np.array(row[9:18], dtype=float).reshape(3, 3)


# ----------------------------------------------------------------------
#  Running GPUMD
# ----------------------------------------------------------------------
def _run_gpumd(workdir, command=None, log=None, stop_event=None, monitor=None,
               poll=1.0, log_name="gpumd.log"):
    """Run GPUMD in `workdir`; stdout+stderr go to workdir/gpumd.log.

    monitor(): called every `poll` s while GPUMD runs (live progress).
    stop_event: a threading.Event; when set the process is terminated.
    Returns (return_code, stopped).
    """
    argv = resolve_gpumd_command(command)
    log_path = _nep_os.path.join(workdir, log_name)
    stopped = False
    with open(log_path, "w") as lf:
        proc = _nep_subprocess.Popen(argv, cwd=workdir, stdout=lf, stderr=_nep_subprocess.STDOUT)
        while True:
            try:
                rc = proc.wait(timeout=poll)
                break
            except _nep_subprocess.TimeoutExpired:
                if monitor is not None:
                    try:
                        monitor()
                    except Exception:
                        pass
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except _nep_subprocess.TimeoutExpired:
                        proc.kill()
                    rc = proc.returncode
                    break
    if monitor is not None:
        try:
            monitor()
        except Exception:
            pass
    if rc != 0 and not stopped:
        raise RuntimeError(f"GPUMD failed (exit code {rc}) in {workdir}:\n"
                           + gpumd_error_text(workdir, log_name))
    return rc, stopped


def gpumd_error_text(workdir, log_name="gpumd.log"):
    """GPUMD's error message: its stderr is unbuffered, so the 'Error text'
    block usually sits at the top of the log, before the buffered stdout."""
    try:
        with open(_nep_os.path.join(workdir, log_name), "r", errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        return ""
    for i, line in enumerate(lines):
        if "Error" in line:
            return "".join(lines[i:i + 5]).rstrip() + "\n"
    return "".join(lines[-25:])


def gpumd_log_tail(workdir, n=25, log_name="gpumd.log"):
    try:
        with open(_nep_os.path.join(workdir, log_name), "r", errors="replace") as fh:
            return "".join(fh.readlines()[-n:])
    except OSError:
        return ""


def _clean(workdir, names):
    for name in names:
        p = _nep_os.path.join(workdir, name)
        if _nep_os.path.exists(p):
            _nep_os.remove(p)


def _check_elements(atoms, info, model_path):
    missing = sorted(set(atoms.get_chemical_symbols()) - set(info["elements"]))
    if missing:
        raise ValueError(f"Elements {missing} are not covered by the NEP model "
                         f"{_nep_os.path.basename(model_path)} "
                         f"(it knows: {' '.join(info['elements'])})")


# ----------------------------------------------------------------------
#  ASE calculator: one GPUMD single point per call
# ----------------------------------------------------------------------
class GPUMDNEPCalculator(_NepCalculatorBase):
    """ASE calculator that evaluates a NEP model by running GPUMD.

    Each new geometry is one GPUMD run (time_step 0, run 1), so a call costs
    the GPUMD start-up (about 1 s, CUDA initialisation + model loading) plus
    the GPU evaluation. Good for single points, phonons, elastic constants,
    EOS, NEB; for MD and relaxations of large systems use gpumd_md /
    gpumd_relax, which run entirely inside GPUMD. There is no fallback: if
    GPUMD is missing or fails, the call raises.
    """
    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]

    def __init__(self, model_filename, command=None, directory=None,
                 keep_files=False, **kwargs):
        super().__init__(**kwargs)
        self.model_filename = _nep_os.path.abspath(model_filename)
        self.model_info = nep_model_info(self.model_filename)
        self.command = command
        self.gpumd_argv = resolve_gpumd_command(command)
        self.keep_files = keep_files
        if directory:
            _nep_os.makedirs(directory, exist_ok=True)
            self.workdir = _nep_os.path.abspath(directory)
        else:
            self.workdir = _nep_tempfile.mkdtemp(prefix="gpumd_nep_")
        self.n_gpumd_calls = 0
        self.gpumd_seconds = 0.0

    def __del__(self):
        try:
            if not self.keep_files and self.workdir and _nep_os.path.basename(
                    self.workdir).startswith("gpumd_nep_"):
                _nep_shutil.rmtree(self.workdir, ignore_errors=True)
        except Exception:
            pass

    def calculate(self, atoms=None, properties=("energy",), system_changes=_nep_all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        _check_elements(atoms, self.model_info, self.model_filename)
        wd = self.workdir
        _clean(wd, ["thermo.out", "sp.xyz", "neighbor.out"])
        write_gpumd_model_xyz(_nep_os.path.join(wd, "model.xyz"), atoms, velocities="zero")
        with open(_nep_os.path.join(wd, "run.in"), "w") as fh:
            fh.write(f"potential {self.model_filename}\n"
                     "ensemble nve\n"
                     "time_step 0\n"
                     "dump_thermo 1\n"
                     "dump_xyz 1 sp.xyz precision double force potential\n"
                     "run 1\n")
        t0 = _nep_time.perf_counter()
        _run_gpumd(wd, self.command, poll=60.0)
        self.gpumd_seconds += _nep_time.perf_counter() - t0
        self.n_gpumd_calls += 1

        _, thermo = read_gpumd_thermo(_nep_os.path.join(wd, "thermo.out"))
        row = thermo[-1]
        energy = float(row[2])
        p_voigt = _nep_np.array(row[3:9], dtype=float)  # xx yy zz yz xz xy, GPa
        stress = -p_voigt * _nep_units.GPa
        if not all(atoms.pbc):
            stress = _nep_np.zeros(6)
        frame = read_gpumd_xyz(_nep_os.path.join(wd, "sp.xyz"), index=-1)
        forces = _nep_np.array(frame.arrays["forces"], dtype=float)
        self.results = {"energy": energy, "free_energy": energy,
                        "forces": forces, "stress": stress}
        if "energies" in frame.arrays:          # per-atom potential energies
            self.results["energies"] = _nep_np.array(frame.arrays["energies"], dtype=float)


def make_nep_calculator(model_filename, command=None):
    """The GPUMD-backed NEP calculator. NEP models run only in GPUMD: there is
    no CPU fallback, a missing or failing GPUMD is an error."""
    return GPUMDNEPCalculator(model_filename, command=command)


# ----------------------------------------------------------------------
#  MD run.in construction
# ----------------------------------------------------------------------
def _steps(tau_fs, dt_fs, minimum=1):
    return max(minimum, int(round(float(tau_fs) / float(dt_fs))))


def _is_orthogonal(atoms, tol=1e-6):
    c = atoms.cell.array
    return all(abs(c[i, j]) < tol for i in range(3) for j in range(3) if i != j)


# The MD ensembles GPUMD runs, as offered by the app when a NEP model is
# selected, and the GPUMD keyword each one becomes.
GPUMD_MD_ENSEMBLES = {
    "NVE": "nve",
    "NVT-Langevin": "nvt_lan",
    "NVT-Berendsen": "nvt_ber",
    "NVT-Bussi (BDP)": "nvt_bdp",
    "NVT-Nose-Hoover": "nvt_nhc",
    "NPT (Berendsen)": "npt_ber",
    "NPT (SCR)": "npt_scr",
    "NPT (MTK Isotropic)": "npt_mttk iso",
    "NPT (MTK Full)": "npt_mttk tri / aniso / x y z",
}
# Pressure couplings per NPT ensemble (same vocabulary as the ASE panel).
GPUMD_NPT_COUPLINGS = {
    "NPT (Berendsen)": ["isotropic", "anisotropic", "full_anisotropic"],
    "NPT (SCR)": ["isotropic", "anisotropic", "full_anisotropic"],
    "NPT (MTK Isotropic)": ["isotropic"],
    "NPT (MTK Full)": ["full_anisotropic", "anisotropic", "axis_selective"],
}


def _need_orthogonal(atoms, what):
    if not _is_orthogonal(atoms):
        raise ValueError(
            f"GPUMD's {what} needs an orthogonal cell (all angles 90°), and this structure "
            "is not orthogonal. Use 'full_anisotropic' coupling or NPT (MTK Isotropic) / "
            "NPT (MTK Full) instead.")


def _ber_scr_pressure_block(p, params, atoms, what):
    """Pressure part of npt_ber / npt_scr: <pressures> <elastic moduli> (GPa).
    A modulus above 2000 GPa holds that component fixed (GPUMD convention)."""
    B = float(params.get("bulk_modulus", 140.0) or 140.0)
    coupling = str(params.get("pressure_coupling_type", "isotropic")).lower()
    FIX = 3000.0
    if coupling == "isotropic":
        _need_orthogonal(atoms, f"isotropic {what} barostat")
        return f"{p:g} {B:g}"
    if coupling == "anisotropic":
        # Independent x, y, z (no shear); an unticked axis is held fixed.
        _need_orthogonal(atoms, f"anisotropic {what} barostat")
        mods = [B if params.get(f"berendsen_mask_{a}", True) else FIX for a in "abc"]
        return f"{p:g} {p:g} {p:g} {mods[0]:g} {mods[1]:g} {mods[2]:g}"
    if coupling == "full_anisotropic":
        # All six components, shear included (triclinic form).
        return f"{p:g} {p:g} {p:g} 0 0 0 {B:g} {B:g} {B:g} {B:g} {B:g} {B:g}"
    raise ValueError(f"Pressure coupling '{coupling}' is not available for GPUMD's {what}.")


def gpumd_ensemble_line(params, atoms, notes=None):
    """The `ensemble ...` line of run.in for one of GPUMD_MD_ENSEMBLES."""
    ens = str(params["ensemble"]).replace("⚠️", "").strip()
    if ens not in GPUMD_MD_ENSEMBLES:
        raise ValueError(f"'{ens}' is not a GPUMD ensemble. NEP models run in GPUMD, which "
                         f"offers: {', '.join(GPUMD_MD_ENSEMBLES)}.")
    T = float(params["temperature"])
    dt = float(params["timestep"])
    p = float(params.get("target_pressure_gpa", 0.0) or 0.0)
    taut = _steps(params.get("taut", 100.0), dt)
    taup = _steps(params.get("taup", 1000.0), dt)
    friction = float(params.get("friction", 0.02) or 0.02)          # 1/fs
    tau_lan = _steps(1.0 / friction, dt)
    if ens != "NVE" and T <= 0:
        raise ValueError("GPUMD thermostats need a temperature > 0 K.")

    if ens == "NVE":
        return "ensemble nve"
    if ens == "NVT-Langevin":
        return f"ensemble nvt_lan {T:g} {T:g} {tau_lan}"
    if ens in ("NVT-Berendsen", "NVT-Bussi (BDP)", "NVT-Nose-Hoover"):
        return f"ensemble {GPUMD_MD_ENSEMBLES[ens]} {T:g} {T:g} {taut}"
    if ens == "NPT (Berendsen)":
        return (f"ensemble npt_ber {T:g} {T:g} {taut} "
                f"{_ber_scr_pressure_block(p, params, atoms, 'Berendsen')} {taup}")
    if ens == "NPT (SCR)":
        return (f"ensemble npt_scr {T:g} {T:g} {taut} "
                f"{_ber_scr_pressure_block(p, params, atoms, 'SCR')} {taup}")
    pperiod = max(200, taup)
    if ens == "NPT (MTK Isotropic)":
        return (f"ensemble npt_mttk temp {T:g} {T:g} iso {p:g} {p:g} "
                f"tperiod {taut} pperiod {pperiod}")
    # NPT (MTK Full)
    coupling = str(params.get("pressure_coupling_type", "full_anisotropic")).lower()
    if coupling == "full_anisotropic":
        press = f"tri {p:g} {p:g}"
    elif coupling == "anisotropic":
        _need_orthogonal(atoms, "anisotropic MTTK barostat")
        press = f"aniso {p:g} {p:g}"
    elif coupling == "axis_selective":
        _need_orthogonal(atoms, "axis-selective MTTK barostat")
        axes = [ax for ax, key in zip("xyz", ("mtk_mask_a", "mtk_mask_b", "mtk_mask_c"))
                if params.get(key, True)]
        if not axes:
            raise ValueError("Axis-selective MTTK: at least one axis must be coupled.")
        press = " ".join(f"{ax} {p:g} {p:g}" for ax in axes)
    else:
        raise ValueError(f"Pressure coupling '{coupling}' is not available for GPUMD's MTTK.")
    return f"ensemble npt_mttk temp {T:g} {T:g} {press} tperiod {taut} pperiod {pperiod}"


def _pre_stage_params(md_params):
    pre = md_params.get("pre_npt") or {}
    stage = {k: v for k, v in md_params.items() if k != "pre_npt"}
    for key in ("ensemble", "n_steps", "target_pressure_gpa", "taup", "bulk_modulus",
                "pressure_coupling_type", "friction", "taut",
                "berendsen_mask_a", "berendsen_mask_b", "berendsen_mask_c",
                "mtk_mask_a", "mtk_mask_b", "mtk_mask_c"):
        if key in pre:
            stage[key] = pre[key]
    return stage


def build_gpumd_md_run_in(md_params, model_path, atoms, traj_file="movie.xyz"):
    """run.in for an MD job. Returns (text, notes, n_pre_steps)."""
    notes = []
    dt = float(md_params["timestep"])
    T = float(md_params["temperature"])
    log_iv = max(1, int(md_params.get("log_interval", 10)))
    traj_iv = max(1, int(md_params.get("traj_interval", 10)))
    n = int(md_params["n_steps"])
    seed = md_params.get("rng_seed")
    lines = [f"# GPUMD input generated by uMLIP-Interactive for {md_params['ensemble']}",
             f"potential {_nep_os.path.abspath(model_path)}",
             f"velocity {max(T, 1e-3):g}" + (f" seed {int(seed)}" if seed else ""),
             f"time_step {dt:g}", ""]
    n_pre = 0
    pre = md_params.get("pre_npt") or {}
    if pre.get("enabled"):
        stage = _pre_stage_params(md_params)
        n_pre = int(stage["n_steps"])
        lines += ["# --- stage 1: NPT pre-equilibration ---",
                  gpumd_ensemble_line(stage, atoms, notes),
                  f"dump_thermo {log_iv}",
                  f"run {n_pre}", ""]
        lines.append("# --- stage 2: production ---")
    lines += [gpumd_ensemble_line(md_params, atoms, notes),
              f"dump_thermo {log_iv}",
              f"dump_xyz {traj_iv} {traj_file} velocity",
              f"dump_restart {max(1, n)}",
              f"run {n}"]
    return "\n".join(lines) + "\n", notes, n_pre


def thermo_records(thermo, md_params, n_atoms, n_pre_steps=0):
    """thermo.out rows -> list of dicts (stage, step, time_ps, energies, T, P,
    cell parameters, volume). Rows of the pre-equilibration come first."""
    from ase.geometry import cell_to_cellpar
    dt = float(md_params["timestep"])
    log_iv = max(1, int(md_params.get("log_interval", 10)))
    n_pre_rows = n_pre_steps // log_iv
    recs = []
    for i, row in enumerate(thermo):
        pre = i < n_pre_rows
        step = (i + 1) * log_iv if pre else (i - n_pre_rows + 1) * log_iv
        cell = thermo_row_cell(row)
        a, b, c, al, be, ga = cell_to_cellpar(cell)
        recs.append({
            "stage": "pre_npt" if pre else "production",
            "step": int(step), "time_ps": step * dt / 1000.0,
            "temperature": float(row[0]), "kinetic_energy": float(row[1]),
            "potential_energy": float(row[2]), "total_energy": float(row[1] + row[2]),
            "pressure": float(_nep_np.mean(row[3:6])),
            "stress_voigt_gpa": [float(x) for x in row[3:9]],
            "a": a, "b": b, "c": c, "alpha": al, "beta": be, "gamma": ga,
            "cell": cell, "volume": float(abs(_nep_np.linalg.det(cell))),
            "n_atoms": n_atoms,
        })
    return recs


def write_md_csv(records, path):
    """Same columns as the ASE MD scripts write (md_<name>_data.csv)."""
    with open(path, "w") as fh:
        fh.write("Time[ps],a[A],b[A],c[A],alpha[deg],beta[deg],gamma[deg],"
                 "Etot[eV],Epot[eV],Ekin[eV],T[K],P[GPa]\n")
        for r in records:
            fh.write(f"{r['time_ps']:.4f},{r['a']:.5f},{r['b']:.5f},{r['c']:.5f},"
                     f"{r['alpha']:.5f},{r['beta']:.5f},{r['gamma']:.5f},"
                     f"{r['total_energy']:.6f},{r['potential_energy']:.6f},"
                     f"{r['kinetic_energy']:.6f},{r['temperature']:.2f},{r['pressure']:.4f}\n")


def gpumd_md(atoms, model_path, md_params, workdir, command=None, log=print,
             stop_event=None, progress=None, poll=2.0):
    """Run a full MD job inside GPUMD.

    Returns a dict: records (thermo rows as dicts, pre-NPT rows included,
    flagged by 'stage'), frames (trajectory Atoms), final_atoms (with
    velocities), run_in, notes, stopped, elapsed.
    """
    info = nep_model_info(model_path)
    _check_elements(atoms, info, model_path)
    _nep_os.makedirs(workdir, exist_ok=True)
    traj = "movie.xyz"
    _clean(workdir, ["thermo.out", traj, "restart.xyz", "neighbor.out"])
    run_in, notes, n_pre = build_gpumd_md_run_in(md_params, model_path, atoms, traj)
    with open(_nep_os.path.join(workdir, "run.in"), "w") as fh:
        fh.write(run_in)
    shift = write_gpumd_model_xyz(_nep_os.path.join(workdir, "model.xyz"), atoms, velocities=None)
    for note in notes:
        log(f"  ℹ️ {note}")

    n_total = n_pre + int(md_params["n_steps"])
    log_iv = max(1, int(md_params.get("log_interval", 10)))
    thermo_path = _nep_os.path.join(workdir, "thermo.out")
    seen = {"rows": 0}
    t0 = _nep_time.time()

    def _monitor():
        if not _nep_os.path.exists(thermo_path):
            return
        try:
            _, data = read_gpumd_thermo(thermo_path)
        except Exception:
            return
        if len(data) <= seen["rows"]:
            return
        seen["rows"] = len(data)
        step = len(data) * log_iv
        row = data[-1]
        vol = abs(_nep_np.linalg.det(thermo_row_cell(row)))
        elapsed = _nep_time.time() - t0
        stage = "NPT pre-eq." if step <= n_pre else "MD"
        log(f"  GPUMD {stage} step {step}/{n_total}: T={row[0]:.1f} K, "
            f"Epot={row[2]:.4f} eV, P={_nep_np.mean(row[3:6]):.3f} GPa, "
            f"V={vol:.2f} Å³ ({elapsed:.0f} s)")
        if progress is not None:
            progress(step, n_total, row, elapsed)

    log(f"  🚀 Running GPUMD in {workdir} ({n_total} steps)")
    _, stopped = _run_gpumd(workdir, command, log=log, stop_event=stop_event,
                            monitor=_monitor, poll=poll)
    elapsed = _nep_time.time() - t0

    _, thermo = read_gpumd_thermo(thermo_path) if _nep_os.path.exists(thermo_path) else (None, _nep_np.zeros((0, 18)))
    records = thermo_records(thermo, md_params, len(atoms), n_pre)
    traj_path = _nep_os.path.join(workdir, traj)
    frames = read_gpumd_xyz(traj_path) if _nep_os.path.exists(traj_path) else []
    restart = _nep_os.path.join(workdir, "restart.xyz")
    if _nep_os.path.exists(restart) and not stopped:
        final = _restore_frame(read_gpumd_xyz(restart, index=-1), atoms, shift)
    elif frames:
        final = _restore_frame(read_gpumd_xyz(traj_path, index=-1), atoms, shift)
    else:
        final = atoms.copy()   # GPUMD wrote nothing: the input, unshifted
    frames = [_restore_frame(f, atoms, shift) for f in frames]
    if records:
        final.info["energy"] = records[-1]["potential_energy"]
    return {"records": records, "frames": frames, "final_atoms": final,
            "run_in": run_in, "notes": notes, "stopped": stopped,
            "elapsed": elapsed, "n_pre_steps": n_pre, "workdir": workdir}


# ----------------------------------------------------------------------
#  Drop-in for an ASE MD object: the steps run inside GPUMD
# ----------------------------------------------------------------------
_OBSERVER_FREQ_ATTRS = ("log_interval", "log_frequency", "traj_frequency", "traj_interval",
                        "sample_interval", "interval")


class GPUMDDynamics:
    """Stands in for an ASE MD integrator in workflows that drive MD from
    Python (tensile test, finite-temperature elastic constants).

    ``run(n)`` executes all n steps in ONE GPUMD run, starting from the
    current positions, velocities and cell of ``atoms``. GPUMD dumps a frame
    (unwrapped positions, velocities, forces, energy, virial) every d steps,
    d = the gcd of the observers' intervals; afterwards the frames are
    replayed: the observers attached with ``attach`` are called after every
    step k with k % interval == 0, and see the exact state of step k whenever
    they read it on one of their own logging steps. At the end ``atoms`` holds
    the final state of the GPUMD run.

    Unlike ASE, observers are not called once more before the first step
    (the state there is the input the caller already has).
    FixAtoms constraints become a fixed GPUMD group (velocities held at zero,
    forces still reported, excluded from the temperature).
    """

    last_step_seconds = None     # wall time per MD step of the latest run (all instances)

    def __init__(self, atoms, timestep_fs, params, model_filename=None, command=None,
                 workdir=None, max_frames=20000):
        calc = atoms.calc
        self.atoms = atoms
        self.timestep_fs = float(timestep_fs)
        self.dt = self.timestep_fs * _nep_units.fs     # ASE units, like ASE's dyn.dt
        self.params = dict(params, timestep=self.timestep_fs)
        self.model_filename = model_filename or getattr(calc, "model_filename", None)
        self.command = command if command is not None else getattr(calc, "command", None)
        if not self.model_filename:
            raise ValueError("GPUMDDynamics needs the NEP model: attach a GPUMDNEPCalculator "
                             "to the atoms or pass model_filename.")
        self.workdir = workdir or _nep_tempfile.mkdtemp(prefix="gpumd_nep_md_")
        _nep_os.makedirs(self.workdir, exist_ok=True)
        self.observers = []
        self.nsteps = 0
        self.max_frames = int(max_frames)
        self.gpumd_seconds = 0.0
        self._own_workdir = workdir is None
        # Fail now, not after the equilibration, if the ensemble cannot run.
        gpumd_ensemble_line(self.params, atoms)

    def __del__(self):
        try:
            if self._own_workdir:
                _nep_shutil.rmtree(self.workdir, ignore_errors=True)
        except Exception:
            pass

    # --- the parts of the ASE Dynamics interface the workflows use ---
    def attach(self, function, interval=1, *args, **kwargs):
        if not callable(function):
            function = function.write
        self.observers.append((function, int(interval), args, kwargs))

    def get_number_of_steps(self):
        return self.nsteps

    def get_time(self):
        return self.nsteps * self.dt

    def todict(self):
        return {"type": "molecular-dynamics", "md-type": "GPUMD",
                "timestep": self.dt, "ensemble": self.params.get("ensemble")}

    # --- running ---
    def _sample_interval(self, steps):
        """Steps between GPUMD frames. An observer that carries its own
        frequency (log_frequency, traj_interval, ...) acts only on multiples of
        it, typically attached with interval=1 and counting its calls, so its
        frequency counts, not the interval (else every step would be dumped).
        The run length joins the gcd: call counters run on across runs."""
        vals = []
        for fn, interval, _, _ in self.observers:
            if interval <= 0:
                continue
            owner = getattr(fn, "__self__", fn)
            own = [int(v) for v in (getattr(owner, a, None) for a in _OBSERVER_FREQ_ATTRS)
                   if isinstance(v, (int, _nep_np.integer)) and not isinstance(v, bool) and v > 0]
            phase = getattr(owner, "steps_done", None)      # whole-run counter: its phase
            if own and isinstance(phase, (int, _nep_np.integer)) and phase > 0:
                own.append(int(phase))
            vals += own if own else [interval]
        if not vals:
            return 0
        d = int(steps)
        for v in vals:
            d = _nep_np.gcd(d, int(v))
        d = int(d)
        if steps // max(d, 1) > self.max_frames:
            d = max(d, -(-steps // self.max_frames))
            print(f"  ⚠️ GPUMDDynamics: sampling every {d} steps (frame limit); observers "
                  "logging in between see the latest sampled state.")
        return d

    def run(self, steps):
        steps = int(steps)
        if steps <= 0:
            return True
        t_start = _nep_time.perf_counter()
        from ase.calculators.singlepoint import SinglePointCalculator
        from ase.constraints import FixAtoms
        atoms = self.atoms
        info = nep_model_info(self.model_filename)
        _check_elements(atoms, info, self.model_filename)
        wd = self.workdir
        _clean(wd, ["thermo.out", "frames.xyz", "restart.xyz", "neighbor.out"])

        fixed = sorted({int(i) for c in atoms.constraints if isinstance(c, FixAtoms)
                        for i in c.get_indices()})
        model = _nep_os.path.join(wd, "model.xyz")
        vel = atoms.get_velocities()
        has_vel = vel is not None and _nep_np.any(vel)
        shift = write_gpumd_model_xyz(model, atoms, velocities="atoms" if has_vel else None)
        if fixed:
            # Append a grouping column: group 1 = fixed atoms.
            with open(model) as fh:
                lines = fh.readlines()
            lines[1] = lines[1].rstrip("\n") + ":group:I:1\n"
            fixed_set = set(fixed)
            for i in range(len(atoms)):
                lines[2 + i] = lines[2 + i].rstrip("\n") + (" 1\n" if i in fixed_set else " 0\n")
            with open(model, "w") as fh:
                fh.writelines(lines)

        d = self._sample_interval(steps)
        T = float(self.params.get("temperature", 300.0))
        run_in = [f"potential {_nep_os.path.abspath(self.model_filename)}"]
        if not has_vel:
            run_in.append(f"velocity {max(T, 1e-3):g}")
        run_in.append(f"time_step {self.timestep_fs:g}")
        if fixed:
            run_in.append("fix 1")
        run_in.append(gpumd_ensemble_line(self.params, atoms))
        if d:
            run_in += [f"dump_thermo {d}",
                       f"dump_xyz {d} frames.xyz precision double velocity force potential "
                       "unwrapped_position"]
        run_in += [f"dump_restart {steps}", f"run {steps}"]
        with open(_nep_os.path.join(wd, "run.in"), "w") as fh:
            fh.write("\n".join(run_in) + "\n")

        t0 = _nep_time.perf_counter()
        _run_gpumd(wd, self.command, poll=5.0)
        self.gpumd_seconds += _nep_time.perf_counter() - t0

        frames = []
        if d and _nep_os.path.exists(_nep_os.path.join(wd, "frames.xyz")):
            frames = [_restore_frame(f, atoms, shift)
                      for f in read_gpumd_xyz(_nep_os.path.join(wd, "frames.xyz"))]
        final = None
        if not (d and len(frames) * d >= steps):
            final = _restore_frame(read_gpumd_xyz(_nep_os.path.join(wd, "restart.xyz"), index=-1),
                                   atoms, shift)

        # Real cost per MD step of this run (input, GPUMD, reading the output):
        # loggers show it, as the replay below takes no time per step.
        GPUMDDynamics.last_step_seconds = (_nep_time.perf_counter() - t_start) / steps

        calc = atoms.calc
        # Constraints stay on during the replay, as in an ASE run (get_forces()
        # then reports zero on FixAtoms atoms; calc.results keeps the raw
        # forces). Positions are assigned directly, which constraints don't touch.

        def _apply(frame):
            atoms.set_cell(frame.cell.array, scale_atoms=False)
            atoms.positions = frame.positions
            v = frame.get_velocities()
            if v is not None:
                atoms.set_velocities(v)
            if "forces" in frame.arrays:
                vir = frame.info.get("gpumd_virial")
                vol = abs(_nep_np.linalg.det(frame.cell.array))
                stress = None
                if vir is not None and vol > 0 and all(atoms.pbc):
                    s = -vir / vol      # ASE convention, virial part only
                    stress = _nep_np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
                e = frame.info.get("energy")
                extra = ({"energies": frame.arrays["energies"]}
                         if "energies" in frame.arrays else {})
                atoms.calc = SinglePointCalculator(atoms, energy=e, free_energy=e,
                                                   forces=frame.arrays["forces"], stress=stress,
                                                   **extra)

        last = None
        try:
            by_step = {(i + 1) * d: f for i, f in enumerate(frames)} if d else {}
            for k in range(1, steps + 1):
                self.nsteps += 1
                if k in by_step:
                    _apply(by_step[k])
                for fn, interval, args, kwargs in self.observers:
                    if interval > 0 and self.nsteps % interval == 0:
                        fn(*args, **kwargs)
            # Final state: the last frame when it is the last step (it carries
            # unwrapped positions), else restart.xyz moved to the nearest images.
            last = by_step.get(steps)
            if last is not None:
                _apply(last)
            else:
                ref = atoms.positions.copy()
                atoms.set_cell(final.cell.array, scale_atoms=False)
                disp = final.positions - ref
                frac = _nep_np.linalg.solve(final.cell.array.T, disp.T).T
                frac -= _nep_np.round(frac) * _nep_np.array(atoms.pbc, dtype=float)
                atoms.positions = ref + frac @ final.cell.array
                if final.get_velocities() is not None:
                    atoms.set_velocities(final.get_velocities())
        finally:
            # Back to the GPUMD calculator, primed with the final state when the
            # last step was dumped (else the next property call evaluates it).
            spc = atoms.calc if (atoms.calc is not calc and last is not None) else None
            atoms.calc = calc
            if spc is not None and calc is not None and hasattr(calc, "results"):
                try:
                    calc.atoms = atoms.copy()
                    calc.results = dict(spc.results)
                except Exception:
                    pass
        return True


# ----------------------------------------------------------------------
#  Tensile strain ramp inside GPUMD ('deform'): many increments per run
# ----------------------------------------------------------------------
_RAMP_FULL_ATTRS = ("traj_frequency", "traj_interval")            # need per-atom frames
_RAMP_LIGHT_ATTRS = ("log_interval", "log_frequency", "sample_interval", "interval")
_RAMP_ENSEMBLES = ("NVE", "NVT-Langevin", "NVT-Berendsen", "NVT-Bussi (BDP)",
                   "NVT-Nose-Hoover", "NPT (Berendsen)", "NPT (SCR)")


def _write_model_with_groups(path, atoms, fixed):
    """model.xyz with a grouping column (group 1 = fixed atoms, else 0)."""
    vel = atoms.get_velocities()
    has_vel = vel is not None and _nep_np.any(vel)
    shift = write_gpumd_model_xyz(path, atoms, velocities="atoms" if has_vel else None)
    with open(path) as fh:
        lines = fh.readlines()
    lines[1] = lines[1].rstrip("\n") + ":group:I:1\n"
    fixed_set = set(fixed)
    for i in range(len(atoms)):
        lines[2 + i] = lines[2 + i].rstrip("\n") + (" 1\n" if i in fixed_set else " 0\n")
    with open(path, "w") as fh:
        fh.writelines(lines)
    return shift, has_vel


def _voigt_from_virial(vir, vol):
    s = -_nep_np.asarray(vir, dtype=float) / vol          # ASE convention, virial part only
    return _nep_np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])


class GPUMDStrainRamp:
    """Uniaxial strain ramp of the tensile test, run by GPUMD's ``deform``.

    The Python tensile loop applies strain increment i (target length
    L0 * (1 + i * dstrain)) and then runs n MD steps at that length. Here the
    box is stretched by GPUMD at a constant rate instead, so that it reaches
    exactly the same length at the end of every increment, and many increments
    run in one GPUMD job (no per-increment start-up). Within an increment the
    strain rises smoothly instead of in one jump at its start; the average
    strain rate is the same.

    ``segment()`` returns a stand-in for the MD object of one increment; its
    ``run(n)`` replays the next n steps of the current GPUMD chunk to the
    observers (launching the next chunk when needed). Steps where a logger
    acts get the exact cell, potential energy, kinetic energy and stress
    (thermo.out + 'compute ... virial'); trajectory steps get full per-atom
    frames (positions, velocities, forces, per-atom energies).
    """

    def __init__(self, atoms, timestep_fs, axis, steps_per_increment, strain_increment,
                 max_strain, params, model_filename=None, command=None, workdir=None,
                 recenter_groups=None, frame_budget_bytes=2.0e8, max_chunk_steps=100000):
        calc = atoms.calc
        self.atoms = atoms
        self.calc = calc
        self.timestep_fs = float(timestep_fs)
        self.axis = int(axis)
        self.n = int(steps_per_increment)
        self.dstrain = float(strain_increment)
        self.max_strain = float(max_strain)
        self.n_increments = int(_nep_np.ceil(self.max_strain / self.dstrain - 1e-12)) \
            if self.dstrain > 0 else 0
        self.params = dict(params, timestep=self.timestep_fs)
        self.model_filename = model_filename or getattr(calc, "model_filename", None)
        self.command = command if command is not None else getattr(calc, "command", None)
        self.workdir = workdir or _nep_tempfile.mkdtemp(prefix="gpumd_nep_ramp_")
        self._own_workdir = workdir is None
        _nep_os.makedirs(self.workdir, exist_ok=True)
        self.frame_budget_bytes = float(frame_budget_bytes)
        self.max_chunk_steps = int(max_chunk_steps)
        self.L0 = float(_nep_np.linalg.norm(atoms.cell.array[self.axis]))
        self.increments_done = 0
        self.cache = None
        self.gpumd_seconds = 0.0
        self._ekin_now = None
        self.recenter = None
        if recenter_groups is not None:
            left, right = (_nep_np.asarray(g, dtype=int) for g in recenter_groups)
            p = atoms.positions[:, self.axis]
            self.recenter = (left, right, 0.5 * (p[left].mean() + p[right].mean()))
        reason = self.unsupported_reason(atoms, self.axis, self.params)
        if reason:
            raise ValueError(reason)
        gpumd_ensemble_line(self.params, atoms)

    @staticmethod
    def unsupported_reason(atoms, axis, params):
        """None when the ramp can run, else why (the caller then uses one
        GPUMD run per increment, the exact Python procedure)."""
        ens = str(params.get("ensemble", "")).replace("⚠️", "").strip()
        if ens not in _RAMP_ENSEMBLES:
            return f"GPUMD's deform cannot be combined with {ens}"
        if ens.startswith("NPT") and str(params.get("pressure_coupling_type", "")) == "isotropic":
            return "GPUMD's deform cannot be combined with isotropic pressure control"
        if not all(atoms.pbc):
            return "the ramp needs a fully periodic cell"
        cell = atoms.cell.array
        if any(abs(cell[i, j]) > 1e-6 for i in range(3) for j in range(3) if i != j):
            return "the ramp needs an orthogonal cell with a, b, c along x, y, z"
        return None

    def segment(self):
        return _GPUMDRampSegment(self)

    def __del__(self):
        try:
            if self._own_workdir:
                _nep_shutil.rmtree(self.workdir, ignore_errors=True)
        except Exception:
            pass

    # --- chunk launch ---
    def _intervals(self, observers):
        light, full = [], []
        for fn, interval, _, _ in observers:
            if interval <= 0:
                continue
            owner = getattr(fn, "__self__", fn)

            def _attrs(names):
                return [int(v) for v in (getattr(owner, a, None) for a in names)
                        if isinstance(v, (int, _nep_np.integer)) and not isinstance(v, bool)
                        and v > 0]
            f, l = _attrs(_RAMP_FULL_ATTRS), _attrs(_RAMP_LIGHT_ATTRS)
            if f:
                # A writer counting over the whole loop ('steps_done') acts at
                # steps_done + k = multiple of f: its phase enters the gcd.
                phase = getattr(owner, "steps_done", None)
                full += f + ([int(phase)] if isinstance(phase, (int, _nep_np.integer))
                             and not isinstance(phase, bool) and phase > 0 else [])
            elif l:
                light += l
            else:
                full.append(interval)      # unknown observer: give it everything
        d_full = self.n
        for v in full:
            d_full = int(_nep_np.gcd(d_full, v))
        d_light = d_full
        for v in light:
            d_light = int(_nep_np.gcd(d_light, v))
        return d_light, d_full

    def _launch(self, observers):
        from ase.constraints import FixAtoms
        atoms = self.atoms
        nat = len(atoms)
        _check_elements(atoms, nep_model_info(self.model_filename), self.model_filename)
        d_light, d_full = self._intervals(observers)
        remaining = self.n_increments - self.increments_done
        if remaining <= 0:
            remaining = 1          # the loop asked for more: continue at the same rate
        max_frames = max(1, int(self.frame_budget_bytes // (nat * 220)))
        incs = max(1, min(remaining, self.max_chunk_steps // self.n,
                          (max_frames * d_full) // self.n))
        # A shortened last increment (max strain not a multiple of the step)
        # runs alone, at its own rate.
        last_partial = (self.n_increments * self.dstrain) > self.max_strain + 1e-12
        if last_partial and incs == remaining and incs > 1:
            incs -= 1
        steps = incs * self.n
        L_now = float(_nep_np.linalg.norm(atoms.cell.array[self.axis]))
        strain_end = min((self.increments_done + incs) * self.dstrain, self.max_strain) \
            if self.increments_done + incs <= self.n_increments else \
            (self.increments_done + incs) * self.dstrain
        rate = (self.L0 * (1.0 + strain_end) - L_now) / steps        # A / step
        print(f"  ⚡ GPUMD: increments {self.increments_done + 1}–{self.increments_done + incs} "
              f"in one run ({steps:,} steps, box +{rate:.3e} Å/step) ...", flush=True)

        t_start = _nep_time.perf_counter()
        wd = self.workdir
        _clean(wd, ["thermo.out", "compute.out", "frames.xyz", "restart.xyz", "neighbor.out"])
        fixed = sorted({int(i) for c in atoms.constraints if isinstance(c, FixAtoms)
                        for i in c.get_indices()})
        shift, has_vel = _write_model_with_groups(_nep_os.path.join(wd, "model.xyz"), atoms, fixed)
        T = float(self.params.get("temperature", 300.0))
        run_in = [f"potential {_nep_os.path.abspath(self.model_filename)}"]
        if not has_vel:
            run_in.append(f"velocity {max(T, 1e-3):g}")
        run_in.append(f"time_step {self.timestep_fs:g}")
        if fixed:
            run_in.append("fix 1")
        run_in += [gpumd_ensemble_line(self.params, atoms),
                   f"dump_thermo {d_light}",
                   f"compute 0 {d_light} 1 virial",
                   f"dump_xyz {d_full} frames.xyz precision double velocity force potential "
                   "unwrapped_position",
                   f"deform {'xyz'[self.axis] * 2} {rate:.12e}",
                   f"run {steps}"]
        with open(_nep_os.path.join(wd, "run.in"), "w") as fh:
            fh.write("\n".join(run_in) + "\n")
        t0 = _nep_time.perf_counter()
        _run_gpumd(wd, self.command, poll=1.0)
        self.gpumd_seconds += _nep_time.perf_counter() - t0

        _, thermo = read_gpumd_thermo(_nep_os.path.join(wd, "thermo.out"))
        comp = _nep_np.loadtxt(_nep_os.path.join(wd, "compute.out"), ndmin=2)
        ng = comp.shape[1] // 9
        # columns: component blocks xx xy xz yx yy yz zx zy zz, each over the groups
        vir = comp[:, :9 * ng].reshape(len(comp), 9, ng).sum(axis=2).reshape(-1, 3, 3)
        light = {}
        for r in range(min(len(thermo), len(vir))):
            row = thermo[r]
            light[(r + 1) * d_light] = (thermo_row_cell(row), float(row[2]), float(row[1]), vir[r])
        keep = self._needed_frames(observers, d_full, steps)
        frames = read_gpumd_xyz(_nep_os.path.join(wd, "frames.xyz"), keep=keep)
        full = {(i + 1) * d_full: _restore_frame(f, atoms, shift)
                for i, f in enumerate(frames) if f is not None}
        if steps not in full:
            raise RuntimeError("GPUMD ramp: the last frame of the chunk is missing")
        self.cache = {"steps": steps, "pos": 0, "light": light, "full": full}
        GPUMDDynamics.last_step_seconds = (_nep_time.perf_counter() - t_start) / steps

    def _needed_frames(self, observers, d_full, steps):
        """Indices of the frames an observer will use (plus the chunk's last
        one); None = all. Only observers with a frequency and a whole-loop
        counter ('steps_done') can be predicted; any other one gets all."""
        want = {steps}
        for fn, interval, _, _ in observers:
            if interval <= 0:
                continue
            owner = getattr(fn, "__self__", fn)
            freq = next((int(getattr(owner, a)) for a in _RAMP_FULL_ATTRS
                         if isinstance(getattr(owner, a, None), (int, _nep_np.integer))), None)
            if freq is None:
                if not any(isinstance(getattr(owner, a, None), (int, _nep_np.integer))
                           for a in _RAMP_LIGHT_ATTRS):
                    return None
                continue
            phase = getattr(owner, "steps_done", None)
            if not isinstance(phase, (int, _nep_np.integer)) or interval != 1:
                return None
            k = (-int(phase)) % freq or freq
            while k <= steps:
                want.add(k)
                k += freq
        return {k // d_full - 1 for k in want if k % d_full == 0}

    # --- replay ---
    def _apply_full(self, frame):
        from ase.calculators.singlepoint import SinglePointCalculator
        atoms = self.atoms
        atoms.set_cell(frame.cell.array, scale_atoms=False)
        pos = frame.positions.copy()
        if self.recenter is not None:
            left, right, c0 = self.recenter
            pos[:, self.axis] += c0 - 0.5 * (pos[left, self.axis].mean() + pos[right, self.axis].mean())
        atoms.positions = pos
        if frame.get_velocities() is not None:
            atoms.set_velocities(frame.get_velocities())
        self._ekin_now = None
        vol = abs(_nep_np.linalg.det(frame.cell.array))
        vir = frame.info.get("gpumd_virial")
        stress = _voigt_from_virial(vir, vol) if vir is not None else None
        e = frame.info.get("energy")
        extra = {"energies": frame.arrays["energies"]} if "energies" in frame.arrays else {}
        atoms.calc = SinglePointCalculator(atoms, energy=e, free_energy=e,
                                           forces=frame.arrays["forces"], stress=stress, **extra)

    def _apply_light(self, state):
        """Exact cell, energies and stress at a logging step. Positions are the
        last ones affinely scaled to the new cell (they are written to the
        trajectory only at full frames); velocities are rescaled to GPUMD's
        kinetic energy, so the temperature is the exact one."""
        from ase.calculators.singlepoint import SinglePointCalculator
        atoms = self.atoms
        cell, epot, ekin, vir = state
        atoms.set_cell(cell, scale_atoms=True)
        k_now = self._ekin_now if self._ekin_now is not None else atoms.get_kinetic_energy()
        if k_now > 0:
            atoms.set_momenta(atoms.get_momenta() * _nep_np.sqrt(ekin / k_now),
                              apply_constraint=False)
            self._ekin_now = ekin
        vol = abs(_nep_np.linalg.det(cell))
        atoms.calc = SinglePointCalculator(atoms, energy=epot, free_energy=epot,
                                           stress=_voigt_from_virial(vir, vol))

    def _consume(self, seg, n):
        n = int(n)
        if n != self.n:
            raise ValueError(f"GPUMD ramp: increments of {self.n} steps expected, got {n}")
        if self.cache is None or self.cache["pos"] >= self.cache["steps"]:
            self._launch(seg.observers)
        c = self.cache
        try:
            for k in range(c["pos"] + 1, c["pos"] + n + 1):
                seg.nsteps += 1
                if k in c["full"]:
                    self._apply_full(c["full"][k])
                elif k in c["light"]:
                    self._apply_light(c["light"][k])
                for fn, interval, args, kwargs in seg.observers:
                    if interval > 0 and seg.nsteps % interval == 0:
                        fn(*args, **kwargs)
        finally:
            c["pos"] += n
            self.increments_done += 1
        if c["pos"] >= c["steps"]:
            # End of the chunk: exact full state; back to the GPUMD calculator,
            # primed with this state.
            self._apply_full(c["full"][c["steps"]])
            spc = self.atoms.calc
            self.atoms.calc = self.calc
            try:
                self.calc.atoms = self.atoms.copy()
                self.calc.results = dict(spc.results)
            except Exception:
                pass
            self.cache = None
        return True


class _GPUMDRampSegment:
    """The MD object of one tensile increment when the ramp runs in GPUMD."""

    def __init__(self, ramp):
        self.ramp = ramp
        self.atoms = ramp.atoms
        self.dt = ramp.timestep_fs * _nep_units.fs
        self.observers = []
        self.nsteps = 0

    def attach(self, function, interval=1, *args, **kwargs):
        if not callable(function):
            function = function.write
        self.observers.append((function, int(interval), args, kwargs))

    def get_number_of_steps(self):
        return self.nsteps

    def get_time(self):
        return self.nsteps * self.dt

    def run(self, steps):
        return self.ramp._consume(self, steps)


# ----------------------------------------------------------------------
#  Native relaxation
# ----------------------------------------------------------------------
_NEP_MIN_RE = _nep_re.compile(
    r"step\s+(\d+):\s*total_potential\s*=\s*([-\d.eE+]+)\s*eV,\s*f_max\w*\s*=\s*([-\d.eE+]+)"
    r"(?:.*?pressure\s*=\s*([-\d.eE+]+))?")


def gpumd_relax(atoms, model_path, fmax=0.01, max_steps=1000, box_change=False,
                hydrostatic=False, workdir=None, command=None, log=print):
    """FIRE minimization inside GPUMD (zero target pressure when the box moves).

    Returns a dict: atoms (relaxed, with energy/forces/stress in a
    SinglePointCalculator), energy, max_force, pressure, history [(step, E,
    fmax, P)], converged, run_in.
    """
    from ase.calculators.singlepoint import SinglePointCalculator
    info = nep_model_info(model_path)
    _check_elements(atoms, info, model_path)
    own_workdir = workdir is None
    workdir = workdir or _nep_tempfile.mkdtemp(prefix="gpumd_relax_")
    _nep_os.makedirs(workdir, exist_ok=True)
    _clean(workdir, ["thermo.out", "relaxed.xyz", "neighbor.out"])
    shift = write_gpumd_model_xyz(_nep_os.path.join(workdir, "model.xyz"), atoms, velocities="zero")
    mini = f"minimize fire {float(fmax):g} {int(max_steps)}"
    if box_change:
        mini += " 1" + (" 1" if hydrostatic else "")
    run_in = (f"potential {_nep_os.path.abspath(model_path)}\n{mini}\n"
              "ensemble nve\ntime_step 0\ndump_thermo 1\n"
              "dump_xyz 1 relaxed.xyz precision double force\nrun 1\n")
    with open(_nep_os.path.join(workdir, "run.in"), "w") as fh:
        fh.write(run_in)
    _run_gpumd(workdir, command, poll=60.0)

    history = []
    with open(_nep_os.path.join(workdir, "gpumd.log"), "r", errors="replace") as fh:
        for line in fh:
            m = _NEP_MIN_RE.search(line)
            if m:
                history.append((int(m.group(1)), float(m.group(2)), float(m.group(3)),
                                float(m.group(4)) if m.group(4) else None))
    _, thermo = read_gpumd_thermo(_nep_os.path.join(workdir, "thermo.out"))
    row = thermo[-1]
    relaxed = _restore_frame(read_gpumd_xyz(_nep_os.path.join(workdir, "relaxed.xyz"), index=-1),
                             atoms, shift)
    # Energy/forces live in the calculator below; duplicates in info/arrays
    # would clash when the structure is written to extxyz.
    for key in ("energy", "time"):
        relaxed.info.pop(key, None)
    relaxed.info.update({k: v for k, v in atoms.info.items()
                         if k not in ("energy", "free_energy", "stress")})
    forces = _nep_np.array(relaxed.arrays.pop("forces"))
    stress = -_nep_np.array(row[3:9], dtype=float) * _nep_units.GPa
    energy = float(row[2])
    relaxed.calc = SinglePointCalculator(relaxed, energy=energy, free_energy=energy,
                                         forces=forces, stress=stress)
    max_force = float(_nep_np.linalg.norm(forces, axis=1).max()) if len(forces) else 0.0
    # GPUMD stops when its own f_max (max per-atom force norm) drops below the
    # tolerance; the re-evaluated final force can differ in the last digit.
    converged = (bool(history) and history[-1][2] < float(fmax)
                 and history[-1][0] < int(max_steps) - 1) or max_force <= float(fmax)
    if own_workdir:
        _nep_shutil.rmtree(workdir, ignore_errors=True)
        workdir = None
    return {"atoms": relaxed, "energy": energy, "max_force": max_force,
            "pressure": float(_nep_np.mean(row[3:6])), "history": history,
            "steps": history[-1][0] if history else 0,
            "converged": converged, "run_in": run_in, "workdir": workdir}
# ======================== end of NEP / GPUMD runtime ========================
