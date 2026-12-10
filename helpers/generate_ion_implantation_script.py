"""Standalone ion-implantation script (NEP potentials, run inside GPUMD).

The script builds a slab from the uploaded structure (vacuum on the chosen
side), equilibrates it, and shoots ions into it one by one. Each ion is one
GPUMD run with an adaptive time step, an electronic-stopping drag
(`electron_stop`, Lindhard-Scharff with Bragg additivity or user tables),
optionally a ZBL short-range core added to the NEP model, thermostatted border
layers and a fixed bottom layer. Output: per-ion CSV, ion tracks, the depth
distribution (histogram + concentration profile) and its plot.
"""
import json

from helpers.nep_models import (
    get_active_nep_settings, nep_model_resolution_code, runtime_source,
    _gpumd_command_literal,
)

ION_IMPLANTATION_DEFAULTS = {
    "structure_file": "",            # "" = first structure file next to the script
    "surface_normal": "c",           # lattice vector a / b / c normal to the surface
    "miller": None,                  # [h, k, l]: surface = plane (hkl) of the cell (overrides surface_normal)
    "entry_side": "+",               # "+": ions come from the + side of that vector
    "repeat": [6, 6, 12],           # supercell: two in-plane repeats, then depth repeats
    "vacuum": 30.0,                  # Å added above the surface
    "temperature": 300.0,            # K
    "equil_steps": 5000,             # target equilibration before the first ion (1 fs)
    "fixed_thickness": 3.0,          # Å, frozen bottom layer
    "bath_thickness": 5.0,           # Å, thermostatted layer above the fixed one
    "border_width": 4.0,             # Å, thermostatted lateral frame (0 = off)
    "bath_tau_steps": 100,           # Langevin coupling of the bath layers (steps)
    "ion": "Ar",
    "ion_mass": 0.0,                 # amu, 0 = standard atomic mass
    "energy_eV": 2000.0,
    "tilt_deg": 7.0,                 # polar angle from the surface normal
    "azimuth_deg": 22.0,             # twist, from the in-plane a axis (7° tilt / 22° twist)
    "random_azimuth": False,
    "impact": "random",              # "random" or "center"
    "n_ions": 50,
    "mode": "dynamic",               # "dynamic": damage builds up; "static": always the undamaged target
    "seed": 12345,
    "dt_max_fs": 1.0,
    "max_displacement": 0.05,        # Å per step (adaptive time step)
    "steps_per_chunk": 6000,
    "max_chunks": 4,
    "stop_energy_eV": 3.0,           # ion is "stopped" below this kinetic energy
    "cool_steps": 2000,              # NVT steps between ions (dynamic mode)
    "track_interval": 10,            # ion-track dump interval (steps)
    "progress_interval": 1000,       # console: ion depth / energy every N steps (0 = off)
    "save_trajectory": False,        # continuous trajectory of the whole system
    "traj_interval": 100,            # steps between trajectory frames
    "electronic_stopping": "ls",     # "ls", "tables" (stopping_<El>.txt), "off"
    "ls_scale": 1.0,
    "es_min_eV": 10.0,               # no electronic drag below this kinetic energy
    "zbl_mode": "auto",              # "auto", "custom", "keep"
    "zbl_inner": 0.7,
    "zbl_outer": 1.4,
    "remove_sputtered": True,
    "hist_bin": 2.0,                 # Å
    "snapshot_every": 10,            # ions; 0 = only the final structure
    "analysis_every": 10,            # ions: molecules of the ion species + voids (dynamic mode; 0 = off)
    "void_grid": 0.5,                # Å, grid spacing of the void search
}


# Presets of the settings panel (first = selected by default).
ION_IMPLANTATION_PRESETS = {
    "Default (2 keV Ar, generic target)": {},
    "N overdosing of TiN: N₂ bubbles / pores (NEP89, TiN_rocksalt.vasp)": dict(
        structure_file="TiN_rocksalt.vasp", surface_normal="c", entry_side="+",
        # 6x6 cells = 25.4 x 25.4 Å: one ion = 1.55e14 cm^-2, 1000 ions = 1.5e17 cm^-2;
        # 16 cells = 68 Å deep, ~3x the range of 500 eV N (also leaves room for swelling)
        repeat=[6, 6, 16], vacuum=40.0, temperature=600.0, equil_steps=5000,
        fixed_thickness=3.0, bath_thickness=5.0, border_width=0.0, bath_tau_steps=100,
        ion="N", energy_eV=500.0, tilt_deg=7.0, azimuth_deg=22.0, random_azimuth=False,
        impact="random", n_ions=1000, mode="dynamic",
        steps_per_chunk=4000, max_chunks=3, cool_steps=3000,
        electronic_stopping="ls", zbl_mode="auto", remove_sputtered=True,
        hist_bin=1.0, snapshot_every=50, analysis_every=10, progress_interval=1000,
        save_trajectory=False,
    ),
}


def _params_literal(params):
    p = dict(ION_IMPLANTATION_DEFAULTS)
    p.update({k: v for k, v in (params or {}).items() if k in ION_IMPLANTATION_DEFAULTS})
    p["repeat"] = [int(x) for x in p["repeat"]]
    p["miller"] = [int(x) for x in p["miller"]] if p.get("miller") else None
    return json.dumps(p, indent=4, ensure_ascii=False).replace("true", "True") \
        .replace("false", "False").replace("null", "None")


_SCRIPT = r'''#!/usr/bin/env python
"""
Ion implantation with a NEP potential, run inside GPUMD.
Generated by uMLIP-Interactive.

  1. The structure next to this script is turned into a slab: vacuum is added
     on the chosen side, the bottom layer is frozen, a layer above it (and an
     optional lateral frame) is a Langevin heat bath, the rest is NVE.
  2. The slab is equilibrated at the target temperature.
  3. Ions are implanted one by one. Each ion is one GPUMD run with
       - an adaptive time step (max. displacement per step),
       - electronic stopping (GPUMD `electron_stop`): a drag force S_e(E) on
         every atom above es_min_eV, Lindhard-Scharff + Bragg additivity or
         your own tables,
       - the ZBL screened-Coulomb core of the NEP model (added to a copy of
         the model when the model has none).
     The run is extended until the ion has stopped (kinetic energy below
     stop_energy_eV) or has left the slab.
  4. Results in implantation_results/:
       ions.csv               one row per ion (depth, lateral range, fate, ...)
       trajectory.xyz         continuous trajectory (if save_trajectory; info: time_fs, stage, ion)
       ion_tracks.csv         ion paths
       depth_profile.csv      histogram + concentration for the fluence
       depth_distribution.png depth histogram, Gaussian fit, ion paths
       target_initial.xyz, structure_after_ion_*.xyz, final_structure.xyz
       dose_evolution.csv/.png  (dynamic mode) molecules of the ion species
                              (e.g. N2) and voids/pores vs fluence;
                              voids_after_ion_*.xyz: void grid points (OVITO)

Run:  python this_script.py     (needs GPUMD: $GPUMD_COMMAND or `gpumd` on PATH)
"""
import os, sys, glob, math, time, shutil, csv
import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.data import atomic_numbers, atomic_masses, covalent_radii

PARAMS = __PARAMS__

__RUNTIME__

__MODEL__

# GPUMD executable: the path below, else $GPUMD_COMMAND, else `gpumd` on PATH.
GPUMD_COMMAND = __GPUMD_COMMAND__

OUT = "implantation_results"
WORK = os.path.join(OUT, "gpumd_work")
SQRT_EV_AMU = 0.09822694750253334       # sqrt(eV/amu) in Å/fs
E2 = 14.399645                          # e^2 [eV Å]
A0 = 0.529177210903                     # Bohr radius [Å]
V0 = 2.18769126364e6                    # Bohr velocity [m/s]


# ----------------------------------------------------------------------
#  Structure -> slab
# ----------------------------------------------------------------------
def find_structure():
    name = PARAMS["structure_file"].strip()
    here = os.path.dirname(os.path.abspath(__file__))
    if name:
        path = name if os.path.isabs(name) else os.path.join(here, name)
        if os.path.isfile(path):
            return path
        print(f"⚠️ {name} not found next to the script; looking for another structure file")
    pats = ["*.cif", "*.vasp", "*POSCAR*", "*.poscar", "*.xyz", "*.extxyz", "*.lmp", "*.data"]
    found = []
    for pat in pats:
        for f in sorted(glob.glob(os.path.join(here, pat))):
            if os.path.isfile(f) and f not in found and OUT not in f:
                found.append(f)
    if not found:
        raise FileNotFoundError("No structure file (.cif/.vasp/POSCAR/.xyz/.lmp) next to the script.")
    if len(found) > 1:
        print(f"⚠️ Several structure files found; using {os.path.basename(found[0])}")
    return found[0]


def read_structure(path):
    if path.endswith((".lmp", ".data")):
        return read(path, format="lammps-data", atom_style="atomic")
    return read(path)


def build_slab(atoms):
    """Surface normal -> +z, ions enter from the top (+z)."""
    k = "abc".index(PARAMS["surface_normal"])
    if PARAMS["miller"]:
        atoms, P = orient_hkl(atoms, PARAMS["miller"])
        k = 2
        print(f"🧭 Surface ({' '.join(str(int(x)) for x in PARAMS['miller'])}): new cell vectors "
              f"(in units of the original cell) a' = {P[0].tolist()}, b' = {P[1].tolist()}, "
              f"c' = {P[2].tolist()}; repeats refer to a', b', c'")
    order = [(k + 1) % 3, (k + 2) % 3, k]          # cyclic: keeps handedness
    at = atoms.copy()
    at.pbc = True
    at.set_cell(at.cell.array[order], scale_atoms=False)
    at = at.repeat(tuple(int(n) for n in PARAMS["repeat"]))
    rcell, _ = at.cell.standard_form()             # a || x, b in the xy plane
    at.set_cell(rcell, scale_atoms=True)
    at.wrap()
    thickness = rcell[2, 2]
    volume = abs(np.linalg.det(rcell))
    if PARAMS["entry_side"] == "-":                # 180° about x: bottom becomes top
        at.positions = at.positions * np.array([1.0, -1.0, -1.0])
        a, b = rcell[0], rcell[1]
        cell = np.array([a, [-b[0], b[1], 0.0], [0.0, 0.0, thickness]])
        # b -> (bx, -by) by the rotation, then b -> -b to keep a right-handed cell.
        at.set_cell(cell, scale_atoms=False)
    z = at.positions[:, 2]
    at.positions[:, 2] += 1.0 - z.min()
    ztop = at.positions[:, 2].max()
    rc = MODEL_INFO["rc_radial"] or 6.0
    start_h = rc + 1.0
    vacuum = max(float(PARAMS["vacuum"]), start_h + 15.0)
    cell = at.cell.array.copy()
    cell[2] = [0.0, 0.0, ztop + vacuum]
    at.set_cell(cell, scale_atoms=False)
    at.pbc = [True, True, False]
    at.wrap()
    return at, volume, thickness, start_h


# ----------------------------------------------------------------------
#  NEP model: ZBL
# ----------------------------------------------------------------------
def nearest_neighbour_distance(at):
    from ase.neighborlist import neighbor_list
    d = neighbor_list("d", at, 4.0)
    return float(d.min()) if len(d) else 2.5


def prepare_model(slab):
    """Copy of the NEP model with the ZBL line PARAMS asks for."""
    with open(NEP_MODEL_PATH) as fh:
        lines = fh.readlines()
    head_end = next((i for i, l in enumerate(lines) if l.startswith("@") or
                     (l.split() and l.split()[0] == "ann")), min(len(lines), 40))
    zi = next((i for i in range(head_end) if lines[i].split()[:1] == ["zbl"]), None)
    existing = lines[zi].strip() if zi is not None else None
    mode = PARAMS["zbl_mode"]
    if mode == "keep" or (mode == "auto" and existing):
        print(f"⚛️  ZBL: {existing + ' (from the model)' if existing else 'none (model as is)'}")
        if not existing:
            print("⚠️ Without ZBL a NEP model is usually wrong at the short distances of "
                  "keV collisions (often even attractive).")
        return NEP_MODEL_PATH, existing
    if existing and existing.split()[1:3] == ["0", "0"]:
        print("⚠️ The model uses flexible ZBL parameters (zbl 0 0); kept as is.")
        return NEP_MODEL_PATH, existing
    if mode == "auto":
        dnn = nearest_neighbour_distance(slab)
        outer = round(0.6 * dnn, 2)
        inner = round(0.5 * outer, 2)
    else:
        inner, outer = float(PARAMS["zbl_inner"]), float(PARAMS["zbl_outer"])
    if not 0 <= inner < outer:
        raise ValueError("ZBL needs 0 <= inner < outer")
    line = f"zbl {inner:g} {outer:g}\n"
    if zi is not None:
        lines[zi] = line
    else:
        fv = next((i for i in range(head_end) if lines[i].split()[:1] in (["model"], ["format_version"])), None)
        if fv is None:
            raise ValueError("Adding ZBL needs a NEP model in format_version 1 "
                             "(with 'format_version 1' / 'model nep' lines).")
        lines.insert(fv + 1, line)
    path = os.path.abspath(os.path.join(WORK, "nep_with_zbl.txt"))
    with open(path, "w") as fh:
        fh.writelines(lines)
    print(f"⚛️  ZBL: added '{line.strip()}' (full ZBL below {inner:g} Å, smoothly off at "
          f"{outer:g} Å; the NEP part is unchanged beyond {outer:g} Å)")
    return path, line.strip()


# ----------------------------------------------------------------------
#  Electronic stopping
# ----------------------------------------------------------------------
def ls_cross_section(Z1, M1, Z2, E):
    """Lindhard-Scharff electronic stopping cross section [eV Å^2] at E [eV]."""
    v = np.sqrt(2.0 * np.asarray(E, float) * 1.602176634e-19 / (M1 * 1.66053906660e-27))
    return (8.0 * np.pi * E2 * A0 * Z1 ** (7.0 / 6.0) * Z2
            / (Z1 ** (2.0 / 3.0) + Z2 ** (2.0 / 3.0)) ** 1.5 * v / V0)


def load_table(el):
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, f"stopping_{el}.txt")
    if not os.path.isfile(path):
        return None
    d = np.loadtxt(path, comments="#")
    order = np.argsort(d[:, 0])
    print(f"   S_e of {el}: table {os.path.basename(path)} ({len(d)} points, eV, eV/Å)")
    return d[order, 0], d[order, 1]


def stopping_functions(type_symbols, density):
    """{element: S_e(E) [eV/Å]} for every atom type in the run."""
    mode = PARAMS["electronic_stopping"]
    funcs = {}
    for el in type_symbols:
        tab = load_table(el) if mode == "tables" else None
        if tab is not None:
            funcs[el] = (lambda E, t=tab: np.interp(E, t[0], t[1]))
            continue
        if mode == "tables":
            print(f"⚠️ stopping_{el}.txt not found: Lindhard-Scharff for {el}")
        Z1 = atomic_numbers[el]
        M1 = ION_MASS if el == PARAMS["ion"] else atomic_masses[Z1]
        def f(E, Z1=Z1, M1=M1):
            return PARAMS["ls_scale"] * sum(n * ls_cross_section(Z1, M1, atomic_numbers[t], E)
                                            for t, n in density.items())
        funcs[el] = f
    return funcs


def write_stopping_file(path, type_symbols, funcs, e_max, npts=2000):
    e_min = float(PARAMS["es_min_eV"])
    E = np.linspace(e_min, e_max, npts)
    S = np.column_stack([funcs[el](E) for el in type_symbols])
    with open(path, "w") as fh:
        fh.write(f"{npts} {e_min:.6f} {e_max:.6f}\n")
        np.savetxt(fh, S, fmt="%.8e")


def vacuum_corrected_energy(E_target, path_len, S_ion):
    """GPUMD's drag also acts in vacuum: start with the energy that arrives at
    the surface with E_target after `path_len` Å of drag."""
    E, n = E_target, 400
    dx = path_len / n
    for _ in range(n):
        if E > PARAMS["es_min_eV"]:
            E += S_ion(E) * dx
    return E


__RANGE__

# ----------------------------------------------------------------------
#  GPUMD runs
# ----------------------------------------------------------------------
def regions(at):
    """Group method 0: 0 NVE core, baths, fixed (labels compact). Returns
    (labels, fixed_label or None, (source, sink) or None)."""
    z = at.positions[:, 2]
    fixed = z < Z_BOTTOM + PARAMS["fixed_thickness"]
    bottom = (~fixed) & (z < Z_BOTTOM + PARAMS["fixed_thickness"] + PARAMS["bath_thickness"])
    lateral = np.zeros(len(at), bool)
    w = float(PARAMS["border_width"])
    if w > 0:
        s = at.cell.scaled_positions(at.positions)[:, :2] % 1.0
        h = INPLANE_HEIGHTS
        dist = np.minimum(np.minimum(s, 1 - s)[:, 0] * h[0], np.minimum(s, 1 - s)[:, 1] * h[1])
        lateral = (~fixed) & (~bottom) & (dist < w)
    if lateral.any() and bottom.any():
        g1, g2 = lateral, bottom
    elif bottom.any():
        mid = Z_BOTTOM + PARAMS["fixed_thickness"] + 0.5 * PARAMS["bath_thickness"]
        g1, g2 = bottom & (z >= mid), bottom & (z < mid)
    elif lateral.any():
        s0 = at.cell.scaled_positions(at.positions)[:, 0] % 1.0
        g1, g2 = lateral & (s0 < 0.5), lateral & (s0 >= 0.5)
    else:
        g1 = g2 = np.zeros(len(at), bool)
    labels = np.zeros(len(at), int)
    baths = None
    nxt = 1
    if g1.any() and g2.any():
        labels[g1], labels[g2] = 1, 2
        baths, nxt = (1, 2), 3
    fixed_label = None
    if fixed.any():
        labels[fixed] = nxt
        fixed_label = nxt
    return labels, fixed_label, baths


def write_model(path, at, vel, ion_flag):
    labels, fixed_label, baths = regions(at)
    cell = np.where(np.abs(at.cell.array) < 1e-9, 0.0, at.cell.array)
    masses = at.get_masses()
    sym = at.get_chemical_symbols()
    with open(path, "w") as fh:
        fh.write(f"{len(at)}\n")
        fh.write('pbc="T T F" lattice="' + " ".join(f"{x:.10f}" for x in cell.reshape(-1))
                 + '" properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:2\n')
        p = at.positions
        for i in range(len(at)):
            fh.write(f"{sym[i]} {p[i,0]:.10f} {p[i,1]:.10f} {p[i,2]:.10f} {masses[i]:.6f} "
                     f"{vel[i,0]:.10e} {vel[i,1]:.10e} {vel[i,2]:.10e} {labels[i]} {int(ion_flag[i])}\n")
    return fixed_label, baths


def run_gpumd(run_in, tag, monitor=None):
    for f in ("final.xyz", "ion_track.xyz", "traj.xyz", "thermo.out"):
        if os.path.exists(os.path.join(WORK, f)):
            os.remove(os.path.join(WORK, f))
    with open(os.path.join(WORK, "run.in"), "w") as fh:
        fh.write(run_in)
    t0 = time.time()
    _run_gpumd(WORK, command=GPUMD_COMMAND, monitor=monitor, poll=0.5)
    return time.time() - t0


def read_state(at_ref):
    """final.xyz -> positions, velocities [Å/fs] (atom order is preserved)."""
    fr = read_gpumd_xyz(os.path.join(WORK, "final.xyz"), index=-1)
    if fr.get_chemical_symbols() != at_ref.get_chemical_symbols():
        raise RuntimeError("GPUMD changed the atom order; cannot continue.")
    return fr.positions.copy(), fr.get_velocities() * FS


def electron_loss():
    try:
        with open(os.path.join(WORK, "gpumd.log"), errors="replace") as fh:
            for line in fh:
                if "electron stopping power loss" in line:
                    return float(line.split("=")[1].split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def common_lines(fixed_label):
    s = f"potential {MODEL_FOR_RUN}\n"
    if fixed_label is not None:
        s += f"fix {fixed_label}\n"
    return s


def equilibrate(at):
    T = float(PARAMS["temperature"])
    vel = np.zeros((len(at), 3))
    fixed_label, _ = write_model(os.path.join(WORK, "model.xyz"), at, vel, np.zeros(len(at)))
    n = int(PARAMS["equil_steps"])
    if n <= 0:
        return at.positions.copy(), vel
    run_in = (common_lines(fixed_label) + f"velocity {T}\ntime_step 1\n"
              f"ensemble nvt_bdp {T} {T} 100\ndump_thermo {max(1, n // 10)}\n"
              f"dump_xyz {n} final.xyz velocity\nrun {n}\n")
    wall = run_gpumd(run_in, "equil")
    pos, vel = read_state(at)
    print(f"🌡️  Equilibrated {n} steps at {T:g} K in {wall:.1f} s")
    return pos, vel


TRAJ_TIME = [0.0]   # fs, continuous time of the trajectory file


def traj_line():
    if not PARAMS["save_trajectory"]:
        return ""
    return f"dump_xyz {int(PARAMS['traj_interval'])} traj.xyz velocity\n"


def append_trajectory(at_ref, stage, ion_no):
    """Frames of the last GPUMD run -> implantation_results/trajectory.xyz,
    with a continuous time axis (atom count changes when ions are added or
    sputtered atoms removed)."""
    if not PARAMS["save_trajectory"]:
        return
    run_time = read_gpumd_xyz(os.path.join(WORK, "final.xyz"), index=-1).info.get("time", 0.0)
    path = os.path.join(WORK, "traj.xyz")
    if os.path.exists(path):
        for fr in read_gpumd_xyz(path):
            if len(fr) != len(at_ref):
                continue
            fr.set_masses(at_ref.get_masses())
            fr.new_array("implant_id", at_ref.arrays["implant_id"].copy())
            t = fr.info.pop("time", 0.0)
            fr.info.pop("gpumd_virial", None)
            fr.info.update(time_fs=round(TRAJ_TIME[0] + t, 4), stage=stage, ion=ion_no)
            write(os.path.join(OUT, "trajectory.xyz"), fr, format="extxyz", append=True)
    TRAJ_TIME[0] += run_time


def cool(at, vel, ion_no=0):
    n = int(PARAMS["cool_steps"])
    if n <= 0:
        return at.positions.copy(), vel
    T = float(PARAMS["temperature"])
    fixed_label, _ = write_model(os.path.join(WORK, "model.xyz"), at, vel, np.zeros(len(at)))
    run_in = (common_lines(fixed_label) + f"time_step 1\nensemble nvt_bdp {T} {T} 100\n"
              + traj_line() + f"dump_xyz {n} final.xyz velocity\nrun {n}\n")
    run_gpumd(run_in, "cool")
    append_trajectory(at, "cooling", ion_no)
    return read_state(at)


def read_track_live(path):
    """(time_fs, unwrapped position, velocity) of the complete frames of the ion
    track GPUMD is still writing."""
    try:
        with open(path) as fh:
            lines = fh.read().splitlines()
    except OSError:
        return []
    out = []
    for i in range(0, len(lines) - 2, 3):
        head, data = lines[i + 1], lines[i + 2].split()
        try:
            props = head.split("roperties=")[1].split()[0].split(":")
            t = float(head.split("Time=")[1].split()[0])
            cols, c = {}, 0
            for j in range(0, len(props) - 2, 3):
                w = int(props[j + 2])
                cols[props[j].lower()] = (c, c + w)
                c += w
            if len(data) < c:
                break
            g = lambda k: np.array(data[cols[k][0]:cols[k][1]], float)
            pos = g("unwrapped_position") if "unwrapped_position" in cols else g("pos")
            vk = "vel" if "vel" in cols else "velocity"
            out.append((t, pos, g(vk)))
        except (IndexError, ValueError, KeyError):
            break
    return out


def implant_ion(at, vel, ion_index, start, v_ion, ion_no=0):
    """Run until the ion stops or leaves. Returns the result dict and the new state."""
    T = float(PARAMS["temperature"])
    vel = vel.copy()
    vel[ion_index] = v_ion
    at.positions[ion_index] = start
    flag = np.zeros(len(at), int)
    flag[ion_index] = 1
    unwrapped = start.copy()
    track = []
    t_total, e_loss, wall = 0.0, 0.0, 0.0
    n = int(PARAMS["steps_per_chunk"])
    status = "not_stopped"
    every = int(PARAMS["progress_interval"])
    e_ion0 = 0.5 * ION_MASS * (v_ion @ v_ion) / SQRT_EV_AMU ** 2
    live = {"next": every, "stopped": False}

    def make_monitor(chunk, p0, unwrapped0, t0):
        path = os.path.join(WORK, "ion_track.xyz")
        ti = int(PARAMS["track_interval"])

        def monitor():
            if every <= 0 or live["stopped"]:
                return
            for j, (t, pos, v) in enumerate(read_track_live(path)):
                step = chunk * n + (j + 1) * ti
                if step < live["next"]:
                    continue
                live["next"] = step + every
                ke = 0.5 * ION_MASS * (v @ v) / SQRT_EV_AMU ** 2
                depth = Z_TOP - (unwrapped0 + pos - p0)[2]
                print(f"      step {step:7d}  t {t0 + t:8.1f} fs  depth {depth:7.1f} Å  "
                      f"E_ion {ke:8.1f} eV  lost {e_ion0 - ke:8.1f} eV ({100 * (1 - ke / e_ion0):5.1f} %)",
                      flush=True)
                if ke < PARAMS["stop_energy_eV"]:
                    live["stopped"] = True
                    print("      ion stopped", flush=True)
                    return
        return monitor

    for chunk in range(int(PARAMS["max_chunks"])):
        fixed_label, baths = write_model(os.path.join(WORK, "model.xyz"), at, vel, flag)
        run_in = common_lines(fixed_label)
        run_in += f"time_step {PARAMS['dt_max_fs']} {PARAMS['max_displacement']}\n"
        if baths:
            run_in += f"ensemble heat_lan {T} {int(PARAMS['bath_tau_steps'])} 0 {baths[0]} {baths[1]}\n"
        else:
            run_in += "ensemble nve\n"
        if PARAMS["electronic_stopping"] != "off":
            run_in += "electron_stop stopping.txt\n"
        run_in += (f"dump_xyz {int(PARAMS['track_interval'])} ion_track.xyz group 1 1 "
                   f"unwrapped_position velocity\n" + traj_line() +
                   f"dump_xyz {n} final.xyz velocity\nrun {n}\n")
        wall += run_gpumd(run_in, "ion", make_monitor(chunk, at.positions[ion_index].copy(),
                                                       unwrapped.copy(), t_total))
        append_trajectory(at, "cascade", ion_no)
        e_loss += electron_loss()
        tr = read_gpumd_xyz(os.path.join(WORK, "ion_track.xyz"))
        p0 = at.positions[ion_index].copy()
        for fr in tr:
            v = fr.get_velocities()[0] * FS
            track.append((t_total + fr.info.get("time", 0.0),
                          *(unwrapped + fr.positions[0] - p0), 0.5 * ION_MASS * (v @ v) / SQRT_EV_AMU ** 2))
        if tr:
            unwrapped = unwrapped + tr[-1].positions[0] - p0
            t_total += tr[-1].info.get("time", 0.0)
        pos, vel = read_state(at)
        at.positions = pos
        z = pos[ion_index, 2]
        ke = 0.5 * ION_MASS * (vel[ion_index] @ vel[ion_index]) / SQRT_EV_AMU ** 2
        if z > Z_TOP + START_HEIGHT:
            status = "backscattered"
            break
        if z < Z_BOTTOM - 1.0:
            status = "transmitted"
            break
        if ke < PARAMS["stop_energy_eV"]:
            status = "implanted"
            break
    ke = 0.5 * ION_MASS * (vel[ion_index] @ vel[ion_index]) / SQRT_EV_AMU ** 2
    res = dict(final_unwrapped=unwrapped, ke=ke, status=status, time_fs=t_total,
               e_loss=e_loss, wall=wall, track=track)
    return res, vel


# ----------------------------------------------------------------------
#  Output
# ----------------------------------------------------------------------
def save_plot(rows, tracks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    depths = np.array([r["depth_A"] for r in rows if r["status"] == "implanted"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    deepest = max([THICKNESS] + [float(d) for d in depths])
    if len(depths):
        b = float(PARAMS["hist_bin"])
        bins = np.arange(min(0.0, depths.min()) - b, deepest + b, b)
        ax1.hist(depths, bins=bins, color="#3b6fb6", alpha=0.75, edgecolor="white",
                 label=f"implanted ions (N={len(depths)})")
        rp, drp = depths.mean(), depths.std()
        if len(depths) > 2 and drp > 0:
            xs = np.linspace(bins[0], bins[-1], 400)
            ax1.plot(xs, len(depths) * b / (drp * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((xs - rp) / drp) ** 2),
                     color="#c0392b", lw=2, label=f"Gaussian: Rp = {rp:.1f} Å, ΔRp = {drp:.1f} Å")
        ax1.axvline(rp, color="#c0392b", ls="--", lw=1)
    ax1.axvspan(THICKNESS - PARAMS["fixed_thickness"] - PARAMS["bath_thickness"], THICKNESS,
                color="grey", alpha=0.2, label="bath + fixed layers")
    ax1.set_xlabel("Depth below the initial surface (Å)")
    ax1.set_ylabel("Ions per bin")
    ax1.set_title(f"{PARAMS['ion']} {PARAMS['energy_eV']:g} eV → {FORMULA}, tilt {PARAMS['tilt_deg']:g}°")
    ax1.legend(fontsize=9)
    colors = {"implanted": "#3b6fb6", "backscattered": "#e67e22", "transmitted": "#8e44ad",
              "not_stopped": "#7f8c8d"}
    for r, tr in zip(rows, tracks):
        if not tr:
            continue
        t = np.array(tr)
        lat = np.hypot(t[:, 1] - r["impact_x"], t[:, 2] - r["impact_y"])
        ax2.plot(lat, Z_TOP - t[:, 3], lw=0.7, color=colors[r["status"]], alpha=0.7)
    for k, c in colors.items():
        ax2.plot([], [], color=c, label=k)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.axhline(THICKNESS, color="grey", lw=0.8, ls=":")
    ax2.set_ylim(THICKNESS + 10.0, -START_HEIGHT - 2.0)      # transmitted paths are clipped
    ax2.set_xlabel("Lateral distance from impact point (Å)")
    ax2.set_ylabel("Depth (Å)")
    ax2.set_title("Ion paths")
    ax2.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "depth_distribution.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
#  Dose evolution: molecules of the ion species, voids / pores
# ----------------------------------------------------------------------
def void_distances(at):
    """Distance from each grid point of the active region to the nearest atom
    (lateral periodic images included). Returns (distances, grid shape, points)."""
    from scipy.spatial import cKDTree
    a, b = at.cell.array[0], at.cell.array[1]
    h = float(PARAMS["void_grid"])
    na = max(4, int(round(np.linalg.norm(a) / h)))
    nb = max(4, int(round(np.linalg.norm(b) / h)))
    z0 = Z_BOTTOM + PARAMS["fixed_thickness"] + PARAMS["bath_thickness"]
    z1 = Z_TOP - 3.0
    nz = max(2, int(round((z1 - z0) / h)))
    fa, fb, zz = np.meshgrid((np.arange(na) + 0.5) / na, (np.arange(nb) + 0.5) / nb,
                             z0 + (np.arange(nz) + 0.5) * (z1 - z0) / nz, indexing="ij")
    pts = fa[..., None] * a + fb[..., None] * b
    pts[..., 2] = zz
    pts = pts.reshape(-1, 3)
    images = np.vstack([at.positions + i * a + j * b for i in (-1, 0, 1) for j in (-1, 0, 1)])
    d, _ = cKDTree(images).query(pts)
    cell_vol = abs(np.cross(a, b)[2]) * (z1 - z0) / (na * nb * nz)
    return d, (na, nb, nz), pts, cell_vol


def analyse_damage(at):
    from ase.neighborlist import neighbor_list
    from scipy import ndimage
    sym = np.array(at.get_chemical_symbols())
    sel = np.where(sym == PARAMS["ion"])[0]
    pairs = in_mol = 0
    if len(sel) > 1:
        sub = at[sel]
        i, j = neighbor_list("ij", sub, MOL_CUTOFF)
        pairs, in_mol = len(i) // 2, len(set(i.tolist()))
    d, shape, pts, dv = void_distances(at)
    void = (d > VOID_THRESHOLD).reshape(shape)
    # pores connected through the periodic in-plane boundaries
    lab, nlab = ndimage.label(void)
    for ax in (0, 1):
        first, last = np.take(lab, 0, axis=ax), np.take(lab, -1, axis=ax)
        for u, v in set(zip(first[(first > 0) & (last > 0)].tolist(), last[(first > 0) & (last > 0)].tolist())):
            if u != v:
                lab[lab == v] = u
    sizes = np.bincount(lab.ravel())[1:] if nlab else np.array([0])
    sizes = sizes[sizes > 0] if sizes.size else np.array([0])
    return dict(molecules=pairs, atoms_in_molecules=in_mol,
                void_volume_A3=round(float(void.sum() * dv), 2),
                largest_void_A3=round(float(sizes.max() * dv) if sizes.size else 0.0, 2),
                n_voids=int(np.sum(sizes * dv > 5.0)),
                void_points=pts[void.ravel()])


def save_evolution(evo):
    keys = [k for k in evo[0] if k != "void_points"]
    with open(os.path.join(OUT, "dose_evolution.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: e[k] for k in keys} for e in evo])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = np.array([float(e["fluence_cm2"]) for e in evo])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.plot(f, [e["molecules"] for e in evo], "o-", color="#3b6fb6", label=f"{PARAMS['ion']}–{PARAMS['ion']} molecules")
    a1.plot(f, [e["atoms_in_molecules"] for e in evo], "s--", color="#7fa7d9", label="atoms in molecules")
    a1.set_xlabel("Fluence (ions/cm²)")
    a1.set_ylabel("Count")
    a1.set_title(f"{PARAMS['ion']}–{PARAMS['ion']} bonds < {MOL_CUTOFF:.2f} Å")
    a1.legend()
    a2.plot(f, [e["void_volume_A3"] for e in evo], "o-", color="#c0392b", label="total void volume")
    a2.plot(f, [e["largest_void_A3"] for e in evo], "s--", color="#e67e22", label="largest pore")
    a2.set_xlabel("Fluence (ions/cm²)")
    a2.set_ylabel("Volume (Å³)")
    a2.set_title(f"Voids: empty sphere > {VOID_THRESHOLD:.2f} Å")
    a2.legend()
    for ax in (a1, a2):
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "dose_evolution.png"), dpi=150)
    plt.close(fig)


def save_profile(rows):
    depths = np.array([r["depth_A"] for r in rows if r["status"] == "implanted"])
    b = float(PARAMS["hist_bin"])
    edges = np.arange(0.0, max(THICKNESS, depths.max() if len(depths) else 0) + b, b)
    counts, _ = np.histogram(depths, bins=edges)
    fluence = len(rows) / (AREA * 1e-16)                  # ions/cm^2
    conc = counts / (AREA * b * 1e-24)                    # atoms/cm^3
    with open(os.path.join(OUT, "depth_profile.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"# fluence = {fluence:.4e} ions/cm^2 ({len(rows)} ions on {AREA:.1f} A^2)"])
        w.writerow(["depth_lo_A", "depth_hi_A", "counts", "concentration_cm-3"])
        for i in range(len(counts)):
            w.writerow([f"{edges[i]:.3f}", f"{edges[i+1]:.3f}", counts[i], f"{conc[i]:.5e}"])


# ----------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------
FS = 1.0
if __name__ == "__main__":
    from ase import units as _u
    FS = _u.fs                                   # ASE velocity -> Å/fs
    os.makedirs(WORK, exist_ok=True)
    rng = np.random.default_rng(int(PARAMS["seed"]))
    MODEL_INFO = nep_model_info(NEP_MODEL_PATH)
    resolve_gpumd_command(GPUMD_COMMAND)         # stops here if GPUMD is missing
    ion = PARAMS["ion"]
    if ion not in atomic_numbers:
        sys.exit(f"Unknown ion element {ion}")
    ION_MASS = float(PARAMS["ion_mass"]) or float(atomic_masses[atomic_numbers[ion]])

    src = find_structure()
    bulk = read_structure(src)
    print(f"📁 Structure: {os.path.basename(src)} ({bulk.get_chemical_formula()}, {len(bulk)} atoms)")
    missing = sorted(set(bulk.get_chemical_symbols() + [ion]) - set(MODEL_INFO["elements"]))
    if missing:
        sys.exit(f"❌ The NEP model has no parameters for {', '.join(missing)}")
    slab, VOLUME, THICKNESS, START_HEIGHT = build_slab(bulk)
    FORMULA = bulk.get_chemical_formula(mode="hill", empirical=True)
    a_vec, b_vec = slab.cell.array[0], slab.cell.array[1]
    AREA = float(np.linalg.norm(np.cross(a_vec, b_vec)))
    INPLANE_HEIGHTS = np.array([AREA / np.linalg.norm(b_vec), AREA / np.linalg.norm(a_vec)])
    Z_BOTTOM = slab.positions[:, 2].min()
    Z_TOP = slab.positions[:, 2].max()
    counts = {el: slab.get_chemical_symbols().count(el) for el in set(slab.get_chemical_symbols())}
    density = {el: c / VOLUME for el, c in counts.items()}       # atoms/Å^3
    print(f"🧱 Slab: {len(slab)} atoms, {np.linalg.norm(a_vec):.1f} × {np.linalg.norm(b_vec):.1f} Å "
          f"in plane, {THICKNESS:.1f} Å thick, vacuum above, n = {sum(density.values()):.4f} atoms/Å³")
    active = THICKNESS - PARAMS["fixed_thickness"] - PARAMS["bath_thickness"]
    _, rp_est = estimate_range(atomic_numbers[ion], ION_MASS, float(PARAMS["energy_eV"]),
                               {(atomic_numbers[el], atomic_masses[atomic_numbers[el]]): n
                                for el, n in density.items()}, PARAMS["ls_scale"])
    print(f"📏 Rough range estimate (amorphous, LSS/ZBL, usually 30-60 % above SRIM): "
          f"Rp ≈ {rp_est:.0f} Å; active slab depth {active:.0f} Å")
    if active < 1.5 * rp_est:
        print(f"⚠️ The slab is probably too thin: ions will go through it. Use an active depth "
              f"of at least ~{1.5 * rp_est:.0f} Å (crystals channel even deeper).")
    write(os.path.join(OUT, "target_initial.xyz"), slab, format="extxyz")

    MODEL_FOR_RUN, zbl_line = prepare_model(slab)
    type_symbols = [el for el in MODEL_INFO["elements"] if el in set(slab.get_chemical_symbols()) | {ion}]

    # electronic stopping, with the drag in vacuum compensated
    E0 = float(PARAMS["energy_eV"])
    tilt = math.radians(float(PARAMS["tilt_deg"]))
    path_vac = START_HEIGHT / max(math.cos(tilt), 0.05)
    if PARAMS["electronic_stopping"] != "off":
        funcs = stopping_functions(type_symbols, density)
        E_start = vacuum_corrected_energy(E0, path_vac, funcs[ion])
        write_stopping_file(os.path.join(WORK, "stopping.txt"), type_symbols, funcs, 1.2 * E_start)
        se = float(funcs[ion](E0))
        print(f"⚡ Electronic stopping ({PARAMS['electronic_stopping']}): S_e({ion}, {E0:g} eV) = "
              f"{se:.3f} eV/Å; drag only above {PARAMS['es_min_eV']:g} eV; start energy "
              f"{E_start:.1f} eV compensates {E_start - E0:.1f} eV lost over {path_vac:.1f} Å of vacuum")
    else:
        E_start = E0
        print("⚡ Electronic stopping: off (nuclear stopping only)")

    print(f"🔫 {PARAMS['n_ions']} × {ion} at {E0:g} eV, tilt {PARAMS['tilt_deg']:g}°, "
          f"{PARAMS['mode']} mode, {PARAMS['temperature']:g} K")
    pos, vel = equilibrate(slab)
    slab.positions = pos
    pristine = (slab.copy(), vel.copy())
    ANALYSE = PARAMS["mode"] == "dynamic" and int(PARAMS["analysis_every"]) > 0
    if ANALYSE:
        # molecule: bond shorter than 0.9 x twice the covalent radius (N2: 1.28 Å);
        # void: empty sphere larger than any interstitial site of the pristine slab
        MOL_CUTOFF = 0.9 * 2 * covalent_radii[atomic_numbers[ion]]
        d0 = void_distances(slab)[0]
        VOID_THRESHOLD = float(d0.max()) + 0.3
        print(f"🫧 Damage analysis every {PARAMS['analysis_every']} ions: {ion}-{ion} molecules "
              f"(d < {MOL_CUTOFF:.2f} Å), voids = empty sphere > {VOID_THRESHOLD:.2f} Å "
              f"(largest interstitial site of the pristine slab {d0.max():.2f} Å)")
    evo = []
    sputtered_total = 0

    rows, tracks = [], []
    current, cur_vel = slab.copy(), vel.copy()
    if not current.has("implant_id"):
        current.new_array("implant_id", np.full(len(current), -1, int))
    v_mag = math.sqrt(2.0 * E_start / ION_MASS) * SQRT_EV_AMU
    # with a lateral bath frame ions hit inside it; without one, the whole surface (uniform dose)
    margin = float(PARAMS["border_width"]) + 2.0 if float(PARAMS["border_width"]) > 0 else 0.0
    t_start = time.time()
    for k in range(int(PARAMS["n_ions"])):
        if PARAMS["mode"] == "static":
            current, cur_vel = pristine[0].copy(), pristine[1].copy()
            current.new_array("implant_id", np.full(len(current), -1, int))
        # impact point on the initial surface plane, direction, start point
        if PARAMS["impact"] == "center":
            s = np.array([0.5, 0.5])
        else:
            lo = np.minimum(margin / INPLANE_HEIGHTS, 0.45)
            s = lo + rng.random(2) * (1.0 - 2.0 * lo)
        impact = s[0] * a_vec + s[1] * b_vec
        phi = rng.uniform(0, 2 * np.pi) if PARAMS["random_azimuth"] else math.radians(float(PARAMS["azimuth_deg"]))
        d = np.array([math.sin(tilt) * math.cos(phi), math.sin(tilt) * math.sin(phi), -math.cos(tilt)])
        start = np.array([impact[0], impact[1], Z_TOP]) - d * path_vac
        # add the ion
        ion_atom = Atoms(ion, positions=[start], masses=[ION_MASS])
        ion_atom.new_array("implant_id", np.array([k]))
        current = current + ion_atom
        current.set_masses(np.where(current.arrays["implant_id"] >= 0, ION_MASS, current.get_masses()))
        cur_vel = np.vstack([cur_vel, np.zeros(3)])
        ion_index = len(current) - 1
        if int(PARAMS["progress_interval"]) > 0:
            print(f"  ▶ ion {k+1}/{PARAMS['n_ions']}: impact ({impact[0]:.1f}, {impact[1]:.1f}) Å, "
                  f"azimuth {math.degrees(phi) % 360:.0f}°, {E_start:.0f} eV at the start", flush=True)
        res, cur_vel = implant_ion(current, cur_vel, ion_index, start, d * v_mag, k + 1)
        fu = res["final_unwrapped"]
        depth = Z_TOP - fu[2]
        lateral = float(np.hypot(fu[0] - impact[0], fu[1] - impact[1]))
        # sputtered / transmitted atoms leave the simulation
        # out of the cutoff above the surface and moving away: never comes back
        z = current.positions[:, 2]
        rc_out = Z_TOP + START_HEIGHT - 1.0
        gone = ((z > rc_out) & (cur_vel[:, 2] > 0)) | (z > rc_out + 4.0) | (z < Z_BOTTOM - 3.0)
        sputtered = int(np.sum(gone & (z > Z_TOP) & (current.arrays["implant_id"] < 0)))
        if PARAMS["mode"] == "dynamic" and PARAMS["remove_sputtered"] and gone.any():
            keep = ~gone
            current = current[keep]
            cur_vel = cur_vel[keep]
        if PARAMS["mode"] == "dynamic" and k + 1 < int(PARAMS["n_ions"]):
            current.positions, cur_vel = cool(current, cur_vel, k + 1)
        row = dict(ion=k + 1, energy_eV=E0, start_energy_eV=round(E_start, 3),
                   tilt_deg=PARAMS["tilt_deg"], azimuth_deg=round(math.degrees(phi) % 360, 3),
                   impact_x=round(impact[0], 4), impact_y=round(impact[1], 4),
                   final_x=round(fu[0], 4), final_y=round(fu[1], 4), final_z=round(fu[2], 4),
                   depth_A=round(depth, 4), lateral_A=round(lateral, 4), status=res["status"],
                   ion_ke_eV=round(res["ke"], 4), electronic_loss_all_atoms_eV=round(res["e_loss"], 3),
                   time_fs=round(res["time_fs"], 2), sputtered_atoms=sputtered,
                   wall_s=round(res["wall"], 2))
        rows.append(row)
        tracks.append(res["track"])
        elapsed = time.time() - t_start
        eta = elapsed / (k + 1) * (int(PARAMS["n_ions"]) - k - 1)
        eta_s = (f"{eta/3600:.1f} h" if eta >= 3600 else f"{eta/60:.1f} min" if eta >= 60 else f"{eta:.0f} s")
        print(f"  ion {k+1:4d}/{PARAMS['n_ions']}: {res['status']:13s} depth {depth:7.1f} Å  "
              f"lateral {lateral:6.1f} Å  S_e loss {res['e_loss']:7.1f} eV  "
              f"{res['time_fs']/1000:5.2f} ps  sputtered {sputtered}  ({res['wall']:.1f} s, "
              f"total {elapsed/60:.1f} min, ETA {eta_s})", flush=True)
        if res["status"] == "implanted" and depth > THICKNESS - PARAMS["fixed_thickness"] - PARAMS["bath_thickness"]:
            print("    ⚠️ the ion stopped in the bath/fixed layers: the target is too thin")
        with open(os.path.join(OUT, "ions.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        if res["track"]:
            with open(os.path.join(OUT, "ion_tracks.csv"), "a" if k else "w", newline="") as fh:
                w = csv.writer(fh)
                if k == 0:
                    w.writerow(["ion", "time_fs", "x_A", "y_A", "z_A", "depth_A", "ke_eV"])
                for t, x, y, zz, ke in res["track"]:
                    w.writerow([k + 1, f"{t:.3f}", f"{x:.4f}", f"{y:.4f}", f"{zz:.4f}",
                                f"{Z_TOP - zz:.4f}", f"{ke:.4f}"])
        every = int(PARAMS["snapshot_every"])
        if PARAMS["mode"] == "dynamic" and every and (k + 1) % every == 0:
            write(os.path.join(OUT, f"structure_after_ion_{k+1:04d}.xyz"), current, format="extxyz")
        sputtered_total += sputtered
        if ANALYSE and ((k + 1) % int(PARAMS["analysis_every"]) == 0 or k + 1 == int(PARAMS["n_ions"])):
            an = analyse_damage(current)
            sym = current.get_chemical_symbols()
            comp = {el: sym.count(el) for el in sorted(set(sym))}
            evo.append(dict(ions=k + 1, fluence_cm2=f"{(k + 1) / (AREA * 1e-16):.4e}", n_atoms=len(current),
                            composition=" ".join(f"{el}{n}" for el, n in comp.items()),
                            sputtered_total=sputtered_total, **an))
            print(f"    🫧 after {k+1} ions ({(k + 1) / (AREA * 1e-16):.2e} cm⁻²): {an['molecules']} "
                  f"{ion}-{ion} molecules, voids {an['void_volume_A3']:.0f} Å³ in {an['n_voids']} pores "
                  f"(largest {an['largest_void_A3']:.0f} Å³)", flush=True)
            save_evolution(evo)
            if every and (k + 1) % every == 0 and len(an["void_points"]):
                write(os.path.join(OUT, f"voids_after_ion_{k+1:04d}.xyz"),
                      Atoms("X" * len(an["void_points"]), positions=an["void_points"],
                            cell=current.cell, pbc=current.pbc), format="extxyz")
        if (k + 1) % 5 == 0 or k + 1 == int(PARAMS["n_ions"]):
            save_plot(rows, tracks)
            save_profile(rows)

    if PARAMS["mode"] == "dynamic":
        write(os.path.join(OUT, "final_structure.xyz"), current, format="extxyz")
    imp = [r["depth_A"] for r in rows if r["status"] == "implanted"]
    print("\n================ Summary ================")
    for st in ("implanted", "backscattered", "transmitted", "not_stopped"):
        n = sum(r["status"] == st for r in rows)
        if n:
            print(f"  {st:14s}: {n}")
    if imp:
        print(f"  Projected range Rp = {np.mean(imp):.1f} Å, straggling ΔRp = {np.std(imp):.1f} Å, "
              f"max depth {np.max(imp):.1f} Å")
    print(f"  Sputtering yield: {sum(r['sputtered_atoms'] for r in rows) / len(rows):.3f} atoms/ion")
    print(f"  Results in {OUT}/ (depth_distribution.png, ions.csv, depth_profile.csv)")
'''


def _orient_source():
    import inspect
    from helpers import implant_orient
    return ("# ----------------------------------------------------------------------\n"
            "#  Surface (hkl): integer, volume-preserving change of the cell basis\n"
            "# ----------------------------------------------------------------------\n"
            "from math import gcd\n\n\n"
            + inspect.getsource(implant_orient.orient_hkl))


def _range_source():
    import inspect
    from helpers import implant_range
    return ("# ----------------------------------------------------------------------\n"
            "#  Range estimate (target sizing only)\n"
            "# ----------------------------------------------------------------------\n"
            + inspect.getsource(implant_range.estimate_range))


def generate_ion_implantation_script(params, model_size, settings=None):
    s = get_active_nep_settings(settings)
    script = _SCRIPT
    script = script.replace("__PARAMS__", _params_literal(params))
    script = script.replace("__RUNTIME__", runtime_source(include_md=False))
    script = script.replace("__RANGE__", _range_source() + "\n\n" + _orient_source())
    script = script.replace("__MODEL__", nep_model_resolution_code(model_size, s))
    script = script.replace("__GPUMD_COMMAND__", _gpumd_command_literal(s))
    return script
