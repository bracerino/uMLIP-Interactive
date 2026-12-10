"""Streamlit settings panel of the ion-implantation tool (NEP / GPUMD only)."""
import os

import numpy as np
import streamlit as st

from helpers.generate_ion_implantation_script import ION_IMPLANTATION_DEFAULTS, ION_IMPLANTATION_PRESETS


def _model_zbl(model_size):
    """(elements, zbl line or None) of the selected NEP model if it is on disk
    (no download from the panel)."""
    try:
        from helpers.nep_models import (NEP_PRETRAINED, get_active_nep_settings, nep_cache_dir,
                                        nep_is_custom, nep_model_id)
        if nep_is_custom(model_size):
            path = os.path.expanduser((get_active_nep_settings().get("custom_path") or "").strip())
        else:
            path = os.path.join(nep_cache_dir(), NEP_PRETRAINED[nep_model_id(model_size)][0])
        if not path or not os.path.isfile(path):
            return None, None
        elements, zbl = None, None
        with open(path, errors="replace") as fh:
            for i, line in enumerate(fh):
                tok = line.split()
                if i == 0:
                    elements = tok[2:2 + int(tok[1])]
                elif tok[:1] == ["zbl"]:
                    zbl = line.strip()
                elif tok[:1] in (["ann"], ["@"]) or i > 40:
                    break
        return elements, zbl
    except Exception:
        return None, None


def _oriented(structure, normal, miller):
    """ASE atoms of the uploaded structure in the orientation the script uses,
    and the index of the out-of-plane cell vector."""
    from pymatgen.io.ase import AseAtomsAdaptor
    at = AseAtomsAdaptor.get_atoms(structure)
    if miller:
        from helpers.implant_orient import orient_hkl
        return orient_hkl(at, miller)[0], 2
    return at, "abc".index(normal)


def _layer_cell(at, k):
    order = [(k + 1) % 3, (k + 2) % 3, k]
    return at.cell.array[order]


def _slab_preview(structure, normal, repeat, miller=None):
    """In-plane size, thickness and atom count of the slab the script builds."""
    try:
        at, k = _oriented(structure, normal, miller)
    except Exception:
        return None
    cell = _layer_cell(at, k) * np.array(repeat, float)[:, None]
    area = np.linalg.norm(np.cross(cell[0], cell[1]))
    thick = abs(np.linalg.det(cell)) / area
    return (np.linalg.norm(cell[0]), np.linalg.norm(cell[1]), thick,
            len(at) * int(np.prod(repeat)), at.get_chemical_formula(mode="hill", empirical=True))


def _range_hint(structure, normal, repeat, ion, ion_mass, energy, inactive, miller=None):
    """Rough Rp and the depth repeat needed for it: (text, n_repeat, too_thin)."""
    try:
        from ase.data import atomic_masses, atomic_numbers
        from helpers.implant_range import estimate_range
        at, k = _oriented(structure, normal, miller)
        Z1 = atomic_numbers[ion]
        M1 = ion_mass or atomic_masses[Z1]
        vol = at.get_volume()
        target = {}
        for z in set(at.numbers):
            target[(int(z), float(atomic_masses[z]))] = float(np.sum(at.numbers == z)) / vol
        _, rp = estimate_range(Z1, M1, energy, target)
        cell = _layer_cell(at, k)
        layer = abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(cell[0], cell[1]))
        need = int(np.ceil((1.5 * rp + inactive) / layer))
        thin = repeat[2] < need
        text = (f"📏 Rough range estimate (amorphous, usually 30–60 % above SRIM): **Rp ≈ {rp:.0f} Å**. "
                f"Suggested depth repeat ≥ **{need}** ({need * layer:.0f} Å incl. bath/fixed layers)"
                + (" — the current slab is probably too thin." if thin else "."))
        return text, need, thin
    except Exception:
        return None


def setup_ion_implantation_ui(model_size, is_nep, structures=None):
    st.subheader("☄️ Ion Implantation (NEP in GPUMD)")
    st.warning("🧪 **Under testing**")
    if not is_nep:
        st.warning("Ion implantation runs only with **NEP models in GPUMD** (thousands of keV "
                   "collision steps per ion). Select a NEP model in the sidebar.")
        return None
    st.info(
        "Each ion is one GPUMD run: adaptive time step, **electronic stopping** "
        "(Lindhard–Scharff + Bragg additivity, or your SRIM tables), **ZBL** short-range "
        "repulsion, Langevin bath at the bottom/sides, frozen bottom layer. "
        "The generated script writes the **depth distribution** (histogram, Rp/ΔRp, "
        "concentration profile) and the ion paths."
    )

    preset = st.selectbox("Preset", list(ION_IMPLANTATION_PRESETS),
                          help="Loads a complete set of settings; everything below can still be changed.")
    d = {**ION_IMPLANTATION_DEFAULTS, **ION_IMPLANTATION_PRESETS[preset]}
    if preset.startswith("N overdosing"):
        st.caption(
            "500 eV N into TiN(001) at 600 K, 1000 ions on 25 × 25 Å (≈1.5·10¹⁷ cm⁻², far above "
            "stoichiometry in the ~20 Å implanted layer), damage accumulates, 3 ps NVT annealing "
            "between ions. Every 10 ions the script counts N–N molecules (N₂, bond < 1.28 Å) and "
            "voids/pores → `dose_evolution.png/.csv`; structures + void points every 50 ions for OVITO. "
            "Elevated T speeds up N/vacancy migration; real bubble growth is slower than MD time scales. "
            "~1–2 h on one GPU.")

    first = None
    if structures:
        name, first = next(iter(structures.items()))

    st.markdown("##### 🧱 Target slab")
    c1, c2, c3 = st.columns(3)
    _nopts = ["c", "b", "a", "Miller plane (hkl)"]
    normal = c1.selectbox("Surface normal (vacuum along)", _nopts,
                          index=3 if d.get("miller") else _nopts.index(d["surface_normal"]),
                          help="Lattice vector perpendicular to the surface (the surface is the "
                               "plane of the other two, e.g. c → (001) for a cubic cell), or any "
                               "plane (hkl) of the uploaded cell, e.g. (110).")
    miller = None
    if normal.startswith("Miller"):
        _hkl = c1.text_input("h k l (indices of the uploaded cell)",
                             " ".join(str(x) for x in (d.get("miller") or [1, 1, 0])),
                             help="Plane indices with respect to the cell of the uploaded file. "
                                  "For cubic cells the plane (hkl) is perpendicular to the direction "
                                  "[hkl], so ions at 0° tilt go along [hkl]. Hexagonal: 3-index "
                                  "form, e.g. (1 1 0) = (11-20).")
        try:
            miller = [int(x) for x in _hkl.replace(",", " ").split()]
            if len(miller) != 3 or not any(miller):
                raise ValueError
        except ValueError:
            c1.error("Give three integers, e.g. 1 1 0")
            miller = None
        normal = "c"
    side = c2.selectbox("Ions come from", ["+ side", "− side"], index=0 if d["entry_side"] == "+" else 1,
                        help="Which face is irradiated (matters for polar or asymmetric cells).")
    vacuum = c3.number_input("Vacuum (Å)", 10.0, 500.0, d["vacuum"], 5.0,
                             help="Added above the irradiated face; at least cutoff + 16 Å is used.")
    c1, c2, c3 = st.columns(3)
    r1 = c1.number_input("Repeat along in-plane vector 1", 1, 100, d["repeat"][0])
    r2 = c2.number_input("Repeat along in-plane vector 2", 1, 100, d["repeat"][1])
    r3 = c3.number_input("Repeat along the normal (depth)", 1, 400, d["repeat"][2],
                         help="The slab must be thicker than the deepest ion: ions stopping in "
                              "the bath/fixed layers are flagged in the output.")
    if first is not None:
        pv = _slab_preview(first, normal, (r1, r2, r3), miller)
        if pv:
            st.caption(f"Slab from **{name}** ({pv[4]}): {pv[0]:.1f} × {pv[1]:.1f} Å in plane, "
                       f"**{pv[2]:.1f} Å thick**, {pv[3]} atoms.")
    c1, c2, c3, c4 = st.columns(4)
    fixed = c1.number_input("Fixed bottom layer (Å)", 0.0, 50.0, d["fixed_thickness"], 0.5)
    bath = c2.number_input("Bottom bath layer (Å)", 0.0, 50.0, d["bath_thickness"], 0.5)
    border = c3.number_input("Lateral bath frame (Å)", 0.0, 50.0, d["border_width"], 0.5,
                             help="Thermostatted frame at the in-plane cell boundaries "
                                  "(0 = only the bottom bath). Ions hit inside the frame.")
    temp = c4.number_input("Temperature (K)", 1.0, 5000.0, d["temperature"], 10.0)
    c1, c2, c3 = st.columns(3)
    equil = c1.number_input("Equilibration steps (1 fs)", 0, 1_000_000, d["equil_steps"], 1000)
    tau = c2.number_input("Bath coupling (steps)", 1, 100000, d["bath_tau_steps"], 10)
    mode_label = c3.selectbox("Implantation mode", ["Dynamic (damage accumulates)",
                                                    "Static (always the undamaged target)"],
                              index=0 if d["mode"] == "dynamic" else 1,
                              help="Dynamic: each ion hits the target damaged by the previous ones "
                                   "(implanted ions stay, sputtered atoms are removed, NVT cooling "
                                   "between ions). Static: every ion hits the same undamaged, "
                                   "equilibrated target (independent ions, no dose effects).")
    mode = "dynamic" if mode_label.startswith("Dynamic") else "static"

    st.markdown("##### ☄️ Ions")
    elements, zbl = _model_zbl(model_size)
    c1, c2, c3, c4 = st.columns(4)
    ion = c1.text_input("Ion element", d["ion"]).strip()
    if elements and ion and ion not in elements:
        c1.error(f"{ion} is not in this NEP model")
    ion_mass = c2.number_input("Ion mass (amu, 0 = standard)", 0.0, 300.0, d["ion_mass"], 1.0)
    energy = c3.number_input("Ion energy (eV)", 1.0, 1.0e6, d["energy_eV"], 100.0)
    n_ions = c4.number_input("Number of ions", 1, 100000, d["n_ions"], 10)
    c1, c2, c3, c4 = st.columns(4)
    tilt = c1.number_input("Tilt from normal (°)", 0.0, 89.0, d["tilt_deg"], 1.0,
                           help="0° = perpendicular to the surface (along [hkl] for cubic). "
                                "7° is the usual tilt against channeling; crystalline targets "
                                "still channel at low energy.")
    if tilt == 0:
        st.caption("⚠️ 0° on a low-index crystal surface is a channeling direction: expect "
                   "a deep channeling tail (and a thicker slab).")
    rand_az = c2.checkbox("Random azimuth", d["random_azimuth"])
    az = c3.number_input("Azimuth from in-plane vector 1 (°)", 0.0, 360.0, d["azimuth_deg"], 1.0,
                         disabled=rand_az)
    impact = c4.selectbox("Impact point", ["random", "center"], index=["random", "center"].index(d["impact"]))
    seed = st.number_input("Random seed", 0, 2**31 - 1, d["seed"])
    if first is not None and ion:
        est = _range_hint(first, normal, (r1, r2, r3), ion, ion_mass, energy, fixed + bath, miller)
        if est:
            (st.warning if est[2] else st.caption)(est[0])

    st.markdown("##### ⚡ Electronic stopping")
    c1, c2, c3 = st.columns(3)
    es_label = c1.selectbox("Model", ["Lindhard–Scharff (automatic)",
                                      "Tables stopping_<El>.txt (e.g. SRIM)", "Off"],
                            index=["ls", "tables", "off"].index(d["electronic_stopping"]))
    es = {"Lindhard–Scharff (automatic)": "ls", "Off": "off"}.get(es_label, "tables")
    ls_scale = c2.number_input("LS scale factor", 0.0, 10.0, d["ls_scale"], 0.1, disabled=es != "ls")
    es_min = c3.number_input("Drag only above (eV)", 0.0, 1000.0, d["es_min_eV"], 1.0,
                             help="Atoms with lower kinetic energy feel no electronic drag "
                                  "(keeps thermal motion untouched).")
    if es == "tables":
        st.caption("Put `stopping_<El>.txt` next to the script for each element (ion and target), "
                   "two columns: energy (eV), S_e (eV/Å) in this target, e.g. converted from SRIM. "
                   "Missing elements fall back to Lindhard–Scharff.")
    st.caption("S_e acts on every atom in the run, also in vacuum: the start energy is raised so "
               "the ion reaches the surface with the set energy.")

    st.markdown("##### ⚛️ ZBL short-range repulsion")
    if zbl:
        st.caption(f"The selected model already contains `{zbl}` (full ZBL below the first "
                   "value, switched off at the second).")
    elif elements:
        st.caption("The selected model has **no ZBL**: NEP models are usually unphysical at the "
                   "sub-Å distances of keV collisions, so ZBL should be added.")
    c1, c2, c3 = st.columns(3)
    zbl_label = c1.selectbox("ZBL", ["auto: model's own, else add one",
                                     "custom cutoffs (replaces the model's)",
                                     "model as is"],
                             index=["auto", "custom", "keep"].index(d["zbl_mode"]),
                             help="auto adds `zbl r_in r_out` with r_out = 0.6 × nearest-neighbour "
                                  "distance and r_in = r_out/2: only real close collisions are "
                                  "changed, equilibrium bonding stays pure NEP.")
    zbl_mode = {"custom cutoffs (replaces the model's)": "custom", "model as is": "keep"}.get(zbl_label, "auto")
    zin = c2.number_input("ZBL inner cutoff (Å)", 0.0, 5.0, d["zbl_inner"], 0.05,
                          disabled=zbl_mode != "custom")
    zout = c3.number_input("ZBL outer cutoff (Å)", 0.1, 5.0, d["zbl_outer"], 0.05,
                           disabled=zbl_mode != "custom")
    if zbl_mode == "custom" and zin >= zout:
        st.error("The inner cutoff must be smaller than the outer one.")

    with st.expander("⏱️ Integration and output"):
        c1, c2, c3 = st.columns(3)
        dt = c1.number_input("Max time step (fs)", 0.01, 5.0, d["dt_max_fs"], 0.1)
        dmax = c2.number_input("Max displacement per step (Å)", 0.005, 0.5, d["max_displacement"], 0.005,
                               format="%.3f", help="Adaptive step: dt = min(max dt, this / v_max).")
        stop_e = c3.number_input("Ion stopped below (eV)", 0.1, 100.0, d["stop_energy_eV"], 0.5)
        c1, c2, c3 = st.columns(3)
        chunk = c1.number_input("Steps per GPUMD run", 100, 10_000_000, d["steps_per_chunk"], 500)
        max_chunks = c2.number_input("Max runs per ion", 1, 100, d["max_chunks"])
        cool = c3.number_input("NVT cooling steps between ions (1 fs)", 0, 1_000_000, d["cool_steps"], 500,
                               disabled=mode != "dynamic")
        c1, c2, c3 = st.columns(3)
        track = c1.number_input("Ion track interval (steps)", 1, 100000, d["track_interval"])
        c1, c2 = st.columns(2)
        analysis = c1.number_input("Damage analysis every N ions (0 = off, dynamic mode)", 0, 100000,
                                   d["analysis_every"], 5, disabled=mode != "dynamic",
                                   help="Counts molecules of the ion species (e.g. N₂) and voids/pores "
                                        "(empty regions larger than any interstitial site of the "
                                        "pristine slab) → dose_evolution.csv/.png.")
        progress = c2.number_input("Console: ion depth & energy every N steps (0 = off)", 0, 10_000_000,
                                   d["progress_interval"], 100,
                                   help="Live lines while GPUMD runs: depth, ion energy and energy lost.")
        hist_bin = c2.number_input("Histogram bin (Å)", 0.1, 100.0, d["hist_bin"], 0.5)
        snap = c3.number_input("Save structure every N ions (0 = final only)", 0, 100000, d["snapshot_every"],
                               disabled=mode != "dynamic")
        remove_sp = st.checkbox("Remove sputtered / transmitted atoms between ions", d["remove_sputtered"])
        c1, c2 = st.columns(2)
        save_traj = c1.checkbox("Save continuous trajectory (trajectory.xyz)", d["save_trajectory"],
                                help="All atoms, cascade and cooling runs of every ion in one extended "
                                     "XYZ with a continuous time axis (time_fs, stage, ion in each "
                                     "frame; implant_id marks the ions). Large for big slabs.")
        traj_int = c2.number_input("Trajectory interval (steps)", 1, 1_000_000, d["traj_interval"], 10,
                                   disabled=not save_traj,
                                   help="In steps: during the cascade the adaptive step is short "
                                        "(~0.05 fs), during cooling it is 1 fs.")
        structure_file = st.text_input("Structure file next to the script (empty = auto-detect)",
                                       d["structure_file"],
                                       placeholder=name if first is not None else "")

    return dict(
        structure_file=structure_file, surface_normal=normal, miller=miller, entry_side="+" if side.startswith("+") else "-",
        repeat=[int(r1), int(r2), int(r3)], vacuum=float(vacuum), temperature=float(temp),
        equil_steps=int(equil), fixed_thickness=float(fixed), bath_thickness=float(bath),
        border_width=float(border), bath_tau_steps=int(tau), ion=ion, ion_mass=float(ion_mass),
        energy_eV=float(energy), tilt_deg=float(tilt), azimuth_deg=float(az), random_azimuth=bool(rand_az),
        impact=impact, n_ions=int(n_ions), mode=mode, seed=int(seed), dt_max_fs=float(dt),
        max_displacement=float(dmax), steps_per_chunk=int(chunk), max_chunks=int(max_chunks),
        stop_energy_eV=float(stop_e), cool_steps=int(cool), track_interval=int(track), progress_interval=int(progress), analysis_every=int(analysis),
        electronic_stopping=es, ls_scale=float(ls_scale), es_min_eV=float(es_min),
        zbl_mode=zbl_mode, zbl_inner=float(zin), zbl_outer=float(zout),
        remove_sputtered=bool(remove_sp), save_trajectory=bool(save_traj), traj_interval=int(traj_int), hist_bin=float(hist_bin), snapshot_every=int(snap),
    )
