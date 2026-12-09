import numpy as np
from ase.md import VelocityVerlet, Langevin
from ase.md.nvtberendsen import NVTBerendsen
from ase.md.nptberendsen import NPTBerendsen, Inhomogeneous_NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase import units
import json
import time
import streamlit as st
import os

# Mirror the main app's online-demo flag (set by online_app.py).
ONLINE_MODE = os.environ.get("MLIP_ONLINE_MODE", "0") == "1"

# Import all NPT implementations
NPT_BERENDSEN_AVAILABLE = True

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

try:
    from ase.md.langevinbaoab import LangevinBAOAB

    NPT_BAOAB_AVAILABLE = True
except ImportError:
    NPT_BAOAB_AVAILABLE = False

try:
    from ase.md.nose_hoover_chain import MaskedMTKNPT
    NPT_MTK_MASKED_AVAILABLE = True
except ImportError:
    NPT_MTK_MASKED_AVAILABLE = False

try:
    from ase.md.melchionna import MelchionnaNPT

    NPT_MELCHIONNA_AVAILABLE = True
except ImportError:
    NPT_MELCHIONNA_AVAILABLE = False

print(
    "MD Status: "
    f"NPT Berendsen = {NPT_BERENDSEN_AVAILABLE}, "
    #f"Berendsen Inhomogeneous = {NPT_BERENDSEN_INHOMO_AVAILABLE}, "
    f"MTK Isotropic = {NPT_MTK_ISO_AVAILABLE}, "
    f"MTK Full = {NPT_MTK_FULL_AVAILABLE}, "
    f"MTK Masked = {NPT_MTK_MASKED_AVAILABLE}, "
    f"BAOAB = {NPT_BAOAB_AVAILABLE}, "
    f"Melchionna = {NPT_MELCHIONNA_AVAILABLE}"
)
class MDTrajectoryLogger:
    def __init__(self, log_queue, structure_name, md_params):
        self.log_queue = log_queue
        self.structure_name = structure_name
        self.md_params = md_params
        self.trajectory_data = []
        self.step_count = 0
        self.start_time = time.perf_counter()
        self.last_log_time = time.perf_counter()
        self.log_interval = md_params.get('log_interval', 10)
        self.traj_interval = md_params.get('traj_interval', 100)

    def __call__(self):
        current_time = time.perf_counter()
        self.step_count += 1

        # Console logging and trajectory-frame saving are independent: logging
        # happens every `log_interval` steps, a trajectory frame is stored every
        # `traj_interval` steps.
        is_log_step = (self.step_count % self.log_interval == 0)
        is_traj_step = (self.step_count % self.traj_interval == 0)

        if not (is_log_step or is_traj_step):
            return

        atoms = self.md_object.atoms
        try:
            energy = atoms.get_potential_energy()
            kinetic_energy = atoms.get_kinetic_energy()
            total_energy = energy + kinetic_energy
            temperature = atoms.get_temperature()

            try:
                stress = atoms.get_stress(voigt=True)
                pressure = -np.mean(stress[:3]) / units.GPa
            except:
                pressure = None

            forces = atoms.get_forces()
            max_force = np.max(np.linalg.norm(forces, axis=1))

            # Save a trajectory frame at the trajectory interval
            if is_traj_step:
                step_data = {
                    'step': self.step_count,
                    'time_ps': self.step_count * self.md_params['timestep'] / 1000.0,
                    'potential_energy': energy,
                    'kinetic_energy': kinetic_energy,
                    'total_energy': total_energy,
                    'temperature': temperature,
                    'pressure': pressure,
                    'max_force': max_force,
                    'positions': atoms.positions.copy(),
                    'velocities': atoms.get_velocities().copy(),
                    'cell': atoms.cell.array.copy(),
                    'volume': atoms.get_volume(),
                    'mass': atoms.get_masses().sum(),
                    'timestamp': current_time
                }
                self.trajectory_data.append(step_data)

                # Calculate displacement between consecutive trajectory frames
                if len(self.trajectory_data) >= 2:
                    prev_pos = self.trajectory_data[-2]['positions']
                    curr_pos = self.trajectory_data[-1]['positions']
                    max_displacement = np.max(np.linalg.norm(curr_pos - prev_pos, axis=1))
                    if self.step_count % (self.traj_interval * 10) == 0:
                        self.log_queue.put(f"    Step-to-step displacement: {max_displacement:.6f} Å")

            # Console / progress logging at the log interval
            if is_log_step:
                elapsed_time = current_time - self.start_time
                if self.step_count > 0:
                    avg_time_per_step = elapsed_time / self.step_count
                    remaining_steps = self.md_params['n_steps'] - self.step_count
                    estimated_remaining = remaining_steps * avg_time_per_step if remaining_steps > 0 else 0
                else:
                    avg_time_per_step = 0
                    estimated_remaining = 0

                # Send progress update
                if current_time - self.last_log_time > 2.0:
                    progress = min(1.0, max(0.0, self.step_count / self.md_params['n_steps']))
                    self.log_queue.put({
                        'type': 'md_step',
                        'structure': self.structure_name,
                        'step': self.step_count,
                        'total_steps': self.md_params['n_steps'],
                        'progress': progress,
                        'potential_energy': energy,
                        'kinetic_energy': kinetic_energy,
                        'total_energy': total_energy,
                        'temperature': temperature,
                        'pressure': pressure,
                        'avg_time_per_step': avg_time_per_step,
                        'estimated_remaining_time': estimated_remaining,
                        'elapsed_time': elapsed_time
                    })
                    self.last_log_time = current_time

                    log_message = (f"  MD Step {self.step_count}/{self.md_params['n_steps']}: "
                                   f"T = {temperature:.1f}K, "
                                   f"E_pot = {energy:.6f} eV, "
                                   f"E_total = {total_energy:.6f} eV, "
                                   f"F_max = {max_force:.4f} eV/Å")
                    if pressure is not None:
                        log_message += f", P = {pressure:.2f} GPa"
                    self.log_queue.put(log_message)

        except Exception as e:
            self.log_queue.put(f"  Warning: MD logging error at step {self.step_count}: {str(e)}")

    def set_md_object(self, md_object):
        self.md_object = md_object


# Settings persisted by the "Save MD Settings as Default" button. Secrets
# (Fairchem token) and per-run/transient values are intentionally excluded.
MD_PERSIST_KEYS = [
    'ensemble', 'n_steps', 'timestep', 'temperature', 'friction',
    'taut', 'taup', 'target_pressure_gpa', 'bulk_modulus',
    'pressure_coupling_type', 'remove_com_motion', 'log_interval', 'traj_interval',
]


def _npt_settings_ui(params, ensemble, _g, key_prefix="", title=None, gpumd=False):
    """Barostat settings of an NPT ensemble (coupling, pressure, barostat time,
    bulk modulus, axis masks), written into ``params``. Shared by the NPT
    production run and the NPT pre-equilibration stage; ``key_prefix`` keeps
    the widgets of the two apart. ``gpumd``: NEP model, the run is GPUMD's
    (only GPUMD's own barostats and coupling modes are offered)."""
    def _k(name):
        return key_prefix + name if key_prefix else None

    is_npt_scr = ensemble == "NPT (SCR)"
    is_npt_berendsen = ensemble == "NPT (Berendsen)"
    is_npt_mtk_iso = ensemble == "NPT (MTK Isotropic)"
    is_npt_mtk_full = ensemble == "NPT (MTK Full)"
    is_npt_baoab = ensemble == "NPT (BAOAB Langevin)"
    is_npt_melchionna = "Melchionna" in ensemble

    st.markdown("---")
    st.subheader(title or f"NPT Configuration: {ensemble}")

    # Show info about the selected NPT method
    if gpumd:
        st.info({
            "NPT (Berendsen)": "🔧 **GPUMD `npt_ber`** (Berendsen): fast, robust equilibration; "
                               "suppresses volume fluctuations.",
            "NPT (SCR)": "🎲 **GPUMD `npt_scr`** (stochastic cell rescaling, Bernetti–Bussi): "
                         "Berendsen-like robustness with correct NPT fluctuations; thermostat is Bussi.",
            "NPT (MTK Isotropic)": "⚖️ **GPUMD `npt_mttk iso`**: MTTK barostat with Nose-Hoover "
                                   "chains; volume only, shape fixed.",
            "NPT (MTK Full)": "🔄 **GPUMD `npt_mttk`**: MTTK barostat; full cell (`tri`), "
                              "a/b/c independently (`aniso`) or selected axes only.",
        }.get(ensemble, ""))
        st.caption("Coupling times are converted to time steps for GPUMD; the MTTK "
                   "barostat period is at least 200 steps. Isotropic/anisotropic Berendsen "
                   "and SCR, and MTTK aniso / axis-selective, need an orthogonal cell.")
    elif is_npt_berendsen:
        st.info(
            "🔧 **Berendsen**: Fast and robust for equilibration. Does NOT produce correct NPT sampling (suppresses fluctuations). Best for initial equilibration only.")
    elif is_npt_mtk_iso:
        st.info(
            "⚖️ **MTK Isotropic**: Proper NPT sampling with Nose-Hoover chains. Only volume changes, cell shape fixed.")
    elif is_npt_mtk_full:
        st.info(
            "🔄 **MTK Full**: Full Parrinello-Rahman-style barostat. Cell shape can change. Best for phase transitions, anisotropic stress, elastic constants.")
    elif is_npt_baoab:
        st.info(
            "🎲 **BAOAB Langevin**: Stochastic NPT with BAOAB integrator. Robust for noisy forces (ML potentials). Variable cell support.")
    elif is_npt_melchionna:
        st.warning(
            "⚠️ **Melchionna**: Deprecated/not recommended. Can be unstable unless parameters are tuned carefully. Consider using MTK or BAOAB instead.")

    col_npt1, col_npt2, col_npt3, col_npt4 = st.columns(4)

    with col_npt1:
        # Pressure coupling type depends on NPT method
        if gpumd:
            from helpers.nep_runtime import GPUMD_NPT_COUPLINGS
            coupling_options = GPUMD_NPT_COUPLINGS[ensemble]
            coupling_help = ("isotropic: volume only | anisotropic: a, b, c lengths independently "
                             "| full_anisotropic: full cell incl. shear | axis_selective: "
                             "only the ticked axes")
            default_coupling_idx = 0
        elif is_npt_berendsen:
            coupling_options = ["isotropic", "anisotropic"]
            coupling_help = "Isotropic: uniform xyz | Anisotropic: independent xyz"
            default_coupling_idx = 0
        elif is_npt_mtk_iso:
            coupling_options = ["isotropic"]
            coupling_help = "MTK Isotropic: only volume changes (cell shape fixed)"
            default_coupling_idx = 0
        elif is_npt_mtk_full:
            coupling_options = ["full_anisotropic", "axis_selective"]
            coupling_help = (
                "Full: complete cell flexibility (incl. shear) | "
                "Axis-selective: choose which of a, b, c may fluctuate independently (no shear)"
            )
            default_coupling_idx = 0
        elif is_npt_baoab:
            coupling_options = ["isotropic", "full_anisotropic"]
            coupling_help = "Isotropic: hydrostatic only (volume scales, shape fixed) | Full: variable cell"
            default_coupling_idx = 0
        elif is_npt_melchionna:
            coupling_options = ["full_anisotropic"]
            coupling_help = "Melchionna: Parrinello-Rahman-like (full cell freedom)"
            default_coupling_idx = 0
        else:
            coupling_options = ["isotropic"]
            coupling_help = ""
            default_coupling_idx = 0

        params['pressure_coupling_type'] = st.selectbox(
            "Pressure Coupling",
            coupling_options,
            index=default_coupling_idx,
            help=coupling_help,
            key=_k("pressure_coupling_type"),
        )

    with col_npt2:
        params['target_pressure_gpa'] = st.number_input(
            "Target Pressure (GPa)",
            min_value=-10.0,
            max_value=100.0,
            value=_g('target_pressure_gpa', 0.0),
            step=0.1,
            format="%.2f",
            help="Target pressure for NPT simulation",
            key=_k("target_pressure_gpa"),
        )

    with col_npt3:
        # Label depends on NPT type
        if gpumd:
            time_label = "Barostat Time (taup / pperiod) (fs)"
            time_help = "Barostat coupling time; GPUMD takes it in time steps (MTTK: ≥ 200 steps)."
            default_time = 1000.0
        elif is_npt_berendsen:
            time_label = "Pressure Time Constant (taup) (fs)"
            time_help = "Berendsen barostat time constant"
            default_time = 1000.0
        elif is_npt_mtk_iso or is_npt_mtk_full:
            time_label = "Barostat Damping (pdamp) (fs)"
            time_help = "MTK barostat damping time"
            default_time = 1000.0
        elif is_npt_baoab:
            time_label = "Barostat Time (fs)"
            time_help = "BAOAB barostat characteristic time"
            default_time = 1000.0
        else:  # Melchionna
            time_label = "Barostat Time (taup) (fs)"
            time_help = "Parrinello-Rahman barostat time"
            default_time = 1000.0

        params['taup'] = st.number_input(
            time_label,
            min_value=10.0,
            max_value=10000.0,
            value=_g('taup', default_time),
            step=100.0,
            help=time_help,
            key=_k("taup"),
        )

    with col_npt4:
        if is_npt_berendsen or is_npt_melchionna or is_npt_scr:
            params['bulk_modulus'] = st.number_input(
                "Bulk Modulus (GPa)",
                min_value=1.0, max_value=1000.0, value=_g('bulk_modulus', 140.0), step=10.0,
                help="Bulk modulus used for compressibility (Berendsen) or pfactor (Melchionna).",
                key=_k("bulk_modulus"),
            )

    # Anisotropic (axis-selective) settings for Berendsen
    if (is_npt_berendsen or is_npt_scr) and params['pressure_coupling_type'] == "anisotropic":
        st.markdown("**Anisotropic Axis Coupling:**")
        st.caption(
            "The Berendsen barostat couples each lattice vector (a, b, c) to the same "
            "target pressure above, but lets their lengths relax independently (angles stay "
            "fixed). Uncheck an axis to hold its length constant. ASE's Berendsen barostat "
            "does not support different target pressures per axis — for that use an MTK or "
            "Nose-Hoover NPT ensemble."
        )
        col_ma, col_mb, col_mc = st.columns(3)
        with col_ma:
            params['berendsen_mask_a'] = st.checkbox("Couple a-axis", value=True, key=key_prefix + "berendsen_mask_a")
        with col_mb:
            params['berendsen_mask_b'] = st.checkbox("Couple b-axis", value=True, key=key_prefix + "berendsen_mask_b")
        with col_mc:
            params['berendsen_mask_c'] = st.checkbox("Couple c-axis", value=True, key=key_prefix + "berendsen_mask_c")

        if not any([params['berendsen_mask_a'], params['berendsen_mask_b'],
                    params['berendsen_mask_c']]):
            st.error(
                "❌ At least one axis must be coupled. "
                "If you don't want any cell changes, switch to NVT instead of NPT."
            )

    # Semi-isotropic mask for MTK Full
    # Axis-selective mask for MTK Full
    if is_npt_mtk_full and params['pressure_coupling_type'] == "axis_selective":
        st.markdown("**Axis-Selective Mask:**")
        st.caption(
            "Pick which lattice vectors may fluctuate. Unchecked axes are fixed. "
            "Common patterns: (a,b,c) all on = independent axis relaxation, no shear; "
            "only c on = thin-film / layered c-axis study; "
            "a and b on = in-plane relaxation with fixed c."
        )
        col_ma, col_mb, col_mc = st.columns(3)
        with col_ma:
            params['mtk_mask_a'] = st.checkbox("Couple a-axis", value=True, key=key_prefix + "mtk_mask_a")
        with col_mb:
            params['mtk_mask_b'] = st.checkbox("Couple b-axis", value=True, key=key_prefix + "mtk_mask_b")
        with col_mc:
            params['mtk_mask_c'] = st.checkbox("Couple c-axis", value=True, key=key_prefix + "mtk_mask_c")

        if not any([params['mtk_mask_a'], params['mtk_mask_b'], params['mtk_mask_c']]):
            st.error(
                "❌ At least one axis must be coupled. "
                "If you don't want any cell changes, switch to NVT instead of NPT."
            )

        mask_label = "({}, {}, {})".format(
            "a" if params['mtk_mask_a'] else "·",
            "b" if params['mtk_mask_b'] else "·",
            "c" if params['mtk_mask_c'] else "·",
        )
        st.info(f"Active axes: {mask_label}")


def _pre_npt_ui(md_params, npt_options, _g, gpumd=False):
    """Optional NPT stage that equilibrates the cell before an NVE / NVT run.

    Fills ``md_params['pre_npt']``. The stage runs at the production
    temperature and timestep; the production run then starts from either the
    last NPT frame (positions, cell and velocities carried over) or the
    time-averaged NPT structure (fresh Maxwell-Boltzmann velocities)."""
    st.markdown("---")
    pre = {'enabled': st.checkbox(
        "NPT pre-equilibration before this run",
        value=False, key="pre_npt_enabled",
        help=(
            "First run NPT at the same temperature to relax the cell volume (and "
            "shape) to the target pressure, then start this "
            f"{md_params['ensemble']} run from the equilibrated structure."
        ),
    )}
    md_params['pre_npt'] = pre
    if not pre['enabled']:
        return
    if not npt_options:
        st.error("❌ No NPT integrator is available in this ASE installation.")
        pre['enabled'] = False
        return

    col_pre1, col_pre2 = st.columns(2)
    with col_pre1:
        pre['ensemble'] = st.selectbox(
            "Pre-equilibration ensemble", npt_options, index=0,
            key="pre_npt_ensemble",
            help="Berendsen relaxes the cell fastest; MTK / BAOAB sample the NPT ensemble properly.",
        )
    with col_pre2:
        pre['n_steps'] = st.number_input(
            "Pre-equilibration steps", min_value=100, max_value=1000000,
            value=5000, step=1000, key="pre_npt_n_steps",
            help=f"Uses the same timestep ({md_params['timestep']} fs) and temperature "
                 f"({md_params['temperature']} K) as the {md_params['ensemble']} run.",
        )

    _npt_settings_ui(pre, pre['ensemble'], _g, key_prefix="pre_npt_",
                     title=f"NPT Pre-equilibration: {pre['ensemble']}", gpumd=gpumd)

    # Thermostat of the NPT stage
    if pre['ensemble'] == "NPT (BAOAB Langevin)":
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            pre['friction'] = st.number_input(
                "Friction coefficient (1/fs)", min_value=0.001, max_value=1.0,
                value=_g('friction', 0.02), step=0.001, format="%.3f",
                key="pre_npt_friction",
                help="Langevin friction of the NPT stage",
            )
        with col_t2:
            seed_input = st.number_input(
                "RNG seed (BAOAB)", min_value=0, max_value=2_147_483_647,
                value=0, step=1, key="pre_npt_rng_seed",
                help="0 = random seed",
            )
            pre['rng_seed'] = None if seed_input == 0 else int(seed_input)
    else:
        is_berendsen = pre['ensemble'] in ("NPT (Berendsen)", "NPT (SCR)")
        pre['taut'] = st.number_input(
            "Temperature Time Constant (taut) (fs)" if is_berendsen
            else "Temperature Damping (tdamp) (fs)",
            min_value=10.0, max_value=1000.0, value=_g('taut', 100.0), step=10.0,
            key="pre_npt_taut",
            help="Thermostat time constant of the NPT stage",
        )

    # Starting structure of the production run
    start_options = {
        "last": "Last NPT step (positions, cell and velocities)",
        "average": "Time-averaged NPT structure (mean cell and positions)",
    }
    if gpumd:
        # Both stages are one GPUMD run: the production continues from the last NPT step.
        pre['start_from'] = "last"
        st.caption(f"The {md_params['ensemble']} run continues from the last NPT step "
                   "(positions, cell, velocities) in the same GPUMD run.")
        st.markdown("---")
        return
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        pre['start_from'] = st.radio(
            f"Start the {md_params['ensemble']} run from",
            list(start_options), format_func=start_options.get,
            key="pre_npt_start_from",
            help=(
                "Last step: a seamless continuation, the velocities are kept.\n\n"
                "Averaged: the cell and the atomic positions are averaged over the end "
                "of the NPT run and new Maxwell-Boltzmann velocities are drawn. Meant for "
                "solids, where atoms vibrate about lattice sites — for liquids or "
                "diffusing atoms an averaged position has no meaning."
            ),
        )
    with col_s2:
        if pre['start_from'] == "average":
            pre['average_fraction'] = st.slider(
                "Average over the last … of the NPT run (%)", 10, 100, 50, 5,
                key="pre_npt_average_percent",
                help=f"Frames are taken every log interval ({md_params.get('log_interval', 10)} steps "
                     "by default) from this final part of the pre-equilibration.",
            ) / 100.0
            if md_params['ensemble'] == "NVE":
                st.warning("⚠️ NVE has no thermostat: from averaged positions the kinetic "
                           "energy is shared with the potential energy, so the run settles "
                           "near half the set temperature. Use the last NPT step for NVE.")
            else:
                st.caption("From averaged positions the temperature first dips (all the "
                           "energy starts as kinetic) and the thermostat brings it back.")
        elif md_params['ensemble'] == "NVE":
            st.caption("NVE continues from the last NPT frame at the NPT-equilibrated "
                       "volume, with no thermostat.")
    st.markdown("---")


def setup_md_parameters_ui(default_settings=None, save_settings_function=None, gpumd=False):
    """Setup MD parameters UI with all NPT options.

    When ``default_settings`` and ``save_settings_function`` are provided, the
    principal settings are seeded from any previously saved defaults and a
    "Save MD Settings as Default" button is shown.
    """
    st.subheader("Molecular Dynamics Parameters")
    md_params = {}

    _md_defaults = (default_settings or {}).get('molecular_dynamics', {})

    def _g(key, fallback):
        """Saved default for ``key`` or ``fallback`` (type-matched to fallback)."""
        val = _md_defaults.get(key, fallback)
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

    def _sel_idx(options, key, fallback_idx):
        val = _md_defaults.get(key)
        return options.index(val) if val in options else fallback_idx

    # Fairchem/UMA override. The normal route is now the sidebar's
    # "UMA (Meta FAIR)" model family, which feeds this same code path; this
    # box stays as an escape hatch for a checkpoint name that is not listed
    # there (a newly released one, or a local fine-tune).
    md_params['use_fairchem'] = False if gpumd else st.checkbox(
        "Override with a hand-typed Fairchem (UMA) model?",
        help=(
            "Not needed for the listed UMA models — pick them in the sidebar "
            "under the 'UMA (Meta FAIR)' family instead. Tick this only to "
            "name a checkpoint that is not in that list; it then overrides "
            "whatever the sidebar has selected."
        )
    )

    if md_params['use_fairchem']:
        st.info("Fairchem (UMA) Model selected. MD settings below will be used.")
        col_fc1, col_fc2 = st.columns(2)
        with col_fc1:
            md_params['fairchem_model_name'] = st.text_input(
                "Fairchem Model Name",
                value="uma-s-1p2p1",
                help="The name of the UMA model to use (e.g., 'uma-s-1p2p1')."
            )
            md_params['fairchem_task'] = st.selectbox(
                "Fairchem Task",
                ["omat", "omc", "odac", "omol", "oc20", "oc25"],
                index=0,
                help="The universal model task (e.g., 'omat' for materials, 'oc20' for catalysis)."
            )
        with col_fc2:
            md_params['fairchem_key'] = st.text_input(
                "Fairchem Hugging Face Key (HF_TOKEN)",
                type="password",
                help="Your Hugging Face access token ('unique key') for gated UMA models."
            )
        st.markdown("---")

    # Basic MD settings
    col_md1, col_md2, col_md3, col_md4 = st.columns(4)

    with col_md1:
        # Build ensemble options based on availability
        ensemble_options = ["NVE", "NVT-Langevin", "NVT-Berendsen"]

        if gpumd:
            # NEP: GPUMD's own integrators only.
            from helpers.nep_runtime import GPUMD_MD_ENSEMBLES
            ensemble_options = list(GPUMD_MD_ENSEMBLES)
        else:
            if NPT_BERENDSEN_AVAILABLE:
                ensemble_options.append("NPT (Berendsen)")
            if NPT_MTK_ISO_AVAILABLE:
                ensemble_options.append("NPT (MTK Isotropic)")
            if NPT_MTK_FULL_AVAILABLE:
                ensemble_options.append("NPT (MTK Full)")
            if NPT_BAOAB_AVAILABLE:
                ensemble_options.append("NPT (BAOAB Langevin)")
            if NPT_MELCHIONNA_AVAILABLE:
                ensemble_options.append("NPT (Melchionna) ⚠️")

        # Set default to first NPT option available
        default_npt_index = (ensemble_options.index("NPT (Berendsen)") if gpumd
                             else 3 if len(ensemble_options) > 3 else 1)

        md_params['ensemble'] = st.selectbox(
            "Ensemble",
            ensemble_options,
            index=_sel_idx(ensemble_options, 'ensemble', default_npt_index),
            help="NVE: Constant energy\nNVT: Constant temperature\nNPT: Constant pressure & temperature"
                 + ("\n\nNEP: GPUMD's own integrators (nve, nvt_lan/ber/bdp/nhc, "
                    "npt_ber/scr/mttk)." if gpumd else "")
        )

    # Check if NPT is selected
    is_npt = "NPT" in md_params['ensemble']
    is_npt_berendsen = md_params['ensemble'] == "NPT (Berendsen)"
    is_npt_mtk_iso = md_params['ensemble'] == "NPT (MTK Isotropic)"
    is_npt_mtk_full = md_params['ensemble'] == "NPT (MTK Full)"
    is_npt_baoab = md_params['ensemble'] == "NPT (BAOAB Langevin)"
    is_npt_melchionna = "Melchionna" in md_params['ensemble']

    # NPT-specific settings
    if is_npt:
        _npt_settings_ui(md_params, md_params['ensemble'], _g, gpumd=gpumd)

    # Basic simulation parameters
    with col_md2:
        md_params['n_steps'] = st.number_input(
            "Number of steps",
            min_value=100,
            max_value=1000000,
            value=_g('n_steps', 10000),
            step=1000,
            help="Total number of MD steps to run"
        )
    with col_md3:
        md_params['timestep'] = st.number_input(
            "Timestep (fs)",
            min_value=0.1,
            max_value=10.0,
            value=_g('timestep', 1.0),
            step=0.1,
            format="%.1f",
            help="MD timestep in femtoseconds"
        )
    with col_md4:
        md_params['temperature'] = st.number_input(
            "Temperature (K)",
            min_value=1,
            max_value=5000,
            value=_g('temperature', 300),
            step=50,
            help="Target temperature for the simulation"
        )

    # Thermostat settings
    if md_params['ensemble'] == 'NVT-Langevin' or is_npt_baoab:
        st.write(f"**Langevin Thermostat Settings**")
        col_thermo1, col_thermo2 = st.columns(2)
        with col_thermo1:
            md_params['friction'] = st.number_input(
                "Friction coefficient (1/fs)",  # was "1/ps"
                min_value=0.001, max_value=1.0,
                value=_g('friction', 0.02), step=0.001, format="%.3f",
                help="Langevin friction coefficient (higher = stronger coupling)"
            )
        if is_npt_baoab:
            with col_thermo2:
                seed_input = st.number_input(
                    "RNG seed (BAOAB)",
                    min_value=0, max_value=2_147_483_647,
                    value=0, step=1,
                    help="Seed for BAOAB.",
                )
                md_params['rng_seed'] = None if seed_input == 0 else int(seed_input)
    elif gpumd and md_params['ensemble'] != 'NVE':
        _thermo_name = {"NVT-Berendsen": "Berendsen", "NPT (Berendsen)": "Berendsen",
                        "NVT-Bussi (BDP)": "Bussi (BDP)", "NPT (SCR)": "Bussi (BDP)",
                        }.get(md_params['ensemble'], "Nose-Hoover chain")
        st.write(f"**{_thermo_name} Thermostat Settings**")
        col_thermo1, col_thermo2 = st.columns(2)
        with col_thermo1:
            md_params['taut'] = st.number_input(
                "Temperature Time Constant (taut) (fs)",
                min_value=10.0, max_value=1000.0, value=_g('taut', 100.0), step=10.0,
                help="Thermostat coupling time; GPUMD takes it in time steps.",
            )
    elif md_params['ensemble'] == 'NVT-Berendsen' or is_npt_berendsen:
        st.write(f"**Berendsen Thermostat Settings**")
        col_thermo1, col_thermo2 = st.columns(2)
        with col_thermo1:
            md_params['taut'] = st.number_input(
                "Temperature Time Constant (taut) (fs)",
                min_value=10.0,
                max_value=1000.0,
                value=_g('taut', 100.0),
                step=10.0,
                help="Berendsen temperature coupling time constant"
            )
    elif is_npt_mtk_iso or is_npt_mtk_full:
        st.write(f"**Nose-Hoover Thermostat Settings**")
        col_thermo1, col_thermo2 = st.columns(2)
        with col_thermo1:
            md_params['taut'] = st.number_input(
                "Temperature Damping (tdamp) (fs)",
                min_value=10.0,
                max_value=1000.0,
                value=100.0,
                step=10.0,
                help="Nose-Hoover thermostat damping time"
            )

    # NPT pre-equilibration ahead of an NVE / NVT run
    md_params['pre_npt'] = {'enabled': False}
    if not is_npt:
        _pre_npt_ui(md_params, [o for o in ensemble_options if "NPT" in o], _g, gpumd=gpumd)

    # Initialization and output settings
    st.write("**Initialization & Output**")
    col_init1, col_init2, col_init3 = st.columns(3)

    with col_init1:
        if gpumd:
            # GPUMD's 'velocity' keyword always zeroes the centre-of-mass momentum.
            md_params['remove_com_motion'] = True
        else:
            md_params['remove_com_motion'] = st.checkbox(
                "Remove COM motion",
                value=_g('remove_com_motion', True),
                help="Remove center-of-mass motion (done during initialization)"
            )
    with col_init2:
        md_params['log_interval'] = st.number_input(
            "Log interval (steps)",
            min_value=1,
            max_value=1000,
            value=_g('log_interval', 10),
            step=10,
            help="Frequency of logging MD properties (console, file, csv)"
        )
    with col_init3:
        md_params['traj_interval'] = st.number_input(
            "Trajectory interval (steps)",
            min_value=1,
            max_value=1000,
            value=_g('traj_interval', 100),
            step=10,
            help="Frequency of saving trajectory frames (.xyz)"
        )

    # Show total simulation time
    total_time_fs = md_params['n_steps'] * md_params['timestep']
    total_time_ps = total_time_fs / 1000.0
    if md_params['pre_npt']['enabled']:
        pre_time_ps = md_params['pre_npt']['n_steps'] * md_params['timestep'] / 1000.0
        st.info(f"**Simulation time:** {pre_time_ps:.2f} ps NPT pre-equilibration "
                f"+ {total_time_ps:.2f} ps {md_params['ensemble']} = "
                f"{pre_time_ps + total_time_ps:.2f} ps")
    else:
        st.info(f"**Simulation time:** {total_time_fs:.0f} fs = {total_time_ps:.2f} ps")

    if default_settings is not None and save_settings_function is not None:
        if st.button("💾 Save MD Settings as Default", key="save_md_defaults",
                     disabled=ONLINE_MODE):
            persisted = {k: md_params[k] for k in MD_PERSIST_KEYS if k in md_params}
            default_settings['molecular_dynamics'] = persisted
            if save_settings_function(default_settings):
                st.toast("✅ MD settings saved as default!")
            else:
                st.toast("❌ Failed to save MD settings")

    return md_params


class _MDStopped(Exception):
    """Raised by the stop observer when the user presses Stop."""


def _pre_npt_helpers():
    """pre_npt_enabled / pre_npt_stage_params / PreNPTAverager, from the very
    source the generated MD script embeds, so both behave identically."""
    from helpers.md_pre_npt import PRE_NPT_SRC
    ns = {}
    exec(PRE_NPT_SRC, ns)
    return ns


def build_md_integrator(atoms, md_params, log):
    """The ASE integrator for ``md_params['ensemble']``.

    Mirrors ``run_md_stage`` of the generated MD script (helpers/
    generate_md_script.py), so a run in the app and a run of the generated
    script use the same integrator with the same parameters.
    """
    dt = md_params['timestep'] * units.fs
    # The panel labels Melchionna "NPT (Melchionna) ⚠️".
    ensemble = md_params['ensemble'].replace("⚠️", "").strip()
    T = md_params['temperature']
    taut_fs = md_params.get('taut', 100.0)
    taup_fs = md_params.get('taup', 1000.0)
    p_gpa = md_params.get('target_pressure_gpa', 0.0)
    coupling = str(md_params.get('pressure_coupling_type', '')).lower()

    def _bulk_modulus():
        b = md_params.get('bulk_modulus', 140.0)
        return b if b and b > 0 else 140.0

    if ensemble == "NVE":
        log("  ✓ NVE (VelocityVerlet)")
        return VelocityVerlet(atoms, timestep=dt)

    if ensemble == "NVT-Langevin":
        friction = md_params.get('friction', 0.02)
        log(f"  ✓ NVT-Langevin (friction = {friction} 1/fs)")
        return Langevin(atoms, timestep=dt, temperature_K=T, friction=friction / units.fs)

    if ensemble == "NVT-Berendsen":
        log(f"  ✓ NVT-Berendsen (taut = {taut_fs} fs)")
        return NVTBerendsen(atoms, timestep=dt, temperature_K=T, taut=taut_fs * units.fs)

    if ensemble == "NPT (Berendsen)":
        b = _bulk_modulus()
        kw = dict(timestep=dt, temperature_K=T, taut=taut_fs * units.fs,
                  taup=taup_fs * units.fs,
                  compressibility_au=1.0 / (b * units.GPa),
                  pressure_au=p_gpa * units.GPa)
        if coupling == 'anisotropic':
            mask = (int(md_params.get('berendsen_mask_a', True)),
                    int(md_params.get('berendsen_mask_b', True)),
                    int(md_params.get('berendsen_mask_c', True)))
            if not any(mask):
                raise ValueError("All Berendsen axis masks are off; couple at least one axis.")
            log(f"  ✓ NPT-Berendsen (anisotropic, axis mask {mask}): P = {p_gpa} GPa, "
                f"taut = {taut_fs} fs, taup = {taup_fs} fs, B = {b} GPa")
            return Inhomogeneous_NPTBerendsen(atoms, mask=mask, **kw)
        log(f"  ✓ NPT-Berendsen (isotropic): P = {p_gpa} GPa, taut = {taut_fs} fs, "
            f"taup = {taup_fs} fs, B = {b} GPa")
        return NPTBerendsen(atoms, **kw)

    if ensemble == "NPT (MTK Isotropic)":
        if not NPT_MTK_ISO_AVAILABLE:
            raise ImportError("IsotropicMTKNPT is not available in this ASE.")
        log(f"  ✓ NPT-MTK isotropic: P = {p_gpa} GPa, tdamp = {taut_fs} fs, pdamp = {taup_fs} fs")
        return IsotropicMTKNPT(atoms, timestep=dt, temperature_K=T,
                               pressure_au=p_gpa * units.GPa,
                               tdamp=taut_fs * units.fs, pdamp=taup_fs * units.fs)

    if ensemble == "NPT (MTK Full)":
        if not NPT_MTK_FULL_AVAILABLE:
            raise ImportError("MTKNPT is not available in this ASE.")
        kw = dict(timestep=dt, temperature_K=T, pressure_au=p_gpa * units.GPa,
                  tdamp=taut_fs * units.fs, pdamp=taup_fs * units.fs)
        if coupling == 'axis_selective':
            mask = (bool(md_params.get('mtk_mask_a', True)),
                    bool(md_params.get('mtk_mask_b', True)),
                    bool(md_params.get('mtk_mask_c', True)))
            if not any(mask):
                raise ValueError("All MTK axis masks are off; couple at least one axis.")
            if NPT_MTK_MASKED_AVAILABLE:
                log(f"  ✓ NPT-MTK axis-selective (mask a,b,c = {mask}): P = {p_gpa} GPa")
                return MaskedMTKNPT(atoms, mask=mask, **kw)
            log("  ⚠️ MaskedMTKNPT is not in this ASE; using full MTK (all axes + shear free).")
        log(f"  ✓ NPT-MTK full: P = {p_gpa} GPa, tdamp = {taut_fs} fs, pdamp = {taup_fs} fs")
        return MTKNPT(atoms, **kw)

    if ensemble == "NPT (BAOAB Langevin)":
        if not NPT_BAOAB_AVAILABLE:
            raise ImportError("LangevinBAOAB is not available in this ASE.")
        friction = md_params.get('friction', 0.02)
        if not friction or friction <= 0:
            friction = 0.02
        hydrostatic = coupling != 'full_anisotropic'
        # ASE's LangevinBAOAB needs an explicit generator (self.rng is not
        # set when rng=None); same workaround as the generated script.
        rng = np.random.default_rng(md_params.get('rng_seed'))
        log(f"  ✓ NPT-BAOAB Langevin ({'isotropic' if hydrostatic else 'full cell'}): "
            f"P = {p_gpa} GPa, friction = {friction} 1/fs, P_tau = {taup_fs} fs")
        # LangevinBAOAB takes a stress: a pressure P is a stress of -P.
        return LangevinBAOAB(atoms, timestep=dt, temperature_K=T,
                             externalstress=-p_gpa * units.GPa, hydrostatic=hydrostatic,
                             T_tau=(1.0 / friction) * units.fs,
                             P_tau=taup_fs * units.fs, rng=rng)

    if ensemble == "NPT (Melchionna)":
        if not NPT_MELCHIONNA_AVAILABLE:
            raise ImportError("MelchionnaNPT is not available in this ASE.")
        b = _bulk_modulus()
        log(f"  ⚠️ NPT-Melchionna (deprecated): P = {p_gpa} GPa, ttime = {taut_fs} fs, "
            f"taup = {taup_fs} fs, B = {b} GPa")
        # A scalar externalstress is read by MelchionnaNPT as a pressure.
        return MelchionnaNPT(atoms, timestep=dt, temperature_K=T,
                             externalstress=p_gpa * units.GPa,
                             ttime=taut_fs * units.fs,
                             pfactor=(taup_fs * units.fs) ** 2 * b * units.GPa)

    raise ValueError(f"Unknown ensemble: {md_params['ensemble']}")


def _run_md_stage(atoms, md_params, log_queue, label, stop_event,
                  init_velocities=True, extra_observers=()):
    """One MD run of ``atoms`` (modified in place).

    Returns (logger, stopped). Integrator errors propagate to the caller.
    """
    log = log_queue.put
    log(f"  Ensemble: {md_params['ensemble']} | T = {md_params['temperature']} K | "
        f"{md_params['n_steps']} steps × {md_params['timestep']} fs")

    if init_velocities:
        MaxwellBoltzmannDistribution(atoms, temperature_K=md_params['temperature'])
        if md_params.get('remove_com_motion', True):
            Stationary(atoms)
            log("  Maxwell-Boltzmann velocities set, centre-of-mass motion removed")
        else:
            log("  Maxwell-Boltzmann velocities set")
    else:
        log(f"  Continuing with the current velocities (T = {atoms.get_temperature():.1f} K)")

    md_object = build_md_integrator(atoms, md_params, log)

    logger = MDTrajectoryLogger(log_queue, label, md_params)
    logger.set_md_object(md_object)
    md_object.attach(logger, interval=1)
    for observer in extra_observers:
        md_object.attach(observer, interval=1)

    def _check_stop():
        if stop_event is not None and stop_event.is_set():
            raise _MDStopped()
    md_object.attach(_check_stop, interval=1)

    try:
        import torch
        if torch.cuda.is_available():
            md_object.attach(torch.cuda.empty_cache, interval=10)
    except Exception:
        pass

    try:
        md_object.run(md_params['n_steps'])
        return logger, False
    except _MDStopped:
        log(f"⏹️ MD stopped by the user at step {md_object.nsteps}")
        return logger, True


def run_md_simulation(atoms, calculator, md_params, log_queue, structure_name,
                      stop_event=None):
    """Run MD inside the app: optional NPT pre-equilibration, then the
    production run. Same integrators and parameters as the generated script.

    Returns a dict; 'success' is True also for a run stopped by the user (the
    frames recorded up to that point are kept, 'stopped' is set).
    """
    import traceback
    log = log_queue.put
    try:
        if md_params.get('use_fairchem'):
            raise ValueError(
                "The hand-typed Fairchem (UMA) override runs in generated scripts only. "
                "Untick it to run with the model selected in the sidebar, or generate "
                "the MD script.")

        atoms = atoms.copy()   # keeps atoms.info (charge / spin metadata)
        atoms.calc = calculator
        log(f"Starting MD for {structure_name}")
        try:
            log(f"  Initial potential energy: {atoms.get_potential_energy():.6f} eV")
        except Exception as e:
            log(f"  ⚠️ Could not compute the initial energy: {e}")

        start_time = time.time()
        pre_logger = None
        init_velocities = True
        pre_ns = _pre_npt_helpers()

        if pre_ns['pre_npt_enabled'](md_params):
            pre = md_params['pre_npt']
            stage = pre_ns['pre_npt_stage_params'](md_params)
            log(f"=== Stage 1/2: NPT pre-equilibration — {stage['ensemble']}, "
                f"{stage['n_steps']} steps, P = {stage.get('target_pressure_gpa', 0.0)} GPa ===")
            v0 = atoms.get_volume()
            averager = None
            if pre.get('start_from') == "average":
                averager = pre_ns['PreNPTAverager'](
                    atoms, stage['n_steps'], pre.get('average_fraction', 0.5),
                    md_params.get('log_interval', 10))
            pre_logger, stopped = _run_md_stage(
                atoms, stage, log_queue, f"{structure_name} (NPT pre-eq.)", stop_event,
                extra_observers=[averager] if averager else [])
            if stopped:
                return _md_result(atoms, md_params, structure_name, pre_logger, None,
                                  start_time, stopped=True)
            init_velocities = False
            if averager is not None:
                averaged = averager.averaged_atoms()
                if averaged is None:
                    log("  ⚠️ No NPT frames collected for the average; starting from the last NPT step.")
                else:
                    averaged.calc = calculator
                    atoms = averaged
                    init_velocities = True
                    log(f"  Averaged {len(averager.frac)} NPT frames "
                        f"(last {100 * pre.get('average_fraction', 0.5):.0f}% of the stage)")
            a, b, c, al, be, ga = atoms.cell.cellpar()
            v1 = atoms.get_volume()
            log(f"  Start structure: a={a:.4f} b={b:.4f} c={c:.4f} Å, "
                f"α={al:.2f} β={be:.2f} γ={ga:.2f}°, V={v1:.3f} Å³ "
                f"({100 * (v1 / v0 - 1):+.2f}% vs input)")
            log(f"=== Stage 2/2: {md_params['ensemble']} ===")

        logger, stopped = _run_md_stage(atoms, md_params, log_queue, structure_name,
                                        stop_event, init_velocities=init_velocities)
        return _md_result(atoms, md_params, structure_name, pre_logger, logger,
                          start_time, stopped=stopped)

    except Exception as e:
        log(f"❌ MD simulation failed for {structure_name}: {e}")
        log(f"Traceback: {traceback.format_exc()}")
        return {'success': False, 'error': str(e), 'traceback': traceback.format_exc()}


def _md_result(atoms, md_params, structure_name, pre_logger, logger, start_time, stopped):
    log_main = logger or pre_logger
    elapsed = time.time() - start_time
    final_energy = atoms.get_potential_energy()
    final_temp = atoms.get_temperature()
    try:
        final_pressure = -np.mean(atoms.get_stress(voigt=True)[:3]) / units.GPa
    except Exception:
        final_pressure = None
    # ASE's own counter: the observers are also called once before step 1.
    steps_run = log_main.md_object.nsteps if log_main else 0
    return {
        'success': True,
        'stopped': stopped,
        'trajectory_data': logger.trajectory_data if logger else [],
        'pre_npt_trajectory_data': pre_logger.trajectory_data if pre_logger else [],
        'symbols': atoms.get_chemical_symbols(),
        'final_atoms': atoms,
        'final_energy': final_energy,
        'final_temperature': final_temp,
        'final_pressure': final_pressure,
        'total_steps_run': steps_run if logger else 0,
        'simulation_time_ps': (steps_run if logger else 0) * md_params['timestep'] / 1000.0,
        'elapsed_time_seconds': elapsed,
        'md_params': md_params,
    }


def create_md_trajectory_xyz(trajectory_data, structure_name, md_params, element_symbols=None):
    """Create XYZ trajectory file from MD data"""
    if not trajectory_data:
        return None

    xyz_content = ""

    for step_data in trajectory_data:
        n_atoms = len(step_data['positions'])
        xyz_content += f"{n_atoms}\n"

        time_ps = step_data.get('time_ps', step_data['step'] * md_params['timestep'] / 1000.0)
        comment = (f"Step={step_data['step']} Time={time_ps:.3f}ps "
                   f"E_pot={step_data['potential_energy']:.6f}eV "
                   f"E_kin={step_data['kinetic_energy']:.6f}eV "
                   f"T={step_data['temperature']:.1f}K")

        if step_data.get('pressure') is not None:
            comment += f" P={step_data['pressure']:.2f}GPa"

        cell = step_data['cell']
        cell_flat = cell.flatten()
        lattice_str = " ".join([f"{x:.6f}" for x in cell_flat])
        comment += f' Lattice="{lattice_str}" Properties=species:S:1:pos:R:3:vel:R:3'

        xyz_content += f"{comment}\n"

        positions = step_data['positions']
        velocities = step_data['velocities']

        for i in range(n_atoms):
            if element_symbols and i < len(element_symbols):
                symbol = element_symbols[i]
            else:
                symbol = "X"

            xyz_content += f"{symbol} {positions[i][0]:12.6f} {positions[i][1]:12.6f} {positions[i][2]:12.6f} "
            xyz_content += f"{velocities[i][0]:12.6f} {velocities[i][1]:12.6f} {velocities[i][2]:12.6f}\n"

    return xyz_content


def create_md_analysis_plots(trajectory_data, md_params):
    """Create analysis plots for MD trajectory"""
    if not trajectory_data or len(trajectory_data) < 2:
        return None, None, None

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    steps = [data['step'] for data in trajectory_data]
    times_ps = [data.get('time_ps', data['step'] * md_params['timestep'] / 1000.0) for data in trajectory_data]
    pot_energies = [data['potential_energy'] for data in trajectory_data]
    kin_energies = [data['kinetic_energy'] for data in trajectory_data]
    total_energies = [data['potential_energy'] + data['kinetic_energy'] for data in trajectory_data]
    temperatures = [data['temperature'] for data in trajectory_data]
    volumes = [data.get('volume', 0) for data in trajectory_data]
    max_forces = [data.get('max_force', 0) for data in trajectory_data]
    pressures = [data.get('pressure') for data in trajectory_data if data.get('pressure') is not None]

    # Main plots
    fig_main = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            'Potential Energy vs Time', 'Kinetic Energy vs Time',
            'Total Energy vs Time', 'Temperature vs Time',
            'Volume vs Time', 'Maximum Force vs Time'
        ),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )

    fig_main.add_trace(
        go.Scatter(x=times_ps, y=pot_energies, name='Potential Energy',
                   line=dict(color='blue', width=3), showlegend=False),
        row=1, col=1
    )

    fig_main.add_trace(
        go.Scatter(x=times_ps, y=kin_energies, name='Kinetic Energy',
                   line=dict(color='red', width=3), showlegend=False),
        row=1, col=2
    )

    fig_main.add_trace(
        go.Scatter(x=times_ps, y=total_energies, name='Total Energy',
                   line=dict(color='black', width=3), showlegend=False),
        row=2, col=1
    )

    fig_main.add_trace(
        go.Scatter(x=times_ps, y=temperatures, name='Temperature',
                   line=dict(color='orange', width=3), showlegend=False),
        row=2, col=2
    )

    fig_main.add_trace(
        go.Scatter(x=times_ps, y=volumes, name='Volume',
                   line=dict(color='green', width=3), showlegend=False),
        row=3, col=1
    )

    fig_main.add_trace(
        go.Scatter(x=times_ps, y=max_forces, name='Max Force',
                   line=dict(color='purple', width=3), showlegend=False),
        row=3, col=2
    )

    # Update axes labels
    for row in [1, 2, 3]:
        for col in [1, 2]:
            fig_main.update_xaxes(title_text="Time (ps)", title_font=dict(size=20), tickfont=dict(size=16), row=row,
                                  col=col)

    fig_main.update_yaxes(title_text="Potential Energy (eV)", title_font=dict(size=20), tickfont=dict(size=16), row=1,
                          col=1)
    fig_main.update_yaxes(title_text="Kinetic Energy (eV)", title_font=dict(size=20), tickfont=dict(size=16), row=1,
                          col=2)
    fig_main.update_yaxes(title_text="Total Energy (eV)", title_font=dict(size=20), tickfont=dict(size=16), row=2,
                          col=1)
    fig_main.update_yaxes(title_text="Temperature (K)", title_font=dict(size=20), tickfont=dict(size=16), row=2, col=2)
    fig_main.update_yaxes(title_text="Volume (Å³)", title_font=dict(size=20), tickfont=dict(size=16), row=3, col=1)
    fig_main.update_yaxes(title_text="Max Force (eV/Å)", title_font=dict(size=20), tickfont=dict(size=16), row=3, col=2)

    fig_main.update_annotations(font_size=22)
    fig_main.update_layout(
        height=900,
        title=dict(text="MD Trajectory Analysis", font=dict(size=26)),
        showlegend=False,
        font=dict(size=18),
        margin=dict(l=80, r=80, t=100, b=80)
    )

    # Pressure plot
    fig_pressure = None
    if pressures and len(pressures) == len(times_ps):
        fig_pressure = go.Figure()
        fig_pressure.add_trace(
            go.Scatter(x=times_ps, y=pressures, name='Pressure',
                       line=dict(color='darkblue', width=3))
        )

        fig_pressure.update_layout(
            title=dict(text="Pressure vs Time", font=dict(size=26)),
            xaxis=dict(title="Time (ps)", title_font=dict(size=20), tickfont=dict(size=16)),
            yaxis=dict(title="Pressure (GPa)", title_font=dict(size=20), tickfont=dict(size=16)),
            height=400,
            font=dict(size=18),
            showlegend=False,
            margin=dict(l=80, r=80, t=60, b=60)
        )

    # Energy conservation plot
    energy_drift = [e - total_energies[0] for e in total_energies]
    fig_conservation = go.Figure()
    fig_conservation.add_trace(
        go.Scatter(x=times_ps, y=energy_drift, name='Energy Drift',
                   line=dict(color='red', width=3))
    )

    fig_conservation.update_layout(
        title=dict(text="Energy Conservation (Total Energy Drift)", font=dict(size=26)),
        xaxis=dict(title="Time (ps)", title_font=dict(size=20), tickfont=dict(size=16)),
        yaxis=dict(title="Energy Drift (eV)", title_font=dict(size=20), tickfont=dict(size=16)),
        height=400,
        font=dict(size=18),
        showlegend=False,
        margin=dict(l=80, r=80, t=60, b=60)
    )

    return fig_main, fig_pressure, fig_conservation


def export_md_results(md_results, structure_name):
    """Export MD results to JSON"""
    if not md_results['success']:
        return None

    export_data = {
        'structure_name': structure_name,
        'md_parameters': md_results['md_params'],
        'simulation_summary': {
            'total_steps': md_results['total_steps_run'],
            'simulation_time_ps': md_results['simulation_time_ps'],
            'final_energy_eV': md_results['final_energy'],
            'final_temperature_K': md_results['final_temperature'],
            'final_pressure_GPa': md_results.get('final_pressure'),
        },
        'trajectory_statistics': {}
    }

    if md_results['trajectory_data']:
        trajectory = md_results['trajectory_data']

        pot_energies = [data['potential_energy'] for data in trajectory]
        temperatures = [data['temperature'] for data in trajectory]

        export_data['trajectory_statistics'] = {
            'average_potential_energy_eV': float(np.mean(pot_energies)),
            'std_potential_energy_eV': float(np.std(pot_energies)),
            'average_temperature_K': float(np.mean(temperatures)),
            'std_temperature_K': float(np.std(temperatures)),
            'energy_drift_eV': float(pot_energies[-1] - pot_energies[0]) if len(pot_energies) > 1 else 0.0
        }

        if any(data.get('pressure') for data in trajectory):
            pressures = [data['pressure'] for data in trajectory if data.get('pressure') is not None]
            export_data['trajectory_statistics']['average_pressure_GPa'] = float(np.mean(pressures))
            export_data['trajectory_statistics']['std_pressure_GPa'] = float(np.std(pressures))

    return json.dumps(export_data, indent=2)


def create_npt_analysis_plots(trajectory_data, md_params):
    """Create NPT-specific analysis plots (cell evolution, density, etc.)"""
    if not trajectory_data or len(trajectory_data) < 2:
        return None

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from ase.cell import Cell

    times_ps = [data.get('time_ps', data['step'] * md_params['timestep'] / 1000.0) for data in trajectory_data]

    # Extract lattice parameters
    cell_a = [np.linalg.norm(data['cell'][0]) for data in trajectory_data]
    cell_b = [np.linalg.norm(data['cell'][1]) for data in trajectory_data]
    cell_c = [np.linalg.norm(data['cell'][2]) for data in trajectory_data]
    volumes = [data.get('volume', 0) for data in trajectory_data]
    densities = [data.get('mass', 0) / data.get('volume', 1) if data.get('volume', 0) > 0 else 0 for data in
                 trajectory_data]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Lattice Parameters vs Time', 'Volume vs Time',
                        'Cell Angles vs Time', 'Density vs Time'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )

    # Lattice parameters
    fig.add_trace(go.Scatter(x=times_ps, y=cell_a, name='a', line=dict(color='red', width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=times_ps, y=cell_b, name='b', line=dict(color='blue', width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=times_ps, y=cell_c, name='c', line=dict(color='green', width=2)), row=1, col=1)

    # Volume
    fig.add_trace(go.Scatter(x=times_ps, y=volumes, name='Volume', line=dict(color='purple', width=3)), row=1, col=2)

    # Cell angles
    angles_alpha = [np.degrees(Cell(data['cell']).angles()[0]) for data in trajectory_data]
    angles_beta = [np.degrees(Cell(data['cell']).angles()[1]) for data in trajectory_data]
    angles_gamma = [np.degrees(Cell(data['cell']).angles()[2]) for data in trajectory_data]

    fig.add_trace(go.Scatter(x=times_ps, y=angles_alpha, name='α', line=dict(color='red', width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=times_ps, y=angles_beta, name='β', line=dict(color='blue', width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=times_ps, y=angles_gamma, name='γ', line=dict(color='green', width=2)), row=2, col=1)

    # Density
    if any(d > 0 for d in densities):
        fig.add_trace(go.Scatter(x=times_ps, y=densities, name='Density', line=dict(color='orange', width=3)), row=2,
                      col=2)

    # Update axes
    fig.update_xaxes(title_text="Time (ps)", title_font=dict(size=18), tickfont=dict(size=14))
    fig.update_yaxes(title_text="Length (Å)", title_font=dict(size=18), tickfont=dict(size=14), row=1, col=1)
    fig.update_yaxes(title_text="Volume (Å³)", title_font=dict(size=18), tickfont=dict(size=14), row=1, col=2)
    fig.update_yaxes(title_text="Angle (°)", title_font=dict(size=18), tickfont=dict(size=14), row=2, col=1)
    fig.update_yaxes(title_text="Density (g/cm³)", title_font=dict(size=18), tickfont=dict(size=14), row=2, col=2)

    fig.update_layout(
        height=700,
        title=dict(text="NPT Cell Evolution", font=dict(size=24)),
        font=dict(size=16),
        margin=dict(l=80, r=80, t=100, b=80)
    )

    return fig
