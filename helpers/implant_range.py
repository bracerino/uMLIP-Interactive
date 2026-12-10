"""Quick ion-range estimate for sizing the implantation target (pasted into
the generated script as well). Amorphous target, continuous slowing down:
universal ZBL nuclear stopping + Lindhard-Scharff electronic stopping, Bragg
additivity; projected range = path / (1 + f_nuc M2/(3 M1)), f_nuc the nuclear
share of the stopping (LSS factor for nuclear-dominated slowing down)."""
import numpy as np


def estimate_range(Z1, M1, E_eV, target, ls_scale=1.0):
    """target: {(Z2, M2): number density [1/Å^3]}. Returns (path_length,
    projected_range) in Å. A rough guide (±30-50 %), not SRIM."""
    E = np.geomspace(1.0, max(E_eV, 2.0), 600)
    v_over_v0 = np.sqrt(2.0 * E * 1.602176634e-19 / (M1 * 1.66053906660e-27)) / 2.18769126364e6
    S = np.zeros_like(E)
    Sn = np.zeros_like(E)
    m2_mean = sum(M2 * n for (Z2, M2), n in target.items()) / sum(target.values())
    for (Z2, M2), n in target.items():
        zz = Z1 ** 0.23 + Z2 ** 0.23
        eps = 32.53 * M2 * (E / 1000.0) / (Z1 * Z2 * (M1 + M2) * zz)
        sn_red = np.where(eps <= 30.0,
                          np.log(1 + 1.1383 * eps) / (2 * (eps + 0.01321 * eps ** 0.21226 + 0.19593 * eps ** 0.5)),
                          np.log(eps) / (2 * eps))
        sn = 8.462 * Z1 * Z2 * M1 * sn_red / ((M1 + M2) * zz) * 10.0    # 1e-15 eV cm^2 -> eV Å^2
        se = ls_scale * 8 * np.pi * 14.399645 * 0.529177 * Z1 ** (7 / 6) * Z2 \
            / (Z1 ** (2 / 3) + Z2 ** (2 / 3)) ** 1.5 * v_over_v0           # eV Å^2
        S += n * (sn + se)                                                # eV/Å
        Sn += n * sn
    trap = getattr(np, "trapezoid", None) or np.trapz
    path = float(trap(1.0 / S, E))
    f_nuc = float(trap(Sn / S ** 2, E)) / path      # nuclear share of the slowing-down
    return path, path / (1.0 + f_nuc * m2_mean / (3.0 * M1))
