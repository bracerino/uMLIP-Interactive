"""Reorient a crystal so that the plane (hkl) of its cell becomes the a-b plane
(pasted into the generated ion-implantation script as well)."""
from math import gcd

import numpy as np


def orient_hkl(atoms, hkl, search=8):
    """Same crystal, new cell: a, b span the plane (hkl) (indices of the given
    cell), c is a lattice vector out of the plane. Integer basis change with
    determinant 1: no atom is added, lost or moved."""
    from ase.build import make_supercell
    h = np.array([int(x) for x in hkl])
    if not h.any():
        raise ValueError("Miller indices (0 0 0)")
    g = gcd(gcd(abs(int(h[0])), abs(int(h[1]))), abs(int(h[2])))
    h = h // g
    cell = atoms.cell.array
    r = np.arange(-search, search + 1)
    cand = np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T
    cand = cand[np.any(cand != 0, axis=1)]
    length = np.linalg.norm(cand @ cell, axis=1)
    dots = cand @ h
    inplane = cand[dots == 0][np.argsort(length[dots == 0], kind="stable")]
    v1 = inplane[0]
    v2 = None
    best = None
    for v in inplane[1:]:
        cr = np.cross(v1 @ cell, v @ cell)
        area = np.linalg.norm(cr)
        if area < 1e-8:
            continue
        # smallest 2-D cell = a basis of the plane lattice; among equal areas the shortest
        key = (round(area, 6), round(float(np.linalg.norm(v @ cell)), 6))
        if best is None or key < best:
            best, v2 = key, v
    if v2 is None:
        raise ValueError(f"No in-plane lattice vectors found for ({hkl})")
    out = cand[dots == 1]
    n = np.cross(v1 @ cell, v2 @ cell)
    n /= np.linalg.norm(n)
    # out-of-plane vector: smallest tilt (shortest in-plane component)
    tilt = np.linalg.norm((out @ cell) - np.outer((out @ cell) @ n, n), axis=1)
    v3 = out[np.argmin(tilt)]
    P = np.array([v1, v2, v3])
    if np.linalg.det(P) < 0:
        P = np.array([v2, v1, v3])
    if round(abs(np.linalg.det(P))) != 1:
        raise ValueError(f"Could not build a primitive ({hkl}) cell (det {np.linalg.det(P):.2f})")
    new = make_supercell(atoms, P, wrap=True)
    return new, P
