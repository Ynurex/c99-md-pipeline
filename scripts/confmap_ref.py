#!/usr/bin/env python3
"""
confmap_ref.py — descriptores de confmap.py para UNA estructura de referencia (p. ej. la
estructura experimental exp.pdb), para comparar el paisaje conformacional de MD con ella.

Calcula exactamente las mismas magnitudes que confmap.py en cada frame (tmd_tilt_deg,
ymd_zipper_angle_deg, ymd_tilt_deg, zipper_tilt_deg, ymd_tmd_angle_deg, ymd_linearity,
hinge_angle_deg, ymd_face_azimuth_deg), con las mismas funciones (helix_axis,
membrane_normal, angle_deg de c99-kink-inclinacion.py) y la misma numeración Aβ/C99
(alineando la secuencia). La normal de la membrana sale de los P de los lípidos (--p-sel).

Sin CRYST1 (exp.pdb de CHARMM-GUI no lo trae) se usa una caja enorme: no se aplica imagen
mínima, así que la estructura tiene que estar entera (no partida por PBC), como en el .pdb
de entrada de CHARMM-GUI.

  --validate TPR XTC [CSV]   aplica la misma función al primer frame de una trayectoria y lo
                             compara con la primera fila del confmap.csv de esa réplica
                             (comprobación de que el cálculo es idéntico).

Ejemplo:
  python confmap_ref.py --pdb test/c99_chol/exp.pdb -o exp_confmap.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import die, info  # noqa: E402
from confmap import abeta_offset, parse_range  # noqa: E402

COLS = ["tmd_tilt_deg", "ymd_zipper_angle_deg", "ymd_tilt_deg", "zipper_tilt_deg", "ymd_tmd_angle_deg",
        "ymd_linearity", "hinge_angle_deg", "ymd_face_azimuth_deg"]


def setup(resnames, a):
    """Índices 0-based de las regiones (igual que confmap.py con --numbering abeta)."""
    k, ident = abeta_offset(list(resnames))
    to_idx = lambda n: n - k
    gly = [int(x) for x in str(a.zipper_gly).split(",") if x]
    idx = {"ymd": np.array([to_idx(n) for n in parse_range(a.ymd)]),
           "tmd": np.array([to_idx(n) for n in parse_range(a.tmd)]),
           "zipper": np.array([to_idx(n) for n in range(min(gly), max(gly) + 1)])}
    idx["hinge_vertex"] = (np.array([to_idx(n) for n in parse_range(a.hinge_vertex)]) if a.hinge_vertex
                           else idx["tmd"][:4])
    n = len(resnames)
    for name, ii in idx.items():
        if ii.min() < 0 or ii.max() >= n:
            die("Región %s fuera de la proteína." % name)
    return idx, [to_idx(n) for n in gly], k, ident


def descriptors(K, ca_xyz, p_xyz, L, idx, gly_idx, axis_method="origins"):
    """Una fila de confmap.py (mismo orden de COLS) para un frame."""
    pos, _ = K.make_whole_chain(ca_xyz, L)
    normal, _ = K.membrane_normal(p_xyz, L, "leaflets")
    ax, lin = {}, {}
    for name in ("ymd", "zipper", "tmd"):
        ax[name], lin[name] = K.helix_axis(pos[idx[name]], axis_method, normal)
    row = [K.angle_deg(ax["tmd"], normal, fold=True), K.angle_deg(ax["ymd"], ax["zipper"]),
           K.angle_deg(ax["ymd"], normal, fold=True), K.angle_deg(ax["zipper"], normal, fold=True),
           K.angle_deg(ax["ymd"], ax["tmd"]), lin["ymd"]]
    vtx = pos[idx["hinge_vertex"]].mean(axis=0)
    c_ymd = pos[idx["ymd"]].mean(axis=0)
    row.append(K.angle_deg(c_ymd - vtx, ax["tmd"]))
    z = ax["zipper"] / np.linalg.norm(ax["zipper"])
    c_zip = pos[idx["zipper"]].mean(axis=0)
    perp = lambda v: v - np.dot(v, z) * z
    g = perp((pos[gly_idx] - c_zip).mean(axis=0))
    w = perp(c_ymd - c_zip)
    row.append(float(np.degrees(np.arctan2(np.dot(z, np.cross(g, w)), np.dot(g, w)))))
    return dict(zip(COLS, (float(v) for v in row)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pdb", help="estructura de referencia (proteína + bicapa)")
    p.add_argument("--protein-sel", default="protein")
    p.add_argument("--p-sel", default="name P and not protein", help="átomos para la normal de la membrana")
    p.add_argument("--ymd", default="16-24")
    p.add_argument("--tmd", default="29-52")
    p.add_argument("--zipper-gly", default="29,33,37")
    p.add_argument("--hinge-vertex", default=None)
    p.add_argument("--axis-method", choices=["origins", "ca"], default="origins")
    p.add_argument("--validate", nargs="+", metavar="FILE", help="TPR XTC [confmap.csv]")
    p.add_argument("-o", "--output", help=".json de salida")
    a = p.parse_args()
    import MDAnalysis as mda
    K = common.kink()

    if a.validate:
        import pandas as pd
        u = mda.Universe(a.validate[0], a.validate[1])
        prot = u.select_atoms(a.protein_sel)
        idx, gly_idx, _, _ = setup(prot.residues.resnames, a)
        ca, P = prot.select_atoms("name CA"), u.select_atoms(a.p_sel)
        ts = u.trajectory[0]
        d = descriptors(K, ca.positions.astype(float), P.positions.astype(float), ts.dimensions[:3].astype(float),
                        idx, gly_idx, a.axis_method)
        if len(a.validate) > 2:
            ref = pd.read_csv(a.validate[2]).iloc[0]
            for c in COLS:
                print("%-22s ref.py %10.4f   confmap.csv %10.4f" % (c, d[c], ref[c]))
        else:
            print(json.dumps(d, indent=1))
        return

    if not a.pdb or not a.output:
        die("Faltan --pdb y -o.")
    u = mda.Universe(a.pdb)
    prot = u.select_atoms(a.protein_sel)
    ca, P = prot.select_atoms("name CA"), u.select_atoms(a.p_sel)
    if P.n_atoms < 6:
        die("Membrana '%s' con %d átomos." % (a.p_sel, P.n_atoms))
    idx, gly_idx, k, ident = setup(prot.residues.resnames, a)
    xyz = u.atoms.positions
    L = np.full(3, 100.0 * float(np.ptp(xyz, axis=0).max()))      # sin PBC
    d = descriptors(K, ca.positions.astype(float), P.positions.astype(float), L, idx, gly_idx, a.axis_method)
    resids = prot.residues.resids
    out = {"pdb": str(Path(a.pdb).resolve()), "abeta_offset": int(k), "abeta_identity": float(ident),
           "first_resid": int(resids[0]), "c99_range": [int(k), int(len(resids) + k - 1)],
           "n_P": int(P.n_atoms), "regions": {"ymd": a.ymd, "tmd": a.tmd, "zipper_gly": a.zipper_gly,
                                                "hinge_vertex": a.hinge_vertex}, **d}
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(out, indent=1))
    info("%s: %s" % (a.pdb, ", ".join("%s=%.1f" % (c, d[c]) for c in COLS)))


if __name__ == "__main__":
    main()
