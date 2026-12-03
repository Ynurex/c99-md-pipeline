#!/usr/bin/env python3
"""
insertion.py — inserción en la membrana y solvatación por residuo (y por copia de ligando).

Lee los segmentos ORIGINALES (con agua) en orden, con el .tpr del sistema completo, sin
escribir un .xtc con agua. Tiempo: igual que 'gmx trjcat -settime' con 0, c, c, ...
(cada segmento continúa donde terminó el anterior y se descarta su primer frame, que
repite el último del segmento previo).

En cada frame con t >= equil_ns (1 de cada --stride):
  * z de los fósforos -> circular_recenter_z (de c99-kink-inclinacion.py) para juntar una
    bicapa partida por PBC. Plano medio = media de z de los P. Valva superior/inferior =
    P por encima/debajo del plano medio; h_sup, h_inf = distancia de cada plano de P al medio.
  * COM de cada residuo (imagen mínima dentro del residuo):
      z_to_midplane_nm   z del COM - plano medio (con signo; + = valva superior, hacia +z)
      leaflet            valva del lado en que está (upper/lower; mayoría de frames)
      dist_to_P_plane_nm |z| - h_valva  (< 0: por debajo del plano de P, dentro de la bicapa)
      rel_depth          1 - |z| / h_valva (1 = plano medio, 0 = plano de P, < 0 = fuera);
                         es la "profundidad de inserción relativa" del notebook de referencia
  * n_waters: oxígenos de agua a <= --cutoff-nm de cualquier átomo del residuo (con PBC).
Salidas: media y SD temporal de cada magnitud.

Ejemplo:
  python insertion.py -s step7_1.tpr -f step7_{1..10}.xtc -n full.ndx --protein-group Protein \
      --membrane-group Membrane --ligand-group Ligand --equil-ns 100 --stride 1 \
      -o insertion_by_residue.csv --ligand-output insertion_ligand.csv
"""
import argparse

import numpy as np
import pandas as pd
from MDAnalysis.lib.distances import capped_distance
from MDAnalysis.lib.formats.libmdaxdr import XTCFile

import common
from common import die, info, warn


def group_com(pos, grp, ngrp, masses, L):
    """COM (nm) de cada grupo, reconstruyendo cada grupo con imagen mínima respecto a su primer átomo."""
    _, first = np.unique(grp, return_index=True)
    ref = pos[first]
    d = pos - ref[grp]
    d -= L * np.round(d / L)
    msum = np.bincount(grp, weights=masses, minlength=ngrp)
    com = np.stack([np.bincount(grp, weights=masses * d[:, k], minlength=ngrp) for k in range(3)], axis=1)
    return ref + com / msum[:, None]


def waters_per_group(pos_g, grp, ngrp, pos_w, cutoff, box):
    """Número de oxígenos de agua distintos a <= cutoff de cada grupo."""
    pairs = capped_distance(pos_g, pos_w, cutoff, box=box, return_distances=False)
    if len(pairs) == 0:
        return np.zeros(ngrp)
    gw = np.unique(grp[pairs[:, 0]] * len(pos_w) + pairs[:, 1])
    return np.bincount(gw // len(pos_w), minlength=ngrp)


def frames(xtcs, n_atoms):
    """Itera (t_ps, posiciones_nm, caja_nm) sobre los segmentos con tiempo continuo, sin duplicados."""
    last = None
    for x in xtcs:
        with XTCFile(x) as fh:
            if fh.n_atoms != n_atoms:
                die("%s tiene %d átomos y el .tpr %d." % (x, fh.n_atoms, n_atoms))
            offset = None
            for fr in fh:
                if offset is None:                              # "0" para el primero, "c" después
                    offset = -fr.time if last is None else last - fr.time
                t = fr.time + offset
                if last is not None and t <= last + 1e-3:
                    continue                                    # frame repetido en la unión
                last = t
                yield t, fr.x, fr.box


def summarize(label_cols, z, dist, rel, nw):
    up = (z > 0).mean(axis=0)
    df = pd.DataFrame(label_cols)
    for name, v in (("z_to_midplane_nm", z), ("dist_to_P_plane_nm", dist), ("rel_depth", rel), ("n_waters", nw)):
        df[name], df[name + "_sd"] = v.mean(axis=0), v.std(axis=0)
    df.insert(len(label_cols), "leaflet", np.where(up >= 0.5, "upper", "lower"))
    df.insert(len(label_cols) + 1, "frac_upper", up)
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--tpr", required=True, help=".tpr del sistema completo (con agua)")
    p.add_argument("-f", "--xtc", nargs="+", required=True, help="segmentos originales, en orden")
    p.add_argument("-n", "--ndx", required=True, help="índice del sistema completo (full.ndx)")
    p.add_argument("--protein-group", default="Protein")
    p.add_argument("--membrane-group", default="Membrane")
    p.add_argument("--ligand-group", default=None, help="grupo del ligando (opcional)")
    p.add_argument("--p-sel", default="name P", help="átomos de referencia de la membrana")
    p.add_argument("--water-sel", default="resname TIP3 and name OH2", help="oxígenos del agua (MDAnalysis)")
    p.add_argument("--cutoff-nm", type=float, default=0.35)
    p.add_argument("--equil-ns", type=float, default=0.0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--first-resid", type=int, default=1)
    p.add_argument("-o", "--output", required=True, help="CSV por residuo")
    p.add_argument("--ligand-output", default=None, help="CSV por copia de ligando")
    common.add_common_args(p)
    a = p.parse_args()

    circ = common.kink().circular_recenter_z
    u = common.load_universe(a.tpr)
    names = [a.protein_group, a.membrane_group] + ([a.ligand_group] if a.ligand_group else [])
    groups = common.read_groups(u, a.ndx, names)
    prot, memb = groups[0], groups[1]
    lig = groups[2] if a.ligand_group else None
    P, W = memb.select_atoms(a.p_sel), u.select_atoms(a.water_sel)
    if P.n_atoms < 6 or W.n_atoms == 0:
        die("Referencia de membrana '%s' (%d átomos) o agua '%s' (%d átomos) vacías."
            % (a.p_sel, P.n_atoms, a.water_sel, W.n_atoms))
    resids, res_of = common.protein_resids(prot, a.first_resid)
    nres = len(resids)
    if lig is not None:
        copy_of = common.copy_index(lig)
        ncop = copy_of.max() + 1
    info("Proteína %d residuos, %d P, %d oxígenos de agua%s."
         % (nres, P.n_atoms, W.n_atoms, ", ligando %d copias" % ncop if lig is not None else ""))

    out = {k: [] for k in ("z", "zl", "h", "hl", "nw", "nwl", "thick", "t")}
    count = 0
    for t, x, box in frames(a.xtc, u.atoms.n_atoms):
        count += 1
        if t < a.equil_ns * 1000.0 - 1e-3 or (count - 1) % a.stride:
            continue
        if np.any(np.abs(box - np.diag(np.diag(box))) > 1e-4):
            die("Caja no ortorrómbica en t = %.1f ps." % t)
        L = np.diag(box).astype(float)
        dims = np.r_[L, 90.0, 90.0, 90.0].astype(np.float32)
        x = x.astype(float)
        zp = x[P.ix, 2]
        zp_rc = circ(zp, L[2])
        shift = zp_rc[0] - zp[0]
        mid = zp_rc.mean()
        up = zp_rc > mid
        h_up, h_lo = zp_rc[up].mean() - mid, mid - zp_rc[~up].mean()
        out["thick"].append(h_up + h_lo)
        out["t"].append(t)

        def to_mid(z):
            dz = (z + shift) % L[2] - mid
            return dz - L[2] * np.round(dz / L[2])

        com = group_com(x[prot.ix], res_of, nres, prot.masses, L)
        z = to_mid(com[:, 2])
        out["z"].append(z)
        out["h"].append(np.where(z > 0, h_up, h_lo))
        out["nw"].append(waters_per_group(x[prot.ix], res_of, nres, x[W.ix], a.cutoff_nm, dims))
        if lig is not None:
            zl = to_mid(group_com(x[lig.ix], copy_of, ncop, lig.masses, L)[:, 2])
            out["zl"].append(zl)
            out["hl"].append(np.where(zl > 0, h_up, h_lo))
            out["nwl"].append(waters_per_group(x[lig.ix], copy_of, ncop, x[W.ix], a.cutoff_nm, dims))
    if not out["t"]:
        die("Ningún frame con t >= %s ns (los segmentos suman %d frames)." % (a.equil_ns, count))

    thick = np.array(out["thick"])
    info("%d frames analizados (%.1f-%.1f ns). Distancia P-P media %.2f nm."
         % (len(thick), out["t"][0] / 1000, out["t"][-1] / 1000, thick.mean()))
    if not 3.0 <= thick.mean() <= 5.0:
        warn("Distancia P-P media %.2f nm (POPC ~3.9 nm). Revisa --p-sel / la membrana." % thick.mean())
    extra = {"n_frames": len(thick), "thickness_PP_nm": float(thick.mean()),
             "window_ns": [out["t"][0] / 1000, out["t"][-1] / 1000]}

    z, h = np.array(out["z"]), np.array(out["h"])
    df = summarize({"resid": resids, "resname": prot.residues.resnames},
                   z, np.abs(z) - h, 1 - np.abs(z) / h, np.array(out["nw"]))
    common.write_csv(common.tag(df, a), a.output, a, extra)

    if a.ligand_output:
        if lig is None:
            df = pd.DataFrame(columns=["lig_copy", "lig_resname", "leaflet", "frac_upper", "z_to_midplane_nm"])
        else:
            zl, hl = np.array(out["zl"]), np.array(out["hl"])
            names_l = [lig.resnames[copy_of == c][0] for c in range(ncop)]
            df = summarize({"lig_copy": np.arange(1, ncop + 1), "lig_resname": names_l},
                           zl, np.abs(zl) - hl, 1 - np.abs(zl) / hl, np.array(out["nwl"]))
        common.write_csv(common.tag(df, a), a.ligand_output, a, extra)


if __name__ == "__main__":
    main()
