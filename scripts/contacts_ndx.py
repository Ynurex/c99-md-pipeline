#!/usr/bin/env python3
"""
contacts_ndx.py — contactos residuo-residuo entre dos grupos de un .ndx (versión vectorizada).

Idea (la misma de la versión anterior): un par (residuo de A, residuo de B) está en
contacto en un frame si algún átomo de A está a <= cutoff de algún átomo de B
(con PBC). Se cuenta en cuántos frames ocurre y se convierte a tiempo de contacto.

Cambios respecto a la versión anterior:
  * capped_distance sobre todos los átomos en cada frame (sin bucles por residuo).
  * solo cuentan los átomos de cada grupo (antes se tomaba el residuo completo).
  * se descartan los frames con t < --begin_ns; --stride opcional.
  * B se separa por copia (molécula): lig_copy = 1..n en orden de topología;
    lig_resid = residuo dentro de la copia (1 para VP o CHL1).
  * salida en formato largo; sin matplotlib.

Salidas:
  --output   pares con contacto: prot_resid, prot_resname, lig_resname, lig_copy,
             lig_resid, n_frames_contact, contact_time_ns, frac_contact
  --summary  por residuo de A: prot_resid, prot_resname, frac_contact_any (con cualquier
             copia), mean_copies_in_contact (copias en contacto por frame), contact_time_ns
  --scalars  metric, value: fracción y tiempo con algún contacto A-B, frames analizados

Ejemplo:
  python contacts_ndx.py --ndx_file dry.ndx --gro_file dry.tpr --traj_file dry.xtc \
      --group_A Protein --group_B Ligand --distance_cutoff 0.6 --begin_ns 100 \
      --output contacts_pairs.csv --summary contacts_by_residue.csv --scalars contacts_scalars.csv
"""
import argparse

import numpy as np
import pandas as pd
from MDAnalysis.lib.distances import capped_distance

import common
from common import die, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-n", "--ndx_file", required=True, help="índice de GROMACS con los dos grupos")
    p.add_argument("-s", "--gro_file", required=True, help="estructura/topología (.tpr recomendado, o .gro)")
    p.add_argument("-f", "--traj_file", required=True, help="trayectoria (.xtc/.trr)")
    p.add_argument("--group_A", required=True, help="grupo A por nombre (p. ej. Protein)")
    p.add_argument("--group_B", required=True, help="grupo B por nombre (p. ej. Ligand)")
    p.add_argument("--distance_cutoff", type=float, default=0.6, help="cutoff en nm (def. 0.6)")
    p.add_argument("--begin_ns", type=float, default=0.0, help="descartar t < begin_ns (equilibrado)")
    p.add_argument("--stride", type=int, default=1, help="1 de cada N frames")
    p.add_argument("--first-resid", type=int, default=1, help="número del primer residuo de A")
    p.add_argument("--output", default="contacts_analysis.csv", help="CSV de pares (formato largo)")
    p.add_argument("--summary", default=None, help="CSV por residuo de A")
    p.add_argument("--scalars", default=None, help="CSV con escalares")
    common.add_common_args(p)
    a = p.parse_args()

    u = common.load_universe(a.gro_file, [a.traj_file])
    A, B = common.read_groups(u, a.ndx_file, [a.group_A, a.group_B])
    if len(np.intersect1d(A.ix, B.ix)):
        die("Los grupos %s y %s comparten átomos." % (a.group_A, a.group_B))
    resids_A, resA = common.protein_resids(A, a.first_resid)
    nA = len(resids_A)
    copyB = common.copy_index(B)                                  # copia de cada átomo de B
    _, unitB = np.unique(B.resindices, return_inverse=True)        # residuo de B de cada átomo
    nB, nC = unitB.max() + 1, copyB.max() + 1
    copy_of_unit = np.zeros(nB, int)
    copy_of_unit[unitB] = copyB
    resB = B.residues
    lig_resid = np.zeros(nB, int)                                  # residuo dentro de la copia (1..)
    for c in range(nC):
        units = np.where(copy_of_unit == c)[0]
        lig_resid[units] = np.arange(1, len(units) + 1)
    info("A '%s': %d átomos, %d residuos. B '%s': %d átomos, %d residuos, %d copias."
         % (a.group_A, A.n_atoms, nA, a.group_B, B.n_atoms, nB, nC))

    cutoff = a.distance_cutoff * 10.0                              # nm -> Å (MDAnalysis)
    pair_frames = np.zeros(nA * nB, dtype=np.int64)
    any_res = np.zeros(nA, dtype=np.int64)                         # frames con contacto (cualquier copia)
    copies_res = np.zeros(nA, dtype=np.int64)                      # suma de copias en contacto
    any_AB, n_frames = 0, 0
    for ts in u.trajectory[common.frames_from(u, a.begin_ns, a.stride)]:
        n_frames += 1
        pairs = capped_distance(A.positions, B.positions, cutoff, box=ts.dimensions,
                                return_distances=False)
        if len(pairs) == 0:
            continue
        any_AB += 1
        ab = np.unique(resA[pairs[:, 0]] * nB + unitB[pairs[:, 1]])
        pair_frames[ab] += 1
        ra = ab // nB
        rc = np.unique(ra * nC + copy_of_unit[ab % nB])
        copies_res += np.bincount(rc // nC, minlength=nA)
        any_res[np.unique(ra)] += 1
    dt_ns = u.trajectory.dt * a.stride / 1000.0

    hit = np.nonzero(pair_frames)[0]
    ia, ib = hit // nB, hit % nB
    pairs_df = pd.DataFrame({
        "prot_resid": resids_A[ia], "prot_resname": A.residues.resnames[ia],
        "lig_resname": resB.resnames[ib], "lig_copy": copy_of_unit[ib] + 1, "lig_resid": lig_resid[ib],
        "n_frames_contact": pair_frames[hit], "contact_time_ns": pair_frames[hit] * dt_ns,
        "frac_contact": pair_frames[hit] / n_frames})
    extra = {"n_frames": n_frames, "dt_ns": dt_ns, "n_ligand_copies": int(nC)}
    common.write_csv(common.tag(pairs_df, a), a.output, a, extra)

    if a.summary:
        res_df = pd.DataFrame({
            "prot_resid": resids_A, "prot_resname": A.residues.resnames,
            "frac_contact_any": any_res / n_frames, "mean_copies_in_contact": copies_res / n_frames,
            "contact_time_ns": any_res * dt_ns})
        common.write_csv(common.tag(res_df, a), a.summary, a, extra)
    if a.scalars:
        sc = pd.DataFrame({"metric": ["frac_frames_any_contact", "contact_time_ns", "n_frames"],
                           "value": [any_AB / n_frames, any_AB * dt_ns, n_frames]})
        common.write_csv(common.tag(sc, a), a.scalars, a, extra)
    info("Tiempo total con contacto A-B: %.3f ns de %.3f ns analizados." % (any_AB * dt_ns, n_frames * dt_ns))


if __name__ == "__main__":
    main()
