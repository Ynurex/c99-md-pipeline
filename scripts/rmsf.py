#!/usr/bin/env python3
"""
rmsf.py — RMSF de los C-alfa por residuo tras alinear sobre la estructura representativa.

  1. alinea cada frame de -f sobre --ref usando el backbone (N CA C O)
  2. RMSF de los CA respecto a su posición media (MDAnalysis.analysis.rms.RMSF)

Salida: resid, resname, rmsf_nm

Ejemplo:
  python rmsf.py -s prot.tpr -f prot_eq.xtc --ref representative.pdb -o rmsf.csv
"""
import argparse
import warnings

import pandas as pd
from MDAnalysis.analysis import align, rms

import common
from common import die, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--tpr", required=True, help=".tpr solo de proteína")
    p.add_argument("-f", "--xtc", required=True, help="trayectoria solo de proteína (ya sin equilibrado)")
    p.add_argument("--ref", required=True, help="estructura de referencia (representative.pdb)")
    p.add_argument("--first-resid", type=int, default=1)
    p.add_argument("-o", "--output", required=True)
    common.add_common_args(p)
    a = p.parse_args()

    u = common.load_universe(a.tpr, [a.xtc])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = common.load_universe(a.ref)
    bb, bb_ref = u.select_atoms("backbone"), ref.select_atoms("backbone")
    if bb.n_atoms == 0 or bb.n_atoms != bb_ref.n_atoms:
        die("Backbone con %d átomos en la trayectoria y %d en la referencia." % (bb.n_atoms, bb_ref.n_atoms))
    if list(bb.names) != list(bb_ref.names):
        die("Los átomos del backbone no coinciden en orden con la referencia.")
    align.AlignTraj(u, ref, select="backbone", in_memory=True).run()
    ca = u.select_atoms("name CA")
    if ca.n_residues != u.atoms.n_residues or ca.n_atoms != ca.n_residues:
        die("Se esperaba exactamente un CA por residuo (%d CA, %d residuos)." % (ca.n_atoms, u.atoms.n_residues))
    r = rms.RMSF(ca).run()
    resids, _ = common.protein_resids(u.atoms, a.first_resid)
    df = pd.DataFrame({"resid": resids, "resname": ca.resnames, "rmsf_nm": r.results.rmsf / 10.0})
    common.write_csv(common.tag(df, a), a.output, a, {"n_frames": u.trajectory.n_frames})
    info("RMSF medio %.3f nm (%d frames)." % (df.rmsf_nm.mean(), u.trajectory.n_frames))


if __name__ == "__main__":
    main()
