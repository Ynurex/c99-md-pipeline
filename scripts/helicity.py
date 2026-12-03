#!/usr/bin/env python3
"""
helicity.py — estructura secundaria por residuo y frame (DSSP) y fracción de hélice.

Dos motores:
  --engine gmx         traduce la salida de 'gmx dssp' (GROMACS >= 2023):
                       --dat dssp.dat (una línea por frame, un carácter por residuo)
                       --num num.xvg  (de 'gmx dssp -num -tu ns'; da el tiempo de cada frame)
  --engine mdanalysis  calcula DSSP con MDAnalysis.analysis.dssp (solo H/E/-) sobre -f.

Códigos (gmx dssp) -> ss_class:
  H alpha | G 3_10 | I pi | E,B sheet | T turn | S,P,~,= y otros coil

Salidas:
  --out-frames   time_ns, resid, resname, ss_code, ss_class   (todos los frames)
  --out-residue  resid, resname, frac_alpha, frac_helix_total (H+G+I), frac_sheet, frac_turn
                 calculadas con t >= equil_ns
  --out-scalars  metric, value: helicidad global (fracción de residuos x frames)

Ejemplo:
  gmx dssp -s dry.tpr -f dry.xtc -n dry.ndx -sel Protein -hmode dssp -tu ns -o dssp.dat -num num.xvg
  python helicity.py --engine gmx --dat dssp.dat --num num.xvg -s dry.tpr -n dry.ndx \
      --group Protein --equil-ns 100 --out-frames f.csv --out-residue r.csv --out-scalars s.csv
"""
import argparse

import numpy as np
import pandas as pd

import common
from common import die, info

CLASS = {"H": "alpha", "G": "3_10", "I": "pi", "E": "sheet", "B": "sheet", "T": "turn"}


def read_gmx(dat, num):
    lines = [ln.rstrip("\n") for ln in open(dat) if ln.strip()]
    times = np.loadtxt(num, comments=("#", "@"), ndmin=2)[:, 0]
    if len(times) != len(lines):
        die("%s tiene %d frames y %s %d." % (dat, len(lines), num, len(times)))
    return times, lines


def read_mdanalysis(u, prot):
    from MDAnalysis.analysis.dssp import DSSP
    d = DSSP(prot).run()
    codes = np.asarray(d.results.dssp)                       # (frames, residuos) con H, E, -
    lines = ["".join(row) for row in codes]
    return np.asarray(d.times) / 1000.0, lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", choices=["gmx", "mdanalysis"], default="gmx")
    p.add_argument("--dat", help="dssp.dat de gmx dssp")
    p.add_argument("--num", help="num.xvg de gmx dssp -num -tu ns")
    p.add_argument("-s", "--tpr", required=True, help=".tpr (nombres y numeración de residuos)")
    p.add_argument("-f", "--xtc", help="trayectoria (solo con --engine mdanalysis)")
    p.add_argument("-n", "--ndx", required=True)
    p.add_argument("--group", default="Protein", help="grupo de la proteína en el .ndx")
    p.add_argument("--equil-ns", type=float, default=0.0)
    p.add_argument("--first-resid", type=int, default=1)
    p.add_argument("--out-frames", required=True)
    p.add_argument("--out-residue", required=True)
    p.add_argument("--out-scalars", required=True)
    common.add_common_args(p)
    a = p.parse_args()

    u = common.load_universe(a.tpr, [a.xtc] if a.engine == "mdanalysis" else None)
    prot = common.read_groups(u, a.ndx, [a.group])[0]
    resids, _ = common.protein_resids(prot, a.first_resid)
    resnames = prot.residues.resnames
    if a.engine == "gmx":
        if not (a.dat and a.num):
            die("--engine gmx necesita --dat y --num.")
        times, lines = read_gmx(a.dat, a.num)
    else:
        times, lines = read_mdanalysis(u, prot)

    lines = [ln.replace("=", "") for ln in lines]              # '=' marca cortes de cadena
    bad = {len(ln) for ln in lines} - {len(resids)}
    if bad:
        die("DSSP da %s caracteres por frame y la proteína tiene %d residuos." % (sorted(bad), len(resids)))
    codes = np.array([list(ln) for ln in lines])               # (frames, residuos)
    nf, nr = codes.shape
    info("DSSP: %d frames x %d residuos (%s)." % (nf, nr, a.engine))

    frames = pd.DataFrame({"time_ns": np.repeat(np.round(times, 6), nr),
                           "resid": np.tile(resids, nf), "resname": np.tile(resnames, nf),
                           "ss_code": codes.ravel()})
    frames["ss_class"] = frames["ss_code"].map(CLASS).fillna("coil")
    common.write_csv(common.tag(frames, a), a.out_frames, a)

    post = times >= a.equil_ns - 1e-9
    if not post.any():
        die("No hay frames con t >= %s ns." % a.equil_ns)
    c = codes[post]
    by_res = pd.DataFrame({"resid": resids, "resname": resnames,
                           "frac_alpha": (c == "H").mean(axis=0),
                           "frac_helix_total": np.isin(c, ["H", "G", "I"]).mean(axis=0),
                           "frac_sheet": np.isin(c, ["E", "B"]).mean(axis=0),
                           "frac_turn": (c == "T").mean(axis=0)})
    extra = {"n_frames": int(post.sum()), "window_ns": [a.equil_ns, float(times[-1])]}
    common.write_csv(common.tag(by_res, a), a.out_residue, a, extra)
    sc = pd.DataFrame({"metric": ["frac_alpha_global", "frac_helix_total_global"],
                       "value": [(c == "H").mean(), np.isin(c, ["H", "G", "I"]).mean()]})
    common.write_csv(common.tag(sc, a), a.out_scalars, a, extra)


if __name__ == "__main__":
    main()
