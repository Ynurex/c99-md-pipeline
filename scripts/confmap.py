#!/usr/bin/env python3
"""
confmap.py — mapa conformacional (EN DISEÑO): orientación de dos regiones de la proteína
("phi" y "psi") y su distancia mínima al ligando, frame a frame.

Cada ángulo se define de una de dos formas (config.yaml, sección confmap):
  --phi-dihedral S1 S2 S3 S4  pseudo-diedro entre los COM de 4 selecciones MDAnalysis,
                              evaluadas DENTRO de la proteína y en su numeración
                              (resid = first_resid, first_resid+1, ...), p. ej.
                              "resid 17-19" "resid 20-22" "resid 23-25" "resid 26-28"
  --phi-region a-b            ángulo (0-180) entre el eje de la región (SVD de sus CA,
                              best_fit_axis de c99-kink-inclinacion.py, orientado N->C) y la
                              normal de la membrana (P superior - P inferior, membrane_normal
                              del mismo script)
Si se dan las dos, el ángulo es el pseudo-diedro y la región solo define la distancia.
Distancia: mínima entre los átomos de la región (o de la unión de las 4 selecciones) y
cada copia del ligando, con PBC.

Salida: time_ns, lig_copy, phi_deg, psi_deg, dist_phi_region_lig_nm, dist_psi_region_lig_nm
        (una fila por frame y copia; sin ligando: lig_copy = 0 y distancias vacías)

Ejemplo:
  python confmap.py -s nowat.tpr -f nowat.xtc -n nowat.ndx --phi-region 17-24 \
      --psi-region 28-40 --ligand-group Ligand -o confmap.csv
"""
import argparse

import numpy as np
import pandas as pd
from MDAnalysis.lib.distances import calc_dihedrals, distance_array

import common
from common import die, info


def build(prot, name, region, dihedral):
    """Devuelve (función ángulo(ts, normal), AtomGroup de la región para la distancia)."""
    K = common.kink()
    if dihedral:
        sels = [prot.select_atoms(s) for s in dihedral]
        for s, ag in zip(dihedral, sels):
            if ag.n_atoms == 0:
                die("confmap %s: la selección '%s' está vacía (numeración de proteína)." % (name, s))
        reg = prot.select_atoms("resid %s" % region.replace("-", ":")) if region else sum(sels[1:], sels[0])

        def angle(ts, normal):
            c = [ag.center_of_mass().reshape(1, 3) for ag in sels]
            return float(np.degrees(calc_dihedrals(*c, box=ts.dimensions))[0])
    elif region:
        reg = prot.select_atoms("resid %s" % region.replace("-", ":"))
        ca = reg.select_atoms("name CA")
        if ca.n_atoms < 4:
            die("confmap %s: la región %s tiene %d CA (mínimo 4)." % (name, region, ca.n_atoms))

        def angle(ts, normal):
            pos, _ = K.make_whole_chain(ca.positions, ts.dimensions[:3])
            axis, _ = K.best_fit_axis(pos)
            return K.angle_deg(axis, normal)
    else:
        die("confmap habilitado pero '%s' no está definido (región o 4 selecciones)." % name)
    if reg.n_atoms == 0:
        die("confmap %s: región vacía." % name)
    info("%s: %s; región para distancias %d átomos." % (name, "pseudo-diedro" if dihedral else "eje vs normal", reg.n_atoms))
    return angle, reg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--tpr", required=True, help="nowat.tpr (con membrana)")
    p.add_argument("-f", "--xtc", required=True, help="nowat.xtc")
    p.add_argument("-n", "--ndx", required=True)
    p.add_argument("--protein-group", default="Protein")
    p.add_argument("--membrane-group", default="Membrane")
    p.add_argument("--ligand-group", default=None)
    p.add_argument("--phi-region", default="")
    p.add_argument("--psi-region", default="")
    p.add_argument("--phi-dihedral", nargs=4, default=None, metavar="SEL")
    p.add_argument("--psi-dihedral", nargs=4, default=None, metavar="SEL")
    p.add_argument("--first-resid", type=int, default=1)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("-o", "--output", required=True)
    common.add_common_args(p)
    a = p.parse_args()

    K = common.kink()
    u = common.load_universe(a.tpr, [a.xtc])
    names = [a.protein_group, a.membrane_group] + ([a.ligand_group] if a.ligand_group else [])
    groups = common.read_groups(u, a.ndx, names)
    prot, P = groups[0], groups[1].select_atoms("name P")
    prot.residues.resids = common.protein_resids(prot, a.first_resid)[0]   # numeración de proteína
    phi, reg_phi = build(prot, "phi", a.phi_region, a.phi_dihedral)
    psi, reg_psi = build(prot, "psi", a.psi_region, a.psi_dihedral)
    copies = []
    if a.ligand_group:
        lig = groups[2]
        cid = common.copy_index(lig)
        copies = [lig[cid == c] for c in range(cid.max() + 1)]

    rows = []
    for ts in u.trajectory[::a.stride]:
        common.check_orthorhombic(ts.dimensions, "(frame %d)" % ts.frame)
        normal, _ = K.membrane_normal(P.positions, ts.dimensions, "leaflets")
        t, f, s = round(ts.time / 1000.0, 6), phi(ts, normal), psi(ts, normal)
        if not copies:
            rows.append((t, 0, f, s, np.nan, np.nan))
        for k, c in enumerate(copies, 1):
            d1 = distance_array(reg_phi.positions, c.positions, box=ts.dimensions).min() / 10.0
            d2 = distance_array(reg_psi.positions, c.positions, box=ts.dimensions).min() / 10.0
            rows.append((t, k, f, s, d1, d2))
    df = pd.DataFrame(rows, columns=["time_ns", "lig_copy", "phi_deg", "psi_deg",
                                     "dist_phi_region_lig_nm", "dist_psi_region_lig_nm"])
    common.write_csv(common.tag(df, a), a.output, a, {"status": "en diseño"})


if __name__ == "__main__":
    main()
