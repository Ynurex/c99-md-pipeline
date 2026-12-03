#!/usr/bin/env python3
"""
check_prep.py — verificaciones de la regla prep.

  inputs : antes de GROMACS. Átomos del .tpr == átomos de cada .xtc, número de
           segmentos, índice de CHARMM-GUI dentro del sistema, resnames presentes,
           copias de ligando (y coincidencia con topol.top), caja ortorrómbica.
  outputs: después de GROMACS. Átomos de cada par .tpr/.xtc, tiempo continuo sin
           frames duplicados, duración ~ n_segments x segment_ns, numeración de la
           proteína, bicapa no partida. Escribe system_info.json.

Ejemplos:
  python check_prep.py inputs --tpr step7_1.tpr --xtc step7_{1..10}.xtc --ligand VP -o check.json
  python check_prep.py outputs --prep-dir results/C99_VP1/rep1/prep --equil-ns 100 -o system_info.json
"""
import argparse
import json
import os

import numpy as np
from MDAnalysis.lib.formats.libmdaxdr import XTCFile

import common
from common import die, info, warn


def xtc_header(path):
    """(n_atoms, caja del primer frame [nm]) sin escribir archivos de offsets."""
    with XTCFile(path) as fh:
        frame = fh.read()
        return fh.n_atoms, frame.box


def xtc_times(path):
    """Tiempos (ps) de todos los frames (lectura secuencial)."""
    times = []
    with XTCFile(path) as fh:
        for frame in fh:
            times.append(frame.time)
    return np.asarray(times, dtype=float)


def ligand_copies(u, lig):
    ag = u.select_atoms("resname %s" % lig)
    return 0 if ag.n_atoms == 0 else int(common.copy_index(ag).max() + 1)


def stage_inputs(a):
    u = common.load_universe(a.tpr)
    n = u.atoms.n_atoms
    info("%s: %d átomos." % (a.tpr, n))
    if len(a.xtc) != a.n_segments:
        die("Hay %d .xtc y n_segments = %d." % (len(a.xtc), a.n_segments))
    for x in a.xtc:
        nx, box = xtc_header(x)
        if nx != n:
            die("%s tiene %d átomos y %s tiene %d. Usa el .tpr de la producción (step7_*.tpr)."
                % (x, nx, a.tpr, n))
        if np.any(np.abs(box - np.diag(np.diag(box))) > 1e-4):
            die("Caja no ortorrómbica en %s; el split de valvas lo requiere." % x)
    info("%d segmentos con %d átomos cada uno; caja ortorrómbica." % (len(a.xtc), n))

    if a.charmm_ndx and os.path.isfile(a.charmm_ndx):
        top = max(int(idx.max()) for _, idx in common.kink().load_ndx(a.charmm_ndx) if len(idx))
        if top >= n:
            die("%s llega al átomo %d pero el sistema tiene %d." % (a.charmm_ndx, top + 1, n))
        info("%s: índice máximo (base 1) %d <= %d átomos." % (a.charmm_ndx, top + 1, n))
    else:
        warn("No se encontró el índice de CHARMM-GUI (%s); no se verifica." % a.charmm_ndx)

    prot = u.select_atoms("protein")
    memb = u.select_atoms("resname %s" % a.membrane)
    solv = u.select_atoms("resname %s" % " ".join(a.solvent))
    if prot.n_residues == 0:
        die("No hay proteína en %s." % a.tpr)
    if memb.select_atoms("name P").n_atoms < 6:
        die("No hay fósforos de resname %s (membrana)." % a.membrane)
    lig, n_copies = None, 0
    if a.ligand != "none":
        lig = u.select_atoms("resname %s" % a.ligand)
        n_copies = ligand_copies(u, a.ligand)
        if n_copies == 0:
            die("No hay átomos con resname %s (columna ligand de samples.csv)." % a.ligand)
        if a.expected_copies >= 0 and n_copies != a.expected_copies:
            die("El .tpr tiene %d copias de %s y topol.top dice %d." % (n_copies, a.ligand, a.expected_copies))
        if a.expected_copies < 0:
            warn("No pude contar %s en topol.top; uso el .tpr: %d copias." % (a.ligand, n_copies))
    classified = prot.n_atoms + memb.n_atoms + solv.n_atoms + (lig.n_atoms if lig is not None else 0)
    if classified != n:
        known = set(prot.ix) | set(memb.ix) | set(solv.ix) | (set(lig.ix) if lig is not None else set())
        other = sorted(set(u.atoms[[i for i in range(n) if i not in known]].resnames))
        warn("%d átomos no son proteína, ligando, membrana ni solvente (resnames %s); quedan "
             "fuera de nowat/dry." % (n - classified, other[:10]))
    info("Proteína: %d residuos. Membrana %s: %d. Ligando %s: %d copias."
         % (prot.n_residues, a.membrane, memb.n_residues, a.ligand, n_copies))
    with open(a.output, "w") as fh:
        json.dump({"n_atoms_full": n, "n_ligand_copies": n_copies, "warnings": common.WARNINGS}, fh, indent=2)


def stage_outputs(a):
    d = a.prep_dir
    for name, xtc in (("nowat", "nowat.xtc"), ("dry", "dry.xtc"), ("prot", "prot_eq.xtc")):
        n_tpr = common.load_universe(os.path.join(d, name + ".tpr")).atoms.n_atoms
        n_xtc, box = xtc_header(os.path.join(d, xtc))
        if n_tpr != n_xtc:
            die("%s.tpr (%d átomos) no coincide con %s (%d)." % (name, n_tpr, xtc, n_xtc))
        info("%s.tpr y %s: %d átomos." % (name, xtc, n_tpr))

    t = xtc_times(os.path.join(d, "dry.xtc"))
    dt = np.diff(t)
    if len(t) < 2:
        die("dry.xtc tiene %d frames." % len(t))
    if np.any(dt <= 0):
        i = int(np.argmax(dt <= 0))
        die("Tiempo no creciente o frame duplicado en dry.xtc cerca de t = %.1f ps. Revisa la "
            "concatenación (trjcat -settime) y los segmentos." % t[i])
    step = float(np.median(dt))
    if np.any(np.abs(dt - step) > 0.01 * step):
        i = int(np.argmax(np.abs(dt - step) > 0.01 * step))
        die("Paso de tiempo irregular en dry.xtc: %.2f ps entre t = %.1f y %.1f ps (paso típico "
            "%.2f ps). ¿Algún segmento con otra frecuencia de escritura o un hueco?" % (dt[i], t[i], t[i + 1], step))
    dur_ns = (t[-1] - t[0]) / 1000.0
    expected = a.n_segments * a.segment_ns
    if abs(dur_ns - expected) > 0.01 * expected:
        warn("La réplica dura %.2f ns y se esperaban %.2f ns (n_segments x segment_ns). Los "
             "promedios usan %.2f - %.2f = %.2f ns." % (dur_ns, expected, dur_ns, a.equil_ns, dur_ns - a.equil_ns))
    if t[-1] / 1000.0 <= a.equil_ns:
        die("La réplica termina en %.2f ns, antes de equil_ns = %s." % (t[-1] / 1000.0, a.equil_ns))
    info("Tiempo continuo: %d frames, %.1f-%.1f ps, dt %.2f ps, %.2f ns." % (len(t), t[0], t[-1], step, dur_ns))

    t_eq = xtc_times(os.path.join(d, "prot_eq.xtc"))
    if t_eq[0] < a.equil_ns * 1000 - step:
        die("prot_eq.xtc empieza en %.1f ps, antes de equil_ns." % t_eq[0])

    # numeración: el .gro conserva los resid originales del .tpr
    pg = common.load_universe(os.path.join(d, "prot_frame0.gro"))
    gro_resids = pg.residues.resids.astype(int)
    gro_first = int(gro_resids[0])
    ours = a.first_resid + np.arange(len(gro_resids))
    if gro_first != a.first_resid:
        warn("En el .gro la proteína empieza en el resid %d y protein_first_resid = %d. Los CSV "
             "usan %d..%d (numeración elegida en config/samples.csv, distinta de la del .gro)."
             % (gro_first, a.first_resid, a.first_resid, ours[-1], ))
    elif not np.array_equal(gro_resids, ours):
        bad = int(np.argmax(gro_resids != ours))
        die("La numeración del .gro no es consecutiva (resid %d donde se esperaba %d). Los CSV numeran "
            "first_resid + índice; revisa el constructo o fija first_resid a mano." % (gro_resids[bad], ours[bad]))
    else:
        info("Numeración de la proteína = la del .gro: %d-%d." % (gro_first, ours[-1]))

    # bicapa partida en z en el frame 0 (los scripts la recentran igual, pero conviene saberlo)
    nw = common.load_universe(os.path.join(d, "nowat_frame0.gro"))
    zp = nw.select_atoms("resname %s and name P" % a.membrane).positions[:, 2]
    lz = nw.dimensions[2]
    if zp.min() < 0.1 * lz and zp.max() > 0.9 * lz:
        warn("La bicapa parece partida por PBC en z en nowat_frame0.gro (centrado en la proteína). "
             "Los análisis la recentran con circular_recenter_z; solo afecta la visualización.")

    dry = common.load_universe(os.path.join(d, "dry.tpr"))
    prot = common.read_groups(dry, os.path.join(d, "dry.ndx"), ["Protein"])[0]
    n_copies = ligand_copies(dry, a.ligand) if a.ligand != "none" else 0
    inputs = json.load(open(os.path.join(d, "check_inputs.json")))
    if n_copies != inputs["n_ligand_copies"]:
        die("dry.tpr tiene %d copias de ligando y el sistema completo %d." % (n_copies, inputs["n_ligand_copies"]))
    out = {
        "system": a.system, "replica": a.replica,
        "n_atoms_full": inputs["n_atoms_full"],
        "n_protein_residues": int(prot.n_residues),
        "protein_sequence": " ".join(prot.residues.resnames),
        "first_resid": a.first_resid, "gro_first_resid": gro_first,
        "ligand": a.ligand, "n_ligand_copies": n_copies,
        "n_frames": int(len(t)), "dt_ps": step, "t_start_ps": float(t[0]), "t_end_ps": float(t[-1]),
        "duration_ns": dur_ns, "equil_ns": a.equil_ns, "analysis_window_ns": [a.equil_ns, t[-1] / 1000.0],
        "versions": common.versions(argparse.Namespace(gmx_version_file=os.path.join(d, "gmx_version.txt"))),
        "warnings": inputs["warnings"] + common.WARNINGS,
    }
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=2)
    info("Escrito %s" % a.output)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    i = sub.add_parser("inputs", help="verificar las entradas antes de GROMACS")
    i.add_argument("--tpr", required=True)
    i.add_argument("--xtc", nargs="+", required=True, help="segmentos en orden")
    i.add_argument("--charmm-ndx", default=None, help="index.ndx de CHARMM-GUI (solo se verifica)")
    i.add_argument("--n-segments", type=int, required=True)
    i.add_argument("--ligand", default="none", help="resname del ligando o 'none'")
    i.add_argument("--expected-copies", type=int, default=-1, help="copias según topol.top (-1 = desconocido)")
    i.add_argument("--membrane", default="POPC")
    i.add_argument("--solvent", nargs="+", default=["TIP3", "SOD", "CLA", "POT"])
    i.add_argument("-o", "--output", required=True, help="json con el resultado")
    o = sub.add_parser("outputs", help="verificar las salidas de prep y escribir system_info.json")
    o.add_argument("--prep-dir", required=True)
    o.add_argument("--equil-ns", type=float, required=True)
    o.add_argument("--n-segments", type=int, required=True)
    o.add_argument("--segment-ns", type=float, required=True)
    o.add_argument("--first-resid", type=int, default=1)
    o.add_argument("--ligand", default="none")
    o.add_argument("--membrane", default="POPC")
    o.add_argument("--system", default="NA")
    o.add_argument("--replica", default="NA")
    o.add_argument("-o", "--output", required=True)
    a = p.parse_args()
    stage_inputs(a) if a.stage == "inputs" else stage_outputs(a)


if __name__ == "__main__":
    main()
