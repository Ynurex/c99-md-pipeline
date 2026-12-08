#!/usr/bin/env python3
"""
extract_structures.py — extrae de las trayectorias ORIGINALES los frames elegidos como
estructuras representativas (mínimos de los mapas de energía libre, frame más parecido a la
estructura experimental, frame de máximo kink...) y los guarda en PDB.

Entrada: --frames, CSV con una fila por estructura (lo escribe paper_figures_stats.py):
  structure_id, kind, system, replica, time_ns, ... (las demás columnas se copian al README)
Las réplicas se localizan con la hoja de muestras del pipeline (--samples; mismas reglas que
el Snakefile: path relativo a la hoja, tpr por defecto step7_1.tpr, xtc step7_1..N.xtc o
xtc_glob). El tiempo es el mismo eje continuo que usan confmap/insertion (segmentos unidos como
'gmx trjcat -settime', sin el frame repetido de cada unión), así que time_ns de los CSV
apunta exactamente al frame analizado.

Cada PDB lleva la proteína (entera y centrada en la caja), el/los ligando(s) enteros y los
lípidos (envueltos por residuo); sin agua ni iones. La proteína se renumera a la numeración de
C99 (= Aβ; alineando su secuencia con C99, como confmap.py), cadena A; ligando cadena L,
lípidos cadena M. Los REMARK dicen de qué réplica y tiempo sale. Con --exp SISTEMA=exp.pdb se
guarda además la estructura experimental sin agua ni iones, para superponerla.

Ejemplo:
  python extract_structures.py --frames results/estructuras_representativas/frames_seleccionados.csv \
      --samples test/samples_all.csv --outdir results/estructuras_representativas
"""
import argparse
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import die, info, warn  # noqa: E402
from insertion import frames  # noqa: E402
from confmap import C99_SEQ, THREE, abeta_offset  # noqa: E402

DROP = "resname TIP3 TIP3P SOL WAT HOH SOD CLA POT NA CL K MG CAL ZN"


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def read_samples(path, nseg):
    base = os.path.dirname(os.path.abspath(path))
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = {}
    for r in df.to_dict("records"):
        d = r["path"] if os.path.isabs(r["path"]) else os.path.join(base, r["path"])
        if r.get("xtc_glob"):
            xtcs = sorted(glob.glob(os.path.join(d, r["xtc_glob"])), key=natural_key)
        else:
            xtcs = [os.path.join(d, f"step7_{i}.xtc") for i in range(1, nseg + 1)]
        out[(r["system"], int(r["replica"]))] = dict(dir=d, xtcs=xtcs, tpr=os.path.join(d, r.get("tpr") or "step7_1.tpr"))
    return out


def place(u, prot):
    """Proteína entera y centrada; ligandos enteros; lípidos envueltos por residuo."""
    rest = u.atoms - prot
    prot.unwrap(compound="fragments")
    u.atoms.translate(u.dimensions[:3] / 2 - prot.center_of_geometry())
    if rest.n_atoms:
        rest.unwrap(compound="fragments")
        rest.wrap(compound="fragments")


def label(u, prot):
    """Proteína en numeración de C99 (cadena A), resto: ligando L, lípidos M. Devuelve líneas REMARK."""
    names = list(prot.residues.resnames)
    k, _ = abeta_offset(names)
    prot.residues.resids = np.arange(len(names)) + k
    odd = [f"{n}{i + k}" for i, n in enumerate(names)
           if not (1 <= i + k <= len(C99_SEQ) and THREE.get(n, "X") == C99_SEQ[i + k - 1])]
    if not hasattr(u.atoms, "chainIDs"):
        u.add_TopologyAttr("chainIDs")
    u.atoms.chainIDs = "M"
    prot.atoms.chainIDs = "A"
    lip = u.select_atoms("resname POPC POPE POPS DPPC DOPC CHL1 POPG SAPI PSM")
    (u.atoms - prot - lip).chainIDs = "L"
    rem = [f"protein chain A in C99 numbering ({names[0]}{k}-{names[-1]}{k + len(names) - 1})",
           "ligand chain L; lipids chain M"]
    if odd:
        rem.append("not C99 (tag/mutation): " + " ".join(odd))
    return rem


def write_pdb(ag, path, remarks):
    import MDAnalysis as mda
    with mda.Writer(str(path), ag.n_atoms) as w:
        w.write(ag)
    txt = Path(path).read_text().splitlines()
    txt = [l for l in txt if not l.startswith(("TITLE", "REMARK"))]
    head = [f"REMARK 250 {r}"[:80] for r in remarks]
    Path(path).write_text("\n".join(head + txt) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", required=True)
    p.add_argument("--samples", required=True)
    p.add_argument("--n-segments", type=int, default=10)
    p.add_argument("--outdir", required=True)
    p.add_argument("--exp", nargs="*", default=[], help="SISTEMA=exp.pdb")
    a = p.parse_args()
    import MDAnalysis as mda

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    fr = pd.read_csv(a.frames)
    samples = read_samples(a.samples, a.n_segments)
    files = []
    for (s, r), g in fr.groupby(["system", "replica"]):
        smp = samples.get((s, int(r)))
        if smp is None:
            die(f"{s} rep{r} no está en {a.samples}.")
        missing = [x for x in [smp["tpr"]] + smp["xtcs"] if not os.path.isfile(x)]
        if missing:
            die(f"{s} rep{r}: faltan {missing[:3]}")
        u = mda.Universe(smp["tpr"])
        keep = u.select_atoms(f"not ({DROP})")
        prot = u.select_atoms("protein")
        lab = label(u, prot)
        want = {round(float(t) * 1000.0, 3): row for t, row in zip(g.time_ns, g.to_dict("records"))}
        got = set()
        for t, x, box in frames(smp["xtcs"], u.atoms.n_atoms):
            k = round(float(t), 3)
            if k not in want:
                continue
            u.atoms.positions = np.asarray(x, float) * 10.0
            u.dimensions = np.r_[np.diag(box) * 10.0, 90.0, 90.0, 90.0]
            place(u, prot)
            row = want[k]
            name = f"{row['structure_id']}.pdb"
            rem = [f"{s} replica {int(r)}, t = {t / 1000.0:.1f} ns ({row['kind']})",
                   f"source: {os.path.relpath(smp['dir'], Path(a.samples).resolve().parent.parent)}",
                   *lab, "water and ions removed"]
            rem += [f"{c} = {row[c]}" for c in row if c.endswith(("_deg", "_kcal")) and pd.notna(row[c])]
            write_pdb(keep, out / name, rem)
            info(f"{name}: {s} rep{r} t = {t / 1000.0:.1f} ns")
            files.append(dict(row, file=name))
            got.add(k)
            if len(got) == len(want):
                break
        for k in set(want) - got:
            warn(f"{s} rep{r}: no encontré el frame t = {k / 1000.0} ns")
    for item in a.exp:
        s, pdb = item.split("=", 1)
        pdb = Path(pdb)
        if not pdb.is_file():
            warn(f"No existe {pdb}")
            continue
        u = mda.Universe(str(pdb))
        lab = label(u, u.select_atoms("protein"))
        name = f"{s}_experimental.pdb"
        write_pdb(u.select_atoms(f"not ({DROP})"), out / name,
                  [f"{s}: experimental structure ({pdb.name}) as built in the bilayer",
                   "water and ions removed",
                   *lab])
        files.append(dict(structure_id=f"{s}_experimental", kind="experimental", system=s, file=name))
    pd.DataFrame(files).to_csv(out / "estructuras.csv", index=False, float_format="%.4g")
    info(f"{len(files)} estructuras en {out}")


if __name__ == "__main__":
    main()
