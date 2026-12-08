#!/usr/bin/env python3
"""
gbsa.py — prepara y resume un cálculo MM/GBSA con gmx_MMPBSA (descomposición por residuo).

  prepare  escribe en --workdir:
             gbsa.ndx         dos grupos: [ Receptor ] (proteína, + membrana si
                              --receptor-membrane true) y [ Ligand ] (UNA copia del ligando)
             topol_nowat.top  topol.top sin moléculas de solvente en [ molecules ] (coincide
                              con nowat.tpr) y con los #include en rutas absolutas
             mmpbsa.in        el que genera `gmx_MMPBSA --create_input gb decomp` (valores por
                              defecto de GB y de la descomposición). Solo se cambian sys_name,
                              startframe/endframe/interval (últimos --last-ns ns cada --stride
                              frames), saltcon (--salt-M), temperature (--temp-K) y
                              print_res="all" (todos los residuos, iguales en todas las
                              réplicas). Debe existir en --workdir antes de prepare.
             gbsa_setup.json  copia elegida y por qué
           Con varias copias se usa la que está en contacto con la proteína (algún átomo a
           <= --contact-cutoff-nm) en más frames DE LA VENTANA DEL GBSA (los mismos frames que
           analiza gmx_MMPBSA: últimos --last-ns ns cada --stride), leídos de nowat.xtc
           (--xtc; por defecto el .xtc junto a --tpr). Así la copia elegida está unida
           justo en los frames que se calculan (antes se elegía con contacts_pairs.csv, que
           cuenta toda la ventana de análisis y podía elegir una copia que ya se había ido).
           --ligand-copy N fija la copia. Las demás copias quedan fuera del cálculo.
  parse    lee FINAL_DECOMP_MMPBSA.dat (CSV, sección Delta), FINAL_DECOMP_MMPBSA.csv (-deo,
           por frame) y FINAL_RESULTS_MMPBSA.csv (-eo, 'Delta Energy Terms') y escribe:
             -o       resid, resname, dG_kcal_mol, dG_kcal_mol_sd, dG_kcal_mol_sem,
                      dG_kcal_mol_sem_block (solo residuos de proteína). SEM = SD/√n_frames de
                      gmx_MMPBSA; SEM por bloques = la de gmx_MMPBSA que tiene en cuenta la
                      correlación entre frames (más honesta con frames correlacionados).
             --total  metric, value, value_sd, value_sem, n_frames:
                        dG_total_kcal_mol    suma de los residuos de proteína de -o, frame a
                                             frame (media y SD de esa suma)
                        dG_complex_kcal_mol  dG del complejo completo (proteína + membrana +
                                             ligando), columna TOTAL de 'Delta Energy Terms'
                        n_heavy_atoms_ligand átomos pesados de la copia del ligando
                                             (_GMXMMPBSA_ligand.pdb)
                        ligand_efficiency_kcal_mol_HA          −dG_total / N_pesados
                        ligand_efficiency_complex_kcal_mol_HA  −dG_complex / N_pesados
                      (eficiencia de ligando: compara ligandos de distinto tamaño; mayor = mejor)

Ejemplo (lo hace la regla gbsa):
  mkdir -p gbsa && (cd gbsa && gmx_MMPBSA --create_input gb decomp)
  python gbsa.py prepare --tpr nowat.tpr --top topol.top --info system_info.json \
      --contacts contacts_pairs.csv --ligand VP --workdir gbsa/
  cd gbsa && gmx_MMPBSA -O -i mmpbsa.in -cs ../prep/nowat.tpr -ci gbsa.ndx -cg 0 1 \
      -ct ../prep/nowat.xtc -cp topol_nowat.top -o FINAL_RESULTS_MMPBSA.dat \
      -do FINAL_DECOMP_MMPBSA.dat -deo FINAL_DECOMP_MMPBSA.csv -eo FINAL_RESULTS_MMPBSA.csv -nogui
  python gbsa.py parse --workdir gbsa/ --info system_info.json -o gbsa_by_residue.csv --total gbsa_total.csv
"""
import argparse
import csv
import json
import os
import re

import numpy as np
import pandas as pd

import common
from common import die, info, warn


def write_ndx(path, groups):
    with open(path, "w") as fh:
        for name, idx in groups:
            fh.write("[ %s ]\n" % name)
            for i in range(0, len(idx), 15):
                fh.write(" ".join(str(j + 1) for j in idx[i:i + 15]) + "\n")


def normalized_copy(src, dst):
    """Copia un .itp quitando los espacios antes de las directivas (' #endif'): GROMACS los
    acepta y ParmEd (usado por gmx_MMPBSA) no. Los #include anidados pasan a rutas absolutas."""
    base = os.path.dirname(os.path.abspath(src))
    out = []
    for line in open(src):
        if line.lstrip().startswith("#"):
            line = line.lstrip()
            m = re.match(r'#include\s+"(.+)"', line)
            if m and not os.path.isabs(m.group(1)):
                line = '#include "%s"\n' % os.path.join(base, m.group(1))
        out.append(line)
    open(dst, "w").writelines(out)


def reduced_topology(top, out, solvent):
    """topol.top sin solvente en [ molecules ]; cada #include se copia normalizado a toppar/."""
    base = os.path.dirname(os.path.abspath(top))
    local = os.path.join(os.path.dirname(os.path.abspath(out)), "toppar")
    os.makedirs(local, exist_ok=True)
    inside, removed, lines = False, [], []
    for line in open(top):
        s = line.split(";")[0].strip()
        m = re.match(r'#include\s+"(.+)"', s)
        if m:
            src = m.group(1) if os.path.isabs(m.group(1)) else os.path.join(base, m.group(1))
            dst = os.path.join(local, os.path.basename(src))
            normalized_copy(src, dst)
            line = '#include "%s"\n' % dst
        if s.startswith("["):
            inside = s.replace(" ", "") == "[molecules]"
        elif inside and s and s.split()[0] in solvent:
            removed.append(s)
            continue
        lines.append(line)
    open(out, "w").writelines(lines)
    info("topol_nowat.top: quitadas %s" % removed)


def edit_input(path, values):
    """Cambia solo las claves de `values` en el mmpbsa.in por defecto; el resto queda igual."""
    if not os.path.isfile(path):
        die("Falta %s. Créalo en esa carpeta con: gmx_MMPBSA --create_input gb decomp" % path)
    todo, lines = dict(values), []
    for line in open(path):
        m = re.match(r"(\s*)(\w+)(\s*=\s*)", line)
        if m and m.group(2) in todo:
            line = "%s%s%s%s\n" % (m.group(1), m.group(2), m.group(3), todo.pop(m.group(2)))
        lines.append(line)
    if todo:
        die("%s no tiene %s. ¿Se generó con gmx_MMPBSA --create_input gb decomp?" % (path, sorted(todo)))
    open(path, "w").writelines(lines)


def read_input(path):
    """{clave: valor} de todas las variables de mmpbsa.in (para gbsa_setup.json)."""
    out = {}
    for line in open(path):
        m = re.match(r'\s*(\w+)\s*=\s*("[^"]*"|[^\s#]+)', line)
        if m:
            out[m.group(1)] = m.group(2).strip('"')
    return out


def window_contacts(a, prot, lig, copy_of, ncop, start, n):
    """Frames de la ventana del GBSA (start..n, 1-based, cada --stride) en que cada copia del
    ligando tiene algún átomo a <= --contact-cutoff-nm de algún átomo de la proteína."""
    from MDAnalysis.lib.distances import capped_distance
    xtc = a.xtc or re.sub(r"\.tpr$", ".xtc", a.tpr)
    if not os.path.isfile(xtc):
        die("No existe %s (trayectoria para elegir la copia del ligando)." % xtc)
    u = common.load_universe(a.tpr, [xtc])
    nt = u.trajectory.n_frames
    if nt != n:
        warn("%s tiene %d frames y system_info.json dice %d; se usa la misma numeración de frames que "
             "gmx_MMPBSA (startframe/endframe)." % (xtc, nt, n))
    P, L = u.atoms[prot.ix], u.atoms[lig.ix]
    counts = np.zeros(ncop, int)
    nf = 0
    for ts in u.trajectory[start - 1:min(n, nt):a.stride]:
        pairs = capped_distance(P.positions, L.positions, a.contact_cutoff_nm * 10.0, box=ts.dimensions,
                                return_distances=False)
        if len(pairs):
            counts[np.unique(copy_of[pairs[:, 1]])] += 1
        nf += 1
    info("Contactos por copia en la ventana del GBSA (%d frames): %s"
         % (nf, {i + 1: int(v) for i, v in enumerate(counts) if v}))
    return counts


def prepare(a):
    os.makedirs(a.workdir, exist_ok=True)
    nfo = json.load(open(a.info))
    u = common.load_universe(a.tpr)
    prot = u.select_atoms("protein")
    memb = u.select_atoms("resname %s" % a.membrane)
    lig = u.select_atoms("resname %s" % a.ligand)
    if lig.n_atoms == 0 or prot.n_atoms == 0:
        die("Sin proteína o sin ligando %s en %s." % (a.ligand, a.tpr))
    copy_of = common.copy_index(lig)
    ncop = copy_of.max() + 1
    n, dt = nfo["n_frames"], nfo["dt_ps"]
    n_last = int(round(a.last_ns * 1000.0 / dt))
    start = max(1, n - n_last + 1)
    window_counts = None
    if a.ligand_copy == "most_contacts" and ncop == 1:
        chosen, why = 1, "una sola copia"
    elif a.ligand_copy == "most_contacts":
        window_counts = window_contacts(a, prot, lig, copy_of, ncop, start, n)
        if window_counts.max() == 0:
            chosen = 1
            why = "ninguna copia toca la proteína en la ventana del GBSA; se usa la copia 1"
            warn(why)
        else:
            best = np.flatnonzero(window_counts == window_counts.max()) + 1
            chosen = int(best[0])
            if len(best) > 1 and a.contacts and os.path.isfile(a.contacts) and os.path.getsize(a.contacts):
                # empate: la copia con más frames de contacto en toda la ventana de análisis
                tot = pd.read_csv(a.contacts).groupby("lig_copy")["n_frames_contact"].sum()
                chosen = int(max(best, key=lambda c: tot.get(c, 0)))
            why = ("más frames con contacto (<= %s nm) en la ventana del GBSA, frames %d-%d cada %d (%s)"
                   % (a.contact_cutoff_nm, start, n, a.stride,
                      {i + 1: int(v) for i, v in enumerate(window_counts) if v})
                   + ("; empate entre %s, desempate por contacts_pairs.csv" % list(map(int, best)) if len(best) > 1 else ""))
    else:
        chosen, why = int(a.ligand_copy), "elegida en config (gbsa_ligand_copy)"
    if not 1 <= chosen <= ncop:
        die("Copia de ligando %d fuera de rango (hay %d)." % (chosen, ncop))
    receptor = prot + memb if a.receptor_membrane == "true" else prot
    ligand = lig[copy_of == chosen - 1]
    write_ndx(os.path.join(a.workdir, "gbsa.ndx"), [("Receptor", receptor.ix), ("Ligand", ligand.ix)])
    reduced_topology(a.top, os.path.join(a.workdir, "topol_nowat.top"), set(a.solvent))

    mmin = os.path.join(a.workdir, "mmpbsa.in")
    header = open(mmin).readline().strip() if os.path.isfile(mmin) else ""
    edit_input(mmin, {"sys_name": '"%s_rep%s"' % (nfo["system"], nfo["replica"]),
                      "startframe": start, "endframe": n, "interval": a.stride,
                      "saltcon": a.salt_M, "temperature": a.temp_K, "print_res": '"all"'})
    par = read_input(mmin)
    setup = {"ligand_copy": chosen, "n_copies": int(ncop), "why": why,
             "copy_selection": "contactos en la ventana del GBSA" if window_counts is not None else a.ligand_copy,
             "window_contact_frames": None if window_counts is None else
             {str(i + 1): int(v) for i, v in enumerate(window_counts)},
             "receptor": "proteína + %s" % a.membrane if a.receptor_membrane == "true" else "proteína",
             "frames": [start, n, a.stride], "window_ns": [(start - 1) * dt / 1000.0, (n - 1) * dt / 1000.0],
             "mmpbsa_in_header": header, "mmpbsa_in": par}
    json.dump(setup, open(os.path.join(a.workdir, "gbsa_setup.json"), "w"), indent=2, ensure_ascii=False)
    info("GBSA: copia %d de %d (%s); frames %d-%d cada %d; receptor %s."
         % (chosen, ncop, why, start, n, a.stride, setup["receptor"]))
    info("mmpbsa.in (%s): igb=%s, PBRadii=%s, saltcon=%s, temperature=%s, idecomp=%s."
         % (header, par.get("igb"), par.get("PBRadii"), par.get("saltcon"), par.get("temperature"), par.get("idecomp")))


def read_decomp(path):
    """Filas 'R:...'/'L:...' de la sección Delta del resumen CSV de descomposición."""
    rows, in_delta = [], False
    for r in csv.reader(open(path)):
        if r and r[0].strip().lower().startswith("delta"):
            in_delta = True
        elif in_delta and r and re.match(r"^[RL]:", r[0]):
            # TOTAL: Avg. (36), SD(Prop.) (37), SD (38), SEM(Prop.) (39), SEM (40), Block SD (41), Block SEM (42)
            rows.append((r[0], float(r[36]), float(r[38]), float(r[40]), float(r[42])))
        elif in_delta and rows and not any(x.strip() for x in r):
            break
    if not rows:
        die("No encontré filas de residuos en la sección Delta de %s." % path)
    return rows


def read_total(path):
    """Columna TOTAL por frame de la sección 'Delta Energy Terms' del CSV de energías."""
    lines = list(csv.reader(open(path)))
    for i, r in enumerate(lines):
        if r and r[0].strip().startswith("Delta Energy Terms"):
            head = lines[i + 1]
            vals = []
            for row in lines[i + 2:]:
                if not row or not row[0].strip():
                    break
                vals.append(float(row[head.index("TOTAL")]))
            return np.array(vals)
    die("No encontré 'Delta Energy Terms' en %s." % path)


def read_decomp_frames(path, keep):
    """Suma por frame de la columna TOTAL de los residuos `keep` en la sección
    DELTAS / Total Decomposition Contribution del CSV por frame (-deo)."""
    lines = list(csv.reader(open(path)))
    start = next((i for i, r in enumerate(lines) if r and r[0].strip().startswith("DELTAS")), None)
    if start is None or not lines[start + 1][0].strip().startswith("Total Decomposition"):
        die("No encontré 'DELTAS: Total Decomposition Contribution' en %s." % path)
    head = lines[start + 2]
    ifr, ires, itot = head.index("Frame #"), head.index("Residue"), head.index("TOTAL")
    per_frame, seen = {}, set()
    for row in lines[start + 3:]:
        if not row or not row[0].strip()[:1].isdigit():
            break
        if row[ires] in keep:
            per_frame[row[ifr]] = per_frame.get(row[ifr], 0.0) + float(row[itot])
            seen.add(row[ires])
    if seen != set(keep):
        die("%s: faltan residuos de proteína en los frames: %s" % (path, sorted(set(keep) - seen)[:5]))
    return np.array(list(per_frame.values()))


def heavy_atoms(pdb):
    """Átomos pesados del ligando en el .pdb que escribe gmx_MMPBSA (una copia)."""
    n = 0
    for line in open(pdb):
        if line.startswith(("ATOM", "HETATM")):
            el = line[76:78].strip() or line[12:16].strip().lstrip("0123456789")[:1]
            n += el.upper() != "H"
    if n == 0:
        die("No encontré átomos en %s." % pdb)
    return n


def parse(a):
    nfo = json.load(open(a.info))
    setup = json.load(open(os.path.join(a.workdir, "gbsa_setup.json")))
    rows = read_decomp(os.path.join(a.workdir, "FINAL_DECOMP_MMPBSA.dat"))
    skip = {nfo["ligand"], a.membrane}
    prot_rows = [r for r in rows if r[0].startswith("R:") and r[0].split(":")[2] not in skip]
    if len(prot_rows) != nfo["n_protein_residues"]:
        die("La descomposición tiene %d residuos de proteína en el receptor y el sistema %d."
            % (len(prot_rows), nfo["n_protein_residues"]))
    names = [r[0].split(":")[2] for r in prot_rows]
    if names != nfo["protein_sequence"].split():
        warn("Los nombres de residuo de gmx_MMPBSA no coinciden exactamente con la secuencia del .tpr.")
    df = pd.DataFrame({"resid": nfo["first_resid"] + np.arange(len(prot_rows)), "resname": names,
                       "dG_kcal_mol": [r[1] for r in prot_rows], "dG_kcal_mol_sd": [r[2] for r in prot_rows],
                       "dG_kcal_mol_sem": [r[3] for r in prot_rows],
                       "dG_kcal_mol_sem_block": [r[4] for r in prot_rows]})
    common.write_csv(common.tag(df, a), a.output, a, {"gbsa_setup": setup})
    # dG total = suma de los residuos de proteína (los mismos de gbsa_by_residue.csv), frame a frame
    prot = read_decomp_frames(os.path.join(a.workdir, "FINAL_DECOMP_MMPBSA.csv"), [r[0] for r in prot_rows])
    if abs(prot.mean() - df["dG_kcal_mol"].sum()) > 0.01 + 0.005 * len(prot_rows):
        warn("Suma por frame (%.3f) distinta de la suma de promedios por residuo (%.3f)."
             % (prot.mean(), df["dG_kcal_mol"].sum()))
    # dG del complejo completo (proteína + membrana + ligando), solo como referencia
    cplx = read_total(os.path.join(a.workdir, "FINAL_RESULTS_MMPBSA.csv"))
    nha = heavy_atoms(os.path.join(a.workdir, "_GMXMMPBSA_ligand.pdb"))
    sem = lambda v: v.std() / np.sqrt(len(v))
    sc = pd.DataFrame({
        "metric": ["dG_total_kcal_mol", "dG_complex_kcal_mol", "n_heavy_atoms_ligand",
                   "ligand_efficiency_kcal_mol_HA", "ligand_efficiency_complex_kcal_mol_HA"],
        "value": [prot.mean(), cplx.mean(), nha, -prot.mean() / nha, -cplx.mean() / nha],
        "value_sd": [prot.std(), cplx.std(), 0.0, prot.std() / nha, cplx.std() / nha],
        "value_sem": [sem(prot), sem(cplx), 0.0, sem(prot) / nha, sem(cplx) / nha],
        "n_frames": [len(prot), len(cplx), 0, len(prot), len(cplx)],
        "lig_copy": [setup["ligand_copy"]] * 5})
    common.write_csv(common.tag(sc, a), a.total, a, {"gbsa_setup": setup})
    info("dG total (suma de %d residuos de proteína) = %.2f +- %.2f kcal/mol (%d frames); "
         "dG complejo = %.2f +- %.2f; %d átomos pesados -> LE = %.4f kcal/mol/HA."
         % (len(prot_rows), prot.mean(), prot.std(), len(prot), cplx.mean(), cplx.std(), nha, -prot.mean() / nha))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--tpr", required=True, help="nowat.tpr")
    q.add_argument("--top", required=True, help="topol.top original de CHARMM-GUI")
    q.add_argument("--info", required=True, help="system_info.json de prep")
    q.add_argument("--contacts", default=None, help="contacts_pairs.csv (ya no se usa para elegir la copia)")
    q.add_argument("--xtc", default=None, help="nowat.xtc para elegir la copia (def.: el .xtc junto a --tpr)")
    q.add_argument("--contact-cutoff-nm", type=float, default=0.6,
                   help="corte de contacto para elegir la copia (= contact_cutoff_nm del config)")
    q.add_argument("--ligand", required=True)
    q.add_argument("--membrane", default="POPC")
    q.add_argument("--solvent", nargs="+", default=["TIP3", "SOD", "CLA", "POT"])
    q.add_argument("--receptor-membrane", choices=["true", "false", "True", "False"], default="true")
    q.add_argument("--ligand-copy", default="most_contacts", help="most_contacts o número de copia")
    q.add_argument("--last-ns", type=float, default=50.0)
    q.add_argument("--stride", type=int, default=10)
    q.add_argument("--salt-M", type=float, default=0.15, help="saltcon de &gb (M)")
    q.add_argument("--temp-K", type=float, default=310.15, help="temperature de &general (K)")
    q.add_argument("--workdir", required=True)
    r = sub.add_parser("parse")
    r.add_argument("--workdir", required=True)
    r.add_argument("--info", required=True)
    r.add_argument("--membrane", default="POPC")
    r.add_argument("-o", "--output", required=True)
    r.add_argument("--total", required=True)
    common.add_common_args(r)
    a = p.parse_args()
    if a.cmd == "prepare":
        a.receptor_membrane = a.receptor_membrane.lower()
        prepare(a)
    else:
        parse(a)


if __name__ == "__main__":
    main()
