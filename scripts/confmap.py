#!/usr/bin/env python3
"""
confmap.py — mapa conformacional de C99: inclinación de la TMD frente al ángulo YMD–Gly zipper.

Por frame (cada --dt-ns) calcula, a partir de los Cα de la proteína:

  tmd_tilt_deg            ángulo entre el eje de la TMD y la normal de la membrana,
                          plegado a 0–90° (no depende de hacia dónde apunte la hélice)
  ymd_zipper_angle_deg    ángulo (0–180°) entre el eje de la YMD (región yuxtamembrana) y el
                          eje de la región del Gly zipper. Los dos ejes van N→C:
                          ~0° = continúan en la misma dirección (hélice recta),
                          ~90° = perpendiculares, >90° = la YMD se dobla hacia atrás.
  ymd_tilt_deg            ángulo YMD–normal plegado (0–90°; ~90° = YMD tumbada en la interfase)
  zipper_tilt_deg         ángulo Gly zipper–normal plegado (0–90°)
  ymd_tmd_angle_deg       ángulo (0–180°) entre los ejes de la YMD y de la TMD completa
  ymd_linearity           s2/s1 del ajuste del eje de la YMD (≈0 recta; alto = YMD sin hélice)
  hinge_angle_deg         apertura YMD–TMD (0–180°), con los dos vectores naciendo en el inicio
                          de la TMD (vértice = centroide de los Cα de --hinge-vertex, por defecto
                          la primera vuelta de la TMD): uno a lo largo del eje de la TMD (N→C,
                          hacia la membrana) y otro hacia el centroide de los Cα de la YMD.
                          ~180° = YMD prolonga la TMD (abierta), ~90° = en L, menor = se cierra
                          sobre la TMD. Usa el centroide de la YMD, así que no exige que sea hélice.
  ymd_face_azimuth_deg    cara hacia la que está la YMD (−180–180°): giro alrededor del eje del
                          Gly zipper entre la dirección de sus glicinas (0° = cara GxxxG) y la del
                          centroide de la YMD; ±180° = cara opuesta a las glicinas.
  dist_ymd_lig_nm,        distancia mínima de cualquier átomo de la región a cualquier átomo
  dist_zipper_lig_nm      del ligando (la copia más cercana) y qué copia es (*_copy).

Ejes: SVD de los orígenes locales de HELANAL (--axis-method origins, por defecto; si la
región tiene < 6 Cα cae a SVD de los Cα) o directamente de los Cα (--axis-method ca),
con helix_axis() de c99-kink-inclinacion.py, igual que el tilt de kink_tilt.
Normal: centroide de los P de la valva superior − el de la inferior (membrane_normal del
mismo script). Cadena reconstruida con imagen mínima entre Cα consecutivos.

Numeración (--numbering):
  abeta  las regiones se dan en numeración Aβ/C99 (D1 = Asp1 de Aβ; G29, G33, G37...).
         El desfase se calcula en cada réplica alineando la secuencia de la proteína con la
         de C99 (alineamiento sin huecos, identidad >= 80 %), así que sirve con constructos
         que empiezan en otro residuo, con etiquetas (GS...) o con mutaciones puntuales.
  resid  las regiones se dan en la numeración de la proteína de los CSV (--first-resid).
Se comprueba que los residuos de --zipper-gly sean GLY; si alguno no lo es, se avisa
(p. ej. un mutante) y se sigue.

Lee los segmentos ORIGINALES con el .tpr del sistema completo (como insertion.py), así que
no necesita nowat.xtc. Tiempo como 'gmx trjcat -settime' (0, c, c, ...).

Ejemplo:
  python confmap.py -s step7_1.tpr -f step7_{1..10}.xtc -n full.ndx --ligand-group Ligand \
      --numbering abeta --ymd 16-24 --zipper-gly 29,33,37 --tmd 29-52 --dt-ns 0.1 \
      --first-resid 3 -o confmap.csv
"""
import argparse

import numpy as np
import pandas as pd
from MDAnalysis.lib.distances import distance_array

import common
from common import die, info, warn
from insertion import frames

# C99 (APP 672–770) en numeración Aβ: posición 1 = D1.
C99_SEQ = ("DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIATVIVITLVMLKKKQYTSIHHGVVEVDAAVTPEERHLSK"
           "MQQNGYENPTYKFFEQMQN")
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
         "GLY": "G", "HIS": "H", "HSD": "H", "HSE": "H", "HSP": "H", "HID": "H", "HIE": "H",
         "HIP": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
         "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def parse_range(text):
    a, b = (int(x) for x in str(text).replace(":", "-").split("-"))
    if b < a:
        die("Rango '%s' al revés." % text)
    return list(range(a, b + 1))


def abeta_offset(resnames):
    """Desfase k tal que el residuo i (0-based) de la proteína es la posición Aβ i + k."""
    seq = "".join(THREE.get(r, "X") for r in resnames)
    best = (-1.0, None, 0)
    for k in range(1 - len(seq) + 10, len(C99_SEQ) - 9):          # solapamiento >= 10
        pairs = [(seq[i], C99_SEQ[i + k - 1]) for i in range(len(seq)) if 1 <= i + k <= len(C99_SEQ)]
        ident = sum(a == b for a, b in pairs) / len(pairs)
        if ident > best[0] or (ident == best[0] and len(pairs) > best[2]):
            best = (ident, k, len(pairs))
    ident, k, n = best
    if ident < 0.8 or n < 20:
        die("La secuencia de la proteína no se alinea con C99 (mejor identidad %.0f %% en %d "
            "residuos). Usa --numbering resid." % (100 * ident, n))
    info("Numeración Aβ: residuo 1 de la proteína = Aβ %d (identidad %.0f %% en %d residuos)."
         % (k, 100 * ident, n))
    return k, ident


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--tpr", required=True, help=".tpr del sistema completo")
    p.add_argument("-f", "--xtc", nargs="+", required=True, help="segmentos originales, en orden")
    p.add_argument("-n", "--ndx", required=True, help="índice del sistema completo (full.ndx)")
    p.add_argument("--protein-group", default="Protein")
    p.add_argument("--membrane-group", default="Membrane")
    p.add_argument("--ligand-group", default=None)
    p.add_argument("--p-sel", default="name P", help="átomos de la membrana para la normal")
    p.add_argument("--numbering", choices=["abeta", "resid"], default="abeta")
    p.add_argument("--ymd", default="16-24", help="región yuxtamembrana (rango)")
    p.add_argument("--tmd", default="29-52", help="región transmembrana (rango)")
    p.add_argument("--zipper-gly", default="29,33,37",
                   help="glicinas del Gly zipper; la región del eje va de la primera a la última")
    p.add_argument("--hinge-vertex", default=None,
                   help="residuos del vértice de la bisagra (rango; por defecto los 4 primeros de la TMD)")
    p.add_argument("--axis-method", choices=["origins", "ca"], default="origins")
    p.add_argument("--dt-ns", type=float, default=0.1, help="paso entre frames analizados (ns)")
    p.add_argument("--first-resid", type=int, default=1)
    p.add_argument("-o", "--output", required=True)
    common.add_common_args(p)
    a = p.parse_args()

    K = common.kink()
    u = common.load_universe(a.tpr)
    names = [a.protein_group, a.membrane_group] + ([a.ligand_group] if a.ligand_group else [])
    groups = common.read_groups(u, a.ndx, names)
    prot, P = groups[0], groups[1].select_atoms(a.p_sel)
    if P.n_atoms < 6:
        die("Referencia de membrana '%s' con %d átomos." % (a.p_sel, P.n_atoms))
    ca = prot.select_atoms("name CA")
    resids, _ = common.protein_resids(prot, a.first_resid)
    if ca.n_atoms != len(resids):
        die("La proteína tiene %d residuos y %d CA." % (len(resids), ca.n_atoms))
    resnames = list(prot.residues.resnames)

    # --- numeración de las regiones ------------------------------------------
    gly = [int(x) for x in str(a.zipper_gly).replace(" ", "").split(",") if x]
    if len(gly) < 2:
        die("--zipper-gly necesita al menos dos residuos (p. ej. 29,33,37).")
    regions_in = {"ymd": parse_range(a.ymd), "tmd": parse_range(a.tmd),
                  "zipper": list(range(min(gly), max(gly) + 1))}
    if a.numbering == "abeta":
        k, ident = abeta_offset(resnames)
        to_idx = lambda n: n - k                                   # Aβ -> índice 0-based
    else:
        k, ident = None, None
        to_idx = lambda n: n - a.first_resid
    idx = {}
    for name, nums in regions_in.items():
        ii = [to_idx(n) for n in nums]
        bad = [n for n, i in zip(nums, ii) if not 0 <= i < len(resids)]
        if bad:
            die("Región %s: los residuos %s (%s) no están en la proteína (resid %d-%d)."
                % (name, bad, a.numbering, resids[0], resids[-1]))
        if len(ii) < 4 and name != "hinge_vertex":
            die("Región %s con %d residuos (mínimo 4)." % (name, len(ii)))
        idx[name] = np.array(ii)
    if a.hinge_vertex:
        hv = parse_range(a.hinge_vertex)
        bad = [n for n in hv if not 0 <= to_idx(n) < len(resids)]
        if bad:
            die("--hinge-vertex: residuos %s fuera de la proteína." % bad)
        regions_in["hinge_vertex"] = hv
        idx["hinge_vertex"] = np.array([to_idx(n) for n in hv])
    else:
        regions_in["hinge_vertex"] = regions_in["tmd"][:4]
        idx["hinge_vertex"] = idx["tmd"][:4]
    gly_idx = [to_idx(n) for n in gly]
    for n, i in zip(gly, gly_idx):
        if not 0 <= i < len(resids):
            die("Glicina %d del zipper fuera de la proteína." % n)
        if resnames[i] != "GLY":
            warn("El residuo %d del Gly zipper (resid %d) es %s, no GLY." % (n, resids[i], resnames[i]))

    def describe(name):
        i = idx[name]
        return "%s%d-%s%d" % (resnames[i[0]], resids[i[0]], resnames[i[-1]], resids[i[-1]])

    mapping = {name: {"input": "%d-%d" % (regions_in[name][0], regions_in[name][-1]),
                      "resid": [int(resids[i]) for i in (idx[name][0], idx[name][-1])],
                      "residues": describe(name)} for name in idx}
    mapping["zipper_gly"] = [{"input": n, "resid": int(resids[i]), "resname": resnames[i]}
                             for n, i in zip(gly, gly_idx)]
    for name in ("ymd", "zipper", "tmd", "hinge_vertex"):
        info("%-6s %s (%s %s)" % (name.upper(), mapping[name]["residues"], a.numbering, mapping[name]["input"]))

    # átomos de cada región (para las distancias al ligando)
    res_ix = prot.residues
    reg_atoms = {name: sum((res_ix[i].atoms for i in idx[name][1:]), res_ix[idx[name][0]].atoms)
                 for name in ("ymd", "zipper")}
    lig, copy_of, ncop = None, None, 0
    if a.ligand_group:
        lig = groups[2]
        copy_of = common.copy_index(lig)
        ncop = int(copy_of.max()) + 1
        info("Ligando: %d copias." % ncop)

    # --- trayectoria -----------------------------------------------------------
    rows, n_read, jumps = [], 0, 0
    dt_ps = a.dt_ns * 1000.0
    for t, x, box in frames(a.xtc, u.atoms.n_atoms):
        n_read += 1
        if abs(t / dt_ps - round(t / dt_ps)) > 1e-3:
            continue
        if np.any(np.abs(box - np.diag(np.diag(box))) > 1e-4):
            die("Caja no ortorrómbica en t = %.1f ps." % t)
        L = np.diag(box).astype(float)
        x = x.astype(float)
        pos, nj = K.make_whole_chain(x[ca.ix], L)
        jumps += nj > 0
        normal, _ = K.membrane_normal(x[P.ix], L, "leaflets")
        ax = {}
        lin = {}
        for name in ("ymd", "zipper", "tmd"):
            ax[name], lin[name] = K.helix_axis(pos[idx[name]], a.axis_method, normal)
        row = [round(t / 1000.0, 6),
               K.angle_deg(ax["tmd"], normal, fold=True),
               K.angle_deg(ax["ymd"], ax["zipper"]),
               K.angle_deg(ax["ymd"], normal, fold=True),
               K.angle_deg(ax["zipper"], normal, fold=True),
               K.angle_deg(ax["ymd"], ax["tmd"]),
               lin["ymd"]]
        # bisagra YMD–TMD: vectores que nacen en el inicio de la TMD
        vtx = pos[idx["hinge_vertex"]].mean(axis=0)
        c_ymd = pos[idx["ymd"]].mean(axis=0)
        row.append(K.angle_deg(c_ymd - vtx, ax["tmd"]))
        # cara: azimut de la YMD alrededor del eje del zipper, 0° = dirección de las glicinas
        z = ax["zipper"] / np.linalg.norm(ax["zipper"])
        c_zip = pos[idx["zipper"]].mean(axis=0)
        perp = lambda v: v - np.dot(v, z) * z
        g = perp((pos[gly_idx] - c_zip).mean(axis=0))
        w = perp(c_ymd - c_zip)
        row.append(float(np.degrees(np.arctan2(np.dot(z, np.cross(g, w)), np.dot(g, w)))))
        if lig is not None:
            dims = np.r_[L, 90.0, 90.0, 90.0].astype(np.float32)
            xl = x[lig.ix]
            for name in ("ymd", "zipper"):
                d = distance_array(x[reg_atoms[name].ix], xl, box=dims).min(axis=0)
                per_copy = np.full(ncop, np.inf)
                np.minimum.at(per_copy, copy_of, d)
                c = int(np.argmin(per_copy))
                row += [per_copy[c], c + 1]
        rows.append(row)
    if not rows:
        die("Ningún frame en la rejilla de %s ns (%d frames leídos)." % (a.dt_ns, n_read))
    cols = ["time_ns", "tmd_tilt_deg", "ymd_zipper_angle_deg", "ymd_tilt_deg", "zipper_tilt_deg",
            "ymd_tmd_angle_deg", "ymd_linearity", "hinge_angle_deg", "ymd_face_azimuth_deg"]
    if lig is not None:
        cols += ["dist_ymd_lig_nm", "dist_ymd_lig_copy", "dist_zipper_lig_nm", "dist_zipper_lig_copy"]
    df = pd.DataFrame(rows, columns=cols)
    info("%d frames analizados de %d leídos (%.1f-%.1f ns); cadena reconstruida en %d frames."
         % (len(df), n_read, df.time_ns.iloc[0], df.time_ns.iloc[-1], jumps))
    extra = {"numbering": a.numbering, "abeta_offset": k, "abeta_identity": ident,
             "regions": mapping, "axis_method": a.axis_method, "dt_ns": a.dt_ns,
             "n_ligand_copies": ncop, "n_frames": int(len(df))}
    common.write_csv(common.tag(df, a), a.output, a, extra)


if __name__ == "__main__":
    main()
