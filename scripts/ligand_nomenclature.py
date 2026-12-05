#!/usr/bin/env python3
"""
ligand_nomenclature.py — etiqueta los átomos pesados de un ligando con una nomenclatura química.

  tetrapirrol  (porfirinas, clorinas, benzoporfirinas como la verteporfina): numeración IUPAC
               de tetrapirroles (Moss 1987): C1–C20 del macrociclo, N21–N24, mesos C5/C10/C15/C20,
               y los sustituyentes con el localizador del carbono del núcleo al que se unen y un
               superíndice con la distancia en enlaces (p. ej. C13¹, C13², C13³ del propionato
               en 13). Anillo A = el pirrol con un anillo fusionado (el ciclohexadieno de la
               benzoporfirina, aducto Diels-Alder); si no hay, el que tenga menos sustituyentes.
               Anillo B = vecino de A con sustituyentes más pequeños (metilo + vinilo); D = el otro
               vecino (propionato), C = el opuesto. Oxígenos: =O carbonilo, –O– éster/éter, OH.
  esteroide    colesterol (CHL/CHL1 de CHARMM, que ya usa la numeración de los esteroides):
               C1–C27 y O3, agrupados en anillos A–D, metilos angulares y cadena lateral.
  nombres      cualquier otro ligando: el nombre del átomo en la topología.

Se usa desde residence.py; también se puede correr solo para ver la tabla:
  python ligand_nomenclature.py -s step7_1.tpr --resname LIG

Visualización en ChimeraX (--chimerax-dir DIR --prefix NOMBRE), escribe en DIR:
  NOMBRE.pdb          una copia del ligando (coordenadas del .tpr, molécula entera)
  NOMBRE.defattr            atributo de átomo lig_group (anillo_A, sust_A, meso...)
  NOMBRE_etiquetas.defattr  lig_label (C13³, N21...)
  NOMBRE_grupo_id.defattr   lig_group_id (entero, para `color byattribute`)
                            (ChimeraX lee un atributo por archivo; los H llevan el valor de su pesado)
  NOMBRE.cxc          script: abre los dos archivos, colorea por grupo y rotula los pesados
                      (en ChimeraX: open NOMBRE.cxc)
"""
import argparse
from collections import deque

import numpy as np
import pandas as pd

SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def heavy(atom):
    el = (getattr(atom, "element", "") or "").strip().upper()
    if el:
        return el != "H"
    return not atom.name.upper().startswith("H") and atom.mass > 1.5


def element(atom):
    el = (getattr(atom, "element", "") or "").strip()
    if el:
        return el.capitalize()
    return "".join(c for c in atom.name if c.isalpha())[:1].upper()


def mol_graph(res):
    """Grafo de átomos pesados de una molécula (índices locales) + H unidos a cada pesado."""
    atoms = list(res.atoms)
    loc = {a.index: i for i, a in enumerate(atoms)}
    H = [i for i, a in enumerate(atoms) if heavy(a)]
    adj = {i: set() for i in H}
    hyd = {i: [] for i in H}
    for b in res.atoms.bonds:
        i, j = (loc.get(x.index) for x in b.atoms)
        if i is None or j is None:
            continue
        if i in adj and j in adj:
            adj[i].add(j); adj[j].add(i)
        elif i in adj:
            hyd[i].append(j)
        elif j in adj:
            hyd[j].append(i)
    return atoms, adj, hyd


def rings_of_size(adj, n):
    """Ciclos simples de n átomos (como frozensets)."""
    out = set()
    for s in adj:
        stack = [(s, [s])]
        while stack:
            v, path = stack.pop()
            for w in adj[v]:
                if w == s and len(path) == n:
                    out.add(frozenset(path))
                elif w not in path and len(path) < n and w > s:
                    stack.append((w, path + [w]))
    return out


def bfs(adj, src, allowed):
    d = {src: 0}
    q = deque([src])
    while q:
        v = q.popleft()
        for w in adj[v]:
            if w in allowed and w not in d:
                d[w] = d[v] + 1
                q.append(w)
    return d


def oxygen_label(i, atoms, adj, hyd):
    if len(adj[i]) >= 2:
        return "–O–"
    return "OH" if hyd[i] else "=O"


def tetrapyrrole(atoms, adj, hyd):
    """Devuelve {índice: (localizador, grupo, orden)} o None si no es un tetrapirrol."""
    el = {i: element(atoms[i]) for i in adj}
    pyr = [r for r in rings_of_size(adj, 5) if sum(el[i] == "N" for i in r) == 1]
    if len(pyr) != 4:
        return None
    rings = []
    for r in pyr:
        n = next(i for i in r if el[i] == "N")
        alpha = [i for i in adj[n] if i in r]
        beta = [i for i in r if i != n and i not in alpha]
        rings.append(dict(atoms=r, N=n, alpha=alpha, beta=beta))
    ring_of = {i: k for k, r in enumerate(rings) for i in r["atoms"]}
    meso = {}
    for i in adj:
        if i in ring_of:
            continue
        nb = {ring_of[j] for j in adj[i] if j in ring_of and j in rings[ring_of[j]]["alpha"]}
        if len(nb) == 2:
            meso[i] = tuple(sorted(nb))
    if len(meso) != 4:
        return None
    nbrs = {k: set() for k in range(4)}
    for a, b in meso.values():
        nbrs[a].add(b); nbrs[b].add(a)
    core = set(ring_of) | set(meso)

    def subst_size(k):
        tot = 0
        for b in rings[k]["beta"]:
            d = bfs(adj, b, set(adj) - core | {b})
            tot += len(d) - 1
        return tot

    def fused(k):
        others = set().union(*(r["atoms"] for r in rings)) - rings[k]["atoms"]
        return any(rings[k]["beta"][0] in c and rings[k]["beta"][1] in c and not (c & others)
                   for c in rings_of_size(adj, 6))
    fz = [k for k in range(4) if fused(k)]
    A = fz[0] if len(fz) == 1 else min(range(4), key=subst_size)
    B, D = sorted(nbrs[A], key=subst_size)
    C = (set(range(4)) - {A, B, D}).pop()
    order = [A, B, C, D]
    letters = dict(zip(order, "ABCD"))
    mesos = {frozenset(v): i for i, v in meso.items()}
    loc = {}
    # meso entre anillos consecutivos: A-B = 5, B-C = 10, C-D = 15, D-A = 20
    for (x, y), num in zip([(A, B), (B, C), (C, D), (D, A)], (5, 10, 15, 20)):
        loc[mesos[frozenset((x, y))]] = num
    for k, base in zip(order, (1, 6, 11, 16)):
        r = rings[k]
        prev_meso = next(i for i, v in loc.items() if v == (base - 1 if base > 1 else 20))
        a1 = next(a for a in r["alpha"] if prev_meso in adj[a])
        a2 = next(a for a in r["alpha"] if a != a1)
        b1 = next(b for b in r["beta"] if a1 in adj[b])
        b2 = next(b for b in r["beta"] if b != b1)
        loc.update({a1: base, b1: base + 1, b2: base + 2, a2: base + 3})
        loc[r["N"]] = 21 + order.index(k)
    lab = {}
    for i, n in loc.items():
        if n >= 21:
            lab[i] = (f"N{n}", f"anillo {letters[order[n - 21]]}", n, 0)
        elif n in (5, 10, 15, 20):
            lab[i] = (f"C{n}", "meso", n, 0)
        else:
            lab[i] = (f"C{n}", f"anillo {'ABCD'[(n - 1) // 5]}", n, 0)
    # sustituyentes: localizador del carbono β más cercano (empate -> menor), superíndice = distancia
    rest = set(adj) - core
    dist = {}
    for i, n in loc.items():
        if n >= 21:
            continue
        d = bfs(adj, i, rest | {i})
        for j, dj in d.items():
            if j != i and (j not in dist or (dj, n) < dist[j]):
                dist[j] = (dj, n)
    used = {}
    for j in rest:
        if j not in dist:
            continue
        dj, n = dist[j]
        e = el[j]
        txt = f"{e}{n}{str(dj).translate(SUP)}"
        if e == "O":
            txt = f"O{n}{str(dj).translate(SUP)}({oxygen_label(j, atoms, adj, hyd)})"
        used[txt] = used.get(txt, 0) + 1
        if used[txt] > 1:
            txt += "'" * (used[txt] - 1)
        ring = "ABCD"[(n - 1) // 5]
        lab[j] = (txt, f"sust. {ring}", n, dj)
    for j in rest - set(lab):
        lab[j] = (atoms[j].name, "otros", 99, 0)
    return lab


STEROID = {"anillo A": {"C1", "C2", "C3", "C4", "C5", "C10", "O3"},
           "anillo B": {"C6", "C7", "C8", "C9"},
           "anillo C": {"C11", "C12", "C13", "C14"},
           "anillo D": {"C15", "C16", "C17"},
           "metilos 18/19": {"C18", "C19"},
           "cadena lateral": {f"C{i}" for i in range(20, 28)}}


def steroid(atoms, adj):
    names = {atoms[i].name for i in adj}
    if not {"C3", "O3", "C17", "C18", "C19", "C27"} <= names:
        return None
    lab = {}
    for i in adj:
        n = atoms[i].name
        g = next((k for k, v in STEROID.items() if n in v), "otros")
        num = int("".join(c for c in n if c.isdigit()) or 99)
        lab[i] = (n, g, num, 0)
    return lab


GROUP_ORDER = ["anillo A", "sust. A", "anillo B", "sust. B", "meso", "anillo C", "sust. C",
               "anillo D", "sust. D", "metilos 18/19", "cadena lateral", "otros"]


def label_ligand(res):
    """DataFrame por átomo (todos, H incluidos) de UNA molécula: name, heavy_name (pesado al que
    pertenece), label, group, order, scheme. Los H heredan la etiqueta de su átomo pesado."""
    atoms, adj, hyd = mol_graph(res)
    lab, scheme = tetrapyrrole(atoms, adj, hyd), "tetrapirrol (IUPAC)"
    if lab is None:
        lab, scheme = steroid(atoms, adj), "esteroide"
    if lab is None:
        lab = {i: (atoms[i].name, "átomos", k, 0) for k, i in enumerate(sorted(adj))}
        scheme = "nombres de la topología"
    owner = {}
    for i in adj:
        owner[i] = i
        for h in hyd[i]:
            owner[h] = i
    rows = []
    for k, a in enumerate(atoms):
        o = owner.get(k, k)
        txt, grp, num, sup = lab.get(o, (atoms[o].name, "otros", 99, 0))
        rows.append(dict(atom_index_in_mol=k, name=a.name, heavy_name=atoms[o].name, label=txt,
                         group=grp, locant=num, superscript=sup, is_heavy=k in adj))
    df = pd.DataFrame(rows)
    gord = {g: i for i, g in enumerate(GROUP_ORDER)}
    df["group_order"] = df.group.map(lambda g: gord.get(g, len(gord)))
    heavy_order = (df[df.is_heavy].sort_values(["group_order", "locant", "superscript", "label"])
                   .reset_index(drop=True))
    rank = {n: i for i, n in enumerate(heavy_order.heavy_name)}
    df["order"] = df.heavy_name.map(rank)
    return df, scheme


GROUP_COLORS = {"anillo_A": "#1f77b4", "sust_A": "#9ecae1", "anillo_B": "#2ca02c", "sust_B": "#a1d99b",
                "meso": "#7f7f7f", "anillo_C": "#d62728", "sust_C": "#fc9272", "anillo_D": "#9467bd",
                "sust_D": "#cbb7e3", "metilos_18_19": "#ff7f0e", "cadena_lateral": "#8c564b",
                "otros": "#bcbd22", "átomos": "#17becf"}


def chimerax_files(res, df, scheme, outdir, prefix):
    """PDB de la molécula + .defattr con la nomenclatura + .cxc que lo aplica."""
    import os
    os.makedirs(outdir, exist_ok=True)
    ag = res.atoms
    try:
        ag.unwrap(compound="fragments")          # molécula entera aunque cruce la caja
    except Exception:
        pass
    # orientación para verla de frente: plano del núcleo (anillos + mesos) en el plano XY de la
    # pantalla (ChimeraX mira a lo largo de −Z). Rotación propia (det = +1): no refleja la quiralidad.
    core = df[df.is_heavy & df.group.str.startswith(("anillo", "meso"))].atom_index_in_mol.values
    core = core if len(core) >= 3 else df[df.is_heavy].atom_index_in_mol.values
    X = ag.positions.astype(float)
    c = X[core].mean(axis=0)
    _, _, Vt = np.linalg.svd(X[core] - c)
    if np.linalg.det(Vt) < 0:
        Vt[2] *= -1
    Y = (X - c) @ Vt.T
    cen = lambda g: Y[df[df.is_heavy & (df.group == g)].atom_index_in_mol.values].mean(axis=0)
    groups = set(df.group)
    Rx = np.diag([1.0, -1.0, -1.0])                                  # 180° alrededor de X (propia)
    if {"anillo A", "anillo B", "meso"} <= groups:
        # porfirina como en los libros: A arriba a la izquierda y numeración en sentido horario
        a_, b_ = cen("anillo A"), cen("anillo B")
        if a_[0] * b_[1] - a_[1] * b_[0] > 0:                        # A->B antihorario visto desde +z
            Y = Y @ Rx
            a_ = cen("anillo A")
        th = np.radians(135) - np.arctan2(a_[1], a_[0])
    elif {"anillo A", "cadena lateral", "metilos 18/19"} <= groups:
        # esteroide: anillo A a la izquierda, cadena lateral a la derecha, metilos 18/19 (cara β) hacia el observador
        if cen("metilos 18/19")[2] < 0:
            Y = Y @ Rx
        v = cen("cadena lateral") - cen("anillo A")
        th = -np.arctan2(v[1], v[0])
    else:
        th = 0.0
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    Y = Y @ Rz.T
    if "metilos 18/19" in groups:
        # inclinar 40° alrededor de X para que los metilos (hacia el observador) se vean hacia arriba
        t = np.radians(-40)
        Y = Y @ np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]).T
    ag.positions = Y
    pdb = os.path.join(outdir, prefix + ".pdb")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ag.write(pdb)
    rn = res.resname
    grp = df.group.str.replace(" ", "_").str.replace(".", "", regex=False).str.replace("/", "_")
    gids = {g: i + 1 for i, g in enumerate(dict.fromkeys(grp[df.sort_values("order").index]))}
    spec = lambda n: f":{rn}@{n}"
    # ChimeraX lee UN atributo por archivo .defattr: un archivo por atributo
    files = [(prefix + ".defattr", "lig_group", grp, "grupo de la nomenclatura (anillo_A, sust_C, meso...)"),
             (prefix + "_etiquetas.defattr", "lig_label", df.label, "localizador de cada átomo (C13³, N21...)"),
             (prefix + "_grupo_id.defattr", "lig_group_id", grp.map(gids), "grupo como entero (color byattribute)")]
    for fname, name, vals, what in files:
        lines = [f"# {rn} ({scheme}): {name} = {what}; generado por ligand_nomenclature.py",
                 "# Sin número de modelo: se aplica a todos los modelos abiertos. Los H llevan el valor",
                 "# de su átomo pesado.",
                 f"attribute: {name}", "match mode: 1-to-1", "recipient: atoms"]
        lines += [f"\t{spec(n)}\t{v}" for n, v in zip(df.name, vals)]
        open(os.path.join(outdir, fname), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    cxc = [f"# {rn}: nomenclatura {scheme}.  En ChimeraX: open {prefix}.cxc",
           f"open {prefix}.pdb"] + [f"open {f[0]}" for f in files] + [f"style :{rn} stick"]
    for g in gids:
        cxc.append(f'color @@lig_group="{g}" {GROUP_COLORS.get(g, "#bcbd22")} target a')
    cxc += [f"label :{rn} & ~H atoms attribute lig_label height 0.35",
            "# leyenda de colores por grupo:"]
    cxc += [f"#   {g:16s} {GROUP_COLORS.get(g, '#bcbd22')}" for g in gids]
    cxc += ["# seleccionar un grupo, p. ej.:  select @@lig_group=sust_C",
            "# colorear con paleta continua:  color byattribute lig_group_id palette paired",
            "view"]
    open(os.path.join(outdir, prefix + ".cxc"), "w", encoding="utf-8").write("\n".join(cxc) + "\n")
    return {g: GROUP_COLORS.get(g, "#bcbd22") for g in gids}


def render_png(outdir, prefix, colors, title, exe="chimerax", size=1800):
    """Render de ChimeraX sin ventana ({prefix}_render.cxc, guardado para repetirlo) y PNG final
    {prefix}.png con la leyenda de grupos (matplotlib)."""
    import os
    import subprocess
    d = os.path.abspath(outdir)
    raw = os.path.join(d, prefix + "_render_raw.png")
    cxc = [f"open {os.path.join(d, prefix)}.cxc", "hide H", "set bgColor white",
           "label delete", "label ~H atoms attribute lig_label height 0.38 color black",
           "graphics silhouettes true width 1.5", "lighting soft", "view", "zoom 0.92",
           f"save {raw} width {size} height {size} supersample 3"]
    rc = os.path.join(d, prefix + "_render.cxc")
    open(rc, "w", encoding="utf-8").write("# render sin ventana: chimerax --nogui --offscreen --exit --cmd 'open "
                                          + rc + "'\n" + "\n".join(cxc) + "\n")
    r = subprocess.run([exe, "--nogui", "--offscreen", "--exit", "--cmd", f"open {rc}"],
                       capture_output=True, text=True, cwd=d)
    if not os.path.isfile(raw):
        raise RuntimeError("ChimeraX no generó %s:\n%s" % (raw, (r.stdout + r.stderr)[-2000:]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    img = plt.imread(raw)
    ink = np.nonzero((img[..., :3] < 0.97).any(axis=2))              # recortar el blanco sobrante
    if len(ink[0]):
        m = 40
        img = img[max(0, ink[0].min() - m):ink[0].max() + m, max(0, ink[1].min() - m):ink[1].max() + m]
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(9, max(3.5, 9 * h / w + 1.2)))
    ax.imshow(img)
    ax.axis("off")
    ax.legend(handles=[Patch(color=c, label=g.replace("_", " ")) for g, c in colors.items()],
              loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=min(5, len(colors)), frameon=False, fontsize=10)
    ax.set_title(title, fontsize=11)
    fig.savefig(os.path.join(d, prefix + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    os.remove(raw)
    return os.path.join(d, prefix + ".png")
    return pdb


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--tpr", required=True)
    p.add_argument("--resname", required=True)
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--chimerax-dir", default=None, help="carpeta para .pdb/.defattr/.cxc de ChimeraX")
    p.add_argument("--prefix", default=None, help="nombre base de esos archivos (def. el resname)")
    p.add_argument("--render", action="store_true", help="además, PNG del render de ChimeraX (sin ventana)")
    p.add_argument("--chimerax", default="chimerax", help="ejecutable de ChimeraX")
    p.add_argument("--title", default=None, help="título del PNG")
    a = p.parse_args()
    import MDAnalysis as mda
    u = mda.Universe(a.tpr)
    res = u.select_atoms(f"resname {a.resname}").residues[0]
    df, scheme = label_ligand(res)
    print("Esquema:", scheme)
    h = df[df.is_heavy].sort_values("order")
    print(h[["name", "label", "group"]].to_string(index=False))
    if a.output:
        df.to_csv(a.output, index=False)
    if a.chimerax_dir:
        colors = chimerax_files(res, df, scheme, a.chimerax_dir, a.prefix or a.resname)
        print("ChimeraX:", a.chimerax_dir)
        if a.render:
            t = a.title or f"{a.prefix or a.resname}: nomenclatura {scheme}"
            print("PNG:", render_png(a.chimerax_dir, a.prefix or a.resname, colors, t, a.chimerax))


if __name__ == "__main__":
    main()
