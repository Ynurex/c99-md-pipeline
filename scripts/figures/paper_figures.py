#!/usr/bin/env python3
"""Figuras para el artículo: un PNG por gráfica (sin figuras compuestas), estilo uniforme.

Convenciones (todas centralizadas en la sección ESTILO de este archivo):
  * Numeración de C99 (= numeración de Aβ, D1 = Asp1; C99 = APP 672–770). Se obtiene
    alineando la secuencia de cada sistema con la de C99, así que no depende del resid de la
    estructura (en estas simulaciones resid 3 = Q15; los residuos 1–2 de apo son un tag GS
    que no pertenece a C99 y no aparecen).
  * Residuos rotulados en código de una letra + número (K16, G29...).
  * Cada sistema conserva su color (paleta Okabe–Ito, apta para daltonismo), su marcador y su
    etiqueta en todas las gráficas; cada tipo de análisis conserva su mapa de color en los
    heatmaps (residencia = azules, contactos = morados, probabilidad conformacional =
    amarillo-marrón, energía libre = viridis, diferencias = morado–naranja divergente).
  * Regiones de C99 (JMD/YMD, TMD y Gly zipper GxxxGxxxG) marcadas en las gráficas por residuo;
    se leen del .json de confmap (config: confmap.ymd / tmd / zipper_gly).
  * Texto de las figuras en inglés, títulos cortos; las leyendas largas van a
    leyendas_figuras.md (una por PNG), con el número de la figura antigua de results/figuras.

Uso:
  python scripts/figures/paper_figures.py --root results --out results/graficas_paper
  (--no-titles quita los títulos, --pdf guarda además un PDF vectorial de cada figura)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# ====================================================================== ESTILO
C99_SEQ = ("DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIATVIVITLVMLKKKQYTSIHHGVVEVDAAVTPEERHLSKMQQNGYENPTYKFFEQMQN")
AA1 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", HSD="H", HSE="H",
           HSP="H", HIE="H", HID="H", HIP="H", ILE="I", LEU="L", LYS="K", LYN="K", MET="M", PHE="F", PRO="P",
           SER="S", THR="T", TRP="W", TYR="Y", VAL="V", ASH="D", GLH="E")

ORDER = ["C99_apo", "C99_chol", "C99_verte_dock", "C99_verte_varias", "C99_ISO"]
# (etiqueta larga, etiqueta corta para ejes); {n} = número de copias del ligando.
# "free" = 14 copias colocadas libremente en el sistema (sin docking); el n de réplicas va en las leyendas
# del .md, no en las figuras.
LABELS = {"C99_apo": ("C99 (apo)", "Apo"),
          "C99_chol": ("C99 + CHOL", "CHOL"),
          "C99_verte_dock": ("C99 + VP (docked)", "VP\n(docked)"),
          "C99_verte_varias": ("C99 + VP (free)", "VP\n(free)"),
          "C99_ISO": ("C99 + VP-iso (free)", "VP-iso\n(free)")}
# Okabe & Ito (2008): distinguibles con deuteranopía, protanopía y tritanopía
COLORS = {"C99_apo": "#4D4D4D", "C99_chol": "#009E73", "C99_verte_dock": "#0072B2",
          "C99_verte_varias": "#D55E00", "C99_ISO": "#CC79A7"}
EXTRA_COLORS = ["#E69F00", "#56B4E9", "#F0E442"]
MARKERS = {"C99_apo": "o", "C99_chol": "s", "C99_verte_dock": "^", "C99_verte_varias": "D", "C99_ISO": "v"}
# un mapa de color por tipo de análisis (heatmaps), siempre el mismo
CMAPS = {"residence": "Blues", "contacts": "Purples", "probability": "YlOrBr", "free_energy": "viridis",
         "difference": "PuOr_r"}
SS_COLORS = {"α-helix": "#882255", "3₁₀/π-helix": "#CC6677", "β-strand": "#332288", "Turn": "#DDCC77",
             "Coil": "#DDDDDD"}                                 # Paul Tol "muted"
REGION_STYLE = {"JMD": ("#DDDDDD", "black"), "TMD": ("#7A7A7A", "white")}
LIG_GROUPS = {"anillo": "Ring", "sust.": "Subst.", "meso": "meso", "metilos 18/19": "C18/C19 methyls",
              "cadena lateral": "Side chain", "otros": "Other"}
RT = 0.0019872 * 310.15                                          # kcal/mol, T del pipeline

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "legend.frameon": False, "savefig.dpi": 600, "figure.dpi": 110,
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular", "hatch.linewidth": 0.6,
})
W1, W2 = 3.5, 7.2                                                # ancho 1 y 2 columnas (in)

# ====================================================================== argumentos y datos
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--root", default="results")
ap.add_argument("--out", default=None, help="por defecto ROOT/graficas_paper")
ap.add_argument("--no-titles", action="store_true", help="sin títulos (la leyenda va en el texto)")
ap.add_argument("--pdf", action="store_true", help="además, PDF vectorial en OUT/pdf/")
A = ap.parse_args()
ROOT = Path(A.root).resolve()
OUT = Path(A.out).resolve() if A.out else ROOT / "graficas_paper"
OUT.mkdir(parents=True, exist_ok=True)

SYSTEMS = [s for s in ORDER if (ROOT / s).is_dir()]
SYSTEMS += sorted(p.name for p in ROOT.glob("C99_*") if p.is_dir() and p.name not in SYSTEMS)
REPS = {s: sorted(int(p.name[3:]) for p in (ROOT / s).glob("rep[0-9]*") if p.is_dir()) for s in SYSTEMS}
INFO = {s: json.load(open(ROOT / s / f"rep{REPS[s][0]}" / "prep" / "system_info.json")) for s in SYSTEMS}
for i, s in enumerate(x for x in SYSTEMS if x not in COLORS):
    COLORS[s] = EXTRA_COLORS[i % len(EXTRA_COLORS)]
    MARKERS[s] = "P"
    LABELS[s] = (s, s)
NCOP = {s: int(INFO[s].get("n_ligand_copies", 0)) for s in SYSTEMS}
LIG_SYS = [s for s in SYSTEMS if NCOP[s] > 0]
MULTI_SYS = [s for s in LIG_SYS if NCOP[s] > 1]
EQ = float(INFO[SYSTEMS[0]].get("equil_ns", 100.0))
T_END = max(float(INFO[s]["duration_ns"]) for s in SYSTEMS)
WIN = f"{EQ:.0f}–{T_END:.0f} ns"
MISSING, CAPTIONS = [], []


def label(s):
    return LABELS[s][0].format(n=NCOP[s])


def short(s):
    return LABELS[s][1].format(n=NCOP[s])


def nrep(s):
    return len(REPS[s])


def label_n(s, n=None):
    return label(s)                      # el número de réplicas se da en la leyenda (leyendas_figuras.md)


def n_text(systems=None):
    """'n = 3 independent replicas per system (C99 + VP-iso: n = 1)'."""
    systems = systems or SYSTEMS
    ns = {s: nrep(s) for s in systems}
    if len(set(ns.values())) == 1:
        return f"n = {next(iter(ns.values()))} independent replicas per system"
    by = {}
    for s, n in ns.items():
        by.setdefault(n, []).append(label(s))
    return "independent replicas: " + "; ".join(f"n = {n} for {', '.join(v)}" for n, v in sorted(by.items(), reverse=True))


def read_all(rel, systems=None):
    dfs = []
    for s in systems or SYSTEMS:
        for r in REPS[s]:
            p = ROOT / s / f"rep{r}" / rel
            if not p.exists() or p.stat().st_size == 0:
                MISSING.append(f"{s}/rep{r}/{rel}")
                continue
            d = pd.read_csv(p)
            d["system"], d["replica"] = s, r
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=["system", "replica"])


# ---------------------------------------------------------------- numeración de C99
def c99_map(s):
    """resid de la estructura -> número de C99, alineando la secuencia del sistema con C99."""
    d = pd.read_csv(ROOT / s / f"rep{REPS[s][0]}" / "rmsf" / "rmsf.csv")[["resid", "resname"]]
    seq = "".join(AA1.get(x, "X") for x in d.resname)
    for k in range(len(seq)):
        i = C99_SEQ.find(seq[k:])
        if i >= 0 and len(seq) - k >= 8:
            off = i + 1 - int(d.resid.iloc[k])
            return {int(r): int(r) + off for r in d.resid.iloc[k:]}
    raise SystemExit(f"{s}: la secuencia {seq} no coincide con C99")


NUM = {s: c99_map(s) for s in SYSTEMS}
OFFSET = {s: next(iter(NUM[s].values())) - next(iter(NUM[s])) for s in SYSTEMS}
print("Numeración de C99 = resid +", {s: OFFSET[s] for s in SYSTEMS},
      "| tag sin numerar:", {s: sorted(set(pd.read_csv(ROOT / s / f'rep{REPS[s][0]}/rmsf/rmsf.csv').resid) - set(NUM[s]))
                             for s in SYSTEMS})


def rl(n):
    """Rótulo de residuo: K16."""
    return f"{C99_SEQ[int(n) - 1]}{int(n)}"


def c99(df, rc="resid"):
    """Añade la columna 'res' (número de C99) y quita los residuos que no son de C99 (tag)."""
    if df.empty:
        return df.assign(res=pd.Series(dtype=float))
    res = [NUM[s].get(int(r), np.nan) for s, r in zip(df.system, df[rc])]
    return df.assign(res=res).dropna(subset=["res"]).astype({"res": int})


# ---------------------------------------------------------------- regiones de C99
def regions():
    reg = {}
    for s in SYSTEMS:
        for j in sorted((ROOT / s).glob("rep*/confmap/confmap.json")):
            reg = json.load(open(j)).get("regions", {})
            if reg:
                break
        if reg:
            break
    rng = lambda k, d: tuple(int(x) for x in reg.get(k, {}).get("input", d).split("-"))
    gly = [int(g["input"]) for g in reg.get("zipper_gly", [])] or [29, 33, 37]
    vtx = rng("hinge_vertex", "29-32")
    return {"JMD": rng("ymd", "16-24"), "TMD": rng("tmd", "29-52")}, gly, vtx


REG, GLY, HINGE_VTX = regions()
GLY_TXT = "xxx".join(f"G{g}" for g in GLY)
REG_TXT = (f"JMD, juxtamembrane domain ({rl(REG['JMD'][0])}–{rl(REG['JMD'][1])}); TMD, transmembrane domain "
           f"({rl(REG['TMD'][0])}–{rl(REG['TMD'][1])}); triangles, glycine zipper {GLY_TXT}")


def region_track(ax, axis="x", lines=True):
    """Barras JMD/TMD y glicinas del zipper fuera del eje (arriba si axis='x', a la derecha si 'y')."""
    lo, hi = sorted(ax.get_xlim() if axis == "x" else ax.get_ylim())
    if axis == "x":
        tr = blended_transform_factory(ax.transData, ax.transAxes)
    else:
        tr = blended_transform_factory(ax.transAxes, ax.transData)
    # tamaños fijos en puntos (independientes del alto/ancho del eje)
    bb = ax.get_position()
    size_in = (bb.height * ax.figure.get_figheight()) if axis == "x" else (bb.width * ax.figure.get_figwidth())
    pt = lambda v: v / 72.0 / size_in
    base, h = 1 + pt(4), pt(9)
    # la cadena: una línea a lo largo de todo el rango de residuos, detrás de las cajas JMD/TMD
    if axis == "x":
        ax.plot([lo, hi], [base + h / 2] * 2, transform=tr, color="black", lw=1.0, clip_on=False,
                solid_capstyle="butt", zorder=2)
    else:
        ax.plot([base + h / 2] * 2, [lo, hi], transform=tr, color="black", lw=1.0, clip_on=False,
                solid_capstyle="butt", zorder=2)
    for name, (a, b) in REG.items():
        a2, b2 = max(a - 0.5, lo), min(b + 0.5, hi)
        if a2 >= b2:
            continue
        fc, tc = REGION_STYLE[name]
        if axis == "x":
            ax.add_patch(Rectangle((a2, base), b2 - a2, h, transform=tr, clip_on=False, fc=fc, ec="black",
                                   lw=0.6, zorder=3))
            ax.text((a2 + b2) / 2, base + h / 2, name, transform=tr, ha="center", va="center", fontsize=6.5,
                    color=tc, fontweight="bold", clip_on=False, zorder=4)
        else:
            ax.add_patch(Rectangle((base, a2), h, b2 - a2, transform=tr, clip_on=False, fc=fc, ec="black",
                                   lw=0.6, zorder=3))
            ax.text(base + h / 2, (a2 + b2) / 2, name, transform=tr, ha="center", va="center", fontsize=6.5,
                    color=tc, fontweight="bold", rotation=270, clip_on=False, zorder=4)
    g = [x for x in GLY if lo <= x <= hi]
    if not g:
        return
    zb = base + h + pt(3)
    if axis == "x":
        ax.plot(g, [zb] * len(g), "v", transform=tr, ms=3.5, color="black", clip_on=False)
        ax.text(np.mean([g[0], g[-1]]), zb + pt(4), f"Gly zipper {GLY_TXT}", transform=tr, ha="center",
                va="bottom", fontsize=6, clip_on=False)
        if lines:
            for x in g:
                ax.axvline(x, color="#9A9A9A", lw=0.5, ls=":", zorder=0)
    else:
        ax.plot([zb] * len(g), g, "<", transform=tr, ms=3.5, color="black", clip_on=False)
        ax.text(zb + pt(4), np.mean([g[0], g[-1]]), f"Gly zipper {GLY_TXT}", transform=tr, ha="left",
                va="center", fontsize=6, rotation=270, clip_on=False)
        if lines:
            for y in g:
                ax.axhline(y, color="#9A9A9A", lw=0.5, ls=":", zorder=0)


def residue_axis(ax, res, axis="x", fs=6):
    res = sorted(set(int(r) for r in res))
    if axis == "x":
        ax.set_xticks(res, [rl(r) for r in res], rotation=90, fontsize=fs)
        ax.set_xlim(res[0] - 0.7, res[-1] + 0.7)
        ax.set_xlabel("Residue")
    else:
        ax.set_yticks(res, [rl(r) for r in res], fontsize=fs)
        ax.set_ylim(res[-1] + 0.7, res[0] - 0.7)                  # N-terminal arriba
        ax.set_ylabel("Residue")


# ---------------------------------------------------------------- utilidades
def title(ax, t, track=False):
    if not A.no_titles:
        ax.set_title(t, pad=30 if track else 6, fontsize=9)


def save(fig, folder, name, cap, old=""):
    d = OUT / folder
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", bbox_inches="tight", pad_inches=0.03)
    if A.pdf:
        (OUT / "pdf" / folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / "pdf" / folder / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    CAPTIONS.append((f"{folder}/{name}.png", old, cap))
    print("  ->", f"{folder}/{name}.png")


def present(df, systems=None):
    return [s for s in (systems or SYSTEMS) if s in set(df.system)]


def rep_mean(df, keys, cols):
    g = df.groupby(["system"] + keys)[cols]
    out = pd.concat([g.mean().add_suffix("_mean"), g.std(ddof=1).add_suffix("_sd"),
                     df.groupby(["system"] + keys).replica.nunique().rename("n")], axis=1).reset_index()
    for c in cols:
        out[f"{c}_sem"] = out[f"{c}_sd"] / np.sqrt(out.n)
    return out


def rolling(t, y, win_ns=5.0):
    t = np.asarray(t)
    dt = np.median(np.diff(t)) if len(t) > 1 else 1.0
    return pd.Series(np.asarray(y, float)).rolling(max(1, int(round(win_ns / dt))), center=True,
                                                   min_periods=1).mean().values


def eq_shade(ax):
    ax.axvspan(0, EQ, color="#E5E5E5", lw=0, zorder=0)


def legend_out(ax, handles, where="right", **kw):
    """Leyenda fuera del área de datos (a la derecha, o debajo con where='below')."""
    if where == "below":
        return ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=kw.pop("ncol", 2),
                         fontsize=kw.pop("fontsize", 6.5), **kw)
    return ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=kw.pop("fontsize", 6.5),
                     borderaxespad=0, **kw)


def sys_handles(systems, line=True, n=True):
    return [Line2D([], [], color=COLORS[s], marker=MARKERS[s], ms=4, lw=1.2 if line else 0,
                   label=label_n(s) if n else label(s)) for s in systems]


def bar_systems(ax, tab, ylabel, systems=None, err="sd"):
    """Barra = media entre réplicas; barra de error = DE (o EE) entre réplicas; círculos = réplicas;
    rayado = una sola réplica."""
    sys_ = present(tab, systems)
    for xi, s in enumerate(sys_):
        v = tab.loc[tab.system == s, "value"].dropna().values
        e = v.std(ddof=1) / (np.sqrt(len(v)) if err == "sem" else 1) if len(v) > 1 else None
        ax.bar(xi, v.mean(), yerr=e, color=COLORS[s], width=0.65, edgecolor="black", lw=0.6,
               hatch="////" if len(v) == 1 else None, error_kw=dict(lw=0.8, capsize=3, capthick=0.8))
        jit = np.linspace(-0.13, 0.13, len(v)) if len(v) > 1 else np.zeros(1)
        ax.scatter(xi + jit, v, s=11, facecolor="white", edgecolor="black", lw=0.6, zorder=3)
    ax.set_xticks(range(len(sys_)), [short(s) for s in sys_], fontsize=6.5)
    ax.set_ylabel(ylabel)
    if (tab.value.dropna() < 0).any():
        ax.axhline(0, color="black", lw=0.6)
    ax.set_xlim(-0.6, len(sys_) - 0.4)
    return sys_


def per_residue(ax, agg, col, err="sd"):
    for s in present(agg):
        d = agg[agg.system == s].sort_values("res")
        m = d[f"{col}_mean"]
        e = d[f"{col}_{err}"].fillna(0)
        ax.plot(d.res, m, "-", marker=MARKERS[s], ms=3, lw=1.1, color=COLORS[s], mec="white", mew=0.3)
        ax.fill_between(d.res, m - e, m + e, color=COLORS[s], alpha=0.18, lw=0)


def bar_caption(what, err="SD"):
    return (f"{what} Bars show the mean over independent replicas, error bars the {err} across replicas and "
            f"open circles the individual replicas; hatched bars denote systems with a single replica. "
            f"Analysis window {WIN}; {n_text()}.")


# ====================================================================== carga
print("Sistemas:", {s: REPS[s] for s in SYSTEMS})
RMSF = c99(read_all("rmsf/rmsf.csv"))
COMMON = sorted(set.intersection(*[set(RMSF.loc[RMSF.system == s, "res"]) for s in present(RMSF)]))
RMSF = RMSF[RMSF.res.isin(COMMON)]
cm = lambda df: df[df.res.isin(COMMON)] if not df.empty else df
HEL = cm(c99(read_all("helicity/helicity_by_residue.csv")))
KT = read_all("kink_tilt/kink_tilt.csv")
KTS = read_all("kink_tilt/kink_tilt_scalars.csv")
HLN = c99(read_all("kink_tilt/kink_tilt_helanal.csv"))
INS = cm(c99(read_all("insertion/insertion_by_residue.csv")))
INSL = read_all("insertion/insertion_ligand.csv", LIG_SYS)
CON = cm(c99(read_all("contacts/contacts_by_residue.csv", LIG_SYS), "prot_resid"))
CONS = read_all("contacts/contacts_scalars.csv", LIG_SYS)
CONP = cm(c99(read_all("contacts/contacts_pairs.csv", MULTI_SYS), "prot_resid"))
GB = cm(c99(read_all("gbsa/gbsa_by_residue.csv", LIG_SYS)))
GBT = read_all("gbsa/gbsa_total.csv", LIG_SYS)
RES = cm(c99(read_all("residence/residence_by_residue.csv", LIG_SYS), "prot_resid"))
RESA = cm(c99(read_all("residence/residence_atoms.csv", LIG_SYS), "prot_resid"))
CL = read_all("cluster/cluster.csv")
CM = read_all("confmap/confmap.csv")
RES_PAR = {}
for s in LIG_SYS:
    j = next((ROOT / s).glob("rep*/residence/residence_by_residue.json"), None)
    if j:
        RES_PAR[s] = json.load(open(j))
THICK = []
for s in SYSTEMS:
    for r in REPS[s]:
        j = ROOT / s / f"rep{r}" / "insertion" / "insertion_by_residue.json"
        if j.exists():
            THICK.append(json.load(open(j)).get("thickness_PP_nm", np.nan))
HALF_PP = np.nanmean(THICK) / 2 if THICK else np.nan
print(f"Residuos comunes: {rl(COMMON[0])}–{rl(COMMON[-1])}; P–P: {2 * HALF_PP:.2f} nm; ventana {WIN}")

# orientación: lado N-terminal (primeros 8 residuos comunes) en z > 0, por réplica
if not INS.empty:
    o = INS[INS.res <= COMMON[0] + 7].groupby(["system", "replica"]).z_to_midplane_nm.mean()
    ORI = {k: 1.0 if v >= 0 else -1.0 for k, v in o.items()}
    for df in (INS, INSL):
        if not df.empty:
            df["z_or"] = df.z_to_midplane_nm * [ORI.get((s, r), 1.0) for s, r in zip(df.system, df.replica)]


def sc(df, metric):
    return df.loc[df.metric == metric, ["system", "replica", "value"]]


# ====================================================================== 01 RMSF
def fig_rmsf():
    agg = rep_mean(RMSF, ["res"], ["rmsf_nm"])
    fig, ax = plt.subplots(figsize=(W2, 2.8))
    per_residue(ax, agg, "rmsf_nm")
    residue_axis(ax, COMMON)
    ax.set_ylabel("Cα RMSF (nm)")
    ax.set_ylim(bottom=0)
    region_track(ax)
    legend_out(ax, sys_handles(present(agg)))
    title(ax, "Per-residue Cα fluctuations", track=True)
    save(fig, "01_rmsf", "01_rmsf_per_residue",
         "Per-residue Cα root-mean-square fluctuation (RMSF) of C99. Lines show the mean over replicas and shaded "
         f"bands ± 1 SD across replicas. {REG_TXT}. Analysis window {WIN}; {n_text()}.", "01")
    t = RMSF.groupby(["system", "replica"]).rmsf_nm.mean().rename("value").reset_index()
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    bar_systems(ax, t, "Mean Cα RMSF (nm)")
    title(ax, "Mean Cα RMSF")
    save(fig, "01_rmsf", "01b_rmsf_mean", bar_caption(
        f"Mean Cα RMSF over residues {rl(COMMON[0])}–{rl(COMMON[-1])} (residues common to all systems)."), "00")


# ====================================================================== 02/03/17 helicidad
def fig_helicity():
    agg = rep_mean(HEL, ["res"], ["frac_alpha", "frac_helix_total", "frac_sheet", "frac_turn"])
    fig, ax = plt.subplots(figsize=(W2, 2.8))
    per_residue(ax, agg, "frac_alpha")
    residue_axis(ax, COMMON)
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("α-helical fraction")
    region_track(ax)
    legend_out(ax, sys_handles(present(agg)))
    title(ax, "Per-residue α-helicity (DSSP)", track=True)
    save(fig, "02_helicidad", "02a_helicity_per_residue",
         "Fraction of frames in which each residue adopts α-helical conformation (DSSP). Lines show the mean over "
         f"replicas and shaded bands ± 1 SD. {REG_TXT}. Analysis window {WIN}; {n_text()}.", "02")

    t = HEL.groupby(["system", "replica"]).frac_alpha.mean().rename("value").reset_index()
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    bar_systems(ax, t, "Global α-helical fraction")
    ax.set_ylim(0, 1)
    title(ax, "Global α-helicity")
    save(fig, "02_helicidad", "02b_helicity_global", bar_caption(
        f"Global α-helical fraction of C99 residues {rl(COMMON[0])}–{rl(COMMON[-1])} (DSSP)."), "02")

    for s in present(agg):
        d = agg[agg.system == s].sort_values("res")
        a = d.frac_alpha_mean.values
        parts = {"α-helix": a, "3₁₀/π-helix": np.clip(d.frac_helix_total_mean.values - a, 0, None),
                 "β-strand": d.frac_sheet_mean.values, "Turn": d.frac_turn_mean.values}
        parts["Coil"] = np.clip(1 - sum(parts.values()), 0, None)
        fig, ax = plt.subplots(figsize=(W2, 2.4))
        bottom = np.zeros(len(d))
        for k, v in parts.items():
            ax.bar(d.res, v, bottom=bottom, width=0.9, color=SS_COLORS[k], label=k, lw=0)
            bottom += v
        residue_axis(ax, COMMON)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Fraction of frames")
        region_track(ax, lines=False)
        ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.32))
        title(ax, f"Secondary structure — {label_n(s)}", track=True)
        save(fig, "02_helicidad", f"03_secondary_structure_{s}",
             f"Per-residue secondary-structure composition of C99 in the {label(s)} system (DSSP), averaged over "
             f"{nrep(s)} replica(s). {REG_TXT}. Analysis window {WIN}.", "03")

    out = {}
    for s in SYSTEMS:
        for r in REPS[s]:
            p = ROOT / s / f"rep{r}" / "helicity" / "helicity_frames.csv"
            if p.exists():
                d = c99(pd.read_csv(p, usecols=["time_ns", "resid", "ss_class"]).assign(system=s))
                d = d[d.res.isin(COMMON)]
                out[(s, r)] = d.assign(a=d.ss_class.eq("alpha")).groupby("time_ns").a.mean()
    fig, ax = plt.subplots(figsize=(W2, 2.6))
    for s in SYSTEMS:
        cur = [(h.index.values, rolling(h.index.values, h.values)) for (ss, r), h in out.items() if ss == s]
        if not cur:
            continue
        for t, y in cur:
            ax.plot(t, y, color=COLORS[s], lw=0.4, alpha=0.35)
        t0 = cur[0][0]
        ax.plot(t0, np.mean([np.interp(t0, t, y) for t, y in cur], axis=0), color=COLORS[s], lw=1.3)
    eq_shade(ax)
    ax.set_xlim(0, T_END)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("α-helical fraction")
    legend_out(ax, sys_handles(SYSTEMS, n=True))
    title(ax, "α-helicity over time")
    save(fig, "02_helicidad", "17_helicity_vs_time",
         "Time evolution of the global α-helical fraction of C99 (5-ns running average). Thick lines: mean over "
         f"replicas; thin lines: individual replicas. Grey area: equilibration (0–{EQ:.0f} ns), excluded from the "
         f"averages. {n_text()}.", "17")


# ====================================================================== 04–07 kink / tilt
def kt_labels():
    lab = {"kink_deg": ("TMD kink angle (°)", "TMD kink angle"),
           "tilt_full_folded_deg": ("TMD tilt angle (°)", "TMD tilt"),
           "tilt_nter_folded_deg": ("N-terminal TMD segment tilt (°)", "N-terminal TMD tilt"),
           "tilt_cter_folded_deg": ("C-terminal TMD segment tilt (°)", "C-terminal TMD tilt")}
    for c in KT.columns:
        if c.startswith("bend_helanal_r"):
            r = int(c[len("bend_helanal_r"):-4])
            n = NUM[SYSTEMS[0]].get(r, r)
            lab[c] = (f"HELANAL local bend at {rl(n)} (°)", f"Local bend at {rl(n)}")
    return lab


def fig_kink_tilt():
    if KT.empty:
        return
    lab = kt_labels()
    defs = ("Kink: angle between the axes of the N- and C-terminal TMD segments (0° = straight helix); tilt: angle "
            "between a helix axis and the bilayer normal (folded to 0–90°).")
    ts_metrics = ["kink_deg", "tilt_full_folded_deg", "tilt_nter_folded_deg", "tilt_cter_folded_deg"]
    eq = KT[KT.time_ns >= EQ]
    for i, m in enumerate(ts_metrics):
        if m not in KT:
            continue
        fig, ax = plt.subplots(figsize=(W2, 2.4))
        for s in SYSTEMS:
            cur = []
            for r, d in KT[KT.system == s].groupby("replica"):
                d = d.sort_values("time_ns")
                cur.append((d.time_ns.values, rolling(d.time_ns.values, d[m].values)))
            if cur:
                t0 = cur[0][0]
                ax.plot(t0, np.mean([np.interp(t0, t, y) for t, y in cur], axis=0), color=COLORS[s], lw=1.1)
        eq_shade(ax)
        ax.set_xlim(0, T_END)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel(lab[m][0])
        legend_out(ax, sys_handles(SYSTEMS))
        title(ax, f"{lab[m][1]} over time")
        save(fig, "03_kink_tilt", f"04{'abcd'[i]}_{m.replace('_deg', '').replace('ymd', 'jmd').replace('hinge_angle', 'jmd_tmd_opening')}_vs_time",
             f"{lab[m][1]} of C99 as a function of time (5-ns running average, mean over replicas). {defs} Grey "
             f"area: equilibration (0–{EQ:.0f} ns). {n_text()}.", "04")

        fig, ax = plt.subplots(figsize=(W1, 2.6))
        bins = np.linspace(0, np.nanpercentile(eq[m], 99.5), 50)
        for s in present(eq):
            v = eq.loc[eq.system == s, m].dropna()
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.2, color=COLORS[s])
        ax.set_xlabel(lab[m][0])
        ax.set_ylabel("Probability density")
        legend_out(ax, sys_handles(present(eq), n=True))
        title(ax, f"{lab[m][1]} distribution")
        save(fig, "03_kink_tilt", f"05{'abcd'[i]}_{m.replace('_deg', '').replace('ymd', 'jmd').replace('hinge_angle', 'jmd_tmd_opening')}_distribution",
             f"Probability distribution of the {lab[m][1].lower()} of C99 (frames of all replicas pooled, {WIN}). "
             f"{defs} {n_text()}.", "05")

    for i, m in enumerate(["kink_deg", "tilt_full_folded_deg"] + [c for c in KT if c.startswith("bend_helanal_r")]):
        t = sc(KTS, m)
        if t.empty:
            continue
        fig, ax = plt.subplots(figsize=(W1, 2.6))
        bar_systems(ax, t, lab[m][0])
        title(ax, f"Mean {lab[m][1].lower()}")
        save(fig, "03_kink_tilt", f"06{'abcd'[i]}_{m.replace('_deg', '')}_mean",
             bar_caption(f"Mean {lab[m][1].lower()} of C99 per replica. {defs}"), "06")

    if not HLN.empty:
        agg = rep_mean(HLN, ["res"], ["bend_mean_deg"])
        fig, ax = plt.subplots(figsize=(W2 * 0.75, 2.6))
        per_residue(ax, agg, "bend_mean_deg")
        residue_axis(ax, agg.res.unique())
        ax.set_ylabel("Mean local bend (°)")
        region_track(ax)
        legend_out(ax, sys_handles(present(agg)))
        title(ax, "Local bending profile of the TMD (HELANAL)", track=True)
        save(fig, "03_kink_tilt", "07_helanal_bend_profile",
             "Per-residue local helix bend of the C99 TMD computed with HELANAL. Lines show the mean over replicas "
             f"and shaded bands ± 1 SD. {REG_TXT}. Analysis window {WIN}; {n_text()}.", "07")


# ====================================================================== 08/09 membrana
def p_planes(ax, axis="y"):
    if not np.isfinite(HALF_PP):
        return
    for z in (HALF_PP, -HALF_PP):
        if axis == "y":
            ax.axhline(z, color="black", lw=0.8, ls=(0, (4, 2.5)), zorder=1)
        else:
            ax.axvline(z, color="black", lw=0.8, ls=(0, (4, 2.5)), zorder=1)
    if axis == "y":
        ax.axhline(0, color="#9A9A9A", lw=0.6, zorder=0)


def fig_membrane():
    if INS.empty:
        return
    agg = rep_mean(INS, ["res"], ["z_or", "n_waters"])
    fig, ax = plt.subplots(figsize=(W2, 3.0))
    per_residue(ax, agg, "z_or")
    residue_axis(ax, COMMON)
    ax.set_ylabel("Distance from bilayer centre (nm)")
    lim = max(np.nanmax(np.abs(agg.z_or_mean)) + 0.3, HALF_PP + 0.4)
    ax.set_ylim(-lim, lim)
    p_planes(ax)
    region_track(ax)
    legend_out(ax, sys_handles(present(agg)))
    title(ax, "Membrane insertion of C99", track=True)
    save(fig, "04_membrana", "08_membrane_insertion_per_residue",
         "Position of each C99 residue (centre of mass) along the bilayer normal relative to the bilayer centre "
         "(z = 0). Each replica was oriented so that the N-terminal side lies at z > 0. Dashed lines: mean "
         f"position of the lipid phosphorus planes (P–P distance {2 * HALF_PP:.2f} nm, averaged over all systems "
         f"and replicas). Lines show the mean over replicas and shaded bands ± 1 SD. {REG_TXT}. Analysis window "
         f"{WIN}; {n_text()}.", "08")

    if not INSL.empty:
        sys_ = present(INSL)
        fig, ax = plt.subplots(figsize=(W1, 3.0))
        rng = np.random.default_rng(0)
        for i, s in enumerate(sys_):
            d = INSL[INSL.system == s]
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(d)), d.z_or, color=COLORS[s], marker=MARKERS[s], s=14,
                       edgecolor="white", lw=0.4, zorder=3)
        ax.set_xticks(range(len(sys_)), [short(s) for s in sys_], fontsize=6.5)
        ax.set_xlim(-0.6, len(sys_) - 0.4)
        ax.set_ylabel("Distance from bilayer centre (nm)")
        lim = max(np.nanmax(np.abs(INSL.z_or)) + 0.3, HALF_PP + 0.4)
        ax.set_ylim(-lim, lim)
        p_planes(ax)
        title(ax, "Ligand insertion depth")
        save(fig, "04_membrana", "08b_ligand_insertion_depth",
             "Mean position of each ligand copy along the bilayer normal (one point per copy and replica), relative "
             "to the bilayer centre; replicas oriented as in the per-residue insertion plot (N-terminal side of C99 "
             f"at z > 0). Dashed lines: phosphorus planes. Analysis window {WIN}; {n_text(sys_)}.", "08")

    fig, ax = plt.subplots(figsize=(W1, 5.6))
    for s in present(agg):
        d = agg[agg.system == s].sort_values("res")
        m, e = d.n_waters_mean, d.n_waters_sd.fillna(0)
        ax.plot(m, d.res, "-", marker=MARKERS[s], ms=3, lw=1.1, color=COLORS[s], mec="white", mew=0.3)
        ax.fill_betweenx(d.res, m - e, m + e, color=COLORS[s], alpha=0.18, lw=0)
    residue_axis(ax, COMMON, axis="y")
    ax.set_xlabel("Water molecules within 0.35 nm")
    ax.set_xlim(left=0)
    region_track(ax, axis="y")
    legend_out(ax, sys_handles(present(agg)), where="below")
    title(ax, "Per-residue hydration")
    save(fig, "04_membrana", "09_hydration_per_residue",
         "Average number of water oxygen atoms within 0.35 nm of any atom of each C99 residue. Lines show the mean "
         f"over replicas and shaded bands ± 1 SD. {REG_TXT}. Analysis window {WIN}; {n_text()}.", "09")

    t = INS.groupby(["system", "replica"]).n_waters.sum().rename("value").reset_index()
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    bar_systems(ax, t, "Water molecules around C99")
    title(ax, "Total hydration of C99")
    save(fig, "04_membrana", "09b_hydration_total", bar_caption(
        f"Sum over residues {rl(COMMON[0])}–{rl(COMMON[-1])} of the water molecules within 0.35 nm of each residue."),
        "00")


# ====================================================================== 10/11 contactos
def fig_contacts():
    if CON.empty:
        return
    agg = rep_mean(CON, ["res"], ["frac_contact_any"])
    cut = RES_PAR.get(LIG_SYS[0], {}).get("parameters", {}).get("cutoff_nm", 0.6)
    tot = sc(CONS, "frac_frames_any_contact")
    for s in present(agg):
        d = agg[agg.system == s].sort_values("res")
        fig, ax = plt.subplots(figsize=(W2, 2.4))
        ax.bar(d.res, d.frac_contact_any_mean, color=COLORS[s], width=0.75, edgecolor="black", lw=0.4,
               yerr=d.frac_contact_any_sd.fillna(0) if d.n.max() > 1 else None,
               error_kw=dict(lw=0.6, capsize=1.5))
        residue_axis(ax, COMMON)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Contact frequency")
        region_track(ax)
        f = tot.loc[tot.system == s, "value"].mean()
        title(ax, f"Ligand contacts — {label_n(s)}", track=True)
        save(fig, "05_contactos", f"10_contacts_per_residue_{s}",
             f"Fraction of frames in which each C99 residue is in contact with the ligand ({label(s)}; any heavy or "
             f"hydrogen atom within {cut} nm, any ligand copy). Bars: mean over {nrep(s)} replica(s); error bars: "
             f"SD across replicas. At least one contact is present in {100 * f:.0f}% of the frames. {REG_TXT}. "
             f"Analysis window {WIN}.", "10")

    fig, ax = plt.subplots(figsize=(W2, 2.8))
    per_residue(ax, agg, "frac_contact_any")
    residue_axis(ax, COMMON)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Contact frequency")
    region_track(ax)
    legend_out(ax, sys_handles(present(agg)))
    title(ax, "Protein–ligand contact frequency", track=True)
    save(fig, "05_contactos", "10b_contacts_per_residue_comparison",
         f"Per-residue contact frequency between C99 and the ligand (contact cut-off {cut} nm) for all ligand-bound "
         f"systems. Lines show the mean over replicas and shaded bands ± 1 SD. {REG_TXT}. Analysis window {WIN}; "
         f"{n_text(present(agg))}.", "10")

    fig, ax = plt.subplots(figsize=(W1, 2.6))
    bar_systems(ax, tot, "Fraction of frames with contact")
    ax.set_ylim(0, 1.05)
    title(ax, "Frames with protein–ligand contact")
    save(fig, "05_contactos", "10c_contact_fraction", bar_caption(
        f"Fraction of frames with at least one C99–ligand contact (cut-off {cut} nm)."), "00")

    if CONP.empty:
        return
    vmax = CONP.groupby(["system", "replica", "lig_copy", "res"]).frac_contact.sum().max()
    for s in MULTI_SYS:
        for r in REPS[s]:
            d = CONP[(CONP.system == s) & (CONP.replica == r)]
            if d.empty:
                continue
            mat = d.pivot_table(index="lig_copy", columns="res", values="frac_contact", aggfunc="sum")
            mat = mat.reindex(index=range(1, NCOP[s] + 1), columns=COMMON).fillna(0)
            fig, ax = plt.subplots(figsize=(W2, 2.6))
            im = ax.imshow(mat.values, aspect="auto", cmap=CMAPS["contacts"], vmin=0, vmax=vmax,
                           interpolation="nearest", extent=[COMMON[0] - .5, COMMON[-1] + .5, NCOP[s] + .5, .5])
            residue_axis(ax, COMMON)
            ax.set_ylabel("Ligand copy")
            ax.set_yticks(range(1, NCOP[s] + 1), [str(i) for i in range(1, NCOP[s] + 1)], fontsize=6)
            region_track(ax, lines=False)
            fig.colorbar(im, ax=ax, pad=0.01, fraction=0.04).set_label("Contact frequency")
            title(ax, f"Contacts per ligand copy — {label(s)}, replica {r}", track=True)
            save(fig, "05_contactos", f"11_contact_map_copies_{s}_rep{r}",
                 f"Contact frequency between each ligand copy and each C99 residue in replica {r} of the {label(s)} "
                 f"system (cut-off {cut} nm). Copy numbering is arbitrary and does not correspond between replicas. "
                 f"Colour scale shared by all replicas and systems. {REG_TXT}. Analysis window {WIN}.", "11")


# ====================================================================== 12/13 MM/GBSA
def fig_gbsa():
    if GB.empty:
        return
    agg = rep_mean(GB, ["res"], ["dG_kcal_mol"])
    if "dG_kcal_mol_sem_block" in GB:
        blk = GB.groupby(["system", "res"]).dG_kcal_mol_sem_block.mean().rename("blk").reset_index()
        agg = agg.merge(blk, on=["system", "res"], how="left")
        agg.loc[agg.n == 1, "dG_kcal_mol_sem"] = agg.loc[agg.n == 1, "blk"]
    sys_ = present(agg)
    sem_txt = ("Error bars: standard error of the mean across replicas (for single-replica systems, the block-"
               "averaged standard error within the trajectory reported by gmx_MMPBSA).")
    fig, ax = plt.subplots(figsize=(W2, 2.8))
    w = 0.8 / len(sys_)
    for i, s in enumerate(sys_):
        d = agg[agg.system == s].sort_values("res")
        ax.bar(d.res + (i - (len(sys_) - 1) / 2) * w, d.dG_kcal_mol_mean, width=w, color=COLORS[s],
               yerr=d.dG_kcal_mol_sem.fillna(0), error_kw=dict(lw=0.5, capsize=1), lw=0,
               hatch="////" if d.n.max() == 1 else None)
    ax.axhline(0, color="black", lw=0.6)
    residue_axis(ax, COMMON)
    ax.set_ylabel("ΔG$_{res}$ (kcal mol$^{-1}$)")
    region_track(ax)
    legend_out(ax, [Patch(color=COLORS[s], label=label(s), hatch="////" if nrep(s) == 1 else None) for s in sys_])
    title(ax, "Per-residue MM/GBSA decomposition", track=True)
    save(fig, "06_mmgbsa", "12a_gbsa_per_residue",
         "Per-residue decomposition of the MM/GBSA binding free energy between C99 and the ligand (negative values "
         f"favour binding). Bars: mean over replicas. {sem_txt} {REG_TXT}. {n_text(sys_)}.", "12")

    for k, (m, yl, tt, cap) in enumerate([
            ("dG_total_kcal_mol", "ΔG$_{bind}$ (kcal mol$^{-1}$)", "MM/GBSA binding free energy",
             "MM/GBSA binding free energy between C99 and the ligand."),
            ("ligand_efficiency_kcal_mol_HA", "LE (kcal mol$^{-1}$ per heavy atom)", "Ligand efficiency",
             "Ligand efficiency, LE = −ΔG$_{bind}$/N$_{heavy}$, which normalises the MM/GBSA binding free energy "
             "by the number of ligand heavy atoms (" + ", ".join(
                 f"{label(s).replace('C99 + ', '')}: {int(v)}" for s, v in
                 GBT[GBT.metric == 'n_heavy_atoms_ligand'].groupby('system').value.first().items()) + ").")]):
        t = sc(GBT, m)
        if t.empty:
            continue
        fig, ax = plt.subplots(figsize=(W1, 2.6))
        bar_systems(ax, t, yl, err="sem")
        title(ax, tt)
        save(fig, "06_mmgbsa", f"12{'bc'[k]}_{'dG_binding' if k == 0 else 'ligand_efficiency'}",
             bar_caption(cap, "SEM"), "12")

    for s in sys_:
        d = agg[agg.system == s].nsmallest(10, "dG_kcal_mol_mean").iloc[::-1]
        fig, ax = plt.subplots(figsize=(W1, 2.8))
        ax.barh([rl(r) for r in d.res], d.dG_kcal_mol_mean, xerr=d.dG_kcal_mol_sem.fillna(0), color=COLORS[s],
                edgecolor="black", lw=0.4, error_kw=dict(lw=0.6, capsize=2), hatch="////" if d.n.max() == 1 else None)
        ax.axvline(0, color="black", lw=0.6)
        ax.set_xlabel("ΔG$_{res}$ (kcal mol$^{-1}$)")
        title(ax, f"Top 10 residues — {label_n(s)}")
        save(fig, "06_mmgbsa", f"13_gbsa_top10_{s}",
             f"Ten C99 residues with the most favourable MM/GBSA contribution to ligand binding in the {label(s)} "
             f"system. {sem_txt} n = {nrep(s)}.", "13")


# ====================================================================== 25/26 residencia
def fig_residence():
    if RES.empty:
        return
    t0 = float(RES_PAR.get(LIG_SYS[0], {}).get("parameters", {}).get("equil_ns", EQ))
    win = T_END - t0
    rwin = f"{t0:.0f}–{T_END:.0f} ns" + (" (whole trajectory)" if t0 == 0 else "")
    r = RES.assign(rt=RES.res_time_mean_ns.where(RES.n_events > 0))
    g = r.groupby(["system", "res"])
    agg = pd.DataFrame({"rt": g.rt.mean(), "rt_sem": g.rt.std(ddof=1) / np.sqrt(g.rt.count()),
                        "occ": g.occupancy.mean(), "occ_sem": g.occupancy.std(ddof=1) / np.sqrt(g.occupancy.count())}
                       ).reset_index()
    par = RES_PAR.get(LIG_SYS[0], {})
    pp = par.get("parameters", {})
    crit = (f"A contact is defined as any ligand atom within {pp.get('cutoff_nm', 0.6)} nm of any residue atom, "
            f"sampled every {par.get('dt_ns', 0.1)} ns; interruptions ≤ {pp.get('gap_ns', 0.2)} ns do not end an "
            "event, and events of all ligand copies are pooled.")
    sys_ = present(agg)
    for k, (col, ecol, yl, tt) in enumerate([("rt", "rt_sem", "Mean residence time (ns)", "Ligand residence time"),
                                              ("occ", "occ_sem", "Occupancy (fraction of frames)", "Ligand occupancy")]):
        fig, ax = plt.subplots(figsize=(W2, 2.8))
        for s in sys_:
            d = agg[agg.system == s].sort_values("res")
            ax.plot(d.res, d[col], "-", marker=MARKERS[s], ms=3, lw=1.1, color=COLORS[s], mec="white", mew=0.3)
            e = d[ecol].fillna(0)
            ax.fill_between(d.res, (d[col] - e).clip(lower=1e-3), d[col] + e, color=COLORS[s], alpha=0.18, lw=0)
        residue_axis(ax, COMMON)
        ax.set_ylabel(yl)
        if col == "rt":
            ax.set_yscale("log")
            ax.axhline(win, color="black", lw=0.7, ls=(0, (4, 2.5)))
            ax.text(COMMON[-1] + 0.6, win, f"entire simulation ({win:.0f} ns)" if t0 == 0 else f"whole window ({win:.0f} ns)", ha="right", va="bottom", fontsize=6)
        else:
            ax.set_ylim(0, 1.02)
        region_track(ax)
        legend_out(ax, sys_handles(sys_))
        title(ax, f"{tt} per residue", track=True)
        extra = (" Mean residence time = mean duration of contact events; at the dashed line the contact lasts the "
                 "whole analysis window, so the value is a lower bound (censored event)." if col == "rt" else
                 " Occupancy = fraction of frames in which any ligand copy contacts the residue.")
        save(fig, "07_residencia", f"25{'ab'[k]}_{'residence_time' if col == 'rt' else 'occupancy'}_per_residue",
             f"{tt} per C99 residue.{extra} {crit} Lines: mean over replicas; shaded bands: ± SEM across replicas. "
             f"{REG_TXT}. Analysis window {rwin}; {n_text(sys_)}.", "25")

    if RESA.empty:
        return
    pooled = (RESA.groupby(["system", "lig_label", "lig_group", "lig_order", "res"])
              [["n_events", "total_time_ns"]].sum().reset_index())
    pooled["rt"] = np.where(pooled.n_events > 0, pooled.total_time_ns / pooled.n_events.clip(lower=1), np.nan)
    norm = LogNorm(vmin=max(0.1, np.nanmin(pooled.rt)), vmax=np.nanmax(pooled.rt))

    def grp_en(g):
        for es, en in LIG_GROUPS.items():
            if g.startswith(es):
                return g.replace(es, en, 1)
        return g

    for s in present(pooled):
        d = pooled[pooled.system == s]
        M = d.pivot(index="lig_order", columns="res", values="rt").sort_index().reindex(columns=COMMON)
        meta = d.drop_duplicates("lig_order").set_index("lig_order").loc[M.index]
        groups = [grp_en(x) for x in meta.lig_group]
        fig, ax = plt.subplots(figsize=(W2, max(3.0, 0.11 * len(M) + 1.2)))
        im = ax.pcolormesh(np.array(COMMON + [COMMON[-1] + 1]) - 0.5, np.arange(len(M) + 1),
                           np.ma.masked_invalid(M.values), cmap=CMAPS["residence"], norm=norm,
                           edgecolors="#F2F2F2", linewidth=0.15)
        residue_axis(ax, COMMON)
        ax.set_yticks(np.arange(len(M)) + 0.5, list(meta.lig_label), fontsize=5)
        ax.set_ylim(len(M), 0)
        edges = [0] + [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]] + [len(groups)]
        for a, b in zip(edges[:-1], edges[1:]):
            if a > 0:
                ax.axhline(a, color="black", lw=0.6)
            ax.annotate(groups[a], xy=(0, (a + b) / 2), xycoords=("axes fraction", "data"), xytext=(-34, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=6.5, fontweight="bold")
        region_track(ax, lines=False)
        fig.colorbar(im, ax=ax, pad=0.01, fraction=0.035).set_label("Mean residence time (ns)")
        sch = RES_PAR.get(s, {}).get("ligand_scheme", "")
        title(ax, f"Residue × ligand-atom residence time — {label_n(s)}", track=True)
        save(fig, "07_residencia", f"26_residence_heatmap_{s}",
             f"Mean residence time of each ligand heavy atom (with its bonded hydrogens) on each C99 residue in the "
             f"{label(s)} system (Σ event duration / Σ events over all copies and {nrep(s)} replica(s); white = no "
             f"contact; logarithmic colour scale shared by all systems). Ligand atoms are labelled and grouped "
             f"following the {sch or 'standard'} nomenclature. {crit} {REG_TXT}. Analysis window {rwin}.", "26")


# ====================================================================== 14 clusters
def fig_cluster():
    for k, (m, yl, tt) in enumerate([("n_clusters", "Number of clusters", "Conformational clusters"),
                                     ("top_cluster_pop_pct", "Population of the top cluster (%)", "Top-cluster population")]):
        t = sc(CL, m)
        if t.empty:
            continue
        fig, ax = plt.subplots(figsize=(W1, 2.6))
        bar_systems(ax, t, yl)
        title(ax, tt)
        save(fig, "08_clusters", f"14{'ab'[k]}_{m}", bar_caption(
            f"{tt} of C99 (GROMOS clustering of the Cα atoms, 0.2 nm cut-off)."), "14")
    sizes = {}
    for s in SYSTEMS:
        for r in REPS[s]:
            p = ROOT / s / f"rep{r}" / "cluster" / "clust-size.xvg"
            if p.exists():
                a = np.array([l.split() for l in open(p) if l.strip() and l[0] not in "#@"], float)
                sizes[(s, r)] = 100 * a[:, 1] / a[:, 1].sum()
    if not sizes:
        return
    n = 8
    fig, ax = plt.subplots(figsize=(W2 * 0.7, 2.6))
    w = 0.8 / len(SYSTEMS)
    for i, s in enumerate(SYSTEMS):
        arr = [v for k, v in sizes.items() if k[0] == s]
        if not arr:
            continue
        mat = np.array([np.pad(x[:n], (0, max(0, n - len(x)))) for x in arr])
        ax.bar(np.arange(1, n + 1) + (i - (len(SYSTEMS) - 1) / 2) * w, mat.mean(0), width=w, color=COLORS[s],
               yerr=mat.std(0, ddof=1) if len(arr) > 1 else None, error_kw=dict(lw=0.5, capsize=1),
               hatch="////" if len(arr) == 1 else None, lw=0)
    ax.set_xticks(range(1, n + 1))
    ax.set_xlabel("Cluster rank")
    ax.set_ylabel("Population (%)")
    legend_out(ax, [Patch(color=COLORS[s], label=label(s)) for s in SYSTEMS])
    title(ax, "Cluster populations")
    save(fig, "08_clusters", "14c_cluster_populations",
         f"Population of the eight most populated conformational clusters of C99 (mean ± SD across replicas). "
         f"Analysis window {WIN}; {n_text()}.", "14")


# ====================================================================== 18 diferencias vs apo
def fig_diff_vs_apo():
    ref = "C99_apo"
    if ref not in SYSTEMS:
        return
    others = [s for s in SYSTEMS if s != ref]
    panels = [(rep_mean(HEL, ["res"], ["frac_alpha"]), "frac_alpha_mean", "Δ α-helical fraction", "helicity",
               "α-helical fraction (DSSP)"),
              (rep_mean(RMSF, ["res"], ["rmsf_nm"]), "rmsf_nm_mean", "Δ Cα RMSF (nm)", "rmsf", "Cα RMSF")]
    if not INS.empty:
        panels.append((rep_mean(INS, ["res"], ["n_waters"]), "n_waters_mean", "Δ water molecules", "hydration",
                       "number of water molecules within 0.35 nm"))
    for k, (agg, col, lab, tag, what) in enumerate(panels):
        piv = agg.pivot(index="system", columns="res", values=col).reindex(columns=COMMON)
        diff = piv.loc[[s for s in others if s in piv.index]] - piv.loc[ref]
        lim = np.nanmax(np.abs(diff.values))
        fig, ax = plt.subplots(figsize=(W2, 0.35 * len(diff) + 1.3))
        im = ax.imshow(diff.values, aspect="auto", cmap=CMAPS["difference"], vmin=-lim, vmax=lim,
                       interpolation="nearest", extent=[COMMON[0] - .5, COMMON[-1] + .5, len(diff) - .5, -.5])
        residue_axis(ax, COMMON)
        ax.set_yticks(range(len(diff)), [label_n(s) for s in diff.index], fontsize=6.5)
        region_track(ax, lines=False)
        fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03).set_label(lab)
        title(ax, f"{lab.replace('Δ ', 'Change in ')} relative to apo C99", track=True)
        save(fig, "09_diferencias_vs_apo", f"18{'abc'[k]}_delta_{tag}_vs_apo",
             f"Per-residue difference in {what} between each ligand-bound system and apo C99 (mean over replicas; "
             f"orange = higher than apo, purple = lower). {REG_TXT}. Analysis window {WIN}; {n_text()}.", "18")


# ====================================================================== 15/16/19–24 mapa conformacional
def hpd_levels(p, qs=(0.5, 0.9)):
    v = np.sort(p.ravel())[::-1]
    c = np.cumsum(v) / v.sum()
    return sorted({float(v[min(np.searchsorted(c, q), len(v) - 1)]) for q in qs})


def fig_confmap():
    if CM.empty or "tmd_tilt_deg" not in CM:
        return
    eq = CM[CM.time_ns >= EQ]
    systems = present(eq)
    X, Y = "tmd_tilt_deg", "ymd_zipper_angle_deg"
    XB, YB = 2.0, 3.0
    xr = (0.0, float(np.ceil(max(50, np.nanpercentile(eq[X], 99.8)) / 10) * 10))
    xe, ye = np.arange(0, xr[1] + XB, XB), np.arange(0, 180 + YB, YB)
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    jmd, tmd = REG["JMD"], REG["TMD"]
    defs = (f"TMD tilt: angle between the TMD axis ({rl(tmd[0])}–{rl(tmd[1])}) and the bilayer normal. JMD–zipper "
            f"angle: angle between the axis of the juxtamembrane helix ({rl(jmd[0])}–{rl(jmd[1])}) and the axis of "
            f"the glycine zipper ({GLY_TXT}).")
    hv = f"{rl(HINGE_VTX[0])}–{rl(HINGE_VTX[1])}"
    hdef = (f"JMD–TMD opening: angle between the TMD axis and the vector from the start of the TMD (Cα centroid of "
            f"{hv}) to the JMD centroid (180° = extended, 90° = L-shaped, < 90° = JMD folded back onto the TMD). "
            f"JMD face: azimuth of the JMD centroid around the glycine-zipper axis (0° = side of the {GLY_TXT} "
            f"glycines, ±180° = opposite side).")

    def h2(d, sigma=1.0):
        h, _, _ = np.histogram2d(d[X], d[Y], bins=[xe, ye])
        p = gaussian_filter(h, sigma) if sigma else h
        return (100 * p / p.sum()).T

    maps = {s: h2(eq[eq.system == s]) for s in systems}
    vmax = max(p.max() for p in maps.values())
    for s in systems:
        p = maps[s]
        # probabilidad
        fig, ax = plt.subplots(figsize=(W1, 2.9))
        im = ax.pcolormesh(xe, ye, np.ma.masked_less(p, 1e-4), cmap=CMAPS["probability"], vmin=0, vmax=vmax,
                           shading="flat", rasterized=True)
        ax.contour(xc, yc, p, levels=hpd_levels(p), colors="black", linewidths=[0.5, 1.0], linestyles=["--", "-"])
        ax.set_xlim(xr)
        ax.set_ylim(0, 180)
        ax.set_yticks(range(0, 181, 30))
        ax.set_xlabel("TMD tilt (°)")
        ax.set_ylabel("JMD–Gly zipper angle (°)")
        fig.colorbar(im, ax=ax, pad=0.02).set_label(f"Probability (% per {XB:.0f}°×{YB:.0f}° bin)")
        title(ax, label_n(s))
        save(fig, "10_mapa_conformacional", f"15_confmap_tilt_vs_jmd_zipper_{s}",
             f"Conformational probability map of C99 in the {label(s)} system: TMD tilt versus JMD–glycine-zipper "
             f"angle (frames of {nrep(s)} replica(s) pooled, {WIN}; Gaussian smoothing σ = 1 bin). {defs} Contours "
             "enclose 50% (solid) and 90% (dashed) of the frames. Colour scale shared by all systems.", "15")
        # energía libre
        with np.errstate(divide="ignore"):
            g = -RT * np.log(p / p.max())
        g = np.ma.masked_where(~np.isfinite(g) | (g > 4), g)
        fig, ax = plt.subplots(figsize=(W1, 2.9))
        cf = ax.contourf(xc, yc, g, levels=np.arange(0, 4.01, 0.25), cmap=CMAPS["free_energy"])
        ax.contour(xc, yc, g, levels=[1, 2, 3], colors="white", linewidths=0.4, alpha=0.8)
        iy, ix = np.unravel_index(np.argmax(p), p.shape)
        ax.plot(xc[ix], yc[iy], "*", ms=9, color="white", mec="black", mew=0.5)
        ax.set_xlim(xr)
        ax.set_ylim(0, 180)
        ax.set_yticks(range(0, 181, 30))
        ax.set_xlabel("TMD tilt (°)")
        ax.set_ylabel("JMD–Gly zipper angle (°)")
        fig.colorbar(cf, ax=ax, pad=0.02, ticks=range(5)).set_label("ΔG (kcal mol$^{-1}$)")
        title(ax, label_n(s))
        save(fig, "10_mapa_conformacional", f"16_free_energy_tilt_vs_jmd_zipper_{s}",
             f"Free-energy landscape ΔG = −RT ln(P/P$_{{max}}$) (T = 310.15 K) of C99 in the {label(s)} system "
             f"projected on the TMD tilt and the JMD–glycine-zipper angle ({WIN}, {nrep(s)} replica(s) pooled). "
             f"{defs} Star: global minimum; white contours every 1 kcal/mol; white background: not sampled or "
             "> 4 kcal/mol.", "16")

    # distribuciones y series 1D
    metrics = [(X, "TMD tilt (°)", (0, xr[1])), (Y, "JMD–Gly zipper angle (°)", (0, 180)),
               ("ymd_tilt_deg", "JMD tilt (°)", (0, 90))]
    if "hinge_angle_deg" in eq:
        lo = float(np.floor(min(60, np.nanpercentile(eq.hinge_angle_deg, 0.2)) / 10) * 10)
        metrics += [("hinge_angle_deg", "JMD–TMD opening (°)", (lo, 180)),
                    ("ymd_face_azimuth_deg", "JMD face around the Gly zipper (°)", (-180, 180))]
    jt = "JMD tilt: angle between the JMD axis and the bilayer normal (90° = parallel to the membrane plane)."
    for i, (m, lab, rng) in enumerate(metrics):
        fig, ax = plt.subplots(figsize=(W1, 2.6))
        bins = np.linspace(rng[0], rng[1], 61)
        for s in systems:
            ax.hist(eq.loc[eq.system == s, m], bins=bins, density=True, histtype="step", lw=1.2, color=COLORS[s])
        ax.set_xlim(rng)
        if m == "ymd_face_azimuth_deg":
            ax.set_xticks(range(-180, 181, 90))
        ax.set_xlabel(lab)
        ax.set_ylabel("Probability density")
        legend_out(ax, sys_handles(systems, n=True))
        title(ax, lab.replace(" (°)", "") + " distribution")
        save(fig, "10_mapa_conformacional", f"19{'abcde'[i]}_{m.replace('_deg', '').replace('ymd', 'jmd').replace('hinge_angle', 'jmd_tmd_opening')}_distribution",
             f"Probability distribution of the {lab.replace(' (°)', '')} (frames of all replicas pooled, {WIN}). "
             f"{defs} {jt} {hdef if 'hinge' in m or 'azimuth' in m else ''} {n_text(systems)}.", "19/22")
        fig, ax = plt.subplots(figsize=(W2, 2.4))
        for s in systems:
            cur = []
            for r, d in CM[CM.system == s].groupby("replica"):
                d = d.sort_values("time_ns")
                y = d[m].values
                if m == "ymd_face_azimuth_deg":                       # circular: media de sen y cos
                    rad = np.deg2rad(y)
                    y = np.degrees(np.arctan2(rolling(d.time_ns, np.sin(rad)), rolling(d.time_ns, np.cos(rad))))
                    cur.append((d.time_ns.values, y))
                else:
                    cur.append((d.time_ns.values, rolling(d.time_ns.values, y)))
            for t, y in cur:
                ax.plot(t, y, color=COLORS[s], lw=0.4, alpha=0.35)
            if m != "ymd_face_azimuth_deg":
                t0 = cur[0][0]
                ax.plot(t0, np.mean([np.interp(t0, t, y) for t, y in cur], axis=0), color=COLORS[s], lw=1.2)
        eq_shade(ax)
        ax.set_xlim(0, T_END)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel(lab)
        legend_out(ax, sys_handles(systems))
        title(ax, lab.replace(" (°)", "") + " over time")
        save(fig, "10_mapa_conformacional", f"20{'abcde'[i]}_{m.replace('_deg', '').replace('ymd', 'jmd').replace('hinge_angle', 'jmd_tmd_opening')}_vs_time",
             f"{lab.replace(' (°)', '')} as a function of time (5-ns running average; thin lines: replicas"
             f"{'' if m == 'ymd_face_azimuth_deg' else ', thick lines: mean over replicas'}). {defs} {jt} "
             f"{hdef if 'hinge' in m or 'azimuth' in m else ''} Grey area: equilibration. {n_text(systems)}.", "20/22")

    # 21: con / sin contacto del ligando con la JMD o el zipper
    cut = RES_PAR.get(LIG_SYS[0], {}).get("parameters", {}).get("cutoff_nm", 0.6) if LIG_SYS else 0.6
    for s in [s for s in systems if "dist_ymd_lig_nm" in eq and eq.loc[eq.system == s, "dist_ymd_lig_nm"].notna().any()]:
        d = eq[eq.system == s]
        ct = (d.dist_ymd_lig_nm <= cut) | (d.dist_zipper_lig_nm <= cut)
        fig, ax = plt.subplots(figsize=(W1, 2.9))
        hs = []
        for flag, color, ls, lab in [(True, COLORS[s], "-", "ligand bound"), (False, "#4D4D4D", "--", "ligand unbound")]:
            sub = d[ct == flag]
            if len(sub) < 100:
                continue
            p = h2(sub, 1.5)
            ax.contour(xc, yc, p, levels=hpd_levels(p), colors=color, linestyles=ls, linewidths=[0.6, 1.3])
            hs.append(Line2D([], [], color=color, ls=ls, label=f"{lab} ({100 * len(sub) / len(d):.0f}% of frames)"))
        ax.set_xlim(xr)
        ax.set_ylim(0, 180)
        ax.set_yticks(range(0, 181, 30))
        ax.set_xlabel("TMD tilt (°)")
        ax.set_ylabel("JMD–Gly zipper angle (°)")
        legend_out(ax, hs, where="below", ncol=1)
        title(ax, label_n(s))
        save(fig, "10_mapa_conformacional", f"21_confmap_ligand_contact_{s}",
             f"Conformational map of C99 in the {label(s)} system split by whether a ligand copy is within {cut} nm "
             f"of the JMD or the glycine zipper. Contours enclose 50% (thick) and 90% (thin) of the frames of each "
             f"subset. {defs} {WIN}; {nrep(s)} replica(s) pooled.", "21")

    if "hinge_angle_deg" not in eq:
        return
    # 22: bisagra por sistema
    H, Az = "hinge_angle_deg", "ymd_face_azimuth_deg"
    ylo = min(30, np.nanpercentile(CM[H], 0.5) - 5)
    for s in systems:
        fig, ax = plt.subplots(figsize=(W1, 2.4))
        lss = ["-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 1))]
        for k, (r, d) in enumerate(CM[CM.system == s].groupby("replica")):
            d = d.sort_values("time_ns")
            ax.plot(d.time_ns, rolling(d.time_ns.values, d[H].values), color=COLORS[s], lw=0.9, ls=lss[k % len(lss)],
                    label=f"Replica {r}")
        eq_shade(ax)
        for ref in (90, 180):
            ax.axhline(ref, color="#9A9A9A", lw=0.5, ls=":")
        ax.set_xlim(0, T_END)
        ax.set_ylim(ylo, 182)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("JMD–TMD opening (°)")
        ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
        title(ax, label_n(s))
        save(fig, "10_mapa_conformacional", f"22_jmd_tmd_opening_vs_time_{s}",
             f"JMD–TMD opening angle of C99 in each replica of the {label(s)} system (5-ns running average). "
             f"{hdef} Grey area: equilibration.", "22")

    # 23/24: cara vs apertura
    ab, hb = 8.0, 3.0
    lo = float(np.floor(min(60, np.nanpercentile(eq[H], 0.2)) / 10) * 10)
    axe, hye = np.arange(-180, 180 + ab, ab), np.arange(lo, 180 + hb, hb)
    axc, hyc = (axe[:-1] + axe[1:]) / 2, (hye[:-1] + hye[1:]) / 2
    xw = np.r_[axc[-1] - 360, axc, axc[0] + 360]
    wrap = lambda z: np.concatenate([z[:, -1:], z, z[:, :1]], axis=1)
    fm = {}
    for s in systems:
        d = eq[eq.system == s]
        h, _, _ = np.histogram2d(d[Az], d[H], bins=[axe, hye])
        p = gaussian_filter(h, 1.0, mode=["wrap", "nearest"])
        fm[s] = (100 * p / p.sum()).T
    vmax = max(p.max() for p in fm.values())
    for s in systems:
        p = fm[s]
        for kind in ("probability", "free_energy"):
            fig, ax = plt.subplots(figsize=(W1, 2.9))
            if kind == "probability":
                im = ax.pcolormesh(axe, hye, np.ma.masked_less(p, 1e-4), cmap=CMAPS["probability"], vmin=0,
                                   vmax=vmax, shading="flat", rasterized=True)
                ax.contour(xw, hyc, wrap(p), levels=hpd_levels(p), colors="black", linewidths=[0.5, 1.0],
                           linestyles=["--", "-"])
                fig.colorbar(im, ax=ax, pad=0.02).set_label(f"Probability (% per {ab:.0f}°×{hb:.0f}° bin)")
            else:
                with np.errstate(divide="ignore"):
                    g = -RT * np.log(p / p.max())
                g = np.where(np.isfinite(g), g, np.nan)
                gm = np.ma.masked_where(~np.isfinite(wrap(g)) | (wrap(g) > 4), wrap(g))
                cf = ax.contourf(xw, hyc, gm, levels=np.arange(0, 4.01, 0.25), cmap=CMAPS["free_energy"])
                ax.contour(xw, hyc, gm, levels=[1, 2, 3], colors="white", linewidths=0.4, alpha=0.8)
                iy, ix = np.unravel_index(np.argmax(p), p.shape)
                ax.plot(axc[ix], hyc[iy], "*", ms=9, color="white", mec="black", mew=0.5)
                fig.colorbar(cf, ax=ax, pad=0.02, ticks=range(5)).set_label("ΔG (kcal mol$^{-1}$)")
            ax.axvline(0, color="#7A7A7A", lw=0.5, ls=":")
            ax.axhline(90, color="#7A7A7A", lw=0.5, ls=":")
            ax.set_xlim(-180, 180)
            ax.set_xticks(range(-180, 181, 90))
            ax.set_ylim(lo, 180)
            ax.set_xlabel("JMD face around the Gly zipper (°)")
            ax.set_ylabel("JMD–TMD opening (°)")
            title(ax, label_n(s))
            if kind == "probability":
                save(fig, "10_mapa_conformacional", f"23_confmap_face_vs_opening_{s}",
                     f"Conformational probability map of the C99 juxtamembrane domain in the {label(s)} system: face "
                     f"of the JMD around the glycine zipper versus JMD–TMD opening ({WIN}, {nrep(s)} replica(s) "
                     f"pooled). {hdef} Contours enclose 50% (solid) and 90% (dashed) of the frames; the azimuth is "
                     "treated as periodic. Colour scale shared by all systems.", "23")
            else:
                save(fig, "10_mapa_conformacional", f"24_free_energy_face_vs_opening_{s}",
                     f"Free-energy landscape ΔG = −RT ln(P/P$_{{max}}$) (T = 310.15 K) of the C99 juxtamembrane "
                     f"domain in the {label(s)} system projected on the JMD face around the glycine zipper and the "
                     f"JMD–TMD opening ({WIN}). {hdef} Star: global minimum; white contours every 1 kcal/mol.", "24")


# ====================================================================== paleta
def fig_palette():
    fig, ax = plt.subplots(figsize=(W2, 2.4))
    ax.axis("off")
    for i, s in enumerate(SYSTEMS):
        y = 0.92 - i * 0.18
        ax.plot([0.02, 0.1], [y, y], color=COLORS[s], lw=2.5, marker=MARKERS[s], ms=6, transform=ax.transAxes)
        ax.text(0.12, y, f"{label(s)}   {COLORS[s]}", va="center", transform=ax.transAxes, fontsize=7)
    names = {"residence": "Residence time", "contacts": "Contacts per copy", "probability": "Conformational probability",
             "free_energy": "Free energy", "difference": "Difference vs apo"}
    grad = np.linspace(0, 1, 128)[None, :]
    for i, (k, cmap) in enumerate(CMAPS.items()):
        y = 0.92 - i * 0.18
        ax.imshow(grad, cmap=cmap, aspect="auto", extent=[0.55, 0.75, y - 0.05, y + 0.05], transform=ax.transAxes)
        ax.text(0.77, y, f"{names[k]} ({cmap})", va="center", transform=ax.transAxes, fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "00_paleta", "paleta_colores",
         "Colour scheme used in all figures: one colour and marker per system (Okabe–Ito colour-blind-safe palette) "
         "and one colour map per type of analysis.", "")


def write_captions():
    lines = ["# Leyendas de las figuras (graficas_paper)", "",
             f"Generado por scripts/figures/paper_figures.py. Numeración de C99 (= Aβ; resid de la estructura + "
             f"{OFFSET[LIG_SYS[0]] if LIG_SYS else ''}). Columna 'antes' = número en results/figuras.", "",
             "Systems: " + "; ".join(f"{label(s)}: {nrep(s)} replica(s)" + (f", {NCOP[s]} ligand copies placed "
             "freely in the system" if NCOP[s] > 1 else "") for s in SYSTEMS) + ".", ""]
    for f, old, cap in CAPTIONS:
        lines += [f"## {f}" + (f"  (antes {old})" if old else ""), "", cap, ""]
    (OUT / "leyendas_figuras.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    for f in [fig_palette, fig_rmsf, fig_helicity, fig_kink_tilt, fig_membrane, fig_contacts, fig_gbsa,
              fig_residence, fig_cluster, fig_diff_vs_apo, fig_confmap, write_captions]:
        print(f.__name__)
        f()
    print(f"{len(CAPTIONS)} figuras en {OUT}")
    if MISSING:
        print("Faltan:", *MISSING, sep="\n  - ")
