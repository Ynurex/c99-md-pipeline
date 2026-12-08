#!/usr/bin/env python3
"""Figuras comparativas entre sistemas (experimentos) de C99.

Adaptado de resultados_preeliminar/results_pre/figuras/make_figures.py y de
resultados_chol/C99_chol/figuras_chol/make_figures_chol.py.

Diferencias con los scripts anteriores:
  * Lee directamente los CSV por réplica (results/<sistema>/rep*/...), no
    results/all_systems/, porque esas tablas se reescriben cada vez que el
    pipeline agrega un subconjunto de sistemas.
  * Media ± DE ENTRE réplicas calculada aquí; los puntos negros son réplicas.
    Los sistemas con una sola réplica se dibujan rayados y marcados "n=1".
  * Solo se comparan los residuos comunes a todos los sistemas (C99_apo tiene
    dos residuos extra, GLY1-SER2).
  * Inserción: la orientación de C99 en la bicapa cambia entre réplicas, así que
    cada réplica se orienta para que el lado N-terminal quede en z > 0.

Las figuras del mapa conformacional (15, 16, 19-21) las hace confmap_figures.py, que
también se puede correr solo.

Uso (lo corre la regla `figures` del pipeline al final):
  python scripts/figures/make_figures.py --root results --out results/figuras
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--root", default="results", help="carpeta de resultados del pipeline (outdir)")
_ap.add_argument("--out", default=None, help="carpeta de salida (por defecto ROOT/figuras)")
_A = _ap.parse_args()
ROOT = Path(_A.root).resolve()                       # results/
OUT = Path(_A.out).resolve() if _A.out else ROOT / "figuras"
OUT.mkdir(parents=True, exist_ok=True)

ORDER = ["C99_apo", "C99_chol", "C99_verte_dock", "C99_verte_varias", "C99_ISO"]
SYSTEMS = [s for s in ORDER if (ROOT / s).is_dir()]
SYSTEMS += sorted(p.name for p in ROOT.glob("C99_*") if p.is_dir() and p.name not in SYSTEMS)

LABELS = {"C99_apo": "C99 apo", "C99_chol": "C99 + CHL",
          "C99_verte_dock": "C99 + verte (dock)", "C99_verte_varias": "C99 + verte (14 copias)",
          "C99_ISO": "C99 + ISO (14 copias)"}
COLORS = {"C99_apo": "#6b6b6b", "C99_chol": "#2a9d4b", "C99_verte_dock": "#1f6fb4",
          "C99_verte_varias": "#e07b00", "C99_ISO": "#b03a8c"}
MARKERS = {"C99_apo": "o", "C99_chol": "s", "C99_verte_dock": "^",
           "C99_verte_varias": "D", "C99_ISO": "v"}
_extra = ["#8c564b", "#17becf", "#bcbd22"]
for i, s in enumerate(s for s in SYSTEMS if s not in COLORS):
    LABELS.setdefault(s, s); COLORS[s] = _extra[i % 3]; MARKERS[s] = "P"

REPS = {s: sorted(int(p.name[3:]) for p in (ROOT / s).glob("rep[0-9]*") if p.is_dir()) for s in SYSTEMS}
INFO = {s: json.load(open(ROOT / s / f"rep{REPS[s][0]}" / "prep" / "system_info.json")) for s in SYSTEMS}
LIG_SYS = [s for s in SYSTEMS if INFO[s].get("n_ligand_copies", 0) > 0]
MULTI_SYS = [s for s in LIG_SYS if INFO[s]["n_ligand_copies"] > 1]
EQ_NS = float(INFO[SYSTEMS[0]].get("equil_ns", 100.0))
T_END = max(float(INFO[s]["duration_ns"]) for s in SYSTEMS)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
})

MISSING = []


# ================================================================ lectura
def read_all(rel, systems=None, **kw):
    """Concatena results/<sys>/rep<r>/<rel> de todos los sistemas y réplicas."""
    dfs = []
    for s in systems or SYSTEMS:
        for r in REPS[s]:
            p = ROOT / s / f"rep{r}" / rel
            if not p.exists() or p.stat().st_size == 0:
                MISSING.append(f"{s}/rep{r}/{rel}")
                continue
            d = pd.read_csv(p, **kw)
            d["system"], d["replica"] = s, r
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=["system", "replica"])


def read_xvg(path):
    rows = [l.split() for l in open(path) if l.strip() and l[0] not in "#@"]
    return np.array(rows, dtype=float)


def present(df, systems=None):
    return [s for s in (systems or SYSTEMS) if s in set(df.system)]


def n_reps(df, s):
    return df.loc[df.system == s, "replica"].nunique()


def rep_mean(df, keys, cols):
    """Media ± DE (ddof=1) entre réplicas agrupando por system + keys."""
    g = df.groupby(["system"] + keys)[cols]
    m = g.mean().add_suffix("_mean")
    sd = g.std(ddof=1).add_suffix("_sd")
    n = df.groupby(["system"] + keys).replica.nunique().rename("n")
    return pd.concat([m, sd, n], axis=1).reset_index()


def scalar_table(df, metric, col="value"):
    """(system, replica, value) para una métrica escalar."""
    return df.loc[df.metric == metric, ["system", "replica", col]].rename(columns={col: "value"})


def rolling(t, y, win_ns=5.0):
    t = np.asarray(t)
    dt = np.median(np.diff(t)) if len(t) > 1 else 1.0
    w = max(1, int(round(win_ns / dt)))
    return pd.Series(np.asarray(y, float)).rolling(w, center=True, min_periods=1).mean().values


def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  ->", name)


# ================================================================ helpers de dibujo
def short(s):
    return LABELS[s].replace(" + ", "\n+ ").replace(" (", "\n(")


def bar_systems(ax, tab, ylabel="", systems=None, fmt="{:.3g}", err="sd"):
    """Barra = media entre réplicas, error = DE (err="sd") o EE = DE/√n (err="sem") entre
    réplicas, puntos = réplicas."""
    sys_ = present(tab, systems)
    x = np.arange(len(sys_))
    for xi, s in zip(x, sys_):
        v = tab.loc[tab.system == s, "value"].dropna().values
        m = v.mean()
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        if err == "sem":
            sd /= np.sqrt(len(v))
        ax.bar(xi, m, yerr=sd if len(v) > 1 else None, capsize=4, color=COLORS[s],
               hatch="//" if len(v) == 1 else None, edgecolor="white", lw=0.5, width=0.7)
        jit = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [0]
        ax.scatter(xi + np.asarray(jit), v, color="k", s=12, zorder=3, lw=0)
        top = max(m + sd, v.max()) if m >= 0 else min(m - sd, v.min())
        txt = fmt.format(m) + ("\n(n=1)" if len(v) == 1 else "")
        ax.annotate(txt, (xi, top), ha="center", va="bottom" if m >= 0 else "top", fontsize=7.5,
                    xytext=(0, 3 if m >= 0 else -3), textcoords="offset points")
    ax.set_xticks(x, [short(s) for s in sys_], fontsize=7.5)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.15)
    if any(v < 0 for v in tab.value.dropna()):
        ax.axhline(0, color="k", lw=0.8)


def per_residue_line(ax, agg, col, ylabel, systems=None, rescol="resid"):
    for s in present(agg, systems):
        d = agg[agg.system == s].sort_values(rescol)
        m, sd = d[f"{col}_mean"], d[f"{col}_sd"].fillna(0)
        lab = LABELS[s] + (" (n=1)" if d.n.max() == 1 else "")
        ax.plot(d[rescol], m, "-", marker=MARKERS[s], ms=3.5, lw=1.4, color=COLORS[s], label=lab)
        ax.fill_between(d[rescol], m - sd, m + sd, color=COLORS[s], alpha=0.15, lw=0)
    ax.set_xlabel("Residuo")
    ax.set_ylabel(ylabel)


def resname_axis(ax, df, rc="resid", nc="resname"):
    r = df.drop_duplicates(rc).sort_values(rc)
    ax2 = ax.secondary_xaxis("top")
    ax2.set_xticks(r[rc], r[nc].str[:3], rotation=90, fontsize=6)
    ax2.tick_params(length=0)


def eq_shade(ax):
    ax.axvspan(0, EQ_NS, color="#bbbbbb", alpha=0.18, lw=0)


def legend_note():
    return "barras/líneas = media entre réplicas; error/sombra = DE entre réplicas; puntos = réplicas"


# ================================================================ carga
print("Sistemas:", {s: REPS[s] for s in SYSTEMS})
RMSF = read_all("rmsf/rmsf.csv")
COMMON = sorted(set.intersection(*[set(RMSF.loc[RMSF.system == s, "resid"]) for s in present(RMSF)]))
RES_LO, RES_HI = COMMON[0], COMMON[-1]
print(f"Residuos comunes: {RES_LO}-{RES_HI} ({len(COMMON)})  equilibrado: {EQ_NS} ns")


def common(df, rc="resid"):
    return df[df[rc].isin(COMMON)]


RMSF = common(RMSF)
HEL = common(read_all("helicity/helicity_by_residue.csv"))
KT = read_all("kink_tilt/kink_tilt.csv")
KTS = read_all("kink_tilt/kink_tilt_scalars.csv")
HLN = read_all("kink_tilt/kink_tilt_helanal.csv")
INS = common(read_all("insertion/insertion_by_residue.csv"))
INSL = read_all("insertion/insertion_ligand.csv", systems=LIG_SYS)
CON = read_all("contacts/contacts_by_residue.csv", systems=LIG_SYS)
CONS = read_all("contacts/contacts_scalars.csv", systems=LIG_SYS)
CONP = read_all("contacts/contacts_pairs.csv", systems=LIG_SYS)
GB = read_all("gbsa/gbsa_by_residue.csv", systems=LIG_SYS)
GBT = read_all("gbsa/gbsa_total.csv", systems=LIG_SYS)
RES = read_all("residence/residence_by_residue.csv", systems=LIG_SYS)
RESA = read_all("residence/residence_atoms.csv", systems=LIG_SYS)
LMAP = read_all("residence/ligand_atoms.csv", systems=LIG_SYS)
CL = read_all("cluster/cluster.csv")

# Orientación de la bicapa por réplica: lado N-terminal (resid común 3-10) en z > 0.
ORIENT = {}
if not INS.empty:
    nt = INS[INS.resid <= RES_LO + 7].groupby(["system", "replica"]).z_to_midplane_nm.mean()
    ORIENT = {k: (1.0 if v >= 0 else -1.0) for k, v in nt.items()}
    print("Orientación (+1 = N-ter ya en z>0):", {f"{s}/rep{r}": int(o) for (s, r), o in ORIENT.items()})
    for df in (INS, INSL):
        if not df.empty:
            o = df.apply(lambda row: ORIENT.get((row.system, row.replica), 1.0), axis=1)
            df["z_oriented_nm"] = df.z_to_midplane_nm * o


def helicity_timeseries():
    out = {}
    for s in SYSTEMS:
        for r in REPS[s]:
            p = ROOT / s / f"rep{r}" / "helicity" / "helicity_frames.csv"
            if not p.exists():
                MISSING.append(f"{s}/rep{r}/helicity/helicity_frames.csv")
                continue
            d = pd.read_csv(p, usecols=["time_ns", "resid", "ss_class"])
            d = d[d.resid.isin(COMMON)]
            out[(s, r)] = d.assign(a=d.ss_class.eq("alpha")).groupby("time_ns").a.mean()
    return out


def cluster_sizes():
    out = {}
    for s in SYSTEMS:
        for r in REPS[s]:
            p = ROOT / s / f"rep{r}" / "cluster" / "clust-size.xvg"
            if p.exists():
                a = read_xvg(p)
                out[(s, r)] = 100 * a[:, 1] / a[:, 1].sum()
    return out


# ================================================================ métricas escalares
def scalars():
    """Tabla larga (system, replica, metric, value) con todas las métricas del resumen."""
    rows = []

    def add(tab, metric):
        for _, x in tab.iterrows():
            rows.append((x.system, x.replica, metric, x.value))

    # helicidad global recalculada sobre los residuos comunes (apo tiene 2 residuos extra)
    add(HEL.groupby(["system", "replica"]).frac_alpha.mean().rename("value").reset_index(),
        "helicidad_alfa_global")
    add(RMSF.groupby(["system", "replica"]).rmsf_nm.mean().rename("value").reset_index(), "rmsf_medio_nm")
    for m in ["kink_deg", "tilt_full_folded_deg", "bend_helanal_r25_deg"]:
        add(scalar_table(KTS, m), m)
    add(scalar_table(CL, "n_clusters"), "n_clusters")
    add(scalar_table(CL, "top_cluster_pop_pct"), "cluster1_pct")
    if not CONS.empty:
        add(scalar_table(CONS, "frac_frames_any_contact"), "frac_frames_contacto")
    if not GBT.empty:
        add(scalar_table(GBT, "dG_total_kcal_mol"), "dG_gbsa_kcal_mol")
        if "ligand_efficiency_kcal_mol_HA" in set(GBT.metric):
            add(scalar_table(GBT, "ligand_efficiency_kcal_mol_HA"), "LE_gbsa_kcal_mol_HA")
    if not INS.empty:
        add(INS.groupby(["system", "replica"]).n_waters.sum().rename("value").reset_index(),
            "aguas_totales_proteina")
    cm = read_all("confmap/confmap.csv")
    if "tmd_tilt_deg" in cm:                    # formato nuevo (tilt TMD vs ángulo YMD–Gly zipper)
        cm = cm[cm.time_ns >= EQ_NS]
        for col, m in [("tmd_tilt_deg", "confmap_tmd_tilt_mediana"),
                       ("ymd_zipper_angle_deg", "confmap_ymd_zipper_mediana")]:
            add(cm.groupby(["system", "replica"])[col].median().rename("value").reset_index(), m)
    return pd.DataFrame(rows, columns=["system", "replica", "metric", "value"])


SC = scalars()
SC_LABELS = {
    "helicidad_alfa_global": "Helicidad global (fracción α)",
    "rmsf_medio_nm": "RMSF medio (nm)",
    "kink_deg": "Kink medio (°)",
    "tilt_full_folded_deg": "Tilt TM medio (°)",
    "bend_helanal_r25_deg": "Bend HELANAL r25 (°)",
    "n_clusters": "Nº de clusters (0.2 nm)",
    "cluster1_pct": "Población cluster principal (%)",
    "frac_frames_contacto": "Fracción de frames con contacto",
    "dG_gbsa_kcal_mol": "ΔG MM/GBSA (kcal/mol)",
    "LE_gbsa_kcal_mol_HA": "Eficiencia de ligando −ΔG/N pesados (kcal/mol/HA)",
    "aguas_totales_proteina": "Aguas alrededor de C99 (Σ residuos)",
    "confmap_tmd_tilt_mediana": "Tilt TMD (mediana, confmap) (°)",
    "confmap_ymd_zipper_mediana": "Ángulo YMD–Gly zipper (mediana) (°)",
}


def sc(metric):
    return SC[SC.metric == metric]


# ================================================================ figuras
def fig_summary():
    ms = ["helicidad_alfa_global", "rmsf_medio_nm", "kink_deg", "tilt_full_folded_deg",
          "bend_helanal_r25_deg", "cluster1_pct", "aguas_totales_proteina",
          "frac_frames_contacto", "dG_gbsa_kcal_mol", "LE_gbsa_kcal_mol_HA", "confmap_tmd_tilt_mediana",
          "confmap_ymd_zipper_mediana"]
    ms = [m for m in ms if not sc(m).empty]
    nc = 3
    nr = int(np.ceil(len(ms) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(14, 3.9 * nr))
    for ax, m in zip(axes.flat, ms):
        bar_systems(ax, sc(m))
        ax.set_title(SC_LABELS[m], fontsize=10)
    for ax in list(axes.flat)[len(ms):]:
        ax.set_visible(False)
    fig.suptitle(f"Resumen comparativo de los sistemas C99 ({EQ_NS:.0f}–{T_END:.0f} ns)\n"
                 f"{legend_note()}; rayado = una sola réplica", fontsize=11)
    save(fig, "00_resumen")


def fig_rmsf():
    agg = rep_mean(RMSF, ["resid", "resname"], ["rmsf_nm"])
    fig, ax = plt.subplots(figsize=(11, 4.2))
    per_residue_line(ax, agg, "rmsf_nm", "RMSF Cα (nm)")
    resname_axis(ax, agg)
    ax.set_title("RMSF por residuo (media ± DE entre réplicas)", pad=28)
    ax.legend(fontsize=8)
    save(fig, "01_rmsf_por_residuo")


def fig_helicity():
    agg = rep_mean(HEL, ["resid", "resname"], ["frac_alpha", "frac_helix_total", "frac_sheet", "frac_turn"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.3), gridspec_kw={"width_ratios": [3, 1.2]})
    per_residue_line(a, agg, "frac_alpha", "Fracción α-hélice")
    resname_axis(a, agg)
    a.set_ylim(-0.02, 1.05)
    a.set_title("Helicidad (DSSP) por residuo", pad=28)
    a.legend(loc="lower center", fontsize=8, ncol=2)
    bar_systems(b, sc("helicidad_alfa_global"), "Fracción α global")
    b.set_ylim(0, 1.1)
    b.set_title("Helicidad global (residuos comunes)")
    save(fig, "02_helicidad")

    sys_ = present(agg)
    fig, axes = plt.subplots(len(sys_), 1, figsize=(10, 1.8 * len(sys_) + 0.8), sharex=True)
    for ax, s in zip(np.atleast_1d(axes), sys_):
        d = agg[agg.system == s].sort_values("resid")
        alpha = d.frac_alpha_mean.values
        oth = np.clip(d.frac_helix_total_mean.values - alpha, 0, None)
        sh, tu = d.frac_sheet_mean.values, d.frac_turn_mean.values
        coil = np.clip(1 - alpha - oth - sh - tu, 0, None)
        bottom = np.zeros(len(d))
        for v, lab, c in [(alpha, "α-hélice", "#c0392b"), (oth, "3₁₀/π", "#f1948a"),
                          (sh, "Lámina β", "#2471a3"), (tu, "Giro", "#27ae60"),
                          (coil, "Coil/otro", "#d5d8dc")]:
            ax.bar(d.resid, v, bottom=bottom, width=0.9, color=c, label=lab)
            bottom += v
        ax.set_ylabel("Fracción")
        ax.set_ylim(0, 1)
        ax.grid(False)
        ax.set_title(LABELS[s] + (" (n=1)" if d.n.max() == 1 else ""), fontsize=10, loc="left")
    np.atleast_1d(axes)[0].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.55), fontsize=8)
    np.atleast_1d(axes)[-1].set_xlabel("Residuo")
    save(fig, "03_estructura_secundaria_apilada")


def fig_helicity_time():
    ts = helicity_timeseries()
    fig, ax = plt.subplots(figsize=(11, 4))
    for s in SYSTEMS:
        curves = [(h.index.values, rolling(h.index.values, h.values)) for (ss, r), h in ts.items() if ss == s]
        if not curves:
            continue
        for t, y in curves:
            ax.plot(t, y, color=COLORS[s], lw=0.5, alpha=0.35)
        t0 = curves[0][0]
        mean = np.mean([np.interp(t0, t, y) for t, y in curves], axis=0)
        ax.plot(t0, mean, color=COLORS[s], lw=1.8,
                label=LABELS[s] + (" (n=1)" if len(curves) == 1 else f" (media de {len(curves)})"))
    eq_shade(ax)
    ax.set_xlabel("Tiempo (ns)")
    ax.set_ylabel("Fracción α (residuos comunes)")
    ax.set_title("Helicidad global vs tiempo (media móvil 5 ns; finas = réplicas; gris = equilibrado)")
    ax.legend(fontsize=8, ncol=2)
    save(fig, "17_helicidad_vs_tiempo")


KT_METRICS = [("kink_deg", "Kink (°)"),
              ("tilt_full_folded_deg", "Tilt TM completo (°)"),
              ("tilt_nter_folded_deg", "Tilt N-ter (°)"),
              ("tilt_cter_folded_deg", "Tilt C-ter (°)")]


def fig_kink_tilt():
    fig, axes = plt.subplots(len(KT_METRICS), 1, figsize=(11, 10), sharex=True)
    for ax, (m, lab) in zip(axes, KT_METRICS):
        for s in SYSTEMS:
            curves = []
            for r, d in KT[KT.system == s].groupby("replica"):
                d = d.sort_values("time_ns")
                curves.append((d.time_ns.values, rolling(d.time_ns.values, d[m].values)))
            if not curves:
                continue
            t0 = curves[0][0]
            mean = np.mean([np.interp(t0, t, y) for t, y in curves], axis=0)
            ax.plot(t0, mean, color=COLORS[s], lw=1.4, label=LABELS[s])
        eq_shade(ax)
        ax.set_ylabel(lab)
    axes[0].legend(ncol=3, fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Tiempo (ns)")
    axes[0].set_title("Kink y tilt de la hélice TM (media entre réplicas de la media móvil 5 ns; gris = equilibrado)")
    save(fig, "04_kink_tilt_series")

    eq = KT[KT.time_ns >= EQ_NS]
    fig, axes = plt.subplots(1, len(KT_METRICS), figsize=(16, 3.8))
    for ax, (m, lab) in zip(axes, KT_METRICS):
        bins = np.linspace(0, np.nanpercentile(eq[m], 99.5), 60)
        for s in SYSTEMS:
            v = eq.loc[eq.system == s, m].dropna()
            if v.empty:
                continue
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.6, color=COLORS[s], label=LABELS[s])
            ax.axvline(v.mean(), color=COLORS[s], ls=":", lw=1)
        ax.set_xlabel(lab)
        ax.set_ylabel("Densidad")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Distribuciones de kink y tilt ({EQ_NS:.0f}–{T_END:.0f} ns, réplicas juntas; punteada = media)")
    save(fig, "05_kink_tilt_distribuciones")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, m in zip(axes, ["kink_deg", "tilt_full_folded_deg", "bend_helanal_r25_deg"]):
        bar_systems(ax, sc(m), SC_LABELS[m])
        ax.set_title(SC_LABELS[m], fontsize=10)
    fig.suptitle(legend_note(), fontsize=9)
    save(fig, "06_kink_tilt_medias")

    agg = rep_mean(HLN, ["resid"], ["bend_mean_deg"])
    fig, ax = plt.subplots(figsize=(9, 4))
    per_residue_line(ax, agg, "bend_mean_deg", "Bend medio HELANAL (°)")
    ax.set_title("Perfil de curvatura local de la hélice TM (media ± DE entre réplicas)")
    ax.legend(fontsize=8)
    save(fig, "07_helanal_perfil")


def fig_insertion():
    if INS.empty:
        return
    agg = rep_mean(INS, ["resid", "resname"], ["z_oriented_nm", "n_waters", "rel_depth"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [3, 1.3]})
    per_residue_line(a, agg, "z_oriented_nm", "z al plano medio (nm)\n(+ = lado N-terminal)")
    a.axhline(0, color="k", lw=0.8)
    a.set_title("Posición de los residuos en la membrana (cada réplica orientada)")
    a.legend(fontsize=8)
    sys_ = present(INSL)
    for i, s in enumerate(sys_):
        d = INSL[INSL.system == s]
        jit = np.random.default_rng(0).uniform(-0.2, 0.2, len(d))
        b.scatter(i + jit, d.z_oriented_nm, color=COLORS[s], marker=MARKERS[s], s=22,
                  edgecolor="white", lw=0.4, zorder=3)
    b.axhline(0, color="k", lw=0.8)
    b.set_xticks(range(len(sys_)), [short(s) for s in sys_], fontsize=7.5)
    b.set_ylabel("z al plano medio (nm)\n(+ = hoja del N-terminal)")
    b.set_title("Inserción del ligando\n(cada punto = una copia en una réplica)", fontsize=9)
    b.grid(axis="x", visible=False)
    save(fig, "08_insercion_membrana")

    fig, ax = plt.subplots(figsize=(11, 4))
    per_residue_line(ax, agg, "n_waters", "Nº aguas cercanas")
    resname_axis(ax, agg)
    ax.set_title("Hidratación por residuo (media ± DE entre réplicas)", pad=28)
    ax.legend(fontsize=8)
    save(fig, "09_hidratacion_por_residuo")


def fig_contacts():
    if CON.empty:
        return
    con = common(CON, "prot_resid")
    agg = rep_mean(con, ["prot_resid", "prot_resname"], ["frac_contact_any"])
    sys_ = present(agg)
    fig, axes = plt.subplots(len(sys_), 1, figsize=(11, 1.9 * len(sys_) + 1), sharex=True, sharey=True)
    for ax, s in zip(np.atleast_1d(axes), sys_):
        d = agg[agg.system == s].sort_values("prot_resid")
        ax.bar(d.prot_resid, d.frac_contact_any_mean, yerr=d.frac_contact_any_sd.fillna(0) if d.n.max() > 1 else None,
               color=COLORS[s], width=0.8, error_kw={"lw": 0.7, "capsize": 1.5})
        tot = sc("frac_frames_contacto")
        tot = tot.loc[tot.system == s, "value"].mean()
        ax.set_title(f"{LABELS[s]}{' (n=1)' if d.n.max() == 1 else ''} — frames con algún contacto: "
                     f"{100 * tot:.0f} %", fontsize=9, loc="left")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Fracción")
        ax.grid(axis="x", visible=False)
    resname_axis(np.atleast_1d(axes)[0], agg.rename(columns={"prot_resid": "resid", "prot_resname": "resname"}))
    np.atleast_1d(axes)[-1].set_xlabel("Residuo")
    fig.suptitle(f"Contactos proteína–ligando por residuo ({EQ_NS:.0f}–{T_END:.0f} ns; media ± DE entre réplicas)")
    save(fig, "10_contactos_por_residuo")

    # mapas copia × residuo (sistemas con varias copias; cada réplica por separado
    # porque la numeración de copias no se corresponde entre réplicas)
    panels = [(s, r) for s in MULTI_SYS for r in REPS[s]
              if not CONP[(CONP.system == s) & (CONP.replica == r)].empty]
    if not panels:
        return
    ncop = max(INFO[s]["n_ligand_copies"] for s in MULTI_SYS)
    vmax = max(0.05, CONP[CONP.system.isin(MULTI_SYS)].groupby(["system", "replica", "lig_copy", "prot_resid"])
               .frac_contact.sum().max())
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 1.9 * len(panels) + 0.6), sharex=True)
    for ax, (s, r) in zip(np.atleast_1d(axes), panels):
        d = CONP[(CONP.system == s) & (CONP.replica == r)]
        mat = d.pivot_table(index="lig_copy", columns="prot_resid", values="frac_contact", aggfunc="sum")
        mat = mat.reindex(index=range(1, ncop + 1), columns=COMMON).fillna(0)
        im = ax.imshow(mat.values, aspect="auto", cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest",
                       extent=[RES_LO - .5, RES_HI + .5, ncop + .5, .5])
        ax.set_ylabel("Copia")
        ax.set_yticks([1, ncop // 2, ncop])
        ax.grid(False)
        ax.set_title(f"{LABELS[s]} — rep{r}", fontsize=9, loc="left")
    np.atleast_1d(axes)[-1].set_xlabel("Residuo")
    fig.colorbar(im, ax=axes, label="Fracción de contacto", shrink=0.8)
    fig.suptitle("Mapa de contactos por copia de ligando")
    save(fig, "11_mapa_contactos_copias", tight=False)


def gbsa_residue_agg():
    """Media entre réplicas y error estándar por residuo: EE = DE/√n entre réplicas; con una sola
    réplica, el EE por bloques de gmx_MMPBSA dentro de la réplica (dG_kcal_mol_sem_block)."""
    gb = common(GB)
    agg = rep_mean(gb, ["resid", "resname"], ["dG_kcal_mol"])
    agg["dG_kcal_mol_sem"] = agg.dG_kcal_mol_sd / np.sqrt(agg.n)
    if "dG_kcal_mol_sem_block" in gb:
        blk = gb.groupby(["system", "resid"]).dG_kcal_mol_sem_block.mean().rename("blk").reset_index()
        agg = agg.merge(blk, on=["system", "resid"], how="left")
        one = agg.n == 1
        agg.loc[one, "dG_kcal_mol_sem"] = agg.loc[one, "blk"]
    return agg


def fig_gbsa():
    if GB.empty:
        return
    agg = gbsa_residue_agg()
    sys_ = present(agg)
    has_le = not sc("LE_gbsa_kcal_mol_HA").empty
    fig, axes = plt.subplots(1, 3 if has_le else 2, figsize=(18 if has_le else 15, 4.5),
                             gridspec_kw={"width_ratios": [3.5, 1, 1] if has_le else [3.5, 1]})
    a, b = axes[0], axes[1]
    w = 0.8 / len(sys_)
    for i, s in enumerate(sys_):
        d = agg[agg.system == s].sort_values("resid")
        lab = LABELS[s] + (" (n=1: EE por bloques)" if d.n.max() == 1 else "")
        a.bar(d.resid + (i - (len(sys_) - 1) / 2) * w, d.dG_kcal_mol_mean, width=w,
              yerr=d.dG_kcal_mol_sem.fillna(0), error_kw={"lw": 0.6, "capsize": 1.2},
              color=COLORS[s], label=lab)
    a.axhline(0, color="k", lw=0.8)
    resname_axis(a, agg)
    a.set_xlabel("Residuo")
    a.set_ylabel("ΔG por residuo (kcal/mol)")
    a.set_title("Descomposición MM/GBSA por residuo (media ± error estándar entre réplicas)", pad=28)
    a.legend(fontsize=8)
    bar_systems(b, sc("dG_gbsa_kcal_mol"), "ΔG total (kcal/mol)", err="sem")
    b.set_title("ΔG de unión (± EE)")
    if has_le:
        bar_systems(axes[2], sc("LE_gbsa_kcal_mol_HA"), "−ΔG / N átomos pesados (kcal/mol)", err="sem",
                    fmt="{:.3f}")
        nha = GBT[GBT.metric == "n_heavy_atoms_ligand"].groupby("system").value.first()
        import textwrap
        txt = "; ".join(f"{LABELS[k].replace('C99 + ', '')} {int(v)}" for k, v in nha.items() if k in sys_)
        axes[2].set_title("Eficiencia de ligando (± EE)\n" + "\n".join(textwrap.wrap("átomos pesados: " + txt, 48)),
                          fontsize=9)
    save(fig, "12_mmgbsa")

    fig, axes = plt.subplots(1, len(sys_), figsize=(4.3 * len(sys_), 4.3))
    for ax, s in zip(np.atleast_1d(axes), sys_):
        d = agg[agg.system == s].nsmallest(10, "dG_kcal_mol_mean").iloc[::-1]
        ax.barh(d.resname + d.resid.astype(str), d.dG_kcal_mol_mean, xerr=d.dG_kcal_mol_sem.fillna(0),
                color=COLORS[s], capsize=2)
        ax.set_xlabel("ΔG (kcal/mol), ± EE")
        ax.set_title(f"Top 10 — {LABELS[s]}" + (" (n=1)" if d.n.max() == 1 else ""), fontsize=10)
        ax.grid(axis="y", visible=False)
    save(fig, "13_mmgbsa_top_residuos")


def fig_residence():
    """25: tiempo de residencia por residuo; 26_*: heatmap residuo × átomo del ligando."""
    if RES.empty:
        return
    from matplotlib.colors import LogNorm
    _j = next((ROOT / LIG_SYS[0]).glob("rep*/residence/residence_by_residue.json"), None)
    t0 = float(json.load(open(_j)).get("parameters", {}).get("equil_ns", EQ_NS)) if _j else EQ_NS
    win = T_END - t0
    r = common(RES, "prot_resid")
    r = r.assign(rt=r.res_time_mean_ns.where(r.n_events > 0))
    g = r.groupby(["system", "prot_resid"])
    agg = pd.DataFrame({"rt": g.rt.mean(), "rt_sem": g.rt.std(ddof=1) / np.sqrt(g.rt.count()),
                        "occ": g.occupancy.mean(), "occ_sem": g.occupancy.std(ddof=1) / np.sqrt(g.occupancy.count()),
                        "mx": g.res_time_max_ns.max(), "cens": g.n_censored.sum(), "n": g.replica.nunique()}).reset_index()
    sys_ = present(agg)
    fig, (a, b) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for s in sys_:
        d = agg[agg.system == s].sort_values("prot_resid")
        lab = LABELS[s] + (" (n=1)" if d.n.max() == 1 else "")
        a.errorbar(d.prot_resid, d.rt, yerr=d.rt_sem.fillna(0), fmt="-", marker=MARKERS[s], ms=4, lw=1.3,
                   color=COLORS[s], label=lab, capsize=1.5, elinewidth=0.6)
        b.plot(d.prot_resid, d.occ, "-", marker=MARKERS[s], ms=3.5, lw=1.3, color=COLORS[s], label=lab)
        b.fill_between(d.prot_resid, d.occ - d.occ_sem.fillna(0), d.occ + d.occ_sem.fillna(0),
                       color=COLORS[s], alpha=0.15, lw=0)
    a.set_yscale("log")
    a.axhline(win, color="#777", ls="--", lw=0.8)
    a.text(RES_LO, win * 1.12, f"ventana completa ({win:.0f} ns)", va="bottom", fontsize=7, color="#555")
    a.set_ylabel("Tiempo de residencia medio (ns)")
    a.set_title("Tiempo de residencia del ligando por residuo (media de la duración de los contactos; "
                "media ± EE entre réplicas)\nen la línea discontinua el contacto dura toda la ventana: "
                "es un mínimo (evento censurado)", fontsize=10, pad=26)
    a.legend(fontsize=8, ncol=2)
    resname_axis(a, agg.merge(r[["prot_resid", "prot_resname"]].drop_duplicates(), on="prot_resid"),
                 rc="prot_resid", nc="prot_resname")
    b.set_ylabel("Ocupación (fracción de frames)")
    b.set_xlabel("Residuo")
    b.set_ylim(0, 1.02)
    cfg = json.load(open(next((ROOT / sys_[0]).glob("rep*/residence/residence_by_residue.json"))))
    par = cfg.get("parameters", {})
    fig.text(0.5, -0.01, f"Contacto: algún átomo del residuo a ≤ {par.get('cutoff_nm', 0.6)} nm del ligando; "
             f"cada {cfg.get('dt_ns')} ns, {t0:.0f}–{T_END:.0f} ns; huecos ≤ {par.get('gap_ns')} ns no cortan un "
             "evento; con varias copias se juntan los eventos de todas.", ha="center", fontsize=8, color="#444")
    save(fig, "25_residencia_por_residuo")

    # ------------------------------------------- heatmaps residuo × átomo del ligando
    if RESA.empty:
        return
    A = common(RESA, "prot_resid")
    pooled = (A.groupby(["system", "lig_atom", "lig_label", "lig_group", "lig_order", "prot_resid", "prot_resname"])
              [["n_events", "total_time_ns"]].sum().reset_index())
    pooled["rt"] = np.where(pooled.n_events > 0, pooled.total_time_ns / pooled.n_events.clip(lower=1), np.nan)
    vmax = np.nanmax(pooled.rt)
    norm = LogNorm(vmin=max(0.1, np.nanmin(pooled.rt)), vmax=vmax)
    for s in present(pooled):
        d = pooled[pooled.system == s]
        M = (d.pivot(index="lig_order", columns="prot_resid", values="rt").sort_index()
             .reindex(columns=sorted(pooled.prot_resid.unique())))       # mismas columnas en todos
        meta = d.drop_duplicates("lig_order").set_index("lig_order").loc[M.index]
        res = list(M.columns)
        rn = pooled.drop_duplicates("prot_resid").set_index("prot_resid").prot_resname
        labels = list(meta.lig_label)
        groups = list(meta.lig_group)
        scheme = ""
        jm = next((ROOT / s).glob("rep*/residence/residence_by_residue.json"), None)
        if jm:
            j = json.load(open(jm))
            scheme = f"{j.get('ligand_resname', '')}, nomenclatura: {j.get('ligand_scheme', '')}"
        fig, ax = plt.subplots(figsize=(max(9, 0.27 * len(res) + 3.5), max(5, 0.2 * len(M) + 2)))
        im = ax.pcolormesh(np.arange(len(res) + 1), np.arange(len(M) + 1), np.ma.masked_invalid(M.values),
                           cmap="magma_r", norm=norm, edgecolors="#eeeeee", linewidth=0.2)
        ax.set_xticks(np.arange(len(res)) + 0.5, [f"{rn[x][:3]}{x}" for x in res], rotation=90, fontsize=6.5)
        ax.set_yticks(np.arange(len(M)) + 0.5, labels, fontsize=6.5)
        ax.invert_yaxis()
        ax.grid(False)
        # separadores y nombres de grupo (anillos A–D, mesos, sustituyentes...)
        edges = [0] + [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]] + [len(groups)]
        for k in range(len(edges) - 1):
            lo, hi = edges[k], edges[k + 1]
            if lo > 0:
                ax.axhline(lo, color="k", lw=0.8)
            ax.annotate(groups[lo], xy=(0, (lo + hi) / 2), xycoords=("axes fraction", "data"),
                        xytext=(-46, 0), textcoords="offset points", ha="right", va="center",
                        fontsize=8, fontweight="bold")
        ax.set_xlabel("Residuo de C99")
        ax.set_ylabel("")
        cb = fig.colorbar(im, ax=ax, pad=0.01, shrink=0.8)
        cb.set_label("Tiempo de residencia medio (ns, escala log)")
        nrep = RESA.loc[RESA.system == s, "replica"].nunique()
        ax.set_title(f"{LABELS[s]}: tiempo de residencia por residuo × átomo del ligando ({scheme})\n"
                     f"{nrep} réplica(s) y todas las copias juntas (Σ duración / Σ eventos); "
                     f"cada átomo pesado incluye sus H; blanco = sin contacto", fontsize=9.5)
        save(fig, f"26_residencia_heatmap_{s}")


def fig_cluster():
    sizes = cluster_sizes()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.6]})
    bar_systems(axes[0], sc("n_clusters"), "Nº de clusters (corte 0.2 nm)", fmt="{:.1f}")
    bar_systems(axes[1], sc("cluster1_pct"), "Población cluster principal (%)")
    a = axes[2]
    w = 0.8 / len(SYSTEMS)
    for i, s in enumerate(SYSTEMS):
        arr = [sizes[k] for k in sizes if k[0] == s]
        if not arr:
            continue
        n = 8
        mat = np.array([np.pad(x[:n], (0, max(0, n - len(x)))) for x in arr])
        a.bar(np.arange(1, n + 1) + (i - (len(SYSTEMS) - 1) / 2) * w, mat.mean(0), width=w,
              yerr=mat.std(0, ddof=1) if len(arr) > 1 else None, error_kw={"lw": 0.6, "capsize": 1},
              color=COLORS[s], label=LABELS[s])
    a.set_xlabel("ID de cluster")
    a.set_ylabel("Población (%)")
    a.set_xticks(range(1, 9))
    a.legend(fontsize=7)
    a.set_title("Poblaciones de los 8 primeros clusters")
    fig.suptitle(f"Clustering conformacional ({EQ_NS:.0f}–{T_END:.0f} ns) — {legend_note()}", fontsize=10)
    save(fig, "14_clusters")


def fig_confmap():
    """Mapa conformacional tilt TMD vs ángulo YMD–Gly zipper: ver confmap_figures.py."""
    import confmap_figures
    confmap_figures.run(ROOT, OUT, eq_ns=EQ_NS, labels=dict(LABELS), colors=dict(COLORS))


def fig_diff_vs_apo():
    """Diferencia por residuo respecto a C99_apo (media entre réplicas)."""
    ref = "C99_apo"
    if ref not in SYSTEMS:
        return
    others = [s for s in SYSTEMS if s != ref]
    panels = [(rep_mean(HEL, ["resid"], ["frac_alpha"]), "frac_alpha_mean", "Δ fracción α"),
              (rep_mean(RMSF, ["resid"], ["rmsf_nm"]), "rmsf_nm_mean", "Δ RMSF (nm)")]
    if not INS.empty:
        panels.append((rep_mean(INS, ["resid"], ["n_waters"]), "n_waters_mean", "Δ nº aguas"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 1.0 + 0.55 * len(others) * len(panels) + 0.6 * len(panels)),
                             sharex=True)
    for ax, (agg, col, lab) in zip(axes, panels):
        piv = agg.pivot(index="system", columns="resid", values=col).reindex(columns=COMMON)
        diff = piv.loc[[s for s in others if s in piv.index]] - piv.loc[ref]
        lim = np.nanmax(np.abs(diff.values))
        im = ax.imshow(diff.values, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
                       extent=[RES_LO - .5, RES_HI + .5, len(diff) - .5, -.5])
        ax.set_yticks(range(len(diff)), [LABELS[s] + (" (n=1)" if len(REPS[s]) == 1 else "") for s in diff.index],
                      fontsize=8)
        ax.grid(False)
        fig.colorbar(im, ax=ax, label=lab, pad=0.01)
        ax.set_title(f"{lab} respecto a {LABELS[ref]} (rojo = mayor que apo)", fontsize=9, loc="left")
    axes[-1].set_xlabel("Residuo")
    save(fig, "18_diferencias_vs_apo")


def write_table():
    t = SC.groupby(["metric", "system"]).value.agg(media="mean", de=lambda v: v.std(ddof=1), n="count")
    t = t.reset_index()
    t["metric"] = pd.Categorical(t.metric, list(SC_LABELS))
    t["system"] = pd.Categorical(t.system, SYSTEMS)
    t = t.sort_values(["metric", "system"])
    t.to_csv(OUT / "tabla_resumen_sistemas.csv", index=False, float_format="%.4g")
    SC.to_csv(OUT / "tabla_resumen_replicas.csv", index=False, float_format="%.4g")
    wide = t.assign(txt=[f"{m:.3g} ± {d:.2g}" if n > 1 else f"{m:.3g} (n=1)"
                         for m, d, n in zip(t.media, t.de, t.n)]).pivot(index="metric", columns="system", values="txt")
    print(wide.to_string())


if __name__ == "__main__":
    for f in [fig_summary, fig_rmsf, fig_helicity, fig_kink_tilt, fig_insertion, fig_contacts,
              fig_gbsa, fig_residence, fig_cluster, fig_confmap, fig_helicity_time, fig_diff_vs_apo, write_table]:
        print(f.__name__)
        f()
    if MISSING:
        print("\nArchivos que faltan (esos sistemas no aparecen en la figura correspondiente):")
        for m in MISSING:
            print("  -", m)
