#!/usr/bin/env python3
"""Figuras estadísticas para el artículo (complementan a paper_figures.py; mismas convenciones).

Importa paper_figures.py (estilo, datos, numeración de C99) y escribe en graficas_paper/:

  03_kink_tilt/
    04a_kink_vs_time_stats.png               media entre réplicas ± DE entre réplicas (réplica atípica aparte)
    04a_kink_vs_time_replicas_<sistema>.png  cada réplica + media del sistema
    04a_kink_cumulative_mean.png             media acumulada desde el fin del equilibrado (convergencia)
    05a_kink_distribution_stats.png          histograma medio ± DE entre réplicas + media ± IC95, test vs apo
                                             y leave-one-out de la réplica atípica
    05a_kink_distribution_replicas_<sistema>.png  histograma de cada réplica
    05a_kink_replica_means.png               media de cada réplica (± EE por bloques) + media ± IC95 del sistema
    05a_kink_jsd_matrix.png                  distancia de Jensen–Shannon entre réplicas (dentro / entre sistemas)
    kink_stats_*.csv, kink_jsd.csv, kink_replicas_atipicas.csv
  10_mapa_conformacional/
    24x_free_energy_face_vs_opening_vs_experimental_<sistema>.png  como la fig. 24 pero ΔG = 0 en el bin de la
                                             estructura experimental (solo sistemas con --exp)
    exp_reference_dG.csv, exp_confmap_<sistema>.json (descriptores de exp.pdb, scripts/confmap_ref.py)
  leyendas_figuras.md                        se le añade la sección de estas figuras

y en estructuras_representativas/frames_seleccionados.csv los frames que luego extrae
scripts/extract_structures.py: mínimo global de las figs. 16 y 24 de cada sistema, frame más
cercano a la estructura experimental en la proyección de la fig. 24x y frame de máximo kink de
los sistemas de --max-kink.

Estadística: la unidad independiente es la RÉPLICA (los frames de una réplica están
correlacionados). Media del sistema = media de las medias de réplica; IC95 con t de Student
(n−1 g.l.); comparación con apo = t de Welch sobre las medias de réplica, p corregida por Holm;
tamaño del efecto = g de Hedges. Error dentro de cada réplica = EE por bloques (8 bloques).
Réplica atípica: difiere de la media de las demás réplicas de su sistema más que la DE del kink
dentro de una réplica y con |z| > 3.29 (EE por bloques); se repite la estadística sin ella.

Uso (lo lanza la regla figures del Snakefile, después de paper_figures.py):
  python scripts/figures/paper_figures_stats.py --root results \
      --exp C99_chol=test/c99_chol/exp.pdb C99_verte_dock=test/c99_verte_dock/exp.pdb
  (--out OTRA_CARPETA para probar sin tocar graficas_paper)
"""
import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--root", default="results")
ap.add_argument("--out", default=None, help="por defecto ROOT/graficas_paper")
ap.add_argument("--structures", default=None, help="por defecto ROOT/estructuras_representativas")
ap.add_argument("--max-kink", nargs="*", default=["C99_verte_dock"], help="sistemas de los que guardar el frame de máximo kink")
ap.add_argument("--exp", nargs="*", default=["C99_chol=test/c99_chol/exp.pdb",
                                              "C99_verte_dock=test/c99_verte_dock/exp.pdb"],
                help="SISTEMA=exp.pdb (estructura de referencia experimental)")
ap.add_argument("--hinge-vertex", default="29-32", help="= confmap.hinge_vertex del config")
ap.add_argument("--blocks", type=int, default=8, help="bloques para el EE dentro de cada réplica")
ap.add_argument("--kinked-deg", type=float, default=30.0, help="umbral de 'TMD doblada' para el reparto por réplica")
ap.add_argument("--no-titles", action="store_true")
ARGS = ap.parse_args()
ROOT = Path(ARGS.root).resolve()
OUTP = Path(ARGS.out).resolve() if ARGS.out else ROOT / "graficas_paper"
STRUCT = Path(ARGS.structures).resolve() if ARGS.structures else ROOT / "estructuras_representativas"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv = [sys.argv[0], "--root", str(ROOT), "--out", str(OUTP)] + (["--no-titles"] if ARGS.no_titles else [])
import paper_figures as pf  # noqa: E402  (carga datos y estilo; no genera figuras)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

pf.OUT = OUTP
LSS = ["-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 1))]
FK = "03_kink_tilt"
FC = "10_mapa_conformacional"
M = "kink_deg"
XL = "TMD kink angle (°)"
REF_CMAP = "RdBu_r"           # divergente (apta para daltonismo): azul = más estable que la referencia


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        out[i] = run
    return out


def stars(p):
    if not np.isfinite(p):
        return "n/a"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def hedges_g(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / sp * (1 - 3 / (4 * (na + nb) - 9)) if sp > 0 else np.nan


def ci95(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def js_distance(p, q):
    from scipy.spatial.distance import jensenshannon
    return float(jensenshannon(p, q, base=2))


# ====================================================================== kink: estadística
def kink_stats():
    KT = pf.KT
    if KT.empty or M not in KT:
        print("Sin kink_tilt.csv")
        return None
    eq = KT[KT.time_ns >= pf.EQ].dropna(subset=[M])
    systems = pf.present(eq)
    # --- por réplica: media, DE, EE por bloques
    rows = []
    for (s, r), d in eq.groupby(["system", "replica"]):
        d = d.sort_values("time_ns")
        edges = np.linspace(pf.EQ, d.time_ns.max() + 1e-9, ARGS.blocks + 1)
        bm = [d.loc[(d.time_ns >= a) & (d.time_ns < b), M].mean() for a, b in zip(edges[:-1], edges[1:])]
        bm = np.array([x for x in bm if np.isfinite(x)])
        rows.append(dict(system=s, replica=r, n_frames=len(d), mean=d[M].mean(), sd=d[M].std(ddof=1),
                         median=d[M].median(), block_sem=bm.std(ddof=1) / np.sqrt(len(bm)),
                         n_blocks=len(bm)))
    rep = pd.DataFrame(rows)
    # --- por sistema
    srows = []
    for s in systems:
        v = rep.loc[rep.system == s, "mean"].values
        within = np.sqrt(np.mean(rep.loc[rep.system == s, "sd"] ** 2))
        between = v.std(ddof=1) if len(v) > 1 else np.nan
        srows.append(dict(system=s, label=pf.label(s), n_replicas=len(v), mean=v.mean(), sd_between=between,
                          sem=between / np.sqrt(len(v)) if len(v) > 1 else np.nan, ci95=ci95(v),
                          sd_within=within,
                          between_fraction=(between ** 2 / (between ** 2 + within ** 2)) if len(v) > 1 else np.nan,
                          min_rep=v.min(), max_rep=v.max()))
    sysd = pd.DataFrame(srows)
    # --- comparaciones: todos los pares, t de Welch sobre medias de réplica, Holm
    crow = []
    for a, b in itertools.combinations(systems, 2):
        va, vb = rep.loc[rep.system == a, "mean"].values, rep.loc[rep.system == b, "mean"].values
        if len(va) > 1 and len(vb) > 1:
            t, p = stats.ttest_ind(vb, va, equal_var=False)
        else:
            t, p = np.nan, np.nan
        crow.append(dict(system_a=a, system_b=b, diff_b_minus_a=vb.mean() - va.mean(), t_welch=t, p=p,
                         hedges_g=hedges_g(vb, va), n_a=len(va), n_b=len(vb), vs_apo=a == "C99_apo"))
    comp = pd.DataFrame(crow)
    # --- réplica atípica: difiere de la media de las demás réplicas del sistema (a) más que la DE de los
    #     frames dentro de una réplica (efecto grande) y (b) de forma significativa con el EE por bloques
    #     (|z| > 3.29, p < 0.001). Se repite la estadística sin ella (leave-one-out).
    apo_v = rep.loc[rep.system == "C99_apo", "mean"].values
    frows = []
    for s in systems:
        d = rep[rep.system == s].reset_index(drop=True)
        kink_tot = (eq.loc[eq.system == s, M] > ARGS.kinked_deg).sum()
        for i, r in d.iterrows():
            o = d.drop(i)
            share = ((eq.system == s) & (eq.replica == r.replica) & (eq[M] > ARGS.kinked_deg)).sum()
            row = dict(system=s, replica=r.replica, mean=r["mean"], kinked_frac=(eq.loc[(eq.system == s) & (eq.replica == r.replica), M] > ARGS.kinked_deg).mean(),
                       share_of_system_kinked_frames=share / kink_tot if kink_tot else np.nan)
            if len(o) >= 2:
                mo = o["mean"].mean()
                se = np.sqrt(r.block_sem ** 2 + (o.block_sem ** 2).sum() / len(o) ** 2)
                row.update(mean_others=mo, diff_vs_others=r["mean"] - mo, z_vs_others=(r["mean"] - mo) / se,
                           sd_within_others=np.sqrt(np.mean(o.sd ** 2)))
                row["atypical"] = bool(abs(row["z_vs_others"]) > 3.29 and abs(row["diff_vs_others"]) > row["sd_within_others"])
                v = o["mean"].values
                row.update(loo_mean=v.mean(), loo_ci95=ci95(v))
                if s != "C99_apo" and len(apo_v) > 1:
                    row["loo_p_vs_apo"] = stats.ttest_ind(v, apo_v, equal_var=False)[1]
            else:
                row["atypical"] = False
            frows.append(row)
    flags = pd.DataFrame(frows)
    # con pocas réplicas, si una es atípica las demás también lo parecen frente a "las otras" (que la incluyen):
    # solo se marca aquella cuya exclusión deja las demás réplicas más parecidas entre sí (menor IC95 sin ella)
    if "z_vs_others" in flags:
        for s_, g in flags[flags.atypical].groupby("system"):
            keep = g.loo_ci95.idxmin()
            flags.loc[g.index.drop(keep), "atypical"] = False
    comp["p_holm_all_pairs"] = holm(comp.p)
    comp["p_holm_vs_apo"] = np.nan
    m = comp.vs_apo
    comp.loc[m, "p_holm_vs_apo"] = holm(comp.loc[m, "p"])
    # --- Jensen–Shannon entre histogramas de réplica
    bins = np.linspace(0, np.nanpercentile(eq[M], 99.5), 50)
    H = {k: np.histogram(d[M], bins=bins)[0] / len(d) for k, d in eq.groupby(["system", "replica"])}
    jrows = []
    for (k1, h1), (k2, h2) in itertools.combinations(H.items(), 2):
        jrows.append(dict(system_1=k1[0], rep_1=k1[1], system_2=k2[0], rep_2=k2[1], jsd=js_distance(h1, h2)))
    jsd = pd.DataFrame(jrows)
    d = pf.OUT / FK
    d.mkdir(parents=True, exist_ok=True)
    rep.to_csv(d / "kink_stats_replicas.csv", index=False, float_format="%.4g")
    sysd.to_csv(d / "kink_stats_sistemas.csv", index=False, float_format="%.4g")
    comp.to_csv(d / "kink_stats_comparaciones.csv", index=False, float_format="%.4g")
    jsd.to_csv(d / "kink_jsd.csv", index=False, float_format="%.4g")
    flags.to_csv(d / "kink_replicas_atipicas.csv", index=False, float_format="%.4g")
    return eq, systems, rep, sysd, comp, jsd, bins, flags


def ptext(comp, s):
    r = comp[(comp.system_a == "C99_apo") & (comp.system_b == s)]
    if r.empty:
        return ""
    p = r.p_holm_vs_apo.iloc[0]
    return stars(p)


def fig_kink(res):
    eq, systems, rep, sysd, comp, jsd, bins, flags = res
    atyp = flags[flags.atypical]
    out_of = {s: pf.nrep(s) for s in systems}

    def atyp_of(s):
        a = atyp[atyp.system == s]
        return None if a.empty else a.iloc[0]
    atyp_txt = (f"A replica is flagged as atypical when its mean differs from the mean of the other replicas of the same "
                f"system by more than the within-replica SD of the kink (large effect) and significantly given the "
                f"block standard errors (|z| > 3.29, p < 0.001); statistics are then repeated without it "
                f"(leave-one-out). Kinked frames: kink > {ARGS.kinked_deg:.0f}°.")
    found = "; ".join(f"{pf.label(r.system)} replica {int(r.replica)} (mean {r['mean']:.1f}° vs {r.mean_others:.1f}° "
                      f"in the other replicas; {100 * r.share_of_system_kinked_frames:.0f}% of the system's kinked "
                      f"frames; without it {r.loo_mean:.1f} ± {r.loo_ci95:.1f}°)" for _, r in atyp.iterrows())
    found = (f"Atypical replicas: {found}. The kinked population of that system therefore comes from a single "
             f"replica and is not reproduced by the others." if found else "No atypical replicas.")
    KT = pf.KT
    defs = "Kink: angle between the axes of the N- and C-terminal TMD segments (0° = straight helix)."
    stat_txt = (f"Statistics use the replica as the independent unit: system mean = mean of replica means; 95% CI from "
                f"Student's t with n − 1 d.f.; comparison with apo = Welch's t-test on replica means, Holm-corrected "
                f"(* p < 0.05, ** p < 0.01, *** p < 0.001, n.s. not significant, n/a fewer than two replicas). "
                f"Within-replica error = block standard error ({ARGS.blocks} blocks).")
    nt = pf.n_text(systems)

    # ---------------- 05a: histograma medio ± DE entre réplicas + forest de medias
    fig = plt.figure(figsize=(pf.W1 + 0.4, 3.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.6], hspace=0.06)
    axf, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    xc = (bins[:-1] + bins[1:]) / 2
    for s in systems:
        hs = np.array([np.histogram(d[M], bins=bins, density=True)[0]
                       for _, d in eq[eq.system == s].groupby("replica")])
        mu = hs.mean(axis=0)
        ax.plot(xc, mu, color=pf.COLORS[s], lw=1.2, drawstyle="steps-mid")
        if len(hs) > 1:
            sd = hs.std(axis=0, ddof=1)
            ax.fill_between(xc, np.maximum(mu - sd, 0), mu + sd, color=pf.COLORS[s], alpha=0.18, lw=0, step="mid")
        a = atyp_of(s)
        if a is not None:
            v = eq.loc[(eq.system == s) & (eq.replica == a.replica), M]
            h1 = np.histogram(v, bins=bins, density=True)[0] / len(hs)        # su aporte a la media
            reps_ = sorted(eq.loc[eq.system == s, "replica"].unique())
            loo = np.delete(hs, reps_.index(a.replica), axis=0).mean(axis=0)  # media sin la réplica atípica
            ax.plot(xc, loo, color=pf.COLORS[s], lw=0.9, ls="--", drawstyle="steps-mid")
            k = np.argmax(np.where(xc > ARGS.kinked_deg, h1, 0))
            ax.annotate(f"replica {int(a.replica)} only\n(1 of {out_of[s]}; "
                        f"{100 * a.share_of_system_kinked_frames:.0f}% of\nframes > {ARGS.kinked_deg:.0f}°)",
                        (xc[k], h1[k]), xytext=(xc[k], h1[k] + 0.25 * np.nanmax(mu)), ha="center", fontsize=5.5,
                        color=pf.COLORS[s], arrowprops=dict(arrowstyle="-", lw=0.5, color=pf.COLORS[s]))
    for i, s in enumerate(systems[::-1]):
        r = sysd[sysd.system == s].iloc[0]
        v = rep.loc[rep.system == s, "mean"].values
        axf.errorbar(r["mean"], i, xerr=None if np.isnan(r.ci95) else r.ci95, fmt=pf.MARKERS[s], color=pf.COLORS[s],
                     ms=4, capsize=2, lw=0.9, mec="black", mew=0.4)
        axf.scatter(v, np.full(len(v), i), s=6, facecolor="white", edgecolor=pf.COLORS[s], lw=0.5, zorder=3)
        a = atyp_of(s)
        txt = ptext(comp, s) if s != "C99_apo" else ""
        if a is not None:
            axf.errorbar(a.loo_mean, i - 0.32, xerr=None if np.isnan(a.loo_ci95) else a.loo_ci95, fmt=pf.MARKERS[s],
                         ms=3.5, color=pf.COLORS[s], mfc="white", capsize=1.5, lw=0.7)
            axf.annotate(f"rep {int(a.replica)}", (a["mean"], i), xytext=(0, 3.5), textcoords="offset points",
                         ha="center", va="bottom", fontsize=5, color=pf.COLORS[s])
            if s != "C99_apo" and np.isfinite(a.get("loo_p_vs_apo", np.nan)):
                txt += f" / w/o rep {int(a.replica)}: {stars(a.loo_p_vs_apo)}"
        if txt:
            axf.text(1.01, i, txt, transform=axf.get_yaxis_transform(), va="center", fontsize=5.5)
    axf.set_yticks(range(len(systems)), [pf.short(s).replace("\n", " ") for s in systems[::-1]], fontsize=5.5)
    axf.set_ylim(-0.6, len(systems) - 0.4)
    axf.set_xlim(bins[0], bins[-1])
    ax.set_xlim(bins[0], bins[-1])
    axf.tick_params(axis="x", labelbottom=False)
    axf.spines["bottom"].set_visible(False)
    axf.tick_params(axis="x", length=0)
    ax.set_xlabel(XL)
    ax.set_ylabel("Probability density")
    pf.legend_out(ax, pf.sys_handles(systems) + [
        Line2D([], [], color=pf.COLORS[r.system], lw=0.9, ls="--",
               label=f"{pf.short(r.system).replace(chr(10), ' ')} w/o rep {int(r.replica)}") for _, r in atyp.iterrows()])
    if not ARGS.no_titles:
        axf.set_title("TMD kink angle distribution", fontsize=9)
    pf.save(fig, FK, "05a_kink_distribution_stats",
            f"Probability distribution of the TMD kink angle of C99 ({pf.WIN}). Lines: mean of the per-replica "
            f"histograms; shaded bands: ± 1 SD across replicas (replica-to-replica variability). Top: mean of the "
            f"replica means ± 95% CI (filled symbols) and the individual replica means (open circles); symbols at the "
            f"right give the comparison with apo (all replicas / without the atypical replica). Dashed line and "
            f"open symbol: mean histogram and system mean (± 95% CI) recomputed without the atypical replica. {found} {defs} {stat_txt} {atyp_txt} {nt}.", "05a")

    # ---------------- 05a por sistema: histograma de cada réplica
    for s in systems:
        fig, ax = plt.subplots(figsize=(pf.W1, 2.5))
        hs = []
        for k, (r, d) in enumerate(eq[eq.system == s].groupby("replica")):
            rr = rep[(rep.system == s) & (rep.replica == r)].iloc[0]
            ax.hist(d[M], bins=bins, density=True, histtype="step", lw=0.9, color=pf.COLORS[s], ls=LSS[k % len(LSS)],
                    label=f"Replica {r}: {rr['mean']:.1f} ± {rr.block_sem:.1f}°")
            hs.append(np.histogram(d[M], bins=bins, density=True)[0])
        ax.plot(xc, np.mean(hs, axis=0), color="black", lw=1.0, drawstyle="steps-mid", label="Mean of replicas")
        ax.set_xlim(bins[0], bins[-1])
        ax.set_xlabel(XL)
        ax.set_ylabel("Probability density")
        js = jsd[(jsd.system_1 == s) & (jsd.system_2 == s)].jsd
        h, l = ax.get_legend_handles_labels()
        extra = [Line2D([], [], lw=0, label=f"JS distance between replicas: {js.mean():.2f}" if len(js) else "")]
        pf.legend_out(ax, h + extra)
        pf.title(ax, f"Kink distribution per replica — {pf.label(s)}")
        pf.save(fig, FK, f"05a_kink_distribution_replicas_{s}",
                f"TMD kink angle distribution of each replica of the {pf.label(s)} system ({pf.WIN}); black: mean of "
                f"the replica histograms. Legend: replica mean ± block standard error ({ARGS.blocks} blocks) and mean "
                f"pairwise Jensen–Shannon distance between replica histograms (0 = identical, 1 = no overlap). {defs}",
                "05a")

    # ---------------- medias por réplica
    fig, ax = plt.subplots(figsize=(pf.W1, 2.7))
    for xi, s in enumerate(systems):
        d = rep[rep.system == s].sort_values("replica")
        jit = np.linspace(-0.18, 0.18, len(d)) if len(d) > 1 else np.zeros(1)
        ax.errorbar(xi + jit, d["mean"], yerr=d.block_sem, fmt="o", ms=3, color=pf.COLORS[s], mfc="white", mew=0.7,
                    lw=0.7, capsize=1.5)
        r = sysd[sysd.system == s].iloc[0]
        ax.errorbar(xi + 0.32, r["mean"], yerr=None if np.isnan(r.ci95) else r.ci95, fmt=pf.MARKERS[s], ms=5,
                    color=pf.COLORS[s], mec="black", mew=0.4, lw=1.1, capsize=3)
        a = atyp_of(s)
        if a is not None:
            k = list(d.replica).index(a.replica)
            ax.annotate(f"rep {int(a.replica)}\n(atypical)", (xi + jit[k], a["mean"]), xytext=(-14, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=5.5, color=pf.COLORS[s],
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=pf.COLORS[s]))
            ax.errorbar(xi + 0.32, a.loo_mean, yerr=None if np.isnan(a.loo_ci95) else a.loo_ci95, fmt=pf.MARKERS[s],
                        ms=4.5, color=pf.COLORS[s], mfc="white", lw=0.8, capsize=2)
    ax.set_ylim(0, max(rep["mean"] + rep.block_sem.fillna(0)).__mul__(1.15))   # el ángulo no es negativo
    for xi, s in enumerate(systems):
        if s != "C99_apo":
            a = atyp_of(s)
            t = ptext(comp, s) + (f"\nw/o rep {int(a.replica)}: {stars(a.loo_p_vs_apo)}" if a is not None
                                  and np.isfinite(a.get("loo_p_vs_apo", np.nan)) else "")
            ax.text(xi + 0.07, 1.0, t, ha="center", va="bottom", fontsize=6,
                    transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(systems)), [pf.short(s) for s in systems], fontsize=6.5)
    ax.set_xlim(-0.6, len(systems) - 0.3)
    ax.set_ylabel("Mean TMD kink angle (°)")
    pf.legend_out(ax, [Line2D([], [], marker="o", mfc="white", color="0.3", lw=0.7, ms=3,
                              label="Replica mean ± block SE"),
                       Line2D([], [], marker="s", color="0.3", mec="black", lw=1.1, ms=5,
                              label="System mean ± 95% CI"),
                       Line2D([], [], marker="s", color="0.3", mfc="white", lw=0.8, ms=4.5,
                              label="Without atypical replica")])
    if not ARGS.no_titles:
        ax.set_title("Replica-level kink statistics", pad=14, fontsize=9)
    pf.save(fig, FK, "05a_kink_replica_means",
            f"Mean TMD kink angle of each replica (open circles; error bars: block standard error, {ARGS.blocks} "
            f"blocks of the {pf.WIN} window) and of each system (filled symbol; mean of replica means ± 95% CI). "
            f"Open symbol: system mean without the atypical replica ± 95% CI. Symbols above each system: comparison "
            f"with apo. {found} {defs} {stat_txt} {atyp_txt} {nt}.", "05a/06a")

    # ---------------- matriz de Jensen–Shannon (dentro / entre sistemas)
    n = len(systems)
    Mx = np.full((n, n), np.nan)
    for i, a in enumerate(systems):
        for j, b in enumerate(systems):
            sel = jsd[((jsd.system_1 == a) & (jsd.system_2 == b)) | ((jsd.system_1 == b) & (jsd.system_2 == a))]
            if a == b:
                sel = sel[sel.rep_1 != sel.rep_2]
            if len(sel):
                Mx[i, j] = sel.jsd.mean()
    fig, ax = plt.subplots(figsize=(pf.W1, 2.9))
    im = ax.imshow(Mx, cmap="Greys", vmin=0, vmax=np.nanmax(Mx) if np.isfinite(Mx).any() else 1)
    for i in range(n):
        for j in range(n):
            if np.isfinite(Mx[i, j]):
                ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if Mx[i, j] > 0.6 * np.nanmax(Mx) else "black",
                        fontweight="bold" if i == j else "normal")
            else:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=5.5, color="0.4")
    labs = [pf.short(s).replace("\n", " ") for s in systems]
    ax.set_xticks(range(n), labs, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(n), labs, fontsize=6)
    for sp in ax.spines.values():
        sp.set_visible(True)
    fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85).set_label("Mean Jensen–Shannon distance")
    pf.title(ax, "Kink distributions: replica vs system differences")
    pf.save(fig, FK, "05a_kink_jsd_matrix",
            f"Mean Jensen–Shannon distance between the TMD kink-angle histograms of pairs of replicas ({pf.WIN}). "
            "Diagonal (bold): replicas of the same system (replica-to-replica variability); off-diagonal: replicas of "
            "different systems. A system difference is only meaningful when the off-diagonal value clearly exceeds both "
            "diagonal values. 0 = identical distributions, 1 = no overlap.", "05a")

    # ---------------- 04a: tiempo, media ± DE entre réplicas
    grid = np.arange(0, pf.T_END + 1e-9, 0.5)
    curves = {}
    for s in systems:
        cur = []
        for r, d in KT[KT.system == s].groupby("replica"):
            d = d.sort_values("time_ns").dropna(subset=[M])
            y = np.interp(grid, d.time_ns.values, pf.rolling(d.time_ns.values, d[M].values),
                          left=np.nan, right=np.nan)
            y[grid > d.time_ns.max() + 1e-6] = np.nan
            cur.append((r, y))
        curves[s] = cur
    fig, ax = plt.subplots(figsize=(pf.W2, 2.4))
    for s in systems:
        Y = np.array([y for _, y in curves[s]])
        mu = np.nanmean(Y, axis=0)
        ax.plot(grid, mu, color=pf.COLORS[s], lw=1.1)
        if len(Y) > 1:
            sd = np.nanstd(Y, axis=0, ddof=1)
            ax.fill_between(grid, np.maximum(mu - sd, 0), mu + sd, color=pf.COLORS[s], alpha=0.15, lw=0)
        a = atyp_of(s)
        if a is not None:
            y = dict(curves[s])[a.replica]
            ax.plot(grid, y, color=pf.COLORS[s], lw=0.7, ls="--")
            k = np.nanargmax(np.where(grid > pf.EQ, y, np.nan))
            ax.annotate(f"{pf.label(s)}, replica {int(a.replica)} only (1 of {out_of[s]})", (grid[k], y[k]),
                        xytext=(6, 2), textcoords="offset points", fontsize=5.5, color=pf.COLORS[s])
    pf.eq_shade(ax)
    ax.set_xlim(0, pf.T_END)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel(XL)
    pf.legend_out(ax, pf.sys_handles(systems))
    pf.title(ax, "TMD kink angle over time (mean ± SD across replicas)")
    pf.save(fig, FK, "04a_kink_vs_time_stats",
            f"TMD kink angle of C99 as a function of time (5-ns running average). Lines: mean over replicas; shaded "
            f"bands: ± 1 SD across replicas at each time; dashed: the atypical replica alone. Grey area: equilibration "
            f"(0–{pf.EQ:.0f} ns). {found} {defs} {atyp_txt} {nt}.",
            "04a")

    for s in systems:
        fig, ax = plt.subplots(figsize=(pf.W2, 2.3))
        hs = []
        for k, (r, y) in enumerate(curves[s]):
            rr = rep[(rep.system == s) & (rep.replica == r)]
            lab = f"Replica {r}" + (f" ({rr['mean'].iloc[0]:.1f} ± {rr.block_sem.iloc[0]:.1f}°)" if len(rr) else "")
            ax.plot(grid, y, color=pf.COLORS[s], lw=0.7, ls=LSS[k % len(LSS)], alpha=0.9)
            hs.append(Line2D([], [], color=pf.COLORS[s], lw=0.8, ls=LSS[k % len(LSS)], label=lab))
        Y = np.array([y for _, y in curves[s]])
        ax.plot(grid, np.nanmean(Y, axis=0), color="black", lw=1.1)
        r = sysd[sysd.system == s].iloc[0]
        ax.axhline(r["mean"], color="black", lw=0.6, ls="--", xmin=pf.EQ / pf.T_END)
        hs += [Line2D([], [], color="black", lw=1.1, label="Mean of replicas"),
               Line2D([], [], color="black", lw=0.6, ls="--",
                      label=f"Mean {pf.WIN}: {r['mean']:.1f}°" + ("" if np.isnan(r.ci95) else f" ± {r.ci95:.1f} (95% CI)"))]
        pf.eq_shade(ax)
        ax.set_xlim(0, pf.T_END)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel(XL)
        pf.legend_out(ax, hs)
        pf.title(ax, f"TMD kink angle per replica — {pf.label(s)}")
        pf.save(fig, FK, f"04a_kink_vs_time_replicas_{s}",
                f"TMD kink angle of each replica of the {pf.label(s)} system (5-ns running average); black: mean over "
                f"replicas; dashed: mean over the analysis window {pf.WIN}. Legend: replica mean ± block standard "
                f"error ({ARGS.blocks} blocks). Grey area: equilibration. {defs}", "04a")

    # ---------------- convergencia: media acumulada
    fig, ax = plt.subplots(figsize=(pf.W2, 2.4))
    for s in systems:
        for k, (r, d) in enumerate(eq[eq.system == s].groupby("replica")):
            d = d.sort_values("time_ns")
            ax.plot(d.time_ns, d[M].expanding().mean(), color=pf.COLORS[s], lw=0.8, ls=LSS[k % len(LSS)])
    ax.set_xlim(pf.EQ, pf.T_END)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Cumulative mean kink (°)")
    nmax = max(pf.nrep(s) for s in systems)
    pf.legend_out(ax, pf.sys_handles(systems) + [Line2D([], [], lw=0, label="")] +
                  [Line2D([], [], color="0.3", lw=0.8, ls=LSS[k % len(LSS)], label=f"Replica {k + 1}")
                   for k in range(nmax)])
    pf.title(ax, "Convergence of the mean kink angle")
    pf.save(fig, FK, "04a_kink_cumulative_mean",
            f"Cumulative mean of the TMD kink angle of each replica from the end of equilibration ({pf.EQ:.0f} ns). "
            "Flat curves indicate a converged replica mean; the spread of the end points within a system is the "
            f"replica-to-replica variability used in the statistics. {defs} {nt}.", "04a")


# ====================================================================== ΔG respecto a la estructura experimental
def exp_reference():
    """Como la fig. 24 (cara de la JMD alrededor del Gly zipper vs apertura JMD–TMD), pero con ΔG = 0 en el bin de
    la estructura experimental en lugar del mínimo global."""
    CM = pf.CM
    H, Az = "hinge_angle_deg", "ymd_face_azimuth_deg"
    if CM.empty or H not in CM:
        return
    exps = dict(x.split("=", 1) for x in ARGS.exp)
    d = pf.OUT / FC
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("16x_*.png"):                                      # versión anterior (ejes de la fig. 16)
        old.unlink()
    eq = CM[CM.time_ns >= pf.EQ]
    RT = pf.RT
    # misma rejilla, suavizado y recorte que la fig. 24 de paper_figures.py
    ab, hb = 8.0, 3.0
    lo = float(np.floor(min(60, np.nanpercentile(eq[H], 0.2)) / 10) * 10)
    axe, hye = np.arange(-180, 180 + ab, ab), np.arange(lo, 180 + hb, hb)
    axc, hyc = (axe[:-1] + axe[1:]) / 2, (hye[:-1] + hye[1:]) / 2
    xw = np.r_[axc[-1] - 360, axc, axc[0] + 360]
    wrap = lambda z: np.concatenate([z[:, -1:], z, z[:, :1]], axis=1)

    def h2(dd):
        h, _, _ = np.histogram2d(dd[Az], dd[H], bins=[axe, hye])
        p = pf.gaussian_filter(h, 1.0, mode=["wrap", "nearest"])
        return (100 * p / p.sum()).T

    def hpd_frac(p, v):
        return float(p[p >= v].sum() / p.sum())

    hv = f"{pf.rl(pf.HINGE_VTX[0])}–{pf.rl(pf.HINGE_VTX[1])}"
    hdef = (f"JMD–TMD opening: angle between the TMD axis and the vector from the start of the TMD (Cα centroid of "
            f"{hv}) to the JMD centroid (180° = extended, 90° = L-shaped). JMD face: azimuth of the JMD centroid around "
            f"the glycine-zipper axis (0° = side of the {pf.GLY_TXT} glycines, ±180° = opposite side).")
    rows = []
    for s, pdb in exps.items():
        if s not in pf.present(eq):
            print(f"  {s}: sin confmap en {ROOT}")
            continue
        pdb = Path(pdb).resolve()                                         # relativa a la carpeta de trabajo
        js = d / f"exp_confmap_{s}.json"
        if not js.exists() or js.stat().st_mtime < pdb.stat().st_mtime:
            subprocess.run([sys.executable, str(HERE.parent / "confmap_ref.py"), "--pdb", str(pdb),
                            "--hinge-vertex", ARGS.hinge_vertex, "-o", str(js)], check=True)
        ex = json.load(open(js))
        ex_x, ex_y = ex[Az], ex[H]
        ix = int(np.clip(np.searchsorted(axe, ex_x) - 1, 0, len(axc) - 1))
        iy = np.searchsorted(hye, ex_y) - 1
        inside = 0 <= iy < len(hyc)
        sets = [("pooled", eq[eq.system == s])] + [(f"rep{r}", g) for r, g in eq[eq.system == s].groupby("replica")]
        for name, g in sets:
            p = h2(g)
            pe = p[iy, ix] if inside else 0.0
            iym, ixm = np.unravel_index(np.argmax(p), p.shape)
            daz = ((g[Az] - ex_x + 180) % 360 - 180).abs()
            rows.append(dict(system=s, set=name, n_frames=len(g), exp_jmd_face_deg=ex_x, exp_jmd_tmd_opening_deg=ex_y,
                             p_exp_bin_pct=pe, p_max_bin_pct=p.max(),
                             dG_exp_minus_min_kcal=(-RT * np.log(pe / p.max())) if pe > 0 else np.inf,
                             md_min_jmd_face_deg=axc[ixm], md_min_jmd_tmd_opening_deg=hyc[iym],
                             exp_inside_hpd_fraction=hpd_frac(p, pe) if pe > 0 else 1.0,
                             frac_frames_within_1bin=float(((daz <= ab) & ((g[H] - ex_y).abs() <= hb)).mean())))
        p = h2(eq[eq.system == s])
        pe = p[iy, ix] if inside else 0.0
        if pe <= 0:
            print(f"  {s}: la estructura experimental cae en un bin no muestreado; no se puede referenciar ΔG")
            continue
        with np.errstate(divide="ignore"):
            gmin = -RT * np.log(p / p.max())
            g = -RT * np.log(p / pe)
        dg_exp = -RT * np.log(pe / p.max())
        gm = np.ma.masked_where(~np.isfinite(wrap(gmin)) | (wrap(gmin) > 4), wrap(g))   # misma zona que la fig. 24
        lo_g, hi_g = -dg_exp, 4 - dg_exp
        lev = np.arange(np.floor(lo_g * 4) / 4, hi_g + 0.01, 0.25)
        norm = TwoSlopeNorm(vmin=min(lo_g, -0.25), vcenter=0.0, vmax=max(hi_g, 0.25))
        fig, ax = plt.subplots(figsize=(pf.W1 + 0.5, 2.9))
        cf = ax.contourf(xw, hyc, gm, levels=lev, cmap=REF_CMAP, norm=norm)
        cs = [c for c in np.arange(np.ceil(lo_g), hi_g, 1.0) if abs(c) > 1e-9]
        if cs:
            ax.contour(xw, hyc, gm, levels=cs, colors="0.25", linewidths=0.35, alpha=0.8)
        ax.contour(xw, hyc, gm, levels=[0], colors="black", linewidths=0.8, linestyles="--")
        iym, ixm = np.unravel_index(np.argmax(p), p.shape)
        ax.plot(axc[ixm], hyc[iym], "*", ms=9, color="white", mec="black", mew=0.5)
        ax.plot(ex_x, ex_y, "X", ms=7, color="#E69F00", mec="black", mew=0.6)
        ax.axvline(0, color="#7A7A7A", lw=0.5, ls=":")
        ax.axhline(90, color="#7A7A7A", lw=0.5, ls=":")
        ax.set_xlim(-180, 180)
        ax.set_xticks(range(-180, 181, 90))
        ax.set_ylim(lo, 180)
        ax.set_xlabel("JMD face around the Gly zipper (°)")
        ax.set_ylabel("JMD–TMD opening (°)")
        cb = fig.colorbar(cf, ax=ax, pad=0.02)
        cb.set_label("ΔG relative to experimental (kcal mol$^{-1}$)")
        cb.set_ticks([t for t in range(int(np.floor(lo_g)), int(np.ceil(hi_g)) + 1) if lo_g - 1e-9 <= t <= hi_g + 1e-9])
        ax.legend(handles=[Line2D([], [], marker="X", lw=0, ms=6, color="#E69F00", mec="black", label="Experimental"),
                           Line2D([], [], marker="*", lw=0, ms=8, color="white", mec="black", label="MD minimum"),
                           Line2D([], [], color="black", lw=0.8, ls="--", label="ΔG = 0")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=6, handletextpad=0.3,
                  columnspacing=0.8)
        pf.title(ax, pf.label(s))
        rp = pd.DataFrame([r for r in rows if r["system"] == s and r["set"] != "pooled"])
        fin = rp.dG_exp_minus_min_kcal.replace(np.inf, np.nan).dropna()
        rep_txt = (f" Per replica, the experimental bin lies {fin.mean():.2f} ± {fin.std(ddof=1):.2f} kcal/mol (mean ± "
                   f"SD, n = {len(fin)}) above that replica's own minimum." if len(fin) > 1 else "")
        nsamp = int((rp.dG_exp_minus_min_kcal == np.inf).sum())
        if nsamp:
            rep_txt += f" {nsamp} replica(s) never visit the experimental bin."
        pf.save(fig, FC, f"24x_free_energy_face_vs_opening_vs_experimental_{s}",
                f"Free-energy landscape of the C99 juxtamembrane domain in the {pf.label(s)} system referenced to the "
                f"experimental structure: ΔG = −RT ln(P/P$_{{exp}}$) (T = 310.15 K), where P$_{{exp}}$ is the "
                f"probability of the {ab:.0f}°×{hb:.0f}° bin that contains the experimental structure (orange cross; "
                f"JMD face {ex_x:.1f}°, JMD–TMD opening {ex_y:.1f}°, computed from exp.pdb with the same definitions "
                f"as the trajectories). Same histogram, periodic smoothing (σ = 1 bin) and window as Fig. 24 "
                f"({pf.WIN}, {pf.nrep(s)} replica(s) pooled). Blue: conformations more stable than the experimental "
                f"one; red: less stable; dashed: ΔG = 0. Star: MD global minimum (face {axc[ixm]:.0f}°, opening "
                f"{hyc[iym]:.0f}°); the experimental conformation lies {dg_exp:.2f} kcal/mol above it and inside the "
                f"{100 * hpd_frac(p, pe):.0f}% highest-density region.{rep_txt} Grey contours every 1 kcal/mol; white "
                f"background: not sampled or > 4 kcal/mol above the MD minimum (as in Fig. 24). {hdef}", "24")
    if rows:
        pd.DataFrame(rows).to_csv(d / "exp_reference_dG.csv", index=False, float_format="%.4g")


# ====================================================================== frames de las estructuras representativas
def select_frames():
    """Frames reales que representan los mínimos de los mapas (mismos histogramas que las figs. 16, 24 y 24x) y el
    máximo kink. Dentro del bin elegido se toma el frame más cercano a su centro (o a la estructura experimental),
    con distancias normalizadas por el ancho del bin y el azimut tratado como periódico."""
    CM = pf.CM
    rows = []
    if not CM.empty and "tmd_tilt_deg" in CM:
        eq = CM[CM.time_ns >= pf.EQ]
        X, Y = "tmd_tilt_deg", "ymd_zipper_angle_deg"
        H, Az = "hinge_angle_deg", "ymd_face_azimuth_deg"
        XB, YB = 2.0, 3.0                                                # fig. 16
        xr1 = float(np.ceil(max(50, np.nanpercentile(eq[X], 99.8)) / 10) * 10)
        e16 = (np.arange(0, xr1 + XB, XB), np.arange(0, 180 + YB, YB))
        ab, hb = 8.0, 3.0                                                # figs. 24 / 24x
        lo = float(np.floor(min(60, np.nanpercentile(eq[H], 0.2)) / 10) * 10)
        e24 = (np.arange(-180, 180 + ab, ab), np.arange(lo, 180 + hb, hb))
        exps = dict(x.split("=", 1) for x in ARGS.exp)

        def nearest(d, xn, yn, tx, ty, bx, by, periodic):
            dx = d[xn] - tx
            if periodic:
                dx = (dx + 180) % 360 - 180
            dist = np.hypot(dx / bx, (d[yn] - ty) / by)
            return d.loc[dist.idxmin()], float(dist.min())

        for s in pf.present(eq):
            d = eq[eq.system == s]
            for kind, fig, (xn, yn), (xe, ye), bw, per, mode in (
                    ("min_tilt_vs_jmd_zipper", "16", (X, Y), e16, (XB, YB), False, None),
                    ("min_face_vs_opening", "24/24x", (Az, H), e24, (ab, hb), True, ["wrap", "nearest"])):
                h, _, _ = np.histogram2d(d[xn], d[yn], bins=[xe, ye])
                pmap = pf.gaussian_filter(h, 1.0, mode=mode) if mode else pf.gaussian_filter(h, 1.0)
                ix, iy = np.unravel_index(np.argmax(pmap), pmap.shape)
                cx, cy = (xe[ix] + xe[ix + 1]) / 2, (ye[iy] + ye[iy + 1]) / 2
                r, dist = nearest(d, xn, yn, cx, cy, *bw, per)
                rows.append(dict(structure_id=f"{s}_{kind}", kind=kind, figure=fig, system=s, replica=int(r.replica),
                                 time_ns=round(float(r.time_ns), 3), target=f"global minimum bin ({cx:.0f}; {cy:.0f})",
                                 in_target_bin=dist <= 0.5 * np.sqrt(2), **{c: r[c] for c in (X, Y, H, Az)}))
            if s in exps:
                js = pf.OUT / FC / f"exp_confmap_{s}.json"
                if js.exists():
                    ex = json.load(open(js))
                    r, dist = nearest(d, Az, H, ex[Az], ex[H], ab, hb, True)
                    rows.append(dict(structure_id=f"{s}_closest_to_experimental", kind="closest_to_experimental",
                                     figure="24x", system=s, replica=int(r.replica), time_ns=round(float(r.time_ns), 3),
                                     target=f"experimental structure ({ex[Az]:.0f}; {ex[H]:.0f})",
                                     in_target_bin=dist <= 0.5 * np.sqrt(2), **{c: r[c] for c in (X, Y, H, Az)}))
    KT = pf.KT
    for s in ARGS.max_kink:
        d = KT[KT.system == s].dropna(subset=[M]) if not KT.empty else KT
        if d is None or d.empty:
            continue
        r = d.loc[d[M].idxmax()]
        rows.append(dict(structure_id=f"{s}_max_kink", kind="max_kink", figure="04a/05a", system=s,
                         replica=int(r.replica), time_ns=round(float(r.time_ns), 3), target="maximum TMD kink angle",
                         in_target_bin=True, kink_deg=r[M]))
    if rows:
        STRUCT.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        if not KT.empty:                                                 # kink de cada frame elegido
            k = KT.set_index(["system", "replica", KT.time_ns.round(3)])[M]
            df["kink_deg"] = [k.get((s, r, t), np.nan) for s, r, t in zip(df.system, df.replica, df.time_ns)]
        df.to_csv(STRUCT / "frames_seleccionados.csv", index=False, float_format="%.4g")
        print(f"  -> {len(df)} frames en {STRUCT / 'frames_seleccionados.csv'}")


MARK = "<!-- paper_figures_stats.py -->"


def write_captions():
    """Añade (o reemplaza) la sección de estas figuras en leyendas_figuras.md."""
    f = pf.OUT / "leyendas_figuras.md"
    old = f.read_text(encoding="utf-8") if f.exists() else "# Leyendas de las figuras (graficas_paper)\n"
    old = old.split(MARK)[0].rstrip() + "\n\n"
    lines = [MARK, "", "# Estadística del kink y referencia experimental (paper_figures_stats.py)", ""]
    for fn, rel, cap in pf.CAPTIONS:
        lines += [f"## {fn}" + (f"  (relacionada con {rel})" if rel else ""), "", cap, ""]
    f.write_text(old + "\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    res = kink_stats()
    if res:
        fig_kink(res)
    exp_reference()
    select_frames()
    write_captions()
    print(f"{len(pf.CAPTIONS)} figuras en {pf.OUT}")
