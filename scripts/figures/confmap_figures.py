#!/usr/bin/env python3
"""Figuras del mapa conformacional: tilt de la TMD vs ángulo YMD–Gly zipper.

Lee results/<sistema>/rep*/confmap/confmap.csv (scripts/confmap.py) y su .json (regiones).
Se puede correr solo o desde make_figures.py:

  python scripts/figures/confmap_figures.py --root results --out results/figuras

Figuras:
  15_confmap_tilt_TMD_vs_YMD_zipper   mapa de probabilidad por sistema (réplicas juntas)
  16_confmap_energia_libre            el mismo mapa como ΔG = −RT ln(P/Pmax)
  19_confmap_distribuciones           distribuciones 1D (tilt TMD, ángulo YMD–zipper, tilt YMD)
  20_confmap_series_tiempo            series temporales (media móvil 5 ns)
  21_confmap_contacto_ligando         mapa con / sin ligando a <= cutoff de la YMD o el zipper
  22_confmap_bisagra_YMD_TMD          apertura YMD–TMD en el tiempo (se abre / se cierra) y cara
  23_confmap_cara_vs_apertura         mapa: cara de la YMD (azimut alrededor del zipper) vs apertura YMD–TMD
  24_confmap_cara_vs_apertura_energia el mismo mapa como ΔG
  tabla_confmap.csv                   medianas y medias por sistema y réplica
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
ORDER = ["C99_apo", "C99_chol", "C99_verte_dock", "C99_verte_varias", "C99_ISO"]
LABELS = {"C99_apo": "C99 apo", "C99_chol": "C99 + CHL",
          "C99_verte_dock": "C99 + verte (dock)", "C99_verte_varias": "C99 + verte (14 copias)",
          "C99_ISO": "C99 + ISO (14 copias)"}
COLORS = {"C99_apo": "#6b6b6b", "C99_chol": "#2a9d4b", "C99_verte_dock": "#1f6fb4",
          "C99_verte_varias": "#e07b00", "C99_ISO": "#b03a8c"}
RT = 0.0019872 * 310.15            # kcal/mol a 310.15 K (temperature_K del pipeline)
X, Y = "tmd_tilt_deg", "ymd_zipper_angle_deg"
XB, YB = 2.0, 3.0                  # tamaño de bin (°)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
})


def load(root, eq_ns):
    dfs, meta = [], {}
    systems = [s for s in ORDER if (root / s).is_dir()] + sorted(
        p.name for p in root.glob("C99_*") if p.is_dir() and p.name not in ORDER)
    for s in systems:
        for f in sorted((root / s).glob("rep*/confmap/confmap.csv")):
            d = pd.read_csv(f)
            if X not in d:
                print(f"  [aviso] {f} es del formato antiguo (sin {X}); se omite")
                continue
            d["system"] = s
            d["replica"] = int(f.parts[-3][3:])
            dfs.append(d)
            j = f.with_suffix(".json")
            if j.exists() and s not in meta:
                meta[s] = json.load(open(j))
    if not dfs:
        raise SystemExit("No hay confmap.csv con el formato nuevo en %s" % root)
    df = pd.concat(dfs, ignore_index=True)
    return df, df[df.time_ns >= eq_ns].copy(), meta


def region_text(meta):
    """'YMD K16–V24 (resid 4–12)' etc. a partir del .json de confmap."""
    m = next(iter(meta.values()), {})
    reg = m.get("regions", {})
    num = "Aβ" if m.get("numbering") == "abeta" else "resid"

    def one(k, name):
        r = reg.get(k)
        if not r:
            return name
        a, b = r["input"].split("-")
        rr = r["resid"]
        return f"{name} {num} {a}–{b} (resid {rr[0]}–{rr[1]})"
    gly = reg.get("zipper_gly", [])
    gtxt = ", ".join(f"G{g['input']}" for g in gly)
    return one("ymd", "YMD"), one("zipper", "Gly zipper") + (f" [{gtxt}]" if gtxt else ""), one("tmd", "TMD")


def coil_note(ax, d, thr=0.15):
    """Aviso en el panel si la YMD no es hélice (eje = dirección principal de un coil)."""
    lin = d["ymd_linearity"].median()
    if lin > thr:
        ax.text(0.03, 0.03, f"YMD sin hélice (linealidad mediana {lin:.2f});\n"
                "su eje es la dirección principal de un coil", transform=ax.transAxes, fontsize=7,
                va="bottom", color="#b00000", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))


def hist2d(d, xr, yr, sigma=1.0):
    h, xe, ye = np.histogram2d(d[X], d[Y], bins=[np.arange(xr[0], xr[1] + XB, XB),
                                                  np.arange(yr[0], yr[1] + YB, YB)])
    p = gaussian_filter(h, sigma) if sigma else h
    p = 100 * p / p.sum()
    return p.T, xe, ye                      # p[y, x] en % por bin


def hpd_levels(p, qs=(0.5, 0.9)):
    """Niveles de P que encierran la fracción q de la probabilidad (contornos HPD)."""
    v = np.sort(p.ravel())[::-1]
    c = np.cumsum(v) / v.sum()
    return sorted({float(v[min(np.searchsorted(c, q), len(v) - 1)]) for q in qs})


def save(fig, out, name, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  ->", name)


def rolling(t, y, win_ns=5.0):
    dt = np.median(np.diff(t)) if len(t) > 1 else 1.0
    w = max(1, int(round(win_ns / dt)))
    return pd.Series(np.asarray(y, float)).rolling(w, center=True, min_periods=1).mean().values


def circ_median_deg(a):
    """Dirección media circular (°) de ángulos en −180–180."""
    r = np.deg2rad(np.asarray(a, float))
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


def fig_hinge(full, eq, systems, labels, colors, title_n, eq_ns, t_end, out, meta, win=50.0):
    """Apertura de la bisagra YMD–TMD por réplica en el tiempo + distribuciones + cara."""
    H, A = "hinge_angle_deg", "ymd_face_azimuth_deg"
    ls = ["-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 1))]
    n = len(systems)
    fig = plt.figure(figsize=(3.4 * n + 0.6, 8.2))
    gs = fig.add_gridspec(2, n * 2, height_ratios=[1.15, 1], hspace=0.42, wspace=0.5)
    top = [fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(n)]
    for ax in top[1:]:
        ax.sharey(top[0])
    rows = []
    for ax, s in zip(top, systems):
        for k, (r, d) in enumerate(full[full.system == s].groupby("replica")):
            d = d.sort_values("time_ns")
            t, y = d.time_ns.values, d[H].values
            first = np.median(y[(t >= eq_ns) & (t < eq_ns + win)])
            last = np.median(y[t > t_end - win])
            slope = np.polyfit(t[t >= eq_ns], y[t >= eq_ns], 1)[0] * 100
            rows.append(dict(system=s, replica=r, hinge_inicio_eq=first, hinge_final=last,
                             hinge_cambio=last - first, hinge_pendiente_deg_100ns=slope,
                             face_azimut_medio=circ_median_deg(d.loc[d.time_ns >= eq_ns, A])))
            ax.plot(t, rolling(t, y), color=colors[s], lw=1.0, ls=ls[k % len(ls)], alpha=0.9,
                    label=f"rep{r}: {first:.0f}° → {last:.0f}°")
        ax.axvspan(0, eq_ns, color="#bbbbbb", alpha=0.18, lw=0)
        for ref in (90, 180):
            ax.axhline(ref, color="#999", lw=0.6, ls=":")
        ax.set_title(title_n(s), fontsize=10)
        ax.set_xlabel("Tiempo (ns)")
        ax.legend(fontsize=7, loc="lower left", handlelength=2.2)
    top[0].set_ylabel("Apertura YMD–TMD (°)")
    top[0].set_ylim(min(30, np.nanpercentile(full[H], 0.5) - 5), 182)
    for ax in top[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)

    # distribuciones de la apertura
    bot = gs[1, :].subgridspec(1, 2, wspace=0.18)
    axd = fig.add_subplot(bot[0])
    bins = np.linspace(0, 180, 73)
    for s in systems:
        d = eq[eq.system == s]
        axd.hist(d[H], bins=bins, density=True, histtype="step", lw=1.6, color=colors[s], label=title_n(s))
        meds = d.groupby("replica")[H].median()
        axd.plot(meds, np.full(len(meds), -0.002 - 0.0025 * systems.index(s)), "|", ms=8, mew=1.5,
                 color=colors[s], clip_on=False)
    for ref, txt in ((90, "en L"), (180, "extendida")):
        axd.axvline(ref, color="#999", lw=0.6, ls=":")
        axd.text(ref - 2, axd.get_ylim()[1] * 0.97, txt, ha="right", va="top", fontsize=7, color="#666")
    lo = float(np.floor(min(60, np.nanpercentile(eq[H], 0.2)) / 10) * 10)
    axd.set_xlim(lo, 180)
    axd.set_xlabel(f"Apertura YMD–TMD (°)  [{eq_ns:.0f}–{t_end:.0f} ns; rayitas = mediana de cada réplica]")
    axd.set_ylabel("Densidad")
    axd.legend(fontsize=7, loc="upper left")

    # cara: azimut alrededor del zipper (0° = cara de las glicinas)
    axa = fig.add_subplot(bot[1])
    bins = np.linspace(-180, 180, 49)
    for s in systems:
        d = eq[eq.system == s]
        axa.hist(d[A], bins=bins, density=True, histtype="step", lw=1.6, color=colors[s])
    axa.axvline(0, color="#999", lw=0.6, ls=":")
    axa.set_xlim(-180, 180)
    axa.set_xticks(range(-180, 181, 60))
    gly = ", ".join(f"G{g['input']}" for g in next(iter(meta.values()), {}).get("regions", {}).get("zipper_gly", []))
    axa.set_xlabel(f"Cara de la YMD: azimut alrededor del eje del zipper (°)\n0° = lado de las glicinas ({gly}); ±180° = lado opuesto")
    axa.set_ylabel("Densidad")

    hv = next(iter(meta.values()), {}).get("regions", {}).get("hinge_vertex", {})
    vtxt = f"Aβ {hv['input'].replace('-', '–')}" if hv else "inicio de la TMD"
    fig.suptitle("Bisagra YMD–TMD: ¿la YMD se abre o se cierra sobre la TMD?\n"
                 f"ángulo entre dos vectores que nacen en el inicio de la TMD (vértice = Cα {vtxt}): uno por el eje "
                 "de la TMD y otro al centroide de la YMD.\n180° = extendida, 90° = en L, < 90° = cerrada sobre la TMD.  "
                 f"Arriba: media móvil 5 ns; leyenda = mediana de los primeros {win:.0f} ns tras el equilibrado → últimos {win:.0f} ns",
                 fontsize=10, y=0.995)
    save(fig, out, "22_confmap_bisagra_YMD_TMD", tight=False)
    return rows


def fig_face_hinge(eq, systems, colors, title_n, eq_ns, t_end, out, meta, ab=8.0, hb=3.0):
    """Mapas 23/24: azimut de la YMD alrededor del zipper (x, circular) vs apertura YMD–TMD (y)."""
    A, H = "ymd_face_azimuth_deg", "hinge_angle_deg"
    lo = float(np.floor(min(60, np.nanpercentile(eq[H], 0.2)) / 10) * 10)
    xe, ye = np.arange(-180, 180 + ab, ab), np.arange(lo, 180 + hb, hb)
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    xw = np.r_[xc[-1] - 360, xc, xc[0] + 360]                      # una columna envuelta a cada lado
    wrap = lambda z: np.ma.concatenate([z[:, -1:], z, z[:, :1]], axis=1) if np.ma.isMA(z) \
        else np.concatenate([z[:, -1:], z, z[:, :1]], axis=1)
    maps = {}
    for s in systems:
        d = eq[eq.system == s]
        h, _, _ = np.histogram2d(d[A], d[H], bins=[xe, ye])
        p = gaussian_filter(h, 1.0, mode=["wrap", "nearest"])     # el azimut es circular
        maps[s] = (100 * p / p.sum()).T                            # p[y, x]
    m = next(iter(meta.values()), {}).get("regions", {})
    gly = ", ".join(f"G{g['input']}" for g in m.get("zipper_gly", []))
    hv = m.get("hinge_vertex", {})
    xlab = f"Cara de la YMD: azimut alrededor del eje del Gly zipper (°)   [0° = lado de {gly}; ±180° = lado opuesto]"
    ylab = "Apertura YMD–TMD (°)"
    foot = (f"Apertura = ángulo entre el eje de la TMD y el vector al centroide de la YMD, ambos desde el inicio de la TMD "
            f"(Cα Aβ {hv.get('input', '29-32').replace('-', '–')}); 180° = extendida, 90° = en L.  "
            f"{eq_ns:.0f}–{t_end:.0f} ns, réplicas juntas.")

    def panels(title):
        fig, axes = plt.subplots(1, len(systems), figsize=(3.6 * len(systems) + 1.2, 4.6),
                                 sharex=True, sharey=True, squeeze=False)
        return fig, axes[0]

    def decorate(ax, s):
        ax.axvline(0, color="#777", lw=0.6, ls=":")
        ax.axhline(90, color="#777", lw=0.6, ls=":")
        ax.set_title(title_n(s), fontsize=10)
        ax.set_xlim(-180, 180)
        ax.set_xticks(range(-180, 181, 90))
        ax.set_ylim(lo, 180)
        ax.grid(alpha=0.15)

    # 23: probabilidad
    vmax = max(p.max() for p in maps.values())
    fig, axes = panels("")
    for ax, s in zip(axes, systems):
        p = maps[s]
        im = ax.pcolormesh(xe, ye, np.ma.masked_less(p, 1e-4), cmap="magma_r", vmin=0, vmax=vmax,
                           shading="flat", rasterized=True)
        ax.contour(xw, yc, wrap(p), levels=hpd_levels(p), colors="k", linewidths=[0.6, 1.1], linestyles=["--", "-"])
        decorate(ax, s)
    axes[0].set_ylabel(ylab)
    fig.supxlabel(xlab, y=-0.01, fontsize=10)
    fig.colorbar(im, ax=list(axes), label=f"Probabilidad (% por bin {ab:.0f}°×{hb:.0f}°)", shrink=0.85, pad=0.01)
    fig.suptitle("Mapa conformacional de la YMD: cara alrededor del Gly zipper vs apertura YMD–TMD\n"
                 "contornos: 50 % (continuo) y 90 % (discontinuo) de los frames",
                 fontsize=11, y=1.04)
    fig.text(0.5, -0.08, foot, ha="center", fontsize=8, color="#444")
    save(fig, out, "23_confmap_cara_vs_apertura", tight=False)

    # 24: energía libre
    gmax = 4.0
    fig, axes = panels("")
    for ax, s in zip(axes, systems):
        p = maps[s]
        with np.errstate(divide="ignore"):
            g = -RT * np.log(p / p.max())
        g = np.ma.masked_where(~np.isfinite(g) | (g > gmax), g)
        cf = ax.contourf(xw, yc, wrap(g), levels=np.arange(0, gmax + 0.01, 0.25), cmap="viridis")
        ax.contour(xw, yc, wrap(g), levels=[1, 2, 3], colors="white", linewidths=0.5, alpha=0.7)
        iy, ix = np.unravel_index(np.argmax(p), p.shape)
        ax.plot(xc[ix], yc[iy], marker="*", ms=12, color="white", mec="k", mew=0.6, zorder=6)
        right = xc[ix] > 60
        ax.annotate(f"mín: {xc[ix]:.0f}°, {yc[iy]:.0f}°", (xc[ix], yc[iy]), xytext=(-6 if right else 6, -14),
                    textcoords="offset points", fontsize=7, ha="right" if right else "left",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
        decorate(ax, s)
    axes[0].set_ylabel(ylab)
    fig.supxlabel(xlab, y=-0.01, fontsize=10)
    cb = fig.colorbar(cf, ax=list(axes), shrink=0.85, pad=0.01)
    cb.set_label("ΔG = −RT ln(P/Pmáx) (kcal/mol)", labelpad=8)
    fig.suptitle("Paisaje de energía libre: cara de la YMD vs apertura YMD–TMD (T = 310.15 K)\n"
                 "blanco = no muestreado o > 4 kcal/mol; ★ = mínimo", fontsize=11, y=1.04)
    fig.text(0.5, -0.08, foot, ha="center", fontsize=8, color="#444")
    save(fig, out, "24_confmap_cara_vs_apertura_energia", tight=False)


def run(root=HERE.parent, out=HERE, eq_ns=100.0, contact_nm=0.6, labels=None, colors=None):
    labels, colors = labels or LABELS, colors or COLORS
    root, out = Path(root), Path(out)
    full, eq, meta = load(root, eq_ns)
    systems = [s for s in ORDER if s in set(eq.system)] + sorted(set(eq.system) - set(ORDER))
    for s in systems:
        labels.setdefault(s, s)
        colors.setdefault(s, "#8c564b")
    nrep = {s: eq.loc[eq.system == s, "replica"].nunique() for s in systems}
    t_end = full.time_ns.max()
    ymd_t, zip_t, tmd_t = region_text(meta)
    xlab = f"Tilt de la TMD respecto a la normal (°)"
    ylab = "Ángulo YMD – Gly zipper (°)"
    foot = f"{ymd_t};  {zip_t};  {tmd_t}.  {eq_ns:.0f}–{t_end:.0f} ns, réplicas juntas."
    xr = (0.0, float(np.ceil(max(50, np.nanpercentile(eq[X], 99.8)) / 10) * 10))
    yr = (0.0, 180.0)
    title_n = lambda s: labels[s] + (f"  (n={nrep[s]})" if nrep[s] != 3 else "")

    # ------------------------------------------------ 15: mapa de probabilidad
    maps = {s: hist2d(eq[eq.system == s], xr, yr) for s in systems}
    vmax = max(m[0].max() for m in maps.values())
    fig, axes = plt.subplots(1, len(systems), figsize=(3.6 * len(systems) + 1.2, 4.6),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes[0]
    for ax, s in zip(axes, systems):
        p, xe, ye = maps[s]
        pm = np.ma.masked_less(p, 1e-4)
        im = ax.pcolormesh(xe, ye, pm, cmap="magma_r", vmin=0, vmax=vmax, shading="flat", rasterized=True)
        xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
        ax.contour(xc, yc, p, levels=hpd_levels(p), colors="k", linewidths=[0.6, 1.1], linestyles=["--", "-"])   # niveles: [90 %, 50 %]
        ax.set_title(title_n(s), fontsize=10)
        ax.set_xlim(xr)
        ax.set_ylim(yr)
        ax.set_yticks(range(0, 181, 30))
        ax.grid(alpha=0.15)
        coil_note(ax, eq[eq.system == s])
    axes[0].set_ylabel(ylab)
    fig.supxlabel(xlab, y=-0.01, fontsize=10)
    fig.colorbar(im, ax=list(axes), label=f"Probabilidad (% por bin {XB:.0f}°×{YB:.0f}°)", shrink=0.85, pad=0.01)
    fig.suptitle("Mapa conformacional: tilt de la TMD vs ángulo entre la YMD y el Gly zipper\n"
                 "contornos: 50 % (continuo) y 90 % (discontinuo) de los frames",
                 fontsize=11, y=1.04)
    fig.text(0.5, -0.06, foot, ha="center", fontsize=8, color="#444")
    save(fig, out, "15_confmap_tilt_TMD_vs_YMD_zipper", tight=False)

    # ------------------------------------------------ 16: energía libre
    fig, axes = plt.subplots(1, len(systems), figsize=(3.6 * len(systems) + 1.2, 4.6),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes[0]
    gmax = 4.0
    levels = np.arange(0, gmax + 0.01, 0.25)
    for ax, s in zip(axes, systems):
        p, xe, ye = maps[s]
        with np.errstate(divide="ignore"):
            g = -RT * np.log(p / p.max())
        g = np.ma.masked_where(~np.isfinite(g) | (g > gmax), g)
        xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
        cf = ax.contourf(xc, yc, g, levels=levels, cmap="viridis", extend="neither")
        ax.contour(xc, yc, g, levels=[1, 2, 3], colors="white", linewidths=0.5, alpha=0.7)
        iy, ix = np.unravel_index(np.argmax(p), p.shape)
        ax.plot(xc[ix], yc[iy], marker="*", ms=12, color="white", mec="k", mew=0.6, zorder=5)
        ax.annotate(f"mín: {xc[ix]:.0f}°, {yc[iy]:.0f}°", (xc[ix], yc[iy]), xytext=(6, -12),
                    textcoords="offset points", fontsize=7, color="k",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
        ax.set_title(title_n(s), fontsize=10)
        ax.set_xlim(xr)
        ax.set_ylim(yr)
        ax.set_yticks(range(0, 181, 30))
        ax.grid(alpha=0.15)
        coil_note(ax, eq[eq.system == s])
    axes[0].set_ylabel(ylab)
    fig.supxlabel(xlab, y=-0.01, fontsize=10)
    cb = fig.colorbar(cf, ax=list(axes), shrink=0.85, pad=0.01)
    cb.set_label("ΔG = −RT ln(P/Pmáx) (kcal/mol)", labelpad=8)
    fig.suptitle("Paisaje de energía libre conformacional (T = 310.15 K)\n"
                 "blanco = no muestreado o > 4 kcal/mol; ★ = mínimo", fontsize=11, y=1.04)
    fig.text(0.5, -0.04, foot, ha="center", fontsize=8, color="#444")
    save(fig, out, "16_confmap_energia_libre", tight=False)

    # ------------------------------------------------ 19: distribuciones 1D
    metrics = [(X, "Tilt de la TMD (°)", (0, xr[1])), (Y, "Ángulo YMD – Gly zipper (°)", (0, 180)),
               ("ymd_tilt_deg", "Tilt de la YMD (°)  [90° = paralela a la membrana]", (0, 90))]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, (m, lab, rng) in zip(axes, metrics):
        bins = np.linspace(rng[0], rng[1], 61)
        for s in systems:
            d = eq[eq.system == s]
            ax.hist(d[m], bins=bins, density=True, histtype="step", lw=1.6, color=colors[s], label=title_n(s))
            meds = d.groupby("replica")[m].median()
            ax.plot(meds, np.full(len(meds), -0.002 - 0.0025 * systems.index(s)), "|", ms=8, mew=1.5,
                    color=colors[s], clip_on=False)
        ax.set_xlabel(lab)
        ax.set_ylabel("Densidad")
        ax.set_xlim(rng)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Distribuciones ({eq_ns:.0f}–{t_end:.0f} ns, réplicas juntas; rayitas bajo el eje = mediana de cada réplica)")
    save(fig, out, "19_confmap_distribuciones")

    # ------------------------------------------------ 20: series de tiempo
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax, (m, lab, _) in zip(axes, metrics):
        for s in systems:
            curves = []
            for r, d in full[full.system == s].groupby("replica"):
                d = d.sort_values("time_ns")
                curves.append((d.time_ns.values, rolling(d.time_ns.values, d[m].values)))
            for t, y in curves:
                ax.plot(t, y, color=colors[s], lw=0.5, alpha=0.3)
            t0 = curves[0][0]
            ax.plot(t0, np.mean([np.interp(t0, t, y) for t, y in curves], axis=0), color=colors[s], lw=1.6,
                    label=title_n(s))
        ax.axvspan(0, eq_ns, color="#bbbbbb", alpha=0.18, lw=0)
        ax.set_ylabel(lab.split("  [")[0])
    axes[0].legend(fontsize=8, ncol=3, loc="upper right")
    axes[-1].set_xlabel("Tiempo (ns)")
    axes[0].set_title("Series temporales (media móvil 5 ns; gruesa = media de réplicas, finas = réplicas; gris = equilibrado)")
    save(fig, out, "20_confmap_series_tiempo")

    # ------------------------------------------------ 21: con / sin contacto del ligando
    lig_sys = [s for s in systems if "dist_ymd_lig_nm" in eq and eq.loc[eq.system == s, "dist_ymd_lig_nm"].notna().any()]
    rows_ct = []
    if lig_sys:
        fig, axes = plt.subplots(1, len(lig_sys), figsize=(3.9 * len(lig_sys) + 0.6, 4.6),
                                 sharex=True, sharey=True, squeeze=False)
        axes = axes[0]
        for ax, s in zip(axes, lig_sys):
            d = eq[eq.system == s]
            ct = (d.dist_ymd_lig_nm <= contact_nm) | (d.dist_zipper_lig_nm <= contact_nm)
            for flag, color, ls, lab in [(True, colors[s], "-", "con contacto"), (False, "#555555", "--", "sin contacto")]:
                sub = d[ct == flag]
                if len(sub) < 100:
                    ax.plot([], [], color=color, ls=ls, label=f"{lab}: {len(sub)} frames (insuficiente)")
                    continue
                p, xe, ye = hist2d(sub, xr, yr, sigma=1.5)
                xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
                ax.contour(xc, yc, p, levels=hpd_levels(p), colors=color, linestyles=ls, linewidths=[0.8, 1.6])   # [90 %, 50 %]
                ax.plot(sub[X].median(), sub[Y].median(), "X", ms=8, color=color, mec="white", mew=0.8)
                ax.plot([], [], color=color, ls=ls, label=f"{lab}: {100 * len(sub) / len(d):.0f} % frames")
            for r, dr in d.groupby("replica"):
                c = (dr.dist_ymd_lig_nm <= contact_nm) | (dr.dist_zipper_lig_nm <= contact_nm)
                rows_ct.append(dict(system=s, replica=r, frac_contacto_ymd_o_zipper=c.mean(),
                                    frac_contacto_ymd=(dr.dist_ymd_lig_nm <= contact_nm).mean(),
                                    frac_contacto_zipper=(dr.dist_zipper_lig_nm <= contact_nm).mean()))
            ax.set_title(title_n(s), fontsize=10)
            ax.set_xlim(xr)
            ax.set_ylim(yr)
            ax.set_yticks(range(0, 181, 30))
            ax.legend(fontsize=7, loc="lower right")
        axes[0].set_ylabel(ylab)
        fig.supxlabel(xlab, y=-0.01, fontsize=10)
        fig.suptitle(f"Conformación según el contacto del ligando con la YMD o el Gly zipper (≤ {contact_nm} nm)\n"
                     "contornos 50 % (grueso) y 90 % (fino); ✕ = mediana", fontsize=11)
        fig.text(0.5, -0.04, foot, ha="center", fontsize=8, color="#444")
        save(fig, out, "21_confmap_contacto_ligando")

    # ------------------------------------------------ 22: bisagra YMD–TMD
    rows_h = []
    if "hinge_angle_deg" in full:
        rows_h = fig_hinge(full, eq, systems, labels, colors, title_n, eq_ns, t_end, out, meta)
        fig_face_hinge(eq, systems, colors, title_n, eq_ns, t_end, out, meta)

    # ------------------------------------------------ tabla
    cols = [X, Y, "ymd_tilt_deg", "zipper_tilt_deg", "ymd_tmd_angle_deg"]
    cols += [c for c in ("hinge_angle_deg",) if c in eq]
    t = eq.groupby(["system", "replica"])[cols].agg(["median", "mean", "std"])
    t.columns = [f"{c}_{f}" for c, f in t.columns]
    t = t.reset_index()
    if rows_ct:
        t = t.merge(pd.DataFrame(rows_ct), on=["system", "replica"], how="left")
    if rows_h:
        t = t.merge(pd.DataFrame(rows_h), on=["system", "replica"], how="left")
    t["system"] = pd.Categorical(t.system, systems)
    t.sort_values(["system", "replica"]).to_csv(out / "tabla_confmap.csv", index=False, float_format="%.4g")
    print(t.groupby("system", observed=True)[[f"{X}_median", f"{Y}_median", "ymd_tilt_deg_median"]]
          .agg(["mean", "std"]).round(1).to_string())
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results", help="carpeta results/")
    ap.add_argument("--out", default="results/figuras")
    ap.add_argument("--equil-ns", type=float, default=100.0)
    ap.add_argument("--contact-nm", type=float, default=0.6)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    run(a.root, a.out, a.equil_ns, a.contact_nm)
