#!/usr/bin/env python3
"""
residence.py — tiempos de residencia del ligando por residuo de la proteína y por átomo del ligando.

Mismo criterio de contacto que contacts_ndx.py: un residuo de la proteína está en contacto con
una copia del ligando si algún átomo del residuo está a <= --cutoff-nm de algún átomo de esa
copia (con PBC). Para el mapa por átomo, cada átomo pesado del ligando cuenta junto con sus H.

Evento de contacto (para un par residuo–copia, o residuo–átomo de una copia): frames seguidos en
contacto; las interrupciones de hasta --gap-ns se puentean (evita romper un evento por una
fluctuación de un frame). Duración = último − primero + 1 frame. Los eventos de todas las copias
se juntan. Ventana: t >= --equil-ns, cada --dt-ns (mismo paso en todos los sistemas, porque la
duración medida depende de la resolución). Los eventos cortados por el final de la ventana
cuentan con la duración observada (subestiman la residencia de los contactos más largos).

Salidas:
  -o            por residuo: prot_resid, prot_resname, n_events, n_censored (eventos cortados por
                el inicio o el final de la ventana: su duración es un mínimo), total_time_ns, occupancy (fracción
                de frames con alguna copia en contacto), res_time_mean_ns (media de las
                duraciones), res_time_median_ns, res_time_max_ns, tau_ns (ajuste exponencial a la
                función de supervivencia de las duraciones; NaN con < --min-events eventos)
  --atoms       por residuo × átomo pesado del ligando (todos los pares, ceros sin contacto):
                prot_resid, prot_resname, lig_atom (nombre en la topología), lig_label,
                lig_group, lig_order, n_events, total_time_ns, res_time_mean_ns, res_time_max_ns,
                occupancy
  --ligand-map  nomenclatura de los átomos del ligando (ligand_nomenclature.py)

Lee los segmentos ORIGINALES con el .tpr del sistema completo (como insertion.py y confmap.py).
"""
import argparse

import numpy as np
import pandas as pd
from MDAnalysis.lib.distances import capped_distance

import common
from common import die, info, warn
from insertion import frames
from ligand_nomenclature import label_ligand


class Events:
    """Eventos de contacto en streaming para n pares (con puente de huecos de hasta `gap` frames)."""

    def __init__(self, n, gap, keep_durations=False):
        self.start = np.full(n, -1, np.int64)
        self.last = np.full(n, -10**9, np.int64)
        self.n = np.zeros(n, np.int64)
        self.total = np.zeros(n, np.int64)
        self.max = np.zeros(n, np.int64)
        self.cens = np.zeros(n, np.int64)          # eventos cortados por el inicio o el final de la ventana
        self.gap = gap
        self.durs = [[] for _ in range(n)] if keep_durations else None

    def _close(self, idx, final=False):
        if len(idx) == 0:
            return
        d = self.last[idx] - self.start[idx] + 1
        self.cens[idx] += (self.start[idx] == 0) | final
        self.n[idx] += 1
        self.total[idx] += d
        self.max[idx] = np.maximum(self.max[idx], d)
        if self.durs is not None:
            for i, x in zip(idx, d):
                self.durs[i].append(int(x))
        self.start[idx] = -1

    def update(self, f, on_idx):
        # cerrar los eventos cuyo hueco ya supera la tolerancia
        stale = np.nonzero((self.start >= 0) & (f - self.last > self.gap + 1))[0]
        self._close(stale)
        new = on_idx[self.start[on_idx] < 0]
        self.start[new] = f
        self.last[on_idx] = f

    def finish(self):
        self._close(np.nonzero(self.start >= 0)[0], final=True)


def tau_fit(durs_ns, dt, min_events):
    """τ de S(t) = P(duración >= t) ≈ exp(-(t - dt)/τ), ajuste lineal de log S (S > 0.01)."""
    d = np.asarray(durs_ns)
    if len(d) < min_events:
        return np.nan
    t = np.unique(d)
    S = np.array([(d >= x).mean() for x in t])
    ok = S > 0.01
    if ok.sum() < 3:
        return np.nan
    slope = np.polyfit(t[ok] - dt, np.log(S[ok]), 1)[0]
    return -1.0 / slope if slope < 0 else np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--tpr", required=True, help=".tpr del sistema completo")
    p.add_argument("-f", "--xtc", nargs="+", required=True, help="segmentos originales, en orden")
    p.add_argument("-n", "--ndx", required=True, help="full.ndx")
    p.add_argument("--protein-group", default="Protein")
    p.add_argument("--ligand-group", default="Ligand")
    p.add_argument("--cutoff-nm", type=float, default=0.6)
    p.add_argument("--gap-ns", type=float, default=0.2, help="huecos <= gap_ns no cortan un evento")
    p.add_argument("--equil-ns", type=float, default=100.0)
    p.add_argument("--dt-ns", type=float, default=0.1)
    p.add_argument("--min-events", type=int, default=10, help="mínimo de eventos para ajustar tau")
    p.add_argument("--first-resid", type=int, default=1)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--atoms", required=True)
    p.add_argument("--ligand-map", required=True)
    common.add_common_args(p)
    a = p.parse_args()

    u = common.load_universe(a.tpr)
    prot, lig = common.read_groups(u, a.ndx, [a.protein_group, a.ligand_group])
    resids, res_of_atom = common.protein_resids(prot, a.first_resid)
    nR = len(resids)
    copy_of = common.copy_index(lig)
    nC = int(copy_of.max()) + 1
    first = lig[copy_of == 0]
    if len(first.residues) != 1 or any(len(lig[copy_of == c]) != len(first) for c in range(nC)):
        die("Cada copia del ligando debe ser un único residuo con el mismo número de átomos.")
    lmap, scheme = label_ligand(first.residues[0])
    heavy = lmap[lmap.is_heavy].sort_values("order").reset_index(drop=True)
    nH = len(heavy)
    hidx = {n: i for i, n in enumerate(heavy.name)}
    owner_local = lmap.heavy_name.map(hidx).values                # pesado (0..nH-1) de cada átomo de la copia
    pos_in_copy = np.concatenate([np.arange(len(lig[copy_of == c])) for c in range(nC)])
    # orden de átomos de cada copia = orden de topología (mismo que la primera copia)
    lig_owner = owner_local[pos_in_copy]                          # pesado de cada átomo del grupo
    info("Proteína: %d residuos. Ligando: %d copias × %d átomos (%d pesados). Esquema: %s."
         % (nR, nC, len(first), nH, scheme))

    gap = int(round(a.gap_ns / a.dt_ns))
    ev_res = Events(nR * nC, gap, keep_durations=True)            # residuo × copia
    ev_atom = Events(nR * nC * nH, gap)                           # residuo × copia × átomo pesado
    occ_res = np.zeros(nR, np.int64)
    occ_atom = np.zeros(nR * nH, np.int64)
    dt_ps, t0_ps = a.dt_ns * 1000.0, a.equil_ns * 1000.0
    f, n_read = 0, 0
    for t, x, box in frames(a.xtc, u.atoms.n_atoms):
        n_read += 1
        if t < t0_ps - 1e-3 or abs(t / dt_ps - round(t / dt_ps)) > 1e-3:
            continue
        L = np.diag(box).astype(np.float32)
        dims = np.r_[L, 90.0, 90.0, 90.0].astype(np.float32)
        pairs = capped_distance(x[prot.ix], x[lig.ix], a.cutoff_nm, box=dims, return_distances=False)
        if len(pairs):
            r, la = res_of_atom[pairs[:, 0]], pairs[:, 1]
            c, h = copy_of[la], lig_owner[la]
            rc = np.unique(r * nC + c)
            rch = np.unique((r * nC + c) * nH + h)
            rh = np.unique(r * nH + h)
            ev_res.update(f, rc)
            ev_atom.update(f, rch)
            occ_res[np.unique(r)] += 1
            occ_atom[rh] += 1
        else:
            empty = np.array([], np.int64)
            ev_res.update(f, empty)
            ev_atom.update(f, empty)
        f += 1
    if f == 0:
        die("Ningún frame con t >= %s ns en la rejilla de %s ns (%d leídos)." % (a.equil_ns, a.dt_ns, n_read))
    ev_res.finish()
    ev_atom.finish()
    dt = a.dt_ns
    info("%d frames analizados (%.1f–%.1f ns), %d leídos; puente de huecos: %d frames."
         % (f, a.equil_ns, a.equil_ns + (f - 1) * dt, n_read, gap))

    # --- por residuo (eventos de todas las copias juntos)
    rows = []
    resn = prot.residues.resnames
    for i in range(nR):
        durs = [d for c in range(nC) for d in ev_res.durs[i * nC + c]]
        d_ns = np.array(durs, float) * dt
        nc = int(ev_res.cens[i * nC:(i + 1) * nC].sum())
        rows.append(dict(prot_resid=resids[i], prot_resname=resn[i], n_events=len(d_ns), n_censored=nc,
                         total_time_ns=d_ns.sum(), occupancy=occ_res[i] / f,
                         res_time_mean_ns=d_ns.mean() if len(d_ns) else 0.0,
                         res_time_median_ns=np.median(d_ns) if len(d_ns) else 0.0,
                         res_time_max_ns=d_ns.max() if len(d_ns) else 0.0,
                         tau_ns=tau_fit(d_ns, dt, a.min_events)))
    res_df = pd.DataFrame(rows)

    # --- por residuo × átomo pesado (sumando copias)
    n = ev_atom.n.reshape(nR, nC, nH).sum(axis=1)
    tot = ev_atom.total.reshape(nR, nC, nH).sum(axis=1) * dt
    mx = ev_atom.max.reshape(nR, nC, nH).max(axis=1) * dt
    occ = occ_atom.reshape(nR, nH) / f
    ri, hi = np.meshgrid(np.arange(nR), np.arange(nH), indexing="ij")
    ri, hi = ri.ravel(), hi.ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n.ravel() > 0, tot.ravel() / n.ravel(), 0.0)
    atom_df = pd.DataFrame({
        "prot_resid": resids[ri], "prot_resname": resn[ri],
        "lig_atom": heavy.name.values[hi], "lig_label": heavy.label.values[hi],
        "lig_group": heavy.group.values[hi], "lig_order": heavy.order.values[hi],
        "n_events": n.ravel(), "n_censored": ev_atom.cens.reshape(nR, nC, nH).sum(axis=1).ravel(),
        "total_time_ns": tot.ravel(), "res_time_mean_ns": mean,
        "res_time_max_ns": mx.ravel(), "occupancy": occ.ravel()})

    extra = {"n_frames": int(f), "dt_ns": dt, "gap_frames": gap, "n_ligand_copies": nC,
             "n_heavy_atoms_ligand": int(nH), "ligand_scheme": scheme,
             "ligand_resname": str(first.residues[0].resname)}
    common.write_csv(common.tag(res_df, a), a.output, a, extra)
    common.write_csv(common.tag(atom_df, a), a.atoms, a, extra)
    lm = lmap.drop(columns=["group_order"]).copy()
    common.write_csv(common.tag(lm, a), a.ligand_map, a, extra)
    top = res_df.sort_values("res_time_mean_ns", ascending=False).head(5)
    info("Mayor residencia media: " + ", ".join(f"{r.prot_resname}{r.prot_resid} {r.res_time_mean_ns:.2f} ns"
                                                for r in top.itertuples()))


if __name__ == "__main__":
    main()
