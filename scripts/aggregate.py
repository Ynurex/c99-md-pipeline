#!/usr/bin/env python3
"""
aggregate.py — agregación genérica de las tablas por réplica.

  check-system  compara los system_info.json de las réplicas de un sistema (mismos residuos
                de proteína, secuencia, copias de ligando y numeración) y falla si difieren.
  mean-sd       media ± SD ENTRE réplicas, agrupando por --keys:
                  * por residuo (p. ej. --keys resid resname): cada réplica ya viene promediada
                    en el tiempo; se verifica que todas tengan los mismos residuos.
                  * escalares (--keys metric): media ± SD de los valores por réplica.
                  * series de tiempo (--keys time_ns ...): verifica que las réplicas compartan
                    la rejilla de tiempos; si no, avisa y las interpola a la rejilla de la
                    primera dentro del intervalo común (recorta lo que sobra).
                Columnas numéricas -> <col>_mean, <col>_sd (ddof=1), <col>_sem (sd/√n) y n_replicas.
                Se ignoran las columnas que terminan en _sd/_sem/_sem_block (error temporal dentro
                de cada réplica).
                Columnas de texto que no son clave -> valores únicos unidos con '|'.
  concat        concatena CSVs (formato largo) en uno solo.

Ejemplos:
  python aggregate.py check-system -o system_check.json rep1/prep/system_info.json rep2/...
  python aggregate.py mean-sd --keys resid resname -o rmsf_mean_sd.csv rep1/rmsf/rmsf.csv rep2/rmsf/rmsf.csv
  python aggregate.py concat -o all_systems/rmsf.csv C99_apo/summary/rmsf_mean_sd.csv ...
"""
import argparse
import json

import numpy as np
import pandas as pd

import common
from common import die, info, warn

FIELDS = ["n_protein_residues", "protein_sequence", "n_ligand_copies", "first_resid", "ligand"]


def check_system(a):
    infos = [json.load(open(f)) for f in a.inputs]
    for k in FIELDS:
        vals = {str(i[k]) for i in infos}
        if len(vals) > 1:
            die("Las réplicas de %s difieren en %s: %s" % (infos[0]["system"], k, vals))
    if len({round(i["dt_ps"], 3) for i in infos}) > 1:
        warn("Las réplicas tienen distinto dt: %s" % [i["dt_ps"] for i in infos])
    durations = [round(i["duration_ns"], 3) for i in infos]
    if len(set(durations)) > 1:
        warn("Las réplicas tienen distinta duración (ns): %s" % durations)
    out = {k: infos[0][k] for k in FIELDS}
    out.update(system=infos[0]["system"], replicas=[i["replica"] for i in infos],
               duration_ns=durations, warnings=common.WARNINGS)
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=2)
    info("%s: %d réplicas consistentes." % (out["system"], len(infos)))


def align_time_grids(dfs, keys):
    """Misma rejilla de tiempos en todas las réplicas; si no, interpola/recorta con aviso."""
    grids = [np.sort(d["time_ns"].round(6).unique()) for d in dfs]
    if all(len(g) == len(grids[0]) and np.allclose(g, grids[0]) for g in grids):
        return dfs
    lo, hi = max(g[0] for g in grids), min(g[-1] for g in grids)
    ref = grids[0][(grids[0] >= lo - 1e-9) & (grids[0] <= hi + 1e-9)]
    warn("Las réplicas no comparten la rejilla de tiempos (n = %s); se recorta a %.3f-%.3f ns "
         "y se interpola a la rejilla de la primera réplica (%d tiempos)."
         % ([len(g) for g in grids], lo, hi, len(ref)))
    other = [k for k in keys if k != "time_ns"]
    out = []
    for d in dfs:
        parts = []
        for key, g in (d.groupby(other) if other else [((), d)]):
            g = g.sort_values("time_ns")
            new = pd.DataFrame({"time_ns": ref})
            for c in g.columns:
                if c == "time_ns" or c in other:
                    continue
                new[c] = np.interp(ref, g["time_ns"], g[c]) if pd.api.types.is_numeric_dtype(g[c]) else g[c].iloc[0]
            for k, v in zip(other, key if isinstance(key, tuple) else (key,)):
                new[k] = v
            parts.append(new)
        out.append(pd.concat(parts, ignore_index=True))
    return out


def mean_sd(a):
    dfs = [pd.read_csv(f) for f in a.inputs]
    keys = a.keys
    for f, d in zip(a.inputs, dfs):
        missing = [k for k in keys + ["replica"] if k not in d.columns]
        if missing:
            die("%s no tiene las columnas %s." % (f, missing))
    if "time_ns" in keys:
        dfs = align_time_grids(dfs, keys)
    else:
        sets = [set(map(tuple, d[keys].astype(str).values)) for d in dfs]
        if any(s != sets[0] for s in sets):
            die("Las réplicas no tienen las mismas filas %s (p. ej. distinto número de residuos): %s"
                % (keys, [len(s) for s in sets]))
    df = pd.concat(dfs, ignore_index=True)
    skip = set(keys) | {"replica"}
    err = lambda c: c.endswith(("_sd", "_sem", "_sem_block"))
    num = [c for c in df.columns if c not in skip and not err(c) and pd.api.types.is_numeric_dtype(df[c])]
    txt = [c for c in df.columns if c not in skip and c not in num and not err(c)]
    g = df.groupby(keys, sort=False)
    out = g[num].agg(["mean", "std"])
    out.columns = ["%s_%s" % (c, s.replace("std", "sd")) for c, s in out.columns]
    for c in txt:
        out[c] = g[c].agg(lambda v: "|".join(sorted(set(map(str, v)))))
    out["n_replicas"] = g["replica"].nunique()
    for c in num:
        out[c + "_sem"] = out[c + "_sd"] / np.sqrt(out["n_replicas"])
    out = out.reset_index()
    lead = [c for c in ["system"] + [t for t in txt if t != "system"] if c in out.columns]
    out = out[lead + keys + [c for c in out.columns if c not in keys + lead]]
    if "time_ns" in keys:
        out = out.sort_values(keys)
    common.write_csv(out, a.output, a, {"inputs": a.inputs})


def concat(a):
    df = pd.concat([pd.read_csv(f) for f in a.inputs], ignore_index=True)
    common.write_csv(df, a.output, a, {"inputs": a.inputs})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check-system", "mean-sd", "concat"])
    p.add_argument("inputs", nargs="+")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--keys", nargs="+", default=[], help="columnas que identifican una fila (mean-sd)")
    a = p.parse_args()
    if a.mode == "mean-sd" and not a.keys:
        die("mean-sd necesita --keys.")
    {"check-system": check_system, "mean-sd": mean_sd, "concat": concat}[a.mode](a)


if __name__ == "__main__":
    main()
