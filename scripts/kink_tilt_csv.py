#!/usr/bin/env python3
"""
kink_tilt_csv.py — convierte la salida de c99-kink-inclinacion.py a CSV limpios.

Entrada: <prefix>_timeseries.csv (comentarios con '# '; los nombres de columna están
en la ÚLTIMA línea de comentario) y <prefix>_helanal_profile.csv.

Salidas:
  -o          time_ns, kink_deg, tilt_full_deg, tilt_nter_deg, tilt_cter_deg,
              tilt_{full,nter,cter}_folded_deg, kink_r<N>_deg..., bend_helanal_r<N>_deg...
              (todos los frames)
  --scalars   metric, value, value_sd, n_frames: media y SD temporal de cada columna
              con t >= equil_ns
  --helanal   resid, bend_mean_deg, bend_std_deg (perfil de HELANAL tal como lo da el
              script: promedio sobre TODOS los frames analizados)

Ejemplo:
  python kink_tilt_csv.py --prefix results/C99_apo/rep1/kink_tilt/c99_tm --equil-ns 100 \
      -o kink_tilt.csv --scalars kink_tilt_scalars.csv --helanal kink_tilt_helanal.csv
"""
import argparse

import pandas as pd

import common
from common import die, info

# tilt_*_folded_deg: tilt plegado a [0,90] (no depende de si la hélice apunta a +z o -z);
# es el que conviene comparar entre sistemas construidos con orientaciones distintas.
KEEP = ["kink_deg", "tilt_full_deg", "tilt_nter_deg", "tilt_cter_deg",
        "tilt_full_folded_deg", "tilt_nter_folded_deg", "tilt_cter_folded_deg"]


def read_commented_csv(path):
    """CSV cuyas columnas vienen en la última línea de comentario '# a,b,c'."""
    header = None
    with open(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            header = line[1:].strip()
    if not header:
        die("%s no tiene línea de comentario con los nombres de columna." % path)
    cols = [c.strip() for c in header.split(",")]
    df = pd.read_csv(path, comment="#", header=None)
    if df.shape[1] != len(cols):
        die("%s: %d columnas de datos y %d nombres en la cabecera (%s)." % (path, df.shape[1], len(cols), header))
    df.columns = cols
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", required=True, help="prefijo usado con -o en c99-kink-inclinacion.py")
    p.add_argument("--equil-ns", type=float, required=True, help="inicio de la ventana para --scalars")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--scalars", required=True)
    p.add_argument("--helanal", required=True)
    common.add_common_args(p)
    a = p.parse_args()

    ts = read_commented_csv(a.prefix + "_timeseries.csv")
    missing = [c for c in ["time_ps"] + KEEP if c not in ts.columns]
    if missing:
        die("Faltan columnas en %s_timeseries.csv: %s" % (a.prefix, missing))
    extra = [c for c in ts.columns if c.startswith("kink_r") or c.startswith("bend_helanal_r")]
    out = ts[KEEP + extra].copy()
    out.insert(0, "time_ns", (ts["time_ps"] / 1000.0).round(6))
    if out["time_ns"].duplicated().any():
        die("Tiempos repetidos en %s_timeseries.csv." % a.prefix)
    note = {"note": "todos los frames de nowat.xtc (0-fin); tilt en [0,180] respecto a la normal hacia +z"}
    common.write_csv(common.tag(out, a), a.output, a, note)

    post = out[out["time_ns"] >= a.equil_ns]
    if post.empty:
        die("No hay frames con t >= %s ns." % a.equil_ns)
    sc = pd.DataFrame({"metric": KEEP + extra,
                       "value": [post[c].mean() for c in KEEP + extra],
                       "value_sd": [post[c].std() for c in KEEP + extra],
                       "n_frames": len(post)})
    common.write_csv(common.tag(sc, a), a.scalars, a, {"note": "media temporal con t >= equil_ns"})

    hp = read_commented_csv(a.prefix + "_helanal_profile.csv")
    common.write_csv(common.tag(hp, a), a.helanal, a,
                     {"note": "perfil HELANAL del script: promedio sobre todos los frames (incluye equilibrado)"})
    info("kink medio (t >= %s ns): %.2f +- %.2f deg" % (a.equil_ns, sc.value[0], sc.value_sd[0]))


if __name__ == "__main__":
    main()
