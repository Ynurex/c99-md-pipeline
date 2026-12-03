#!/usr/bin/env python3
"""
cluster_summary.py — estructura representativa y población del cluster más poblado.

Lee la salida de:
  gmx cluster -method gromos -cl clusters.pdb -sz clust-size.xvg ...
clusters.pdb trae la estructura central de cada cluster (MODEL 1 = cluster 1, ...).
El cluster más poblado (con gromos es el 1) da representative.pdb / .gro.

Salida (-o): metric, value -> n_clusters, n_frames_clustered, top_cluster_id,
             top_cluster_size, top_cluster_pop_pct, cutoff_nm

Ejemplo:
  python cluster_summary.py --size clust-size.xvg --clusters clusters.pdb --cutoff-nm 0.2 \
      -o cluster.csv --rep-pdb representative.pdb --rep-gro representative.gro
"""
import argparse
import warnings

import numpy as np
import pandas as pd

import common
from common import die, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", required=True, help="clust-size.xvg (id, tamaño)")
    p.add_argument("--clusters", required=True, help="clusters.pdb (estructura central de cada cluster)")
    p.add_argument("--cutoff-nm", type=float, default=None, help="solo para registrarlo")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--rep-pdb", required=True)
    p.add_argument("--rep-gro", required=True)
    common.add_common_args(p)
    a = p.parse_args()

    size = np.loadtxt(a.size, comments=("#", "@"), ndmin=2)
    ids, n = size[:, 0].astype(int), size[:, 1].astype(int)
    if len(ids) == 0 or n.sum() == 0:
        die("%s no tiene clusters." % a.size)
    top = int(np.argmax(n))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = common.load_universe(a.clusters)
    if u.trajectory.n_frames != len(ids):
        die("%s tiene %d modelos y %s %d clusters." % (a.clusters, u.trajectory.n_frames, a.size, len(ids)))
    u.trajectory[top]
    u.atoms.write(a.rep_pdb)
    u.atoms.write(a.rep_gro)
    pop = 100.0 * n[top] / n.sum()
    if pop < 20:
        common.warn("El cluster más poblado solo tiene el %.1f%% de los frames: la estructura "
                    "'representativa' representa poco. Considera otro cutoff o ajustar sobre la hélice TM." % pop)
    df = pd.DataFrame({"metric": ["n_clusters", "n_frames_clustered", "top_cluster_id", "top_cluster_size",
                                  "top_cluster_pop_pct", "cutoff_nm"],
                       "value": [len(ids), int(n.sum()), int(ids[top]), int(n[top]), pop, a.cutoff_nm]})
    common.write_csv(common.tag(df, a), a.output, a)
    info("Cluster %d: %d de %d frames (%.1f%%) -> %s" % (ids[top], n[top], n.sum(), pop, a.rep_pdb))


if __name__ == "__main__":
    main()
