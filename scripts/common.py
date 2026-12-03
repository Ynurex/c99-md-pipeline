"""
common.py — utilidades compartidas por los scripts del pipeline.

  * mensajes (info / warn / die) en español; los avisos quedan en el .json de salida
  * reutiliza funciones del script validado c99-kink-inclinacion.py (load_ndx,
    circular_recenter_z, ...) importándolo, sin copiar su lógica
  * grupos del .ndx SIEMPRE por nombre, con verificaciones
  * numeración de residuos de la proteína (protein_first_resid + índice local)
  * escritura de CSV + .json hermano (parámetros, versiones, avisos)
"""
import importlib.util
import json
import os
import platform
import sys
from datetime import datetime

import numpy as np
import pandas as pd

WARNINGS = []


def info(msg):
    print("[INFO ] %s" % msg, flush=True)


def warn(msg):
    WARNINGS.append(msg)
    print("[AVISO] %s" % msg, file=sys.stderr, flush=True)


def die(msg):
    print("[ERROR] %s" % msg, file=sys.stderr, flush=True)
    sys.exit(1)


_KINK = None


def kink():
    """Módulo c99-kink-inclinacion.py (el guion en el nombre impide un import normal)."""
    global _KINK
    if _KINK is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "c99-kink-inclinacion.py")
        spec = importlib.util.spec_from_file_location("c99_kink", path)
        _KINK = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_KINK)
    return _KINK


def add_common_args(p):
    p.add_argument("--system", default="NA", help="nombre del sistema (columna 'system')")
    p.add_argument("--replica", default="NA", help="número de réplica (columna 'replica')")
    p.add_argument("--gmx-version-file", default=None,
                   help="archivo con la versión de GROMACS (lo escribe la regla prep)")


def load_universe(top, traj=None):
    import MDAnalysis as mda
    traj = [t for t in (traj or []) if t]
    try:
        return mda.Universe(top, *traj) if traj else mda.Universe(top)
    except Exception as exc:  # típico: número de átomos distinto
        die("No se pudo cargar %s + %s: %s\nRevisa que el .tpr y el .xtc sean del mismo "
            "subconjunto (mismo número de átomos)." % (top, traj, exc))


def read_groups(u, ndx, names):
    """AtomGroups de los grupos `names` del .ndx (por nombre). Verifica índices y vacíos."""
    groups = dict(kink().load_ndx(ndx))
    n = u.atoms.n_atoms
    top = max(int(idx.max()) for idx in groups.values() if len(idx))
    if top >= n:
        die("El índice %s llega al átomo %d pero el sistema tiene %d átomos: el .ndx no "
            "corresponde a esta topología." % (ndx, top + 1, n))
    out = []
    for name in names:
        if name not in groups:
            die("El grupo '%s' no está en %s (grupos: %s)." % (name, ndx, ", ".join(groups)))
        if len(groups[name]) == 0:
            die("El grupo '%s' de %s está vacío." % (name, ndx))
        out.append(u.atoms[np.unique(groups[name])])
    return out


def protein_resids(prot, first):
    """(resid por residuo, índice local de residuo por átomo) en orden de topología."""
    _, local = np.unique(prot.resindices, return_inverse=True)
    return first + np.arange(prot.n_residues), local


def copy_index(ag):
    """Índice de copia (0..n-1) por átomo, en orden de topología: una copia = una molécula.

    Se usan los fragmentos (átomos conectados por los enlaces del .tpr) y no los molnums:
    los .tpr recortados con `gmx convert-tpr` (nowat, dry) juntan todo el subconjunto en
    una sola molécula (molnum 0), y con varias copias de ligando todas quedaban como la
    copia 1. Sin enlaces en la topología se usa un residuo por copia.
    """
    try:
        key = ag.fragindices
    except Exception:
        key = ag.resindices
    uniq, inv = np.unique(key, return_inverse=True)
    # numerar las copias por su primer átomo (orden de topología), no por el id del fragmento
    first = np.full(len(uniq), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first, inv, ag.indices)
    rank = np.empty(len(uniq), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(uniq))
    return rank[inv]


def check_orthorhombic(dims, what=""):
    if dims is None or np.any(np.asarray(dims[:3]) <= 0):
        die("Sin dimensiones de caja %s." % what)
    if not np.allclose(dims[3:], 90.0, atol=0.5):
        die("Caja no ortorrómbica %s (ángulos %s). El análisis de valvas lo requiere."
            % (what, np.round(dims[3:], 2)))


def frames_from(u, begin_ns, stride=1):
    """slice de frames con tiempo >= begin_ns (prep verificó que dt es uniforme)."""
    t0, dt = u.trajectory[0].time, u.trajectory.dt
    i0 = max(0, int(np.ceil((begin_ns * 1000.0 - t0) / dt - 1e-6)))
    t_end = t0 + (u.trajectory.n_frames - 1) * dt
    if i0 >= u.trajectory.n_frames:
        die("La trayectoria termina en %.3f ns, antes de equil_ns = %s ns." % (t_end / 1000, begin_ns))
    info("Frames %d-%d (t >= %s ns), stride %d, dt %.1f ps."
         % (i0, u.trajectory.n_frames - 1, begin_ns, stride, dt))
    return slice(i0, None, int(stride))


def versions(args=None):
    v = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import MDAnalysis
        v["MDAnalysis"] = MDAnalysis.__version__
    except ImportError:
        pass
    f = getattr(args, "gmx_version_file", None)
    if f and os.path.isfile(f):
        v["GROMACS"] = open(f).read().strip()
    return v


def write_csv(df, path, args, extra=None):
    """CSV + <nombre>.json con parámetros, versiones y avisos emitidos."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6g")
    meta = {"file": os.path.basename(path), "script": os.path.basename(sys.argv[0]),
            "command": " ".join(sys.argv), "date": datetime.now().isoformat(timespec="seconds"),
            "parameters": vars(args) if args is not None else {}, "versions": versions(args),
            "n_rows": int(len(df)), "warnings": list(WARNINGS)}
    meta.update(extra or {})
    with open(os.path.splitext(path)[0] + ".json", "w") as fh:
        json.dump(meta, fh, indent=2, default=str, ensure_ascii=False)
    info("Escrito %s (%d filas)" % (path, len(df)))


def tag(df, args):
    """Añade system y replica como primeras columnas."""
    df.insert(0, "replica", args.replica)
    df.insert(0, "system", args.system)
    return df
