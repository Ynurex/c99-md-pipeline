# ----------------------------------------------------------------------------
# 8. mapa conformacional: tilt de la TMD vs ángulo YMD–Gly zipper (scripts/confmap.py)
#    Lee los segmentos originales (como insertion), así que no necesita nowat.xtc.
# ----------------------------------------------------------------------------
from snakemake.exceptions import WorkflowError

CONFMAP_KEYS = {"enabled", "numbering", "ymd", "tmd", "zipper_gly", "axis_method", "dt_ns", "p_sel", "hinge_vertex"}


def confmap_args(w):
    c = config["confmap"]
    old = [k for k in ("phi_dihedral", "psi_dihedral", "phi_region", "psi_region") if c.get(k)]
    if old or any(config.get(k) for k in ("phi_dihedral", "psi_dihedral")):
        raise WorkflowError(f"confmap ya no usa {old or 'phi/psi'}: ahora se define con ymd, tmd y "
                            f"zipper_gly (ver config_confmap.yaml).")
    unknown = set(c) - CONFMAP_KEYS - {"phi_dihedral", "psi_dihedral", "phi_region", "psi_region"}
    if unknown:
        raise WorkflowError(f"confmap: claves desconocidas {sorted(unknown)}; válidas: {sorted(CONFMAP_KEYS)}")
    gly = c.get("zipper_gly", [29, 33, 37])
    gly = ",".join(str(int(g)) for g in (gly if isinstance(gly, (list, tuple)) else str(gly).split(",")))
    a = ["--numbering", str(c.get("numbering", "abeta")),
         "--ymd", str(c.get("ymd", "16-24")), "--tmd", str(c.get("tmd", "29-52")),
         "--zipper-gly", gly, "--axis-method", str(c.get("axis_method", "origins")),
         "--dt-ns", str(c.get("dt_ns", 0.1)), "--p-sel", str(c.get("p_sel", "name P"))]
    if c.get("hinge_vertex"):
        a += ["--hinge-vertex", str(c["hinge_vertex"])]
    if LIG[w.system]:
        a += ["--ligand-group", "Ligand"]
    return " ".join(shlex.quote(x) for x in a)


rule confmap:
    input:
        tpr=lambda w: S(w)["tpr"], xtcs=lambda w: S(w)["xtcs"],
        ndx=f"{P}/full.ndx", info=f"{P}/system_info.json",
    output: f"{R}/confmap/confmap.csv"
    params: args=confmap_args, first=lambda w: S(w)["first_resid"], common=common
    log: f"{LOG}/confmap.log"
    resources: mem_mb=3000, runtime=120
    shell:
        """
        python {SCRIPTS}/confmap.py -s {input.tpr:q} -f {input.xtcs:q} -n {input.ndx} \
            --protein-group Protein --membrane-group Membrane {params.args} \
            --first-resid {params.first} {params.common} -o {output} &> {log:q}
        """
