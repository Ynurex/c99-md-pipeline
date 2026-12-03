# ----------------------------------------------------------------------------
# 8. mapa conformacional (en diseño; desactivado por defecto)
# ----------------------------------------------------------------------------
def confmap_args(w):
    c, a = config["confmap"], []
    for k in ("phi", "psi"):
        if c.get(f"{k}_region"):
            a += [f"--{k}-region", str(c[f"{k}_region"])]
        if c.get(f"{k}_dihedral"):
            a += [f"--{k}-dihedral"] + list(c[f"{k}_dihedral"])
    if LIG[w.system]:
        a += ["--ligand-group", "Ligand"]
    return " ".join(shlex.quote(x) for x in a)


rule confmap:
    input: xtc=f"{P}/nowat.xtc", tpr=f"{P}/nowat.tpr", ndx=f"{P}/nowat.ndx", info=f"{P}/system_info.json"
    output: f"{R}/confmap/confmap.csv"
    params: args=confmap_args, first=lambda w: S(w)["first_resid"], common=common
    log: f"{LOG}/confmap.log"
    resources: mem_mb=4000, runtime=120
    shell:
        """
        python {SCRIPTS}/confmap.py -s {input.tpr} -f {input.xtc} -n {input.ndx} \
            --protein-group Protein --membrane-group Membrane {params.args} \
            --first-resid {params.first} {params.common} -o {output} &> {log:q}
        """
