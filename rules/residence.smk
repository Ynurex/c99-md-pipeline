from snakemake.exceptions import WorkflowError

# ----------------------------------------------------------------------------
# 10. tiempos de residencia del ligando por residuo y por átomo del ligando (scripts/residence.py)
#     Mismo criterio de contacto que contacts (contact_cutoff_nm); lee los segmentos
#     originales (como insertion y confmap), así que no necesita dry.xtc.
# ----------------------------------------------------------------------------
RESIDENCE_KEYS = {"dt_ns", "gap_ns", "min_events", "start_ns"}


def residence_args(w):
    c = config.get("residence") or {}
    unknown = set(c) - RESIDENCE_KEYS
    if unknown:
        raise WorkflowError(f"residence: claves desconocidas {sorted(unknown)}; válidas: {sorted(RESIDENCE_KEYS)}")
    start = c.get("start_ns")
    start = EQ if start in (None, "") else float(start)     # vacío = equil_ns, como los demás análisis
    return (f"--equil-ns {start} --dt-ns {c.get('dt_ns', 0.1)} --gap-ns {c.get('gap_ns', 0.2)} "
            f"--min-events {c.get('min_events', 10)}")


rule residence:
    input:
        tpr=lambda w: S(w)["tpr"], xtcs=lambda w: S(w)["xtcs"],
        ndx=f"{P}/full.ndx", info=f"{P}/system_info.json",
    output:
        res=f"{R}/residence/residence_by_residue.csv",
        atoms=f"{R}/residence/residence_atoms.csv",
        lmap=f"{R}/residence/ligand_atoms.csv",
    params: args=residence_args, first=lambda w: S(w)["first_resid"], common=common
    log: f"{LOG}/residence.log"
    resources: mem_mb=4000, runtime=120
    shell:
        """
        python {SCRIPTS}/residence.py -s {input.tpr:q} -f {input.xtcs:q} -n {input.ndx} \
            --protein-group Protein --ligand-group Ligand --cutoff-nm {config[contact_cutoff_nm]} \
            {params.args} --first-resid {params.first} {params.common} \
            -o {output.res} --atoms {output.atoms} --ligand-map {output.lmap} &> {log:q}
        """


# ----------------------------------------------------------------------------
# 10b. nomenclatura del ligando para ChimeraX: {outdir}/visualizacion_chimerax/{system}_{lig}.*
#      (.pdb de una copia, .defattr con lig_group / lig_group_id / lig_label, .cxc que lo aplica).
#      Una vez por sistema, con el .tpr de la primera réplica. Con `chimerax:` en el config,
#      además {system}_{lig}.png: render sin ventana (orientación de libro + leyenda de grupos).
# ----------------------------------------------------------------------------
rule chimerax_nomenclature:
    input: tpr=lambda w: SAMPLES[(w.system, REPS[w.system][0])]["tpr"]
    output:
        pdb=f"{OUT}/visualizacion_chimerax/{{system}}_{{lig}}.pdb",
        defattr=f"{OUT}/visualizacion_chimerax/{{system}}_{{lig}}.defattr",
        cxc=f"{OUT}/visualizacion_chimerax/{{system}}_{{lig}}.cxc",
        table=f"{OUT}/visualizacion_chimerax/{{system}}_{{lig}}_nomenclatura.csv",
        **({"png": f"{OUT}/visualizacion_chimerax/{{system}}_{{lig}}.png",
            "render": f"{OUT}/visualizacion_chimerax/{{system}}_{{lig}}_render.cxc"} if CHIMERAX else {}),
    params:
        d=f"{OUT}/visualizacion_chimerax",
        render=f"--render --chimerax {shlex.quote(CHIMERAX)}" if CHIMERAX else "",
    log: "logs/{system}/chimerax_nomenclature_{lig}.log"
    shell:
        """
        python {SCRIPTS}/ligand_nomenclature.py -s {input.tpr:q} --resname {wildcards.lig} \
            --chimerax-dir {params.d} --prefix {wildcards.system}_{wildcards.lig} {params.render} \
            -o {output.table} &> {log:q}
        """
