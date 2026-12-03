# ----------------------------------------------------------------------------
# 7. GBSA (gmx_MMPBSA): receptor = proteína (+ POPC explícitos), ligando = una copia.
#    Parámetros GB: los de `gmx_MMPBSA --create_input gb decomp`, salvo sal y temperatura.
#    gbsa.py prepare/parse necesitan MDAnalysis (entorno principal); gmx_MMPBSA se llama
#    por config["gmx_mmpbsa"] (ruta al ejecutable de su entorno, o nombre si está en el PATH).
# ----------------------------------------------------------------------------
rule gbsa:
    input:
        xtc=f"{P}/nowat.xtc", tpr=f"{P}/nowat.tpr", info=f"{P}/system_info.json",
        top=lambda w: S(w)["top"], contacts=f"{R}/contacts/contacts_pairs.csv",
    output:
        res=f"{R}/gbsa/gbsa_by_residue.csv",
        total=f"{R}/gbsa/gbsa_total.csv",
    params:
        wd=lambda w: os.path.abspath(f"{OUT}/{w.system}/rep{w.rep}/gbsa"),
        lig=lambda w: LIG[w.system], common=common,
        exe=config.get("gmx_mmpbsa", "gmx_MMPBSA"),
    conda: "../envs/gmx_mmpbsa.yml"
    log: f"{LOG}/gbsa.log"
    threads: 16
    resources: mem_mb=16000, runtime=1440
    shell:
        """
        exec &> {log:q}
        xtc=$(realpath {input.xtc}); tpr=$(realpath {input.tpr})
        exe=$(command -v {params.exe}); bin=$(dirname "$exe")
        # entrada por defecto de gmx_MMPBSA: GB + descomposición por residuo
        mkdir -p {params.wd}
        ( export PATH="$bin:$PATH"; cd {params.wd}; rm -f mmpbsa.in; $exe --create_input gb decomp )
        # gbsa.py solo cambia en mmpbsa.in: sys_name, startframe, endframe, interval, saltcon,
        # temperature y print_res="all"
        python {SCRIPTS}/gbsa.py prepare --tpr {input.tpr} --top {input.top:q} --info {input.info} \
            --contacts {input.contacts} --ligand {params.lig} --membrane {config[membrane_resname]} \
            --solvent {SOLV} --receptor-membrane {config[gbsa_membrane]} \
            --ligand-copy {config[gbsa_ligand_copy]} --last-ns {config[gbsa_last_ns]} \
            --stride {config[gbsa_stride]} --salt-M {config[salt_M]} --temp-K {config[temperature_K]} \
            --workdir {params.wd}
        # OpenMPI del entorno; --oversubscribe porque Slurm da 1 tarea con {threads} CPUs (cpus_per_task)
        run="$exe"; [ {threads} -gt 1 ] && run="mpirun --oversubscribe -np {threads} $exe MPI"
        # subshell: AmberTools (cpptraj, sander, mpirun) del entorno de gmx_MMPBSA primero en el PATH
        ( export PATH="$bin:$PATH"; cd {params.wd}
          $run -O -i mmpbsa.in -cs "$tpr" -ci gbsa.ndx -cg 0 1 -ct "$xtc" -cp topol_nowat.top \
              -o FINAL_RESULTS_MMPBSA.dat -eo FINAL_RESULTS_MMPBSA.csv \
              -do FINAL_DECOMP_MMPBSA.dat -deo FINAL_DECOMP_MMPBSA.csv -nogui )
        python {SCRIPTS}/gbsa.py parse --workdir {params.wd} --info {input.info} \
            --membrane {config[membrane_resname]} {params.common} \
            -o {output.res} --total {output.total}
        """
