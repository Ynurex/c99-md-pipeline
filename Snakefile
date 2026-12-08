# =============================================================================
# Pipeline de análisis de MD de C99 en membrana (GROMACS + MDAnalysis)
#
#   snakemake --profile profiles/local -n     # dry run
#   snakemake --profile profiles/local
#   snakemake --profile profiles/slurm
#
# Cada regla llama a un script de scripts/ que se puede correr a mano (--help).
# Salidas: results/{system}/rep{rep}/<análisis>/*.csv  (+ .json con parámetros y avisos)
#          results/{system}/summary/<tabla>_mean_sd.csv  (media ± SD entre réplicas)
#          results/all_systems/<tabla>.csv               (todos los sistemas, formato largo)
# =============================================================================
import glob
import os
import re
import shlex

import pandas as pd

configfile: "config.yaml"

OUT = config["outdir"]
SCRIPTS = os.path.join(workflow.basedir, "scripts")
GMX = config["gmx"]
NSEG = int(config["n_segments"])
EQ = config["equil_ns"]

# Prefijo opcional de entorno (p. ej. "module load gromacs/2024.4 &&"), una vez por regla.
_setup = (config.get("gmx_prefix") or "").strip()
_setup = _setup[:-2].strip() if _setup.endswith("&&") else _setup
shell.prefix("set -eo pipefail; export GMX_MAXBACKUP=-1; " + (f"{_setup}; " if _setup else ""))


# ----------------------------------------------------------------------------
# samples.csv  ->  SAMPLES[(system, rep)] = {...}
# ----------------------------------------------------------------------------
def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def ligand_copies_in_top(top, resname):
    """Copias de `resname` en [ molecules ] de topol.top (None si no se puede leer)."""
    if not os.path.isfile(top):
        return None
    n, inside, found = 0, False, False
    for line in open(top):
        line = line.split(";")[0].strip()
        if line.startswith("["):
            inside = line.replace(" ", "") == "[molecules]"
            found = found or inside
        elif inside and line:
            name, count = line.split()[:2]
            n += int(count) if name == resname else 0
    return n if found else None


AMINO = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HSD", "HSE", "HSP", "ILE",
         "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"}


def gro_first_resid(d, gro=""):
    """resid del primer aminoácido en el .gro de CHARMM-GUI (numeración original del constructo)."""
    for name in ([gro] if gro else ["step7_1.gro", "step5_input.gro"]):
        f = os.path.join(d, name)
        if os.path.isfile(f):
            with open(f) as fh:
                for i, line in enumerate(fh):
                    if i >= 2 and line[5:10].strip() in AMINO:
                        return int(line[0:5])
            raise ValueError(f"{f}: no encontré residuos de proteína.")
    raise ValueError(f"No hay step7_1.gro ni step5_input.gro en {d}: pon la columna gro o "
                     f"first_resid en samples.csv, o un número en protein_first_resid.")


def read_samples(path):
    base = os.path.dirname(os.path.abspath(path))
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in ("system", "replica", "path", "ligand"):
        if col not in df.columns:
            raise ValueError(f"{path}: falta la columna '{col}'")
    samples = {}
    for r in df.to_dict("records"):
        d = r["path"] if os.path.isabs(r["path"]) else os.path.join(base, r["path"])
        if r.get("xtc_glob"):
            xtcs = sorted(glob.glob(os.path.join(d, r["xtc_glob"])), key=natural_key)
        else:
            xtcs = [os.path.join(d, f"step7_{i}.xtc") for i in range(1, NSEG + 1)]
        missing = [x for x in xtcs if not os.path.isfile(x)]
        if missing or len(xtcs) != NSEG:
            raise ValueError(f"{r['system']} rep{r['replica']}: se esperaban {NSEG} .xtc en {d} "
                             f"(n_segments), hay {len(xtcs) - len(missing)}. Faltan: {missing[:3]}")
        lig = r["ligand"].strip()
        top = os.path.join(d, r.get("top") or "topol.top")
        samples[(r["system"], str(int(r["replica"])))] = dict(
            dir=d, xtcs=xtcs, ligand=lig, top=top,
            tpr=os.path.join(d, r.get("tpr") or "step7_1.tpr"),
            ndx=os.path.join(d, r.get("ndx") or "index.ndx"),
            ncopies=ligand_copies_in_top(top, lig) if lig else 0,
            first_resid=int(r.get("first_resid") or (gro_first_resid(d, r.get("gro", ""))
                            if str(config["protein_first_resid"]) == "gro" else config["protein_first_resid"])))
    # mismas condiciones en todas las réplicas de un sistema
    for s in {k[0] for k in samples}:
        reps = [v for k, v in samples.items() if k[0] == s]
        for field in ("ligand", "first_resid", "ncopies"):
            vals = {v[field] for v in reps if v[field] is not None}
            if len(vals) > 1:
                raise ValueError(f"{s}: las réplicas difieren en '{field}': {vals}. Revisa samples.csv/topol.top.")
    return samples


SAMPLES = read_samples(config["samples"])
SYSTEMS = sorted({s for s, _ in SAMPLES})
REPS = {s: sorted([r for s2, r in SAMPLES if s2 == s], key=int) for s in SYSTEMS}
LIG = {s: SAMPLES[(s, REPS[s][0])]["ligand"] for s in SYSTEMS}


def S(w):
    return SAMPLES[(w.system, w.rep)]


# ----------------------------------------------------------------------------
# Qué análisis aplican a cada sistema (se deduce del ligando; el usuario no lo escribe)
# ----------------------------------------------------------------------------
ALL = ["kink_tilt", "helicity", "rmsf", "contacts", "insertion", "gbsa", "confmap", "residence"]
ANALYSES = ALL if config["analyses"] == "all" else list(config["analyses"])


def applies(analysis, system):
    if analysis not in ANALYSES:
        return False
    if analysis in ("contacts", "gbsa", "residence"):
        return bool(LIG[system])
    if analysis == "confmap":
        return bool(config["confmap"]["enabled"])
    return True


# tabla: (análisis, archivo dentro de results/{system}/rep{rep}/, claves para agregar)
# claves "" = solo se concatena (no tiene sentido promediar entre réplicas).
TABLES = {
    "kink_tilt":         ("kink_tilt", "kink_tilt/kink_tilt.csv", "time_ns"),
    "kink_tilt_scalars": ("kink_tilt", "kink_tilt/kink_tilt_scalars.csv", "metric"),
    "kink_tilt_helanal": ("kink_tilt", "kink_tilt/kink_tilt_helanal.csv", ""),
    "helicity":          ("helicity", "helicity/helicity_by_residue.csv", "resid resname"),
    "helicity_scalars":  ("helicity", "helicity/helicity_scalars.csv", "metric"),
    "cluster":           ("rmsf", "cluster/cluster.csv", "metric"),
    "rmsf":              ("rmsf", "rmsf/rmsf.csv", "resid resname"),
    "contacts":          ("contacts", "contacts/contacts_by_residue.csv", "prot_resid prot_resname"),
    "contacts_scalars":  ("contacts", "contacts/contacts_scalars.csv", "metric"),
    "contacts_pairs":    ("contacts", "contacts/contacts_pairs.csv", ""),
    "insertion":         ("insertion", "insertion/insertion_by_residue.csv", "resid resname"),
    "insertion_ligand":  ("insertion", "insertion/insertion_ligand.csv", ""),
    "gbsa":              ("gbsa", "gbsa/gbsa_by_residue.csv", "resid resname"),
    "gbsa_total":        ("gbsa", "gbsa/gbsa_total.csv", "metric"),
    "confmap":           ("confmap", "confmap/confmap.csv", "time_ns"),
    "residence":         ("residence", "residence/residence_by_residue.csv", "prot_resid prot_resname"),
    "residence_atoms":   ("residence", "residence/residence_atoms.csv",
                          "prot_resid prot_resname lig_atom lig_label lig_group lig_order"),
    "residence_ligand_map": ("residence", "residence/ligand_atoms.csv", ""),
}


def table_applies(t, s):
    return applies(TABLES[t][0], s) and (t != "insertion_ligand" or bool(LIG[s]))


def rep_file(s, r, t):
    return f"{OUT}/{s}/rep{r}/{TABLES[t][1]}"


wildcard_constraints:
    system="|".join(map(re.escape, SYSTEMS)),
    rep=r"\d+",
    table="|".join(TABLES),
    lig=r"[A-Za-z0-9]+",


CHIMERAX = (config.get("chimerax") or "").strip()      # vacío = sin PNG de la nomenclatura del ligando
ALL_TABLES = ([f"{OUT}/all_systems/{t}.csv" for t in TABLES
               if TABLES[t][2] and any(table_applies(t, s) for s in SYSTEMS)]
              + [f"{OUT}/all_systems/{t}_replicas.csv" for t in TABLES
                 if any(table_applies(t, s) for s in SYSTEMS)])


# Estructuras representativas: estructura experimental de cada sistema (para el ΔG de la fig. 24x)
# y sistemas de los que se guarda el frame de máximo kink (config: representative_structures).
REPSTRUCT = config.get("representative_structures") or {}
EXP_PDB = {s: f for s, f in (REPSTRUCT.get("experimental") or {}).items() if s in SYSTEMS}
EXP_ARGS = " ".join(shlex.quote(f"{s}={f}") for s, f in EXP_PDB.items())
MAXKINK_ARGS = " ".join(s for s in (REPSTRUCT.get("max_kink") or []) if s in SYSTEMS)


rule all:
    input:
        ALL_TABLES,
        [f"{OUT}/figuras/tabla_resumen_sistemas.csv", f"{OUT}/graficas_paper/leyendas_figuras.md"] if config.get("figures", True) else [],
        [f"{OUT}/estructuras_representativas/estructuras.csv"] if config.get("figures", True) and REPSTRUCT.get("enabled", True) else [],
        [f"{OUT}/visualizacion_chimerax/{s}_{LIG[s]}.{ext}" for s in SYSTEMS if applies("residence", s)
         for ext in (["defattr", "png"] if CHIMERAX else ["defattr"])],


R = f"{OUT}/{{system}}/rep{{rep}}"
P = f"{R}/prep"
LOG = "logs/{system}/rep{rep}"
keep = (lambda f: f) if config.get("keep_trajectories", True) else temp
SOLV = " ".join(config["solvent_resnames"])


def common(w):
    """Argumentos comunes a todos los scripts de análisis."""
    return (f"--system {w.system} --replica {w.rep} "
            f"--gmx-version-file {OUT}/{w.system}/rep{w.rep}/prep/gmx_version.txt")


# ----------------------------------------------------------------------------
# Índices propios: grupos por nombre a partir de resnames (gmx select)
# ----------------------------------------------------------------------------
def selections(w, level):
    lig, memb = LIG[w.system], config["membrane_resname"]
    prot = 'group "Protein"'                      # grupo por defecto de GROMACS (residuetypes.dat)
    prot_lig = f"{prot} or resname {lig}" if lig else prot
    s = [f'"Protein" {prot}'] + ([f'"Ligand" resname {lig}'] if lig else [])
    if level in ("full", "nowat"):
        s += [f'"Membrane" resname {memb}']
    s += [f'"Prot_Lig" {prot_lig}']
    if level == "full":
        s += [f'"NoWat" {prot_lig} or resname {memb}',
              f'"Solvent" resname {" ".join(config["solvent_resnames"])}']
    return "; ".join(s)


# ----------------------------------------------------------------------------
# 1. prep: PBC + quitar solvente por segmento, concatenar, subconjuntos con su .tpr
# ----------------------------------------------------------------------------
rule prep:
    input:
        tpr=lambda w: S(w)["tpr"],
        xtcs=lambda w: S(w)["xtcs"],
    output:
        full_ndx=f"{P}/full.ndx",
        nowat_xtc=keep(f"{P}/nowat.xtc"), nowat_tpr=f"{P}/nowat.tpr",
        nowat_ndx=f"{P}/nowat.ndx", nowat_gro=f"{P}/nowat_frame0.gro",
        dry_xtc=keep(f"{P}/dry.xtc"), dry_tpr=f"{P}/dry.tpr",
        dry_ndx=f"{P}/dry.ndx", dry_gro=f"{P}/dry_frame0.gro",
        prot_xtc=keep(f"{P}/prot_eq.xtc"), prot_tpr=f"{P}/prot.tpr", prot_gro=f"{P}/prot_frame0.gro",
        info=f"{P}/system_info.json",
    params:
        sel_full=lambda w: selections(w, "full"),
        sel_nowat=lambda w: selections(w, "nowat"),
        sel_dry=lambda w: selections(w, "dry"),
        lig=lambda w: LIG[w.system] or "none",
        ncopies=lambda w: -1 if S(w)["ncopies"] is None else S(w)["ncopies"],
        first=lambda w: S(w)["first_resid"],
        cg_ndx=lambda w: S(w)["ndx"],
        eq_ps=int(EQ * 1000),
    log: f"{LOG}/prep.log"
    threads: 1
    resources: mem_mb=4000, runtime=240
    shell:
        r"""
        exec &> {log:q}
        d=$(dirname {output.info:q}); tmp="$d/tmp_segments"; rm -rf "$tmp"; mkdir -p "$tmp"
        {GMX} --version | grep -i "GROMACS version" > "$d/gmx_version.txt"

        # 0. entradas: átomos tpr/xtc, número de segmentos, resnames, copias de ligando, caja
        python {SCRIPTS}/check_prep.py inputs --tpr {input.tpr:q} --xtc {input.xtcs:q} \
            --charmm-ndx {params.cg_ndx:q} --n-segments {NSEG} --ligand {params.lig} \
            --expected-copies {params.ncopies} --membrane {config[membrane_resname]} \
            --solvent {SOLV} -o "$d/check_inputs.json"

        # 1. índice propio por resname (sin depender de los números de grupo de CHARMM-GUI)
        {GMX} select -s {input.tpr:q} -on {output.full_ndx:q} -select {params.sel_full:q}

        # 2. por segmento: -pbc mol centrando en Protein (sistema completo) y escribir solo NoWat
        i=0
        for x in {input.xtcs:q}; do
            i=$((i+1))
            printf "Protein\nNoWat\n" | {GMX} trjconv -s {input.tpr:q} -n {output.full_ndx:q} \
                -f "$x" -o "$tmp/seg_$i.xtc" -pbc mol -center
        done

        # 3. concatenar con tiempo continuo (0, c, c, ...); trjcat elimina el frame repetido en cada unión
        {{ echo 0; for j in $(seq 2 $i); do echo c; done; }} | \
            {GMX} trjcat -f $(for j in $(seq 1 $i); do echo "$tmp/seg_$j.xtc"; done) -settime -o {output.nowat_xtc:q}
        rm -rf "$tmp"

        # 4. .tpr e índice de cada subconjunto (mismo número de átomos que su .xtc)
        echo NoWat | {GMX} convert-tpr -s {input.tpr:q} -n {output.full_ndx:q} -o {output.nowat_tpr:q}
        {GMX} select -s {output.nowat_tpr:q} -on {output.nowat_ndx:q} -select {params.sel_nowat:q}
        echo Prot_Lig | {GMX} convert-tpr -s {output.nowat_tpr:q} -n {output.nowat_ndx:q} -o {output.dry_tpr:q}
        {GMX} select -s {output.dry_tpr:q} -on {output.dry_ndx:q} -select {params.sel_dry:q}
        echo Protein | {GMX} convert-tpr -s {output.dry_tpr:q} -n {output.dry_ndx:q} -o {output.prot_tpr:q}

        # 5. trayectorias reducidas: dry (proteína+ligando, 0-fin) y prot_eq (proteína, equil-fin)
        echo Prot_Lig | {GMX} trjconv -s {output.nowat_tpr:q} -n {output.nowat_ndx:q} \
            -f {output.nowat_xtc:q} -o {output.dry_xtc:q}
        echo Protein | {GMX} trjconv -s {output.dry_tpr:q} -n {output.dry_ndx:q} \
            -f {output.dry_xtc:q} -b {params.eq_ps} -o {output.prot_xtc:q}

        # 6. primer frame de cada subconjunto
        echo System | {GMX} trjconv -s {output.nowat_tpr:q} -f {output.nowat_xtc:q} -dump 0 -o {output.nowat_gro:q}
        echo System | {GMX} trjconv -s {output.dry_tpr:q} -f {output.dry_xtc:q} -dump 0 -o {output.dry_gro:q}
        echo System | {GMX} trjconv -s {output.prot_tpr:q} -f {output.prot_xtc:q} -dump 0 -o {output.prot_gro:q}

        # 7. salidas: átomos, tiempo continuo sin duplicados, duración, numeración -> system_info.json
        python {SCRIPTS}/check_prep.py outputs --prep-dir "$d" --equil-ns {EQ} --n-segments {NSEG} \
            --segment-ns {config[segment_ns]} --first-resid {params.first} --ligand {params.lig} \
            --membrane {config[membrane_resname]} --system {wildcards.system} --replica {wildcards.rep} \
            -o {output.info:q}
        """


# ----------------------------------------------------------------------------
# 2. kink/tilt: script validado, sin cambios, sobre nowat (0-fin)
# ----------------------------------------------------------------------------
rule kink_tilt:
    input: xtc=f"{P}/nowat.xtc", tpr=f"{P}/nowat.tpr", ndx=f"{P}/nowat.ndx", info=f"{P}/system_info.json"
    output:
        csv=f"{R}/kink_tilt/kink_tilt.csv",
        scalars=f"{R}/kink_tilt/kink_tilt_scalars.csv",
        helanal=f"{R}/kink_tilt/kink_tilt_helanal.csv",
        summary=f"{R}/kink_tilt/c99_tm_summary.json",
    params: prefix=f"{R}/kink_tilt/c99_tm", first=lambda w: S(w)["first_resid"], common=common
    log: f"{LOG}/kink_tilt.log"
    resources: mem_mb=4000, runtime=120
    shell:
        """
        exec &> {log:q}
        python {SCRIPTS}/c99-kink-inclinacion.py -s {input.tpr} -f {input.xtc} -n {input.ndx} \
            --protein-group Protein --lipid-group Membrane --renumber {params.first} \
            --resid-range {config[kink_resid_range]} --kink-resid {config[kink_resid]} \
            --normal-mode leaflets --axis-method origins --helanal --no-plots -o {params.prefix}
        python {SCRIPTS}/kink_tilt_csv.py --prefix {params.prefix} --equil-ns {EQ} {params.common} \
            -o {output.csv} --scalars {output.scalars} --helanal {output.helanal}
        """


# ----------------------------------------------------------------------------
# 3. contactos proteína-ligando (versión vectorizada de contacts_ndx.py), sobre dry
# ----------------------------------------------------------------------------
rule contacts:
    input: xtc=f"{P}/dry.xtc", tpr=f"{P}/dry.tpr", ndx=f"{P}/dry.ndx", info=f"{P}/system_info.json"
    output:
        pairs=f"{R}/contacts/contacts_pairs.csv",
        res=f"{R}/contacts/contacts_by_residue.csv",
        scalars=f"{R}/contacts/contacts_scalars.csv",
    params: first=lambda w: S(w)["first_resid"], common=common
    log: f"{LOG}/contacts.log"
    resources: mem_mb=4000, runtime=120
    shell:
        """
        python {SCRIPTS}/contacts_ndx.py --ndx_file {input.ndx} --gro_file {input.tpr} \
            --traj_file {input.xtc} --group_A Protein --group_B Ligand \
            --distance_cutoff {config[contact_cutoff_nm]} --begin_ns {EQ} --stride {config[stride]} \
            --first-resid {params.first} {params.common} \
            --output {output.pairs} --summary {output.res} --scalars {output.scalars} &> {log:q}
        """


# ----------------------------------------------------------------------------
# 4. helicidad: gmx dssp (o MDAnalysis) sobre dry
# ----------------------------------------------------------------------------
rule helicity:
    input: xtc=f"{P}/dry.xtc", tpr=f"{P}/dry.tpr", ndx=f"{P}/dry.ndx", info=f"{P}/system_info.json"
    output:
        frames=f"{R}/helicity/helicity_frames.csv",
        res=f"{R}/helicity/helicity_by_residue.csv",
        scalars=f"{R}/helicity/helicity_scalars.csv",
    params:
        d=f"{R}/helicity", first=lambda w: S(w)["first_resid"],
        engine=config.get("dssp_engine", "gmx"), common=common,
    log: f"{LOG}/helicity.log"
    resources: mem_mb=4000, runtime=120
    shell:
        """
        exec &> {log:q}
        if [ "{params.engine}" = "gmx" ]; then
            {GMX} dssp -s {input.tpr} -f {input.xtc} -n {input.ndx} -sel Protein -hmode dssp \
                -tu ns -o {params.d}/dssp.dat -num {params.d}/dssp_num.xvg
            src="--dat {params.d}/dssp.dat --num {params.d}/dssp_num.xvg"
        else
            src="-f {input.xtc}"
        fi
        python {SCRIPTS}/helicity.py --engine {params.engine} $src -s {input.tpr} -n {input.ndx} \
            --group Protein --equil-ns {EQ} --first-resid {params.first} {params.common} \
            --out-frames {output.frames} --out-residue {output.res} --out-scalars {output.scalars}
        """


# ----------------------------------------------------------------------------
# 5. cluster (estructura representativa) + RMSF, sobre prot_eq (equil-fin)
# ----------------------------------------------------------------------------
rule cluster:
    input: xtc=f"{P}/prot_eq.xtc", tpr=f"{P}/prot.tpr"
    output:
        csv=f"{R}/cluster/cluster.csv",
        pdb=f"{R}/cluster/representative.pdb",
        gro=f"{R}/cluster/representative.gro",
    params: d=f"{R}/cluster", common=common
    log: f"{LOG}/cluster.log"
    resources: mem_mb=8000, runtime=240
    shell:
        """
        exec &> {log:q}
        printf "Backbone\nProtein\n" | {GMX} cluster -s {input.tpr} -f {input.xtc} \
            -dt {config[cluster_dt_ps]} -method gromos -cutoff {config[cluster_cutoff_nm]} \
            -g {params.d}/cluster.log -cl {params.d}/clusters.pdb -sz {params.d}/clust-size.xvg \
            -clid {params.d}/clust-id.xvg -o {params.d}/rmsd-clust.xpm -dist {params.d}/rmsd-dist.xvg
        python {SCRIPTS}/cluster_summary.py --size {params.d}/clust-size.xvg \
            --clusters {params.d}/clusters.pdb --cutoff-nm {config[cluster_cutoff_nm]} {params.common} \
            -o {output.csv} --rep-pdb {output.pdb} --rep-gro {output.gro}
        """


rule rmsf:
    input: xtc=f"{P}/prot_eq.xtc", tpr=f"{P}/prot.tpr", ref=f"{R}/cluster/representative.pdb"
    output: f"{R}/rmsf/rmsf.csv"
    params: first=lambda w: S(w)["first_resid"], common=common
    log: f"{LOG}/rmsf.log"
    resources: mem_mb=4000, runtime=60
    shell:
        """
        python {SCRIPTS}/rmsf.py -s {input.tpr} -f {input.xtc} --ref {input.ref} \
            --first-resid {params.first} {params.common} -o {output} &> {log:q}
        """


# ----------------------------------------------------------------------------
# 6. inserción y aguas: lee los segmentos ORIGINALES (con agua) con stride;
#    así no se escribe ningún .xtc con agua.
# ----------------------------------------------------------------------------
rule insertion:
    input:
        tpr=lambda w: S(w)["tpr"], xtcs=lambda w: S(w)["xtcs"],
        ndx=f"{P}/full.ndx", info=f"{P}/system_info.json",
    output:
        res=f"{R}/insertion/insertion_by_residue.csv",
        lig=f"{R}/insertion/insertion_ligand.csv",
    params:
        first=lambda w: S(w)["first_resid"],
        lig=lambda w: "--ligand-group Ligand" if LIG[w.system] else "",
        water=config["water_oxygen_sel"], common=common,
    log: f"{LOG}/insertion.log"
    resources: mem_mb=6000, runtime=240
    shell:
        """
        python {SCRIPTS}/insertion.py -s {input.tpr:q} -f {input.xtcs:q} -n {input.ndx} \
            --protein-group Protein --membrane-group Membrane {params.lig} \
            --water-sel {params.water:q} --cutoff-nm {config[water_cutoff_nm]} \
            --equil-ns {EQ} --stride {config[stride]} --first-resid {params.first} {params.common} \
            -o {output.res} --ligand-output {output.lig} &> {log:q}
        """


include: "rules/gbsa.smk"      # 7. GBSA (gmx_MMPBSA), solo con ligando
include: "rules/confmap.smk"   # 8. mapa conformacional: tilt TMD vs YMD–Gly zipper; cara vs apertura
include: "rules/residence.smk" # 10. tiempos de residencia del ligando (por residuo y por átomo)


# ----------------------------------------------------------------------------
# 9. agregación: verificación entre réplicas, media ± SD por sistema, tabla de todos
# ----------------------------------------------------------------------------
rule check_system:
    input: lambda w: [f"{OUT}/{w.system}/rep{r}/prep/system_info.json" for r in REPS[w.system]]
    output: f"{OUT}/{{system}}/summary/system_check.json"
    log: "logs/{system}/check_system.log"
    shell: "python {SCRIPTS}/aggregate.py check-system -o {output} {input} &> {log:q}"


rule aggregate:
    input:
        check=f"{OUT}/{{system}}/summary/system_check.json",
        csvs=lambda w: [rep_file(w.system, r, w.table) for r in REPS[w.system]],
    output: f"{OUT}/{{system}}/summary/{{table}}_mean_sd.csv"
    params: by=lambda w: TABLES[w.table][2]
    log: "logs/{system}/aggregate_{table}.log"
    shell: "python {SCRIPTS}/aggregate.py mean-sd --keys {params.by} -o {output} {input.csvs} &> {log:q}"


rule all_systems:
    input: lambda w: [f"{OUT}/{s}/summary/{w.table}_mean_sd.csv" for s in SYSTEMS if table_applies(w.table, s)]
    output: f"{OUT}/all_systems/{{table}}.csv"
    log: "logs/all_systems/{table}.log"
    shell: "python {SCRIPTS}/aggregate.py concat -o {output} {input} &> {log:q}"


# ----------------------------------------------------------------------------
# 11. figuras comparativas de TODOS los sistemas de {outdir} (scripts/figures/), al final.
#     Leen los CSV por réplica; sistemas o análisis que falten se omiten con aviso.
# ----------------------------------------------------------------------------
rule figures:
    input: ALL_TABLES, list(EXP_PDB.values())
    output:
        table=f"{OUT}/figuras/tabla_resumen_sistemas.csv",
        paper=f"{OUT}/graficas_paper/leyendas_figuras.md",
        frames=f"{OUT}/estructuras_representativas/frames_seleccionados.csv",
    params: out=f"{OUT}/figuras", paper=f"{OUT}/graficas_paper", struct=f"{OUT}/estructuras_representativas",
            hinge=config["confmap"].get("hinge_vertex") or "29-32"
    log: "logs/all_systems/figures.log"
    resources: mem_mb=8000, runtime=60
    shell:
        "(python {SCRIPTS}/figures/make_figures.py --root {OUT} --out {params.out} && "
        "python {SCRIPTS}/figures/paper_figures.py --root {OUT} --out {params.paper} && "
        "python {SCRIPTS}/figures/paper_figures_stats.py --root {OUT} --out {params.paper} "
        "--structures {params.struct} --hinge-vertex {params.hinge} --exp " + EXP_ARGS + " "
        "--max-kink " + MAXKINK_ARGS + ") &> {log:q}"


rule representative_structures:
    input:
        frames=f"{OUT}/estructuras_representativas/frames_seleccionados.csv",
        exp=list(EXP_PDB.values()),
    output: f"{OUT}/estructuras_representativas/estructuras.csv"
    params: outdir=f"{OUT}/estructuras_representativas", samples=config["samples"]
    log: "logs/all_systems/representative_structures.log"
    resources: mem_mb=6000, runtime=60
    shell:
        "python {SCRIPTS}/extract_structures.py --frames {input.frames} --samples {params.samples} "
        "--n-segments " + str(NSEG) + " --outdir {params.outdir} --exp " + EXP_ARGS + " &> {log:q}"


rule all_systems_replicas:
    input:
        lambda w: [rep_file(s, r, w.table) for s in SYSTEMS if table_applies(w.table, s) for r in REPS[s]]
    output: f"{OUT}/all_systems/{{table}}_replicas.csv"
    log: "logs/all_systems/{table}_replicas.log"
    shell: "python {SCRIPTS}/aggregate.py concat -o {output} {input} &> {log:q}"
