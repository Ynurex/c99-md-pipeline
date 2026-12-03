# Pipeline de análisis de MD de C99 en membrana

Snakemake (≥ 8) + GROMACS + MDAnalysis. A partir de `samples.csv`, para cada réplica:
prepara las trayectorias, corre los análisis que aplican según el sistema, escribe **solo CSV**
(más la estructura representativa), promedia los triplicados (media ± SD) y junta todos los
sistemas en tablas largas listas para graficar por fuera.

**Análisis incluidos:** kink y tilt de la hélice TM, helicidad (DSSP), cluster + RMSF,
contactos proteína–ligando, inserción en la membrana (z, profundidad y aguas por residuo),
energía de unión por GBSA (gmx_MMPBSA) y un mapa conformacional (en diseño).

```
Snakefile           reglas (cada una llama a un script de scripts/)
rules/              gbsa.smk y confmap.smk (las dos reglas opcionales)
config.yaml         parámetros comentados
samples.csv         ejemplo: una fila por réplica
profiles/           local y slurm
envs/               analysis.yml (todo) y gmx_mmpbsa.yml (solo GBSA)
scripts/            un script por análisis (todos con --help) + aggregate.py + common.py
                    (+ notebooks .ipynb originales de referencia)
test/               plantillas: samples_template.csv y config_run.template.yaml
                    (los datos de MD no se suben al repositorio)
```

## Inicio rápido

```bash
# 1. Clonar
git clone https://github.com/Ynurex/c99-md-pipeline.git && cd c99-md-pipeline

# 2. Entorno (ver "Requisitos" para GBSA)
mamba env create -f envs/analysis.yml
mamba install -n c99_analysis -c conda-forge -c bioconda "snakemake>=8"
conda activate c99_analysis

# 3. Describir tus réplicas y la corrida a partir de las plantillas
cp test/samples_template.csv      test/samples_run.csv
cp test/config_run.template.yaml  test/config_run.yaml
#    - en samples_run.csv: una fila por réplica con la carpeta de sus archivos de GROMACS
#    - en config_run.yaml: samples, gmx y gmx_mmpbsa de tu máquina

# 4. Revisar qué se va a correr y lanzar
snakemake --profile profiles/local --configfile test/config_run.yaml -n
snakemake --profile profiles/local --configfile test/config_run.yaml
```

Los resultados quedan en `results/` (ver [Salidas](#salidas)). `results/`, `logs/`,
`.snakemake/` y el contenido de `test/` (salvo las plantillas) están en `.gitignore`.

### Plantillas de `test/`

| archivo | para qué |
|---|---|
| `test/samples_template.csv` | formato del CSV de réplicas, con todas las columnas (obligatorias y opcionales). Las columnas opcionales vacías usan los valores por defecto. Las rutas relativas se resuelven desde la carpeta del CSV, así que `c99/r1` apunta a `test/c99/r1/`. |
| `test/config_run.template.yaml` | overrides de `config.yaml` para una corrida concreta (CSV de muestras, binarios de GROMACS y gmx_MMPBSA, ventana de GBSA). Solo hace falta poner lo que cambia. |

Estructura esperada de cada carpeta de réplica (la `gromacs/` de CHARMM-GUI):

```
test/c99/r1/
├── step7_1.tpr          # o el nombre que pongas en la columna tpr
├── step7_1.xtc … step7_10.xtc   # n_segments segmentos (o xtc_glob)
├── step7_1.gro          # de aquí sale la numeración de residuos
├── index.ndx
├── topol.top
└── toppar/              # .itp incluidos por topol.top
```

## Requisitos

- GROMACS ≥ 2023 (`gmx dssp`) en el PATH, o cargado con `gmx_prefix` (p. ej. `module load ...`).
- Entorno de Python con MDAnalysis ≥ 2.11 (necesario para `.tpr` de GROMACS 2026; con 2025 basta 2.8), numpy, pandas y scipy, más Snakemake ≥ 8:
  ```bash
  mamba env create -f envs/analysis.yml
  mamba install -n c99_analysis -c conda-forge -c bioconda "snakemake>=8" snakemake-executor-plugin-slurm
  conda activate c99_analysis
  ```
- Solo para GBSA: `mamba env create -f envs/gmx_mmpbsa.yml` (gmx_MMPBSA 1.7, AmberTools ≥ 24.8).
  - En `config.yaml`, pon en `gmx_mmpbsa` la ruta del ejecutable (p. ej. `~/miniforge3/envs/gmx_mmpbsa/bin/gmx_MMPBSA`). La regla antepone ese `bin/` al PATH solo para gmx_MMPBSA, así que no hace falta activar ese entorno.
  - gmx_MMPBSA usa el `gmx` del PATH, que debe poder leer los `.tpr` de la producción (GROMACS 2026 para `.tpr` de 2026).

## samples.csv

```csv
system,replica,path,ligand
C99_apo,1,/ruta/C99_apo/rep1/gromacs,
C99_VP1,1,/ruta/C99_VP1/rep1/gromacs,VP
```

- `path` es la carpeta `gromacs/` de CHARMM-GUI. Puede ser absoluta o relativa al CSV.
- `ligand` es el resname del ligando; vacío significa solo proteína. El tipo de sistema y los análisis se deducen de aquí. Las copias se cuentan en `[ molecules ]` de `topol.top` y se verifican contra el `.tpr`.
- Columnas opcionales:
  - `tpr`, `ndx`, `top`, `xtc_glob`: por defecto `step7_1.tpr`, `index.ndx`, `topol.top` y `step7_1.xtc … step7_{n_segments}.xtc`.
  - `gro`: `.gro` del que se toma la numeración (por defecto `step7_1.gro` o `step5_input.gro`).
  - `first_resid`: fija a mano la numeración de esa fila (desde ese número).
- Todas las réplicas de un sistema deben tener el mismo ligando, número de copias y numeración. Si no, el pipeline falla al leer el CSV.

## config.yaml

Lo principal (todo está comentado en el archivo):

| clave | qué es |
|---|---|
| `analyses` | `all` o una lista: `kink_tilt, helicity, rmsf, contacts, insertion, gbsa, confmap` |
| `equil_ns` | se descarta para promedios, cluster y RMSF (las series de tiempo guardan 0–fin) |
| `n_segments`, `segment_ns` | se verifican: número de `.xtc` y duración esperada |
| `protein_first_resid` | `gro` (por defecto): numeración del `.gro` de CHARMM-GUI de cada réplica; o un número |
| `kink_resid_range`, `kink_resid` | se pasan tal cual a `c99-kink-inclinacion.py` (en esa numeración) |
| `contact_cutoff_nm`, `water_cutoff_nm`, `cluster_*`, `stride` | cortes y paso de frames |
| `gmx`, `gmx_prefix` | binario de GROMACS y comando previo (p. ej. `module load gromacs/2024.4 &&`) |

## Correr

```bash
snakemake --profile profiles/local -n      # dry run
snakemake --profile profiles/local
snakemake --profile profiles/slurm         # llena cuenta, partición y módulo en profiles/slurm/config.yaml
```

- Rehacer un análisis: `snakemake --profile profiles/local --forcerun kink_tilt`. Snakemake **no** detecta cambios dentro de los scripts, así que úsalo si editas uno.
- Una regla a mano: cada script corre solo (`python scripts/insertion.py --help`). El comando exacto de cada regla aparece en la salida (`printshellcmds`), y su log en `logs/{system}/rep{rep}/<regla>.log`.

**LSF.** Instala `snakemake-executor-plugin-lsf` y copia `profiles/slurm/config.yaml` a `profiles/lsf/config.yaml` con estos cambios:

```yaml
executor: lsf
default-resources:
  lsf_project: "MI_PROYECTO"   # bsub -P
  lsf_queue: "MI_COLA"         # bsub -q
  runtime: 120
  mem_mb: 4000
```

Quita `slurm_account`, `slurm_partition` y `cpus_per_task`. `set-resources` y `set-threads` funcionan igual.

## Qué hace cada regla

| regla | entrada | qué hace |
|---|---|---|
| `prep` | segmentos + `.tpr` | Índice propio por resname (`gmx select`). Por segmento: `trjconv -pbc mol -center` (centro: `Protein`), escribiendo solo proteína+ligando+membrana. Luego `trjcat -settime` (0, c, c…), y `nowat`, `dry` y `prot_eq` cada uno con su `.tpr` (`convert-tpr`), `.ndx` y `*_frame0.gro`. Verifica todo y escribe `system_info.json`. |
| `kink_tilt` | nowat | `c99-kink-inclinacion.py` sin cambios (`--renumber`, `-n`, grupos `Protein`/`Membrane`, `--no-plots`) y conversión a CSV limpio |
| `contacts` | dry | `contacts_ndx.py` vectorizado (solo con ligando) |
| `helicity` | dry | `gmx dssp -hmode dssp` (o MDAnalysis con `dssp_engine: mdanalysis`) |
| `cluster`, `rmsf` | prot_eq | `gmx cluster` gromos (ajuste `Backbone`, salida `Protein`) y RMSF de Cα alineando sobre la representativa |
| `insertion` | segmentos originales | z y aguas por residuo y por copia de ligando |
| `gbsa` | nowat | gmx_MMPBSA, GB con la entrada por defecto (`--create_input gb decomp`) y descomposición por residuo |
| `confmap` | nowat | en diseño, desactivado |
| `aggregate` | CSV por réplica | verifica las réplicas y calcula media ± SD, y la tabla de todos los sistemas |

## Salidas

```
results/{system}/rep{rep}/prep/           nowat/dry/prot_eq .xtc/.tpr/.ndx/_frame0.gro, system_info.json
results/{system}/rep{rep}/<análisis>/     CSV por réplica (+ .json con parámetros, versiones y avisos)
results/{system}/summary/<tabla>_mean_sd.csv   media ± SD entre réplicas
results/all_systems/<tabla>.csv                todas las tablas *_mean_sd juntas (columna system)
results/all_systems/<tabla>_replicas.csv       todas las tablas por réplica juntas
```

Todas las tablas son largas y llevan `system` y `replica`. Las de `summary/` cambian cada
columna numérica `x` por `x_mean`, `x_sd` (SD entre réplicas, ddof=1) y `n_replicas`. Las
columnas `*_sd` por réplica (SD temporal dentro de la réplica) no se promedian.

| tabla (archivo por réplica) | columnas | se agrega por |
|---|---|---|
| `kink_tilt` (`kink_tilt.csv`) | `time_ns, kink_deg, tilt_full_deg, tilt_nter_deg, tilt_cter_deg, tilt_{full,nter,cter}_folded_deg, kink_r<N>_deg, bend_helanal_r<N>_deg` | `time_ns` |
| `kink_tilt_scalars` | `metric, value, value_sd, n_frames` (media temporal con t ≥ equil_ns) | `metric` |
| `kink_tilt_helanal` | `resid, bend_mean_deg, bend_std_deg` (perfil HELANAL del script) | solo se concatena |
| `helicity` (`helicity_by_residue.csv`) | `resid, resname, frac_alpha, frac_helix_total, frac_sheet, frac_turn` | `resid` |
| `helicity_scalars` | `metric (frac_alpha_global, frac_helix_total_global), value` | `metric` |
| `helicity_frames.csv` (no se agrega) | `time_ns, resid, resname, ss_code, ss_class` (alpha, 3_10, pi, sheet, turn, coil) | — |
| `cluster` | `metric (n_clusters, top_cluster_size, top_cluster_pop_pct, …), value` + `representative.pdb/.gro` | `metric` |
| `rmsf` | `resid, resname, rmsf_nm` | `resid` |
| `contacts` (`contacts_by_residue.csv`) | `prot_resid, prot_resname, frac_contact_any, mean_copies_in_contact, contact_time_ns` | `prot_resid` |
| `contacts_pairs` | `prot_resid, prot_resname, lig_resname, lig_copy, lig_resid, n_frames_contact, contact_time_ns, frac_contact` (solo pares con contacto) | solo se concatena |
| `contacts_scalars` | `metric (frac_frames_any_contact, contact_time_ns, n_frames), value` | `metric` |
| `insertion` (`insertion_by_residue.csv`) | `resid, resname, leaflet, frac_upper, z_to_midplane_nm(_sd), dist_to_P_plane_nm(_sd), rel_depth(_sd), n_waters(_sd)` | `resid` |
| `insertion_ligand` | lo mismo con `lig_copy, lig_resname` | solo se concatena |
| `gbsa` (`gbsa_by_residue.csv`) | `resid, resname, dG_kcal_mol, dG_kcal_mol_sd` | `resid` |
| `gbsa_total` | `metric (dG_total_kcal_mol = suma de residuos de proteína de gbsa_by_residue; dG_complex_kcal_mol = complejo completo), value, value_sd, n_frames, lig_copy` | `metric` |
| `confmap` | `time_ns, lig_copy, phi_deg, psi_deg, dist_phi_region_lig_nm, dist_psi_region_lig_nm` | `time_ns, lig_copy` |

Unidades: nm, grados, ns y kcal/mol. Los residuos llevan la numeración del `.gro` (o `protein_first_resid` + índice si se fija un número), igual en todos los análisis.

## Decisiones y limitaciones

- **Centrado PBC.** Cada segmento se procesa con `-pbc mol -center` sobre `Protein` usando el sistema completo, y se quita el solvente en el mismo paso. Centrar en la proteína deja al complejo proteína–ligando en la misma imagen periódica, que es lo que necesita GBSA, y hace legibles los `.gro`. Si la bicapa queda partida en z, `prep` avisa. `kink_tilt`, `insertion` y `confmap` la reconstruyen igual (`circular_recenter_z`, imagen mínima).
- **Aguas sin trayectoria con agua.** `insertion` lee los segmentos originales con `stride` y reproduce los tiempos de `trjcat -settime` (0, c, c…). No escribe ningún `.xtc` con agua. GBSA usa `nowat` (solvente implícito).
- **Orientación.** Los sistemas pueden estar construidos con la hélice apuntando a +z o a −z (en los datos de prueba, el apo y el de verteporfina están invertidos entre sí). Por eso:
  - `tilt_*_deg` (0–180) y el signo de `z_to_midplane_nm` y `leaflet` (relativo a la caja) **no se comparan entre sistemas**.
  - Para comparar usa `tilt_*_folded_deg`, `dist_to_P_plane_nm`, `rel_depth` o `|z|`.
- **Numeración.** Con `.tpr`, MDAnalysis numera 1..N en todo el sistema. Por eso todos los scripts renumeran la proteína desde un primer resid (al script de kink se le pasa `--renumber`). Ese primer resid sale por defecto del `.gro` de CHARMM-GUI de cada réplica, así que dos constructos con distinto inicio (p. ej. con y sin tag GS) quedan alineados. `prep` verifica, residuo a residuo, que la numeración coincida con el `.gro` que GROMACS escribe desde el `.tpr`; si el `.gro` tiene huecos, falla.
- **Equilibrado.** Las series de tiempo cubren 0–fin; promedios, cluster, RMSF, contactos, helicidad e inserción usan t ≥ `equil_ns`. Si una réplica es más corta, se avisa y se usa `total − equil_ns`. Excepción: el perfil HELANAL (`kink_tilt_helanal`) y las estadísticas de `c99_tm_summary.json` las calcula el script de kink sobre todos los frames.
- **Contactos con varias copias.** `lig_copy` (1..n en orden de topología) no identifica la misma molécula entre réplicas. Por eso entre réplicas se promedia el resumen por residuo (`frac_contact_any`, `mean_copies_in_contact`), y `contacts_pairs` solo se concatena.
- **GBSA y membrana.** La regla genera `mmpbsa.in` con `gmx_MMPBSA --create_input gb decomp`, es decir, con los valores por defecto de GB y de la descomposición.
  - En gmx_MMPBSA 1.7.1 eso es `igb=8`, `PBRadii=4` (mbondi3, los radios de igb=8) e `idecomp=2`. Con otra versión los defaults pueden cambiar: los usados quedan en `gbsa/mmpbsa.in` y en `gbsa_setup.json`.
  - `gbsa.py` solo cambia `sys_name`, `startframe`/`endframe`/`interval` (los últimos `gbsa_last_ns` ns cada `gbsa_stride` frames), `saltcon` (`salt_M`, 0.15 M), `temperature` (`temperature_K`, 310.15 K) y `print_res="all"`. El default `"within 6"` elige los residuos según la estructura del `.tpr` (inicio de la producción), así que cambiaría entre réplicas y no se podrían promediar.
  - Las opciones de membrana implícita (`memopt`, `emem`, `mthick`…) **solo existen en `&pb`**; en GB no hay membrana implícita (lo revisé en el código de gmx_MMPBSA 1.7.1).
  - `gbsa_membrane: true` no activa nada implícito: solo pone los POPC **explícitos** dentro del receptor (receptor = proteína + POPC). Así el ligando "ve" las interacciones con los lípidos, pero el solvente implícito sigue siendo agua (ε = 80) alrededor de un parche finito de lípidos.
  - Con `false`, el receptor es solo la proteína y el ligando queda en agua implícita, lo que es peor para un ligando dentro de la bicapa.
  - Recomendación: usar `true` e interpretar los ΔG de forma comparativa (entre sistemas o residuos), no absoluta. Para valores absolutos con membrana implícita habría que usar PB con `memopt`.
- **GBSA con varias copias.** Se usa una copia: la de más frames de contacto (`gbsa_ligand_copy: most_contacts`) o un número fijo. Las demás quedan fuera del complejo. `gbsa_setup.json` registra cuál se usó y por qué. La "ventana" es solo `gbsa_stride`; no hay partición en bloques.
- **GBSA, detalles prácticos.**
  - Los `.itp` se copian a `gbsa/toppar/` quitando los espacios antes de las directivas `#`. Por ejemplo, el ` #endif` de `LIG_GMX.itp` lo acepta GROMACS pero ParmEd falla con él.
  - Con `threads > 1` se usa `mpirun --oversubscribe` del entorno de gmx_MMPBSA. Slurm da 1 tarea con `cpus_per_task` CPUs.
  - Costo medido: 10 frames de un complejo con 41 residuos + 72 POPC tardan ~2 min con 4 procesos. Escala ~N² con el número de átomos del receptor, así que 200 POPC son unas 9 veces más por frame.
  - Queda el aviso de gmx_MMPBSA "CHARMM + radios de Amber": es una parametrización cruzada, otra razón para leer los ΔG de forma comparativa.
- **Mapa conformacional (en diseño, `enabled: false`).** Para cada región ("phi" y "psi") se define, en `config.yaml`:
  - `phi_region`: rango de residuos, p. ej. `"17-24"`. Sin diedro, el ángulo es el del eje de la región (SVD de sus Cα) respecto a la normal de la membrana, en 0–180°.
  - `phi_dihedral`: 4 selecciones de MDAnalysis evaluadas dentro de la proteína y en su numeración. El ángulo es el pseudo-diedro entre sus centros de masa, en −180–180°.
  - Las distancias son mínimas entre la región (o las 4 selecciones) y cada copia de ligando.
  - Ojo: el pseudo-diedro es circular, y la media ± SD por tiempo de `aggregate` no lo trata como tal cerca de ±180°.
- **Notebooks de referencia** (`scripts/*.ipynb`). Se tomaron las ideas y se cambió lo siguiente:
  - Los notebooks recortaban por número de frame (`[10000:160000]`); aquí se usa el tiempo.
  - Calculaban la inserción relativa con posiciones z ya promediadas en el tiempo; aquí se calcula frame a frame contra el plano medio. Su `rel_depth` se conserva como columna.
  - MMPBSA convertía a kJ/mol; aquí se reporta en kcal/mol.
  - Su helicidad salía de un `.xvg` de origen desconocido; aquí sale de `gmx dssp`.
  - El `contacts_ndx.py` anterior contaba residuos completos y no solo los átomos del grupo. Con grupos de residuos completos el resultado es idéntico (verificado).

## Pruebas (`test/`)

Los datos de prueba (trayectorias reales recortadas) no se suben a GitHub por su tamaño.
Para probar el pipeline, pon tus réplicas en `test/` y crea `test/samples_run.csv` y
`test/config_run.yaml` a partir de las plantillas (ver [Inicio rápido](#inicio-rápido)).
Para una prueba rápida, usa pocos segmentos y una ventana corta de GBSA, por ejemplo:

```yaml
n_segments: 2
equil_ns: 0.5
gbsa_last_ns: 1
```

```bash
snakemake --profile profiles/local --configfile test/config_run.yaml
```

Si los `.tpr` de prueba son de GROMACS 2026, el `gmx` del PATH debe ser 2026 (o usa `--config gmx=<ruta>`).
Como referencia, una corrida de prueba con 4 réplicas cortas (GBSA incluido) tarda ~6 min en 8 núcleos.
