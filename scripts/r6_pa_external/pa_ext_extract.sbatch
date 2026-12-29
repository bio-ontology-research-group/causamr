#!/bin/bash
#SBATCH --job-name=pa-ext-r6
#SBATCH --account=pi-hohndor
#SBATCH --partition=batch
#SBATCH --array=0-19
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/scratch/projects/c2014/hohndor/causamr_pa_external_r6/logs/pa-ext-%A_%a.log

set -euo pipefail
module load singularity/3.9.7
module load rgi/6.0.8
module load abricate/1.0.1
module load minimap2/2.31

BASE=/ibex/scratch/hohndor/project-nelly
PA_CV=$BASE/cross-kingdom-pa
EXT=/ibex/scratch/projects/c2014/hohndor/causamr_pa_external_r6
AMRF_SIF=$BASE/amrfinder-pilot-18765ca3a342c1e8/environment/amrfinderplus.sif
AMRF_DB=$BASE/amrfinder-pilot-18765ca3a342c1e8/environment/2026-10-29.1
PAO1=$PA_CV/ref/Pa_PAO1.fasta

mkdir -p "$EXT/assemblies" "$EXT/amrfinder" "$EXT/rgi" "$EXT/resfinder" "$EXT/pao1_paf" "$EXT/logs"

mapfile -t GIDS < "$EXT/meta/pa_external_gids.list"
N=${#GIDS[@]}
SHARD=${SLURM_ARRAY_TASK_ID}
STRIDE=20
WORK="/tmp/pa_ext_${SLURM_JOB_ID}_${SHARD}"
mkdir -p "$WORK"
trap "rm -rf $WORK" EXIT
cd "$WORK"

OK=0; FAIL=0
for (( i=SHARD; i<N; i+=STRIDE )); do
    GID="${GIDS[$i]}"
    [[ -z "$GID" ]] && continue
    FA="$EXT/assemblies/${GID}.fna"
    if [[ ! -s "$FA" ]]; then
        if ! curl -fsSL -A 'CausAMR-PA-Ext/1.0' --retry 4 --retry-delay 2 --max-time 60 \
          "https://www.bv-brc.org/api/genome_sequence/?eq(genome_id,${GID})&http_accept=application/dna+fasta&limit(2000)" \
          -o "$WORK/${GID}.fna"; then
            FAIL=$((FAIL+1)); continue
        fi
        SZ=$(stat -c%s "$WORK/${GID}.fna" 2>/dev/null || echo 0)
        if [[ $SZ -lt 5000000 || $SZ -gt 8500000 ]]; then
            rm -f "$WORK/${GID}.fna"
            FAIL=$((FAIL+1)); continue
        fi
        mv "$WORK/${GID}.fna" "$FA"
    fi

    AMRF_OUT="$EXT/amrfinder/${GID}.tsv"
    if [[ ! -s "$AMRF_OUT" ]]; then
        singularity exec --cleanenv -B "$BASE:$BASE" -B "$EXT:$EXT" -B "$AMRF_DB:/db:ro" "$AMRF_SIF" \
          amrfinder -n "$FA" --organism Pseudomonas_aeruginosa --plus -d /db --threads 4 -o "$AMRF_OUT" || true
    fi

    RGI_OUT="$EXT/rgi/${GID}.txt"
    if [[ ! -s "$RGI_OUT" ]]; then
        rgi main --input_sequence "$FA" --output_file "$EXT/rgi/${GID}" \
          --input_type contig -n 4 --clean --low_quality || true
        rm -f "$EXT/rgi/${GID}.json"
    fi

    RES_OUT="$EXT/resfinder/${GID}.tsv"
    if [[ ! -s "$RES_OUT" ]]; then
        abricate --db resfinder --threads 4 "$FA" > "$RES_OUT" || true
    fi

    PAF_OUT="$EXT/pao1_paf/${GID}.paf.gz"
    if [[ ! -s "$PAF_OUT" ]]; then
        minimap2 -x asm5 --cs=short -t 4 "$PAO1" "$FA" | gzip -1 > "$PAF_OUT" || true
    fi
    OK=$((OK+1))
done
echo "PA_EXT_SHARD_${SHARD}_DONE ok=${OK} fail=${FAIL}"
