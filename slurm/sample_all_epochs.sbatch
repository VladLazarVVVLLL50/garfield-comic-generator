#!/bin/bash
#SBATCH -J sample_all_epochs
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Renders the same prompts with the LoRA saved after every epoch, to choose the best epoch.
#
# Usage: sbatch slurm/sample_all_epochs.sbatch [LORA_ROOT] [CONFIG]

set -e
source slurm/env.sh

ROOT=${1:-outputs/garfield_sdxl_lora_v3}
CONFIG=${2:-configs/sdxl/lora_v3.yaml}

shopt -s nullglob
EPOCHS=("$ROOT"/epoch_*)
if [ ${#EPOCHS[@]} -eq 0 ]; then
    echo "No epoch_* folders in $ROOT"
    exit 1
fi

for dir in "${EPOCHS[@]}"; do
    n=${dir##*_}
    echo "Epoch $n -> $ROOT/samples_cast_e$n"
    run_in_container python -u -m garfield_diffusion.cli.sample_sdxl_lora \
        --config "$CONFIG" \
        --prompt-file configs/prompts/cast_battery.txt \
        --lora-dir "$dir" \
        --out-dir "$ROOT/samples_cast_e$n" \
        --steps 35 --guidance 7.0 --seed 42 --panels-per-strip 7
done
