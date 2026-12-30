#!/bin/bash
#SBATCH -J probe_sd15_panels
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH -t 00:30:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Stable Diffusion 1.5 on single 512x512 panels: the base model compared with the strip LoRA.
# Results: outputs/garfield_sd_lora_r32/panel_validation/

set -e
source slurm/env.sh

probe () {
    run_in_container python -m garfield_diffusion.cli.probe_sd15_panels \
        --config configs/sd15/strips_lora.yaml --num-strips 4 "$@"
}

probe --lora-scale 0.0
probe --lora-scale 1.0 --compare-strip
