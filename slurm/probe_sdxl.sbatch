#!/bin/bash
#SBATCH -J probe_sdxl
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Panels generated with the base SDXL model, before any training.
# Results: outputs/sdxl_probe/

set -e
source slurm/env.sh

run_in_container python -m garfield_diffusion.cli.probe_sdxl --out-dir outputs/sdxl_probe "$@"
