#!/bin/bash
#SBATCH -J app
#SBATCH -p dgxa100
#SBATCH --gres gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

# Runs the web app on a GPU node.
#
# --share prints a public gradio.live link in the log. Without it, open an SSH tunnel:
#   ssh -N -L 7860:<node>:7860 <login node>   and then   http://localhost:7860

set -e
source slurm/env.sh

export APPTAINERENV_no_proxy=localhost,127.0.0.1,0.0.0.0
export APPTAINERENV_NO_PROXY=localhost,127.0.0.1,0.0.0.0

run_in_container python -u -m garfield_comic.app \
    --config configs/sdxl/lora_v3.yaml \
    --lora-dir outputs/garfield_sdxl_lora_v3/epoch_5 \
    --port 7860 \
    --share "$@"
