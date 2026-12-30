#!/bin/bash
# Installs the Python packages for the jobs in the user's home folder, using the container.
# Run it once, from the root of the repository: bash slurm/install.sh

set -e
source slurm/env.sh

run_in_container python -m pip install --user \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    -r requirements.txt
