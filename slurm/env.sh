# Common setup, sourced by every job. Submit the jobs from the root of the repository.

PROJECT_DIR=${PROJECT_DIR:-$PWD}
CONTAINER=${CONTAINER:-$HOME/caption.sif}

# The pretrained models are downloaded once and shared by all jobs.
export HF_HOME=${HF_HOME:-$PROJECT_DIR/.hf_cache}
mkdir -p "$HF_HOME"

run_in_container () {
    apptainer exec --nv \
        --bind "$PROJECT_DIR":/workspace \
        --bind "$HF_HOME":/opt/hf_cache \
        --pwd /workspace \
        "$CONTAINER" "$@"
}
