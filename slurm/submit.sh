#!/bin/bash
# Submits a job and waits until it is running. If the job stops at once because of a broken
# node, the node is excluded and the job is submitted again.
#
# Usage: bash slurm/submit.sh slurm/train_sdxl_lora.sbatch [ARGUMENTS OF THE JOB]

set -u
SCRIPT=$1; shift
MAX_TRIES=6
EXCLUDE=""

for try in $(seq 1 "$MAX_TRIES"); do
    JID=$(sbatch --parsable ${EXCLUDE:+--exclude=$EXCLUDE} "$SCRIPT" "$@")
    echo ">> attempt $try: submitted $SCRIPT as job $JID${EXCLUDE:+  (excluding $EXCLUDE)}"

    while true; do
        ST=$(squeue -j "$JID" -h -o %T 2>/dev/null)
        [ -z "$ST" ] || [ "$ST" = "RUNNING" ] && break
        sleep 3
    done
    sleep 2   # sacct is updated with a small delay

    STATE=$(sacct -j "$JID" -n -o State       | head -1 | tr -d ' ')
    ELAP=$( sacct -j "$JID" -n -o Elapsed     | head -1 | tr -d ' ')
    CODE=$( sacct -j "$JID" -n -o ExitCode    | head -1 | tr -d ' ')
    NODE=$( sacct -j "$JID" -n -o NodeList%60 | head -1 | tr -d ' ')

    if [ "$STATE" = "RUNNING" ] || [ "$STATE" = "COMPLETED" ]; then
        echo ">> job $JID is $STATE on $NODE"
        echo ">> follow it with:  tail -f *.$JID.out"
        exit 0
    fi

    if [ "$CODE" = "0:53" ] || [ "$ELAP" = "00:00:00" ] || [ "$ELAP" = "00:00:01" ]; then
        echo ">> node failure on $NODE (State=$STATE Elapsed=$ELAP Exit=$CODE), trying another node"
        EXCLUDE="${EXCLUDE:+$EXCLUDE,}$NODE"
        continue
    fi

    echo ">> job $JID failed (State=$STATE Elapsed=$ELAP Exit=$CODE):"
    cat ./*."$JID".err 2>/dev/null
    exit 1
done

echo ">> gave up after $MAX_TRIES tries. Excluded: ${EXCLUDE:-none}. The partition may be down."
exit 1
