#!/usr/bin/env bash
#
# Launch one train_quantile_regression.py --samples_only shard on each of
# several remote machines (all sharing the same repo/filesystem via NFS
# home), each in its own detached `screen` session so it survives after
# this script (and your ssh connection) exits.
#
# Run this FROM YOUR PERSONAL COMPUTER, not from one of the cluster nodes.
#
# Usage:
#   scripts/quantile_regression/launch_qr_shards.sh          # launch all shards
#   scripts/quantile_regression/launch_qr_shards.sh status   # check whether each shard's screen is still running
#   scripts/quantile_regression/launch_qr_shards.sh merge    # merge finished shards + train (run this LAST, once all are done)

set -euo pipefail

# --- Configure your hosts here: one entry per line, space-separated:
#   hostname  user  shard_id  seed  n_jobs
# n_jobs is explicit per host: the config default is memory-capped on whichever host reads it. Size it
# as min(idle cores, free GB / 3). 2026-10-14 pool (TES prior [-2, 2], bounded scans): seeds 2001-2004;
# the 2026-10-08 pool used 1001-1004.
HOSTS=(
  "ghidorah2.stat.cmu.edu jcarzon 1 2001 16"
  "leviathan3.stat.cmu.edu jcarzon 2 2002 18"
  "leviathan9.stat.cmu.edu jcarzon 3 2003 16"
  "leviathan10.stat.cmu.edu jcarzon 4 2004 20"
)

REPO_DIR="/home/jcarzon/research/nsbi-lhc-toolkit/examples/FAIR_universe_Higgs_tautau"
PYTHON="/home/jcarzon/miniconda3/envs/fair2/bin/python"
CONFIG="config.pipeline.yaml"

# --- Auth: "key" (recommended -- no password needed, requires
# `ssh-copy-id user@host` done once per machine beforehand) or "password"
# (plain interactive ssh -- it will prompt you for the password itself,
# once per host, right there in the terminal; no extra tooling needed).
AUTH_METHOD="key"

# ---------------------------------------------------------------------

run_remote() {
    local host="$1" user="$2" remote_cmd="$3"
    if [[ "$AUTH_METHOD" == "key" ]]; then
        ssh -o BatchMode=yes "$user@$host" "$remote_cmd"
    else
        ssh "$user@$host" "$remote_cmd"
    fi
}

cmd="${1:-launch}"

case "$cmd" in
    launch)
        for entry in "${HOSTS[@]}"; do
            read -r host user shard_id seed n_jobs <<< "$entry"
            session="qr_shard${shard_id}"
            shard_path="output/train_quantile_regression/shards/shard${shard_id}.csv"

            remote_cmd="cd '$REPO_DIR' && mkdir -p output/train_quantile_regression/shards && \
screen -dmS '$session' bash -c '$PYTHON -u scripts/quantile_regression/run_train_quantile_regression.py --config $CONFIG --samples_only --seed $seed --n_jobs $n_jobs --results_path $shard_path 2>&1 | tee output/train_quantile_regression/shards/shard${shard_id}.log'"

            echo "Launching shard $shard_id on $user@$host (screen session: $session)..."
            run_remote "$host" "$user" "$remote_cmd"
        done
        echo
        echo "All shards launched. Check with: $0 status"
        echo "Once all are done, merge + train with: $0 merge"
        ;;

    status)
        for entry in "${HOSTS[@]}"; do
            read -r host user shard_id seed n_jobs <<< "$entry"
            session="qr_shard${shard_id}"
            echo -n "$host (shard $shard_id): "
            remote_cmd="screen -list | grep -q '$session' && echo RUNNING || echo done/not-found"
            run_remote "$host" "$user" "$remote_cmd" || echo "unreachable"
        done
        ;;

    merge)
        cd "$REPO_DIR"
        shard_paths=(output/train_quantile_regression/shards/shard*.csv)
        echo "Merging: ${shard_paths[*]}"
        "$PYTHON" scripts/quantile_regression/merge_qr_shards.py \
            --shards "${shard_paths[@]}" \
            --output output/train_quantile_regression/samples.csv
        echo "Training QR models on the merged data..."
        "$PYTHON" -u scripts/quantile_regression/run_train_quantile_regression.py --config "$CONFIG"
        ;;

    *)
        echo "Usage: $0 [launch|status|merge]" >&2
        exit 1
        ;;
esac
