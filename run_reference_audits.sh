#!/usr/bin/env bash
# Run the reference audits concurrently under a GPU-memory budget.
#
# Reference audits are independent, but their fitting buffers do not all fit on one GPU at once. The
# scheduler reserves each audit's measured peak GPU memory, starts the first audit in ORDER whose peak
# fits the remaining budget, and keeps at most MAX_RUNNING audits alive. The memory-heavy audits thus
# serialize; the long-running audit and the short audits fill the spare capacity of that chain. Worker
# counts come from WORKERS; every other audit keeps its config's default (physical cores).
#
# Usage:
#   PYTHON=/path/to/env/bin/python bash run_reference_audits.sh
#   PYTHON=... KEEP_OUTPUT=0 OUT=scratch/reference_audits bash run_reference_audits.sh
#
# Environment:
#   PYTHON       interpreter with the audit dependencies (default: python3)
#   OUT          working directory for config copies and logs (default: scratch/reference_audits)
#   KEEP_OUTPUT  1: keep audit_ws/<dataset> outputs (default); 0: write under OUT/out/<dataset>
#   BUDGET_MIB   GPU-memory budget for the reservations (default: 31000)
#   MAX_RUNNING  maximum concurrent audits (default: 2)
#
# Requires bash >= 5.1 for `wait -n -p`. The peak-memory defaults and the humaps worker cap are
# measured on the reference machine; adjust them to the GPU and datasets in use.
set -u

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PY=${PYTHON:-python3}
OUT=${OUT:-$ROOT/scratch/reference_audits}
KEEP_OUTPUT=${KEEP_OUTPUT:-1}
BUDGET_MIB=${BUDGET_MIB:-31000}
MAX_RUNNING=${MAX_RUNNING:-2}

# Measured peak total GPU memory per audit (MiB, including the idle baseline), and the worker cap that
# keeps the long humaps run from starving its chain companion.
declare -A PEAK=(
    [humaps]=5252 [castellaz]=18314 [hgom]=15582 [kedl]=24936
    [step2motion]=24570 [wgpd]=25520 [whip]=1446 [prism]=4886 [underpressure]=5228
)
declare -A WORKERS=([humaps]=8)
ORDER=(humaps castellaz hgom kedl step2motion wgpd whip prism underpressure)

if (( BASH_VERSINFO[0] < 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1) )); then
    echo "bash >= 5.1 required (wait -n -p)" >&2
    exit 1
fi
[[ $OUT == /* ]] || OUT="$ROOT/$OUT"
mkdir -p "$OUT/cfg" "$OUT/log" "$OUT/out"
OUT_REL=$(realpath --relative-to="$ROOT" "$OUT")

START=$SECONDS
schedule() { printf '[%s +%ss] %s\n' "$(date -u +%T)" "$((SECONDS - START))" "$*" | tee -a "$OUT/schedule.log"; }

prepare() {
    local d=$1 src="$ROOT/cfg/audit_$1.yaml" dst="$OUT/cfg/audit_$1.yaml"
    local -a sedargs=()
    [[ -f $src ]] || { echo "missing config: $src" >&2; return 1; }
    [[ -n ${WORKERS[$d]:-} ]] && sedargs+=(-e "s|^  jobs: null.*$|  jobs: ${WORKERS[$d]}|")
    [[ $KEEP_OUTPUT == 1 ]] || sedargs+=(-e "s|audit_ws/$d|$OUT_REL/out/$d|g")
    if (( ${#sedargs[@]} )); then
        sed "${sedargs[@]}" "$src" >"$dst" || return 1
    else
        cp "$src" "$dst" || return 1
    fi
    printf '%s\n' "$dst"
}

declare -A PID_OF=()
PENDING=("${ORDER[@]}")
reserved=0
failed=0

cleanup() { for pid in "${!PID_OF[@]}"; do kill "$pid" 2>/dev/null; done; }
trap cleanup INT TERM

cd "$ROOT" || exit 1
schedule "begin: budget ${BUDGET_MIB} MiB, max ${MAX_RUNNING} running"

while (( ${#PENDING[@]} )) || (( ${#PID_OF[@]} )); do
    while (( ${#PID_OF[@]} < MAX_RUNNING )); do
        picked=""
        for d in "${PENDING[@]}"; do
            if (( reserved + PEAK[$d] <= BUDGET_MIB )); then picked=$d; break; fi
        done
        [[ -n $picked ]] || break

        cfg=$(prepare "$picked") || exit 1
        "$PY" src/run_audit.py "$cfg" >"$OUT/log/$picked.log" 2>&1 &
        PID_OF[$!]=$picked
        reserved=$((reserved + PEAK[$picked]))
        rest=(); for x in "${PENDING[@]}"; do [[ $x == "$picked" ]] || rest+=("$x"); done; PENDING=("${rest[@]}")
        schedule "start $picked (reserved ${reserved} MiB, running ${#PID_OF[@]})"
    done

    (( ${#PID_OF[@]} )) || continue
    finished=""
    wait -n -p finished
    rc=$?
    d=${PID_OF[$finished]:-}
    if [[ -n $d ]]; then
        unset 'PID_OF[$finished]'
        reserved=$((reserved - PEAK[$d]))
        (( rc == 0 )) || failed=1
        schedule "end   $d rc=$rc (reserved ${reserved} MiB, running ${#PID_OF[@]})"
    fi
done

schedule "done in $((SECONDS - START))s"
exit "$failed"
