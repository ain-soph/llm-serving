#!/bin/zsh
# run_acceptance.sh BASE_DIR [--model ID] [--tasks "1 2"] [--runs N] [HARNESS...]: the local-worker acceptance test.
# For each task, run, harness: a fresh copy of the task's fixture repo, all inside ONE exclusive gpu-lock session
# (exclusive because the summaries report prefill/decode speeds, AGENTS.md rule 1). The share is released in the EXIT
# trap, before the CPU-only verification (verify.sh / verify2.sh) runs. Task 1 = task.md (fixture/, 2 bugs + top_n),
# task 2 = task2.md (fixture2/, multi-file rename + git mv + log-collection checklist).
set -u
base=${1:?usage: run_acceptance.sh BASE_DIR [--model ID] [--tasks "1 2"] [--runs N] [claude codex]}; shift
model=qwen4-35b-a3b tasks=(1 2) runs=1 harnesses=()
while (( $# )); do
  case $1 in
    --model) model=$2; shift 2 ;;
    --tasks) tasks=(${=2}); shift 2 ;;
    --runs) runs=$2; shift 2 ;;
    *) harnesses+=($1); shift ;;
  esac
done
(( $#harnesses )) || harnesses=(claude codex)
here=${0:A:h}; worker=${here:h}/run; lock=$HOME/llm-serving/bin/gpu-lock
name=local_worker_accept_$$; per_run=${ACCEPT_TIMEOUT:-30m}
fixture_of() { [[ $1 == 1 ]] && echo $here/fixture || echo $here/fixture$1; }
taskfile_of() { [[ $1 == 1 ]] && echo $here/task.md || echo $here/task$1.md; }
verify_of() { [[ $1 == 1 ]] && echo $here/verify.sh || echo $here/verify$1.sh; }
mkdir -p $base
for t in $tasks; do for i in $(seq 1 $runs); do for h in $harnesses; do
  $here/make_repo.sh $base/repo-t$t-$h-$i $(fixture_of $t) || exit 3
done; done; done

held=0 hb=
cleanup() {
  trap - EXIT INT TERM
  [[ -n $hb ]] && kill $hb 2>/dev/null
  (( held )) && { echo "[accept] $($lock release $name | tail -1)"; held=0; }
  $lock status | tail -2
}
trap cleanup EXIT
trap 'exit 143' INT TERM

while true; do
  $lock acquire $name all; rc=$?
  (( rc == 0 )) && break
  (( rc == 1 )) || { echo "[accept] gpu-lock refused ($rc)"; exit 75; }
done
held=1; echo "[accept] $(date +%T) exclusive share $name acquired"
( while sleep 600; do $lock heartbeat $name >/dev/null; done ) & hb=$!

for t in $tasks; do for i in $(seq 1 $runs); do for h in $harnesses; do
  echo "[accept] $(date +%T) task $t run $i harness $h model $model"
  $worker --under-lock $name --model $model --harness $h --cwd $base/repo-t$t-$h-$i --timeout $per_run \
    --label accept-t$t --task-file $(taskfile_of $t) > $base/summary-t$t-$h-$i.json; rc=$?
  echo "[accept] $(date +%T) task $t run $i $h exit $rc"
done; done; done
cleanup   # release before the CPU-only checks

for t in $tasks; do for i in $(seq 1 $runs); do for h in $harnesses; do
  r=t$t-$h-$i
  echo "================ verify $r"; $(verify_of $t) $base/repo-$r > $base/verify-$r.txt 2>&1
  sed -n '1,/^== diff/p' $base/verify-$r.txt
done; done; done
