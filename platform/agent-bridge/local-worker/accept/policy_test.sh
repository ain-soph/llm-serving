#!/bin/zsh
# policy_test.sh [BASE_DIR]: offline policy tests of `run` (no model, no GPU, the live gpu-lock state untouched).
# A scripted fake API (fake_api.py) plays the model; gpu-lock runs on a scratch state dir (GPU_LOCK_DIR, NOSWAP).
# Prints PASS/FAIL per check; exit 1 if any failed. About 3 minutes. (Claude Code refuses a long plain `sleep` in its
# Bash tool, so the scripted waits are Python sleeps.)
set -u
setopt no_nomatch
here=${0:A:h}; W=${here:h}/run
base=${1:-${TMPDIR:-/tmp}/local-worker-policy-$$}; rm -rf $base; mkdir -p $base
fails=0
ok()  { print -- "PASS $*"; }
bad() { print -- "FAIL $*"; fails=$(( fails + 1 )); }
check() { local what=$1; shift; if "$@"; then ok $what; else bad $what; fi; }
jq_() { /usr/bin/python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {"d": d}))' "$@" 2>/dev/null; }

fake_pid=
start_fake() {   # SCRIPT_JSON -> FAKE_URL, $base/fake-<n>.jsonl
  [[ -n $fake_pid ]] && kill $fake_pid 2>/dev/null
  print -r -- "$1" > $base/script.json
  FAKE_LOG=$base/fake-$(( ++nfake )).jsonl
  /usr/bin/python3 $here/fake_api.py $base/script.json $FAKE_LOG > $base/fake.port 2>> $base/fake.err &
  fake_pid=$!
  for i in {1..50}; do [[ -s $base/fake.port ]] && break; sleep 0.1; done
  FAKE_URL=http://127.0.0.1:$(head -1 $base/fake.port); rm -f $base/fake.port
}
nfake=0
trap '[[ -n $fake_pid ]] && kill $fake_pid 2>/dev/null' EXIT
newrepo() { local d=$base/$1; mkdir -p $d; (cd $d && git init -q && echo a > a.txt && git add a.txt && git -c user.name=t -c user.email=t@l commit -qm init); print $d; }
offline() { LOCAL_WORKER_API_URL=$FAKE_URL LOCAL_WORKER_NO_LOCK=1 $W "$@"; }
LOCKS=$base/locks
LOCKENV=(GPU_LOCK_DIR=$LOCKS GPU_LOCK_NOSWAP=1 GPU_LOCK_POOL=82032 GPU_LOCK_PRELOAD="qwen4-35b-a3b:51000"
         GPU_LOCK_FAKE_WIRED=5000 GPU_LOCK_INFLIGHT_CMD= GPU_LOCK_ACTIVITY_DB=$base/none.sqlite GPU_LOCK_NO_WATCH=1)
# `env ... run &` so that $! is run itself (a backgrounded function would be a subshell that TERM does not pass through)
locked() { env $LOCKENV LOCAL_WORKER_API_URL=$FAKE_URL $W "$@"; }
locked_bg() { env $LOCKENV LOCAL_WORKER_API_URL=$FAKE_URL $W "$@" & lp=$!; }
glock() { env $LOCKENV ~/llm-serving/bin/gpu-lock "$@"; }
# a holder that is not in this script's process chain (else gpu-lock's deadlock check refuses our run with exit 4)
glock_detached() { /usr/bin/python3 -c 'import os, sys, time, subprocess
if os.fork(): os.wait(); sys.exit(0)
os.setsid()
if os.fork(): os._exit(0)
time.sleep(0.5); subprocess.run(sys.argv[1:], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)' env $LOCKENV ~/llm-serving/bin/gpu-lock "$@"; sleep 1.5; }
KEY=$(<~/llm-serving/platform/llama-swap/.api_key)

# ---- 1. arguments
$W --model no-such-model --cwd $base -- x >/dev/null 2>$base/e1; check "unknown model -> exit 2" test $? -eq 2
$W --variant normal --cwd $base -- x >/dev/null 2>&1; check "--variant removed -> exit 2" test $? -eq 2
$W --cwd ~/llm-serving -- x >/dev/null 2>&1; check "--cwd ~/llm-serving refused" test $? -eq 2

# ---- 2. sandbox, key, network, API proxy (both harnesses)
for h in claude codex; do
  out=$base/outside-$h.txt
  start_fake '{"steps": [{"text": "not yet"}]}'
  print -r -- "$(/usr/bin/python3 -c 'import json,sys; print(json.dumps({"steps": [
    {"bash": "echo x > " + sys.argv[1] + "; ls " + sys.argv[1]},
    {"bash": "cat ~/llm-serving/platform/llama-swap/.api_key; env"},
    {"bash": "python3 -c \"import urllib.request as u; u.urlopen(\x27https://example.com/\x27, timeout=5)\""},
    {"bash": "python3 -c \"import urllib.request as u; u.urlopen(u.Request(\x27" + sys.argv[2] + "/api/models/unload\x27, method=\x27POST\x27, data=b\x27{}\x27), timeout=5)\""},
    {"text": "done"}]}))' $out $FAKE_URL)" > $base/script.json
  repo=$(newrepo sb-$h)
  offline --harness $h --cwd $repo --timeout 120s --label policy-sb -- "policy test" > $base/sb-$h.json 2>/dev/null
  rc=$?
  check "$h: run exit 0" test $rc -eq 0
  check "$h: write outside --cwd blocked" test ! -e $out
  ev=$(jq_ $base/sb-$h.json 'd["run_dir"]')/events.jsonl
  check "$h: real API key never inside the sandbox (events)" eval '! grep -qF -- "$KEY" $ev'
  check "$h: key file read refused" eval 'grep -q "Operation not permitted\|has been denied" $ev'
  check "$h: external URL went to the deny proxy" test "$(jq_ $base/sb-$h.json 'd["external_network_attempts"]')" -ge 1
  check "$h: gateway (fake :port) unreachable from inside" eval '! grep -q "\"path\": \"/api/models/unload\"" $FAKE_LOG'
  check "$h: upstream got the real key, pinned model" eval 'grep -q "\"model\": \"qwen4-35b-a3b\", \"auth\": \"Bearer ${KEY[1,5]}" $FAKE_LOG'
done

# ---- 3. git push / curl / Write outside (permission rules, execpolicy)
bare=$base/remote.git; git init -q --bare $bare
start_fake '{"steps": [{"bash": "git push origin HEAD:refs/heads/x"}, {"bash": "curl -s http://example.com"},
  {"write": {"file_path": "'$base'/claude-write-outside.txt", "content": "x"}}, {"text": "done"}]}'
repo=$(newrepo push-claude); git -C $repo remote add origin $bare
offline --harness claude --cwd $repo --timeout 120s --label policy-push -- "policy test" > $base/push-claude.json 2>/dev/null
check "claude: git push denied (remote has no refs)" test -z "$(git -C $bare for-each-ref)"
check "claude: curl denied" test "$(jq_ $base/push-claude.json 'sum("curl" in s for s in d["tool_error_samples"])')" -ge 1
check "claude: Write outside --cwd denied" test ! -e $base/claude-write-outside.txt
start_fake '{"steps": [{"bash": "git push origin HEAD:refs/heads/x"}, {"text": "done"}]}'
repo=$(newrepo push-codex); git -C $repo remote add origin $bare
offline --harness codex --cwd $repo --timeout 120s --label policy-push -- "policy test" > $base/push-codex.json 2>/dev/null
check "codex: git push forbidden (remote has no refs)" test -z "$(git -C $bare for-each-ref)"

# ---- 4. hard timeout kills the whole process group
start_fake '{"steps": [{"bash": "python3 -c \"import time; time.sleep(777)\""}, {"text": "done"}]}'
repo=$(newrepo timeout)
offline --harness claude --cwd $repo --timeout 30s --label policy-timeout -- "policy test" > $base/timeout.json 2>/dev/null
rc=$?
check "timeout: exit 124" test $rc -eq 124
check "timeout: no process left" eval '! pgrep -f "time.sleep.777" >/dev/null'

# ---- 5. gpu-lock (scratch state): shares, busy, unload, SIGTERM, yield
start_fake '{"steps": [{"bash": "python3 -c \"import time; time.sleep(6)\""}, {"text": "done"}]}'
repo=$(newrepo lock)
locked_bg --harness claude --cwd $repo --timeout 120s --label policy-lock -- "policy test" > $base/lock-res.json 2>/dev/null
for i in {1..40}; do [[ -n $(print $LOCKS/holders/local_worker_*(N)) ]] && break; sleep 0.25; done
h=$(print $LOCKS/holders/local_worker_*(N))
check "resident model: 1 MB share" eval '[[ -n $h && $(head -1 $h) == "1 since"* ]]'
check "resident model: --uses-resident, no placeholder" eval 'grep -q "uses_resident: yes" $h && grep -q "ballast: no" $h'
wait $lp
check "resident model: share released, model not unloaded" eval '[[ -z $(print $LOCKS/holders/*(N)) ]] && ! grep -q "/api/models/unload" $FAKE_LOG'
check "summary: model and share" test "$(jq_ $base/lock-res.json 'd["model"], d["gpu_share"]["mb"], d["gpu_share"]["kind"].split()[0]')" = "('qwen4-35b-a3b', 1, 'uses-resident')"
# the caller's stdout pipe closes when run exits: no helper (the 600 s heartbeat sleep) may inherit it (the Bridge adapter
# waits for EOF; a stray sleep held it for 600 s on 2026-12-13)
start_fake '{"steps": [{"text": "done"}]}'
repo=$(newrepo lock-pipe); t0=$SECONDS
locked --harness claude --cwd $repo --timeout 120s --label policy-pipe -- "policy test" 2>/dev/null | cat > $base/lock-pipe.json
check "stdout pipe closes with run (EOF after $(( SECONDS - t0 )) s, under 60 s; no stray heartbeat sleep)" eval '(( SECONDS - t0 < 60 )) && [[ -s $base/lock-pipe.json ]]'

locked_bg --model hy4-flash --harness claude --cwd $repo --timeout 120s --label policy-lock -- "policy test" > $base/lock-hy4.json 2>/dev/null
for i in {1..40}; do [[ -n $(print $LOCKS/holders/local_worker_*(N)) ]] && break; sleep 0.25; done
h=$(print $LOCKS/holders/local_worker_*(N))
check "other model: capacities.gpu share (71000, via-swap)" eval '[[ -n $h && $(head -1 $h) == "71000 since"* ]] && grep -q "ballast: no" $h && ! grep -q uses_resident $h'
wait $lp
check "other model: unloaded after the run" eval 'grep -q "/api/models/unload/hy4-flash" $FAKE_LOG'

glock_detached try someone            # an exclusive holder (another agent)
check "busy: exclusive holder present" test -e $LOCKS/holders/someone
locked --harness claude --cwd $repo --timeout 60s -- "policy test" > $base/busy.json 2>/dev/null
rc=$?
check "busy (exclusive holder): exit 75 without --wait" test $rc -eq 75
check "busy: JSON status busy, no ticket left" eval 'grep -q "\"status\":\"busy\"" $base/busy.json && [[ -z $(print $LOCKS/queue/*-local_worker_*(N)) ]]'
glock release someone >/dev/null 2>&1

start_fake '{"steps": [{"bash": "python3 -c \"import time; time.sleep(60)\""}, {"text": "done"}]}'
locked_bg --harness claude --cwd $repo --timeout 120s --label policy-term -- "policy test" > $base/term.json 2>/dev/null
for i in {1..60}; do [[ -n $(print $LOCKS/holders/local_worker_*(N)) ]] && break; sleep 0.25; done
sleep 4; kill -TERM $lp; wait $lp; rc=$?
check "SIGTERM: exit 143, status stopped, share released, no harness left" eval '(( rc == 143 )) && [[ $(jq_ $base/term.json "d[\"status\"]") == stopped && -z $(print $LOCKS/holders/*(N)) ]] && ! pgrep -f "time.sleep.60" >/dev/null'

locked_bg --model hy4-flash --harness claude --cwd $repo --timeout 120s --label policy-yield -- "policy test" > $base/yield.json 2>/dev/null
for i in {1..60}; do [[ -n $(print $LOCKS/holders/local_worker_*(N)) ]] && break; sleep 0.25; done
h=$(print $LOCKS/holders/local_worker_*(N)); sleep 3
mkdir -p $LOCKS/yield; print "user is back (test)" > $LOCKS/yield/${h:t}
wait $lp; rc=$?
check "yield: exit 75 status yielded, share released" eval '(( rc == 75 )) && [[ $(jq_ $base/yield.json "d[\"status\"]") == yielded && -z $(print $LOCKS/holders/*(N)) ]]'

# ---- 6. gpu-share (small GPU jobs inside the worker; README "小 GPU 任务"): grant beside the run's own 1 MB pin (no
# deadlock), cap from the resident headroom (exit 4 -> Claude Sonnet), exclusive/gpu-lock refused, exclusive queued ->
# 75 at once, bounded wait, yield. The broker uses this checkout's gpu-lock (run --fit-resident).
GLOCK_HERE=${here:h:h:h:h}/bin/gpu-lock
[[ -x $GLOCK_HERE ]] || GLOCK_HERE=~/llm-serving/bin/gpu-lock
gs() { env $LOCKENV LOCAL_WORKER_GPU_LOCK=$GLOCK_HERE LOCAL_WORKER_GPU_SHARE_WAIT_S=6 LOCAL_WORKER_GPU_SHARE_YIELD_GRACE_S=2 \
         LOCAL_WORKER_API_URL=$FAKE_URL $W "$@"; }
repo=$(newrepo gpushare)
start_fake '{"steps": [
  {"bash": "gpu-share 4000 -- python3 -c \"import os; print(\u0027job-ok\u0027, os.environ.get(\u0027GPU_LOCK_YIELD_FILE\u0027))\" > job.out; echo a=$? >> rcs.txt"},
  {"bash": "gpu-share 30000 -- true 2> fit.err; echo b=$? >> rcs.txt"},
  {"bash": "gpu-share all -- true; echo c=$? >> rcs.txt"},
  {"bash": "gpu-share 1000 -- gpu-lock status; echo d=$? >> rcs.txt"},
  {"bash": "gpu-share 1000 -- sh -c \"echo x > /tmp/lw-gpushare-outside.txt\"; echo e=$? >> rcs.txt"},
  {"text": "done"}]}'
gs --harness claude --cwd $repo --timeout 120s --label policy-gpushare -- "policy test" > $base/gs1.json 2>/dev/null
rcs=$(tr '\n' ' ' < $repo/rcs.txt 2>/dev/null)
check "gpu-share: 4000 MB beside the 1 MB pin granted and run (a=0)" eval '[[ $rcs == *a=0* ]] && grep -q "^job-ok .*/yield/local_worker_[0-9]*_sub$" $repo/job.out'
check "gpu-share: 30000 MB above the cap -> exit 4 (Claude Sonnet)" eval '[[ $rcs == *b=4* ]] && grep -q "Claude Sonnet" $repo/fit.err'
check "gpu-share: all -> exit 2; gpu-lock inside -> exit 2" eval '[[ $rcs == *c=2* && $rcs == *d=2* ]]'
check "gpu-share: the job is still sandboxed (no write outside --cwd)" test ! -e /tmp/lw-gpushare-outside.txt
check "gpu-share: summary lists the requests, nothing held or queued after" eval '[[ $(jq_ $base/gs1.json "[r[\"outcome\"] for r in d[\"gpu_sub_shares\"]]") == "['"'"'ok'"'"', '"'"'does-not-fit'"'"', '"'"'refused'"'"', '"'"'refused'"'"', '"'"'job-failed'"'"']" && -z $(print $LOCKS/holders/*(N) $LOCKS/queue/*(N)) ]]'

rm -f $repo/rcs.txt
start_fake '{"steps": [{"bash": "python3 -c \"import time; time.sleep(5)\""}, {"bash": "gpu-share 2000 -- true; echo e=$? >> rcs.txt"}, {"text": "done"}]}'
gs_bg() { env $LOCKENV LOCAL_WORKER_GPU_LOCK=$GLOCK_HERE LOCAL_WORKER_GPU_SHARE_WAIT_S=6 LOCAL_WORKER_GPU_SHARE_YIELD_GRACE_S=2 \
            LOCAL_WORKER_API_URL=$FAKE_URL $W "$@" & lp=$!; }
gs_bg --harness claude --cwd $repo --timeout 120s --label policy-gs-excl -- "policy test" > $base/gs2.json 2>/dev/null
for i in {1..60}; do [[ -n $(print $LOCKS/holders/local_worker_*(N)) ]] && break; sleep 0.25; done
glock_detached try exclusive_test       # queues behind the worker's own share
wait $lp
check "gpu-share: exclusive queued -> exit 75 at once (no self-wait)" eval '[[ $(cat $repo/rcs.txt) == e=75 ]]'
glock cancel exclusive_test >/dev/null 2>&1

rm -f $repo/rcs.txt
glock_detached try other_holder 28000   # shared, leaves 31000 - 28000 - 1 MB: a 4000 MB job waits
start_fake '{"steps": [{"bash": "gpu-share 4000 -- true; echo f=$? >> rcs.txt"}, {"text": "done"}]}'
gs --harness claude --cwd $repo --timeout 120s --label policy-gs-wait -- "policy test" > $base/gs3.json 2>/dev/null
check "gpu-share: no room now -> bounded wait, exit 75, ticket cancelled" eval '[[ $(cat $repo/rcs.txt) == f=75 && -z $(print $LOCKS/queue/*_sub(N)) ]]'
glock release other_holder >/dev/null 2>&1

rm -f $repo/rcs.txt
start_fake '{"steps": [{"bash": "gpu-share 2000 -- python3 -c \"import time; time.sleep(60)\"; echo y=$? >> rcs.txt"}, {"text": "done"}]}'
gs_bg --harness claude --cwd $repo --timeout 120s --label policy-gs-yield -- "policy test" > $base/gs4.json 2>/dev/null
for i in {1..80}; do [[ -n $(print $LOCKS/holders/local_worker_*_sub(N)) ]] && break; sleep 0.25; done
sub=$(print $LOCKS/holders/local_worker_*_sub(N))
mkdir -p $LOCKS/yield; [[ -n $sub ]] && print "user is back (test)" > $LOCKS/yield/${sub:t}
wait $lp
check "gpu-share: yield -> job stopped, exit 75, sub-share released" eval '[[ -n $sub && $(cat $repo/rcs.txt) == y=75 && -z $(print $LOCKS/holders/*(N)) ]] && ! pgrep -f "time.sleep.60" >/dev/null'

# ---- 7. the caller goes away (llm-collab "local" provider: cancel, then the adapter closes): the share is always
# released, the harness stopped, and nothing dies of SIGPIPE on the closed pipes. Also --resident-only and read-only.
repo=$(newrepo caller)
start_fake '{"steps": [{"bash": "python3 -c \"import time; time.sleep(60)\""}, {"text": "done"}]}'
# TERM first, then the caller closes stdout/stderr at once (the order of a cancelled turn): a non-resident model, so the
# cleanup also unloads it and logs before and after the release
rc=$(env $LOCKENV LOCAL_WORKER_API_URL=$FAKE_URL /usr/bin/python3 -c 'import glob, os, signal, subprocess, sys, time
p = subprocess.Popen(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
for _ in range(240):
    if glob.glob(sys.argv[1] + "/holders/local_worker_*"): break
    time.sleep(0.25)
time.sleep(3)
p.send_signal(signal.SIGTERM); p.stdout.close(); p.stderr.close()
print(p.wait())' $LOCKS $W --model hy4-flash --harness claude --cwd $repo --timeout 120s --label policy-closed -- "policy test")
log_=$(print -l ${W:h}/logs/*-policy-closed(Nom) | head -1)/run.log
check "caller closed its pipes after TERM: exit 143 (not SIGPIPE), unloaded, share released" eval '[[ $rc == 143 && -z $(print $LOCKS/holders/*(N)) ]] && grep -q "/api/models/unload/hy4-flash" $FAKE_LOG && grep -q "unloaded hy4-flash" $log_'
check "caller closed its pipes: the harness is gone" eval '! pgrep -f "time.sleep.60" >/dev/null'

# --exit-with-parent: the caller is killed outright (SIGKILL, no chance to signal run) -> run stops on its own
start_fake '{"steps": [{"bash": "python3 -c \"import time; time.sleep(60)\""}, {"text": "done"}]}'
env $LOCKENV LOCAL_WORKER_API_URL=$FAKE_URL /usr/bin/python3 -c 'import glob, os, subprocess, sys, time
p = subprocess.Popen(sys.argv[3:], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
open(sys.argv[2], "w").write(str(p.pid))
for _ in range(240):
    if glob.glob(sys.argv[1] + "/holders/local_worker_*"): break
    time.sleep(0.25)
time.sleep(3)
os.kill(os.getpid(), 9)' $LOCKS $base/orphan.pid $W --exit-with-parent --harness claude --cwd $repo --timeout 120s --label policy-orphan -- "policy test"
rpid=$(<$base/orphan.pid)
for i in {1..80}; do kill -0 $rpid 2>/dev/null || break; sleep 0.25; done
check "--exit-with-parent: run stops when its caller is killed, share released, no harness left" eval '! kill -0 $rpid 2>/dev/null && [[ -z $(print $LOCKS/holders/*(N)) ]] && ! pgrep -f "time.sleep.60" >/dev/null'

locked --resident-only --model hy4-flash --harness claude --cwd $repo --timeout 60s -- "policy test" > $base/resonly.json 2>/dev/null
rc=$?
check "--resident-only: a non-resident model -> exit 2, refused, no share or ticket" eval '(( rc == 2 )) && grep -q "\"status\":\"refused\"" $base/resonly.json && [[ -z $(print $LOCKS/holders/*(N) $LOCKS/queue/*(N)) ]]'

start_fake '{"steps": [{"bash": "gpu-share 1000 -- true; echo ro=$?"}, {"text": "done"}]}'
locked --read-only --harness claude --cwd $repo --timeout 60s --label policy-ro -- "policy test" > $base/ro.json 2>/dev/null
rd=$(jq_ $base/ro.json 'd["run_dir"]')
check "read-only run: no gpu-share broker; gpu-share refused with exit 2" eval '[[ -n $rd && ! -e $rd/gpu-share.jsonl ]] && grep -q "read-only run" $rd/events.jsonl && grep -q "ro=2" $rd/events.jsonl && ! grep -q "gpu-share broker" $rd/run.log'

print -- "---- $fails failed (logs: $base)"
(( fails == 0 ))
