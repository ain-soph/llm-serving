#!/usr/bin/python3 -I
"""gpu-share broker: the local worker's only way to the GPU (README "小 GPU 任务：gpu-share").

`run` starts it OUTSIDE the sandbox once it holds the run's own share; the sandboxed harness reaches it through
lib/bin/gpu-share (a unix socket; the sandbox allows no other way to gpu-lock or llama-swap). For each request
    gpu-share MB -- COMMAND [ARGS...]
the broker
  - refuses exclusive shares (all / no MB / 0), gpu-lock, lsw-apply, regress and llama-swap model management
    (exit 2: orchestrator or Claude Sonnet work);
  - computes a hard cap from `gpu-lock status`: the shared headroom beside the resident model(s) ("resident: ...
    at most N MB"; the whole pool when nothing is resident) minus this run's own share minus a 1000 MB margin, with the
    request rounded up to 1000 MB like gpu-lock's placeholders. Above the cap -> exit 4 "does not fit: not for the
    local worker, use Claude Sonnet";
  - fails fast with exit 75 while an exclusive request is queued: it waits for this run's own share, so a sub-share
    queued behind it would wait for itself (deadlock);
  - runs `gpu-lock run <LOCK_NAME>_sub MB --fit-resident --lease-min L -- sandbox-exec <same profile> COMMAND`
    (managed lease, memguard, release on exit; --fit-resident is the real enforcement: exit 4 before a grant = does
    not fit), with the client's stdin/stdout/stderr passed over the socket, cwd inside the run's directory;
  - gives up waiting for the grant after LOCAL_WORKER_GPU_SHARE_WAIT_S (default 300, never past the run's own
    deadline): exit 75 busy, ticket cancelled;
  - on a yield request for the sub-share (a user came back: .locks/yield/NAME) gives the command 30 s to finish
    (it sees GPU_LOCK_YIELD_FILE), then stops it: exit 75 yielded;
  - stops the job when the client goes away (harness killed, timeout).
One request at a time per run. Every request is logged as one JSON line in RUN_DIR/gpu-share.jsonl (summarize.py
puts them in the run summary as gpu_sub_shares).

  gpu_share_broker.py --socket PATH --run-dir DIR --lock-name NAME --own-mb MB --deadline EPOCH --work DIR
                      --sandbox-profile FILE --sandbox-param K=V ...
"""
import argparse
import array
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HOME = Path.home()
GPU_LOCK = os.environ.get("LOCAL_WORKER_GPU_LOCK") or str(HOME / "llm-serving/bin/gpu-lock")
LOCKS = Path(os.environ.get("GPU_LOCK_DIR") or HOME / "llm-serving/.locks")
MARGIN_MB = 1000
WAIT_S = int(os.environ.get("LOCAL_WORKER_GPU_SHARE_WAIT_S") or 300)
YIELD_GRACE_S = int(os.environ.get("LOCAL_WORKER_GPU_SHARE_YIELD_GRACE_S") or 30)
SONNET = "not suitable for the local worker: give this task to Claude Sonnet (L1 fallback)"
# commands that manage the GPU, llama-swap or the deployment: never from inside the worker
FORBIDDEN = re.compile(r"(^|[\s/'\"])(gpu-lock|gpu-lock-run|lsw-apply|lsw-ballast|lsw-capacities|regress|gpu-share|launchctl"
                       r"|memguard)(\s|$|['\"])|/api/models/(pause|resume|unload)|/upstream/")


def ceil1000(mb):
    return (mb + 999) // 1000 * 1000


def gpu_status():
    r = subprocess.run([GPU_LOCK, "status"], capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout


def parse_status(text):
    """pool, resident headroom (None = nothing resident), held MB by name, queued (name, MB)."""
    pool = limit = None
    holders, queue = {}, []
    for line in text.splitlines():
        m = re.match(r"^(?:free \(\d+|reserved \d+) of (\d+) MB", line)
        if m:
            pool = int(m.group(1))
        m = re.match(r"^  ([A-Za-z0-9_.]+): (\d+) MB", line)
        if m:
            holders[m.group(1)] = int(m.group(2))
        if line.startswith("queue:"):
            for entry in line[6:].split():
                q = re.match(r"^([^=]+)=(\d+)MB", entry)
                if q:
                    queue.append((q.group(1), int(q.group(2))))
        m = re.match(r"^resident: .* at most (\d+) MB", line)
        if m:
            limit = int(m.group(1))
    return pool, limit, holders, queue


class Broker:
    def __init__(self, a):
        self.a = a
        self.sub = a.lock_name + "_sub"
        self.busy = threading.Lock()
        self.log_file = Path(a.run_dir) / "gpu-share.jsonl"

    def log(self, rec):
        with open(self.log_file, "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ---- policy
    def check(self, req):
        """(exit code, message) to refuse, or (None, info) to go ahead."""
        mb, argv = req.get("mb"), req.get("argv") or []
        if not argv:
            return 2, "usage: gpu-share MB -- COMMAND [ARGS...]"
        if not isinstance(mb, int) or mb <= 0:
            return 2, (f"gpu-share needs a positive MB (got {mb!r}): exclusive GPU use (all / no MB) is never available "
                       f"inside the local worker (speed tests, benchmarks, lsw-apply, deployment); {SONNET}")
        if FORBIDDEN.search(" ".join(argv)):
            return 2, ("this command manages the GPU lock, llama-swap or the deployment (gpu-lock, lsw-apply, regress, "
                       f"llama-swap pause/resume/load/unload); {SONNET}")
        rc, text = gpu_status()
        if rc != 0:
            return 75, f"gpu-lock status failed (exit {rc}); retry later"
        pool, limit, holders, queue = parse_status(text)
        if pool is None:
            return 75, "gpu-lock status was not readable; retry later"
        headroom = limit if limit is not None else pool
        cap = headroom - self.a.own_mb - MARGIN_MB
        info = {"headroom_mb": headroom, "own_mb": self.a.own_mb, "cap_mb": max(cap, 0), "pool_mb": pool}
        if ceil1000(mb) > cap:
            return 4, (f"does not fit: {mb} MB (placeholders: {ceil1000(mb)} MB) is above this worker's cap of "
                       f"{max(cap, 0)} MB (shared headroom {headroom} MB beside the resident model(s), minus this run's "
                       f"own share {self.a.own_mb} MB and a {MARGIN_MB} MB margin); {SONNET}"), info
        exclusive = [n for n, q in queue if q >= pool] + [n for n, h in holders.items() if h >= pool]
        if exclusive:
            return 75, (f"GPU busy: an exclusive request ({', '.join(exclusive)}) waits for this run's own share, so "
                        "a share queued behind it would wait for itself; retry later or hand the task to Claude Sonnet"), info
        return None, info

    # ---- one request
    def handle(self, conn):
        fds = []
        try:
            msg, fds, _flags, _addr = socket.recv_fds(conn, 1 << 20, 3)
            req = json.loads(msg.decode())
            if len(fds) != 3:
                raise ValueError("expected stdin, stdout and stderr")
        except (OSError, ValueError) as e:
            self.reply(conn, {"exit": 2, "message": f"bad gpu-share request: {e}"})
            for fd in fds:
                os.close(fd)
            return
        rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "mb": req.get("mb"), "argv": (req.get("argv") or [])[:20]}
        t0 = time.time()
        try:
            if not self.busy.acquire(blocking=False):
                code, message, info = 2, "another gpu-share is running in this run; run GPU commands one after another", {}
            else:
                try:
                    code, message, info = self.run_one(conn, req, fds, rec)
                finally:
                    self.busy.release()
        finally:
            for fd in fds:
                os.close(fd)
        rec.update(info, exit=code, outcome=rec.get("outcome") or ("ok" if code == 0 else "refused"),
                   seconds=round(time.time() - t0, 1), message=message)
        self.log(rec)
        self.reply(conn, {"exit": code, "message": message, "outcome": rec["outcome"]})

    def run_one(self, conn, req, fds, rec):
        verdict = self.check(req)
        code = verdict[0]
        message = verdict[1] if code is not None else ""
        info = verdict[2] if len(verdict) > 2 else (verdict[1] if code is None else {})
        if code is not None:
            rec["outcome"] = {4: "does-not-fit", 75: "busy"}.get(code, "refused")
            return code, message, info
        mb, argv = req["mb"], req["argv"]
        cwd = os.path.realpath(req.get("cwd") or self.a.work)
        work = os.path.realpath(self.a.work)
        if cwd != work and not cwd.startswith(work + os.sep):
            cwd = work
        remaining = self.a.deadline - time.time()
        if remaining < 60:
            rec["outcome"] = "busy"
            return 75, "less than a minute left in this run; not starting GPU work", info
        lease = max(1, min(60, int(remaining // 60)))
        env_args = [f"{k}={v}" for k, v in (req.get("env") or {}).items()
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) and not k.startswith("GPU_LOCK_")]
        sandbox = ["/usr/bin/sandbox-exec", "-f", self.a.sandbox_profile]
        for p in self.a.sandbox_param:
            sandbox += ["-D", p]
        # stdout of the job = the client's stdout, passed as our child's stdin (fd 0) and moved to fd 1 inside: gpu-lock
        # prints its own lines on stdout, which therefore go to the client's stderr and never mix with the job's output
        # GPU_SHARE_MARK: the job touches it when it starts (= the share was granted; a short job may come and go
        # between two looks at holders/)
        inner = sandbox + ["/bin/sh", "-c",
                           ': > "$GPU_SHARE_MARK"; exec 1>&0 0</dev/null; exec /usr/bin/env -i '
                           '"GPU_LOCK_YIELD_FILE=$GPU_LOCK_YIELD_FILE" "GPU_LOCK_DEADLINE_EPOCH_S=$GPU_LOCK_DEADLINE_EPOCH_S" '
                           '"$@"', "gpu-share", *env_args, *argv]
        cmd = [GPU_LOCK, "run", self.sub, str(mb), "--fit-resident", "--lease-min", str(lease),
               "--eta-min", str(lease), "--", *inner]
        holder, yfile = LOCKS / "holders" / self.sub, LOCKS / "yield" / self.sub
        mark = Path(self.a.run_dir) / "tmp" / f"gpu-share-started.{os.getpid()}.{time.time_ns()}"
        for f in (yfile, mark):
            try:
                f.unlink()
            except OSError:
                pass
        proc = subprocess.Popen(cmd, stdin=fds[1], stdout=fds[2], stderr=fds[2], cwd=cwd, start_new_session=True,
                                env=dict(os.environ, GPU_SHARE_MARK=str(mark)))
        gone = threading.Event()
        threading.Thread(target=self.watch_client, args=(conn, gone), daemon=True).start()
        start, granted, stopped, yield_seen = time.time(), None, None, None
        wait_limit = min(WAIT_S, max(0, remaining - 60))
        next_check = start + 10
        while proc.poll() is None:
            now = time.time()
            if granted is None and (holder.exists() or mark.exists()):
                granted = now
                self.reply(conn, {"event": "granted", "after_s": round(now - start, 1)})
            if gone.is_set():
                stopped = "client-gone"
            elif granted is None and now - start > wait_limit:
                stopped = "busy"
            elif granted is None and now >= next_check:
                next_check = now + 10
                pool, _l, _h, queue = parse_status(gpu_status()[1])
                if pool and any(q >= pool for _n, q in queue):
                    stopped = "busy-exclusive"
            if granted is not None and yfile.exists():
                yield_seen = yield_seen or now
                if now - yield_seen > YIELD_GRACE_S:
                    stopped = "yielded"
            if stopped:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=40)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                break
            time.sleep(0.5 if granted is None else 1)
        rc = proc.wait()
        if granted is None and mark.exists():
            granted = time.time()
        try:
            mark.unlink()
        except OSError:
            pass
        rec["granted_after_s"] = None if granted is None else round(granted - start, 1)
        rec["held_s"] = None if granted is None else round(time.time() - granted, 1)
        if stopped == "yielded" or (yield_seen and rc != 0):
            rec["outcome"] = "yielded"
            return 75, ("yielded: a user came back for the resident model and gpu-lock asked this share to make room; "
                        "run it again later"), info
        if stopped in ("busy", "busy-exclusive"):
            rec["outcome"] = "busy"
            why = ("an exclusive request queued meanwhile waits for this run's own share" if stopped == "busy-exclusive"
                   else f"no grant within {int(wait_limit)} s")
            return 75, f"GPU busy: {why}; retry later or hand the task to Claude Sonnet", info
        if stopped == "client-gone":
            rec["outcome"] = "client-gone"
            return 143, "the gpu-share client went away; the job was stopped", info
        if granted is None:
            if rc == 4:
                rec["outcome"] = "does-not-fit"
                return 4, f"does not fit beside the resident model(s) (gpu-lock --fit-resident refused it); {SONNET}", info
            rec["outcome"] = "lock-error"
            return (rc or 75), f"gpu-lock run ended before a grant (exit {rc})", info
        rec["outcome"] = "ok" if rc == 0 else "job-failed"
        note = {124: " (lease deadline reached)", 137: " (memguard: over the declared MB or memory low)"}.get(rc, "")
        return rc, f"job exited {rc}{note}", info

    def watch_client(self, conn, gone):
        try:
            while True:
                if not conn.recv(1):
                    break
        except OSError:
            pass
        gone.set()

    def reply(self, conn, obj):
        try:
            conn.sendall((json.dumps(obj) + "\n").encode())
        except OSError:
            pass

    def serve(self):
        path = self.a.socket
        try:
            os.unlink(path)
        except OSError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(path)
        os.chmod(path, 0o600)
        srv.listen(4)
        print("ready", flush=True)
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self.serve_one, args=(conn,), daemon=True).start()

    def serve_one(self, conn):
        with conn:
            self.handle(conn)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--socket", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--lock-name", required=True)
    p.add_argument("--own-mb", type=int, required=True)
    p.add_argument("--deadline", type=int, required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--sandbox-profile", required=True)
    p.add_argument("--sandbox-param", action="append", default=[])
    a = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    Broker(a).serve()


if __name__ == "__main__":
    main()
