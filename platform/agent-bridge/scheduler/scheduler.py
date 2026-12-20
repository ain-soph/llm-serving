"""One window's scheduler. All mutable paths are relative to its private directory."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent
ROOT = Path.home() / ".local/state/llm-scheduler"
ACTIVE = {"queued", "running", "recovering", "cancelling"}
IDS = {"neon": "neon.conv", "astra": "astra.thread"}
PERIOD, BATCH = 120, 90


def write(path, text):
    tmp = path.with_name(".tmp-" + uuid.uuid4().hex)
    tmp.write_text(text)
    tmp.replace(path)


def read(path):
    return path.read_text().strip() if path.exists() else ""


def initialize(d, project):
    text = project.read_text()
    d.mkdir(mode=0o700, parents=True)
    for name in ("inbox/done", "turns", "attn"):
        (d / name).mkdir(parents=True)
    for name in ("watch.tsv", "handled.txt", "neond.log", *IDS.values()):
        (d / name).touch()
    (d / "PROJECT.md").write_text(text)
    (d / "LEDGER.md").write_text("# 调度台账\n")
    write(d / "backend", "neon\n")


def events(d):
    seen = set(read(d / "handled.txt").splitlines())
    ready = {}
    for row in (d / "watch.tsv").read_text().splitlines():
        bid, _, topic = row.partition("\t")
        if not re.fullmatch(r"[\w-]+", bid):
            continue
        for folder in (BRIDGE / "state", BRIDGE / "state/archive"):
            try:
                data = json.loads((folder / (bid + ".json")).read_text())
                break
            except FileNotFoundError:
                continue
            except ValueError:
                data = {}
                break
        else:
            continue
        status = data.get("status")
        key = f"{bid} {status} {data.get('updatedAt')}"
        if not status or status in ACTIVE or key in seen:
            continue
        last = (data.get("handoffs") or [{}])[-1]
        summary = {k: last.get(k) for k in ("outcome", "summary", "commit", "remaining", "nextAction")}
        ready[key] = f"READY {bid} status={status} {topic}\n" + json.dumps(summary, ensure_ascii=False)[:1500]
    return ready


def route(d, current):
    try:
        result = subprocess.run(["agy", "usage", "--json"], capture_output=True,
                                cwd=d, timeout=60, check=True)
        data = json.loads(result.stdout)
        if data.get("status", "SUCCESS") != "SUCCESS" or data.get("num_turns") or data.get("conversation_id"):
            return current
        limits = {"5h": .05, "weekly": .02}
        known = set()
        for group in data["command"]["data"]["groups"]:
            if "gemini" not in group["name"].lower():
                continue
            for bucket in group["buckets"]:
                window = bucket.get("window")
                value = bucket.get("remaining_fraction")
                if window not in limits or value is None:
                    continue
                value = float(value)
                if math.isfinite(value):
                    if value <= limits[window]:
                        return "astra"
                    known.add(window)
        if known == limits.keys():
            return "neon"
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print("Quota unavailable", exc, flush=True)
    return current


def invoke(d, backend, session, prompt):
    number = 1 + max((int(f.name.split(".")[0][5:]) for f in (d / "turns").glob("turn-*.*")
                      if f.name.split(".")[0][5:].isdigit()), default=0)
    base = d / "turns" / f"turn-{number:06}"
    base.with_suffix(".in.md").write_text(prompt)
    reply = base.with_suffix(".md")
    env = os.environ.copy()
    if backend == "neon":
        cmd = ["agy", "-p", prompt, "--model", "gemini-4-neon-high",
               "--dangerously-skip-permissions", "--output-format", "json"]
        if session:
            cmd.extend(["--conversation", session])
        output = base.with_suffix(".json")
    else:
        env["BRIDGE_LLM_COLLAB_CODEX"] = str(BRIDGE / "codex-select")
        node = BRIDGE / "runtime/node/bin/node"
        if node.exists():
            env["NODE_BIN"] = str(node)
        cmd = [str(BRIDGE / "release/bin/codex"), "exec"]
        if session:
            cmd.extend(["resume", session])
        cmd.extend(["--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check",
                    "--json", "-m", "gpt-6.3-astra", "-c", 'model_reasoning_effort="high"',
                    "-c", "mcp_servers.llm-collab.command=" + json.dumps(str(BRIDGE / "mcp")),
                    "-c", "mcp_servers.llm-collab.enabled=true",
                    "-c", "mcp_servers.llm-collab.required=true", "-o", str(reply), prompt])
        output = base.with_suffix(".jsonl")
    print(time.ctime(), backend, base, flush=True)
    with output.open("w") as out, base.with_suffix(".err").open("w") as err:
        proc = subprocess.Popen(cmd, cwd=d, env=env, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=err, start_new_session=True)
        try:
            rc = proc.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            rc = 124
    cached = None
    if backend == "neon":
        try:
            data = json.loads(output.read_text())
        except ValueError:
            data = {}
        reply.write_text(data.get("response") or "")
        session = data.get("conversation_id") or session
        cached = (data.get("usage") or {}).get("cache_read_tokens")
    else:
        with output.open() as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("type") == "thread.started":
                    session = event.get("thread_id") or session
                if event.get("type") == "turn.completed":
                    cached = (event.get("usage") or {}).get("cached_input_tokens")
    return rc, reply, session, cached


def marker(d, kind, body):
    write(d / "attn" / f"{time.time_ns()}-{kind}", str(body) + "\n")


def attention(reply):
    last = reply.strip().splitlines()[-1] if reply.strip() else ""
    match = re.fullmatch(r"ATTN:\s*(none|user|main)", last)
    return match[1] if match else "user"


def deliver(d, ready, messages):
    backend = read(d / "backend")
    target = route(d, backend)
    intro = (f"Read {HERE / 'BRIEF.md'}, PROJECT.md, LEDGER.md and watch.tsv first. "
             "Read HANDOFF-scheduler.md if present. Work only for this window.\n")
    if target != backend:
        handoff = d / "HANDOFF-scheduler.md"
        old = d / "turns" / f"handoff-{time.time_ns()}.md"
        if handoff.exists():
            handoff.replace(old)
            intro += f"Previous handoff: {old}.\n"
        rc, path, _, _ = invoke(d, backend, read(d / IDS[backend]), intro +
            f"Hand off to {target}. No dispatch or event processing. Update LEDGER.md and watch.tsv. "
            "Write HANDOFF-scheduler.md with active IDs, queue, decisions, blockers and next actions. End ATTN: none.")
        # An exhausted provider may be unable to respond. Continue from the ledger.
        warning = " (handoff failed, use ledger)" if rc or not read(handoff) else ""
        (d / "ROTATE").touch()
        write(d / "backend", target)
        marker(d, "switch", f"{backend} -> {target}{warning} {path}")
        backend = target
    identity = d / IDS[backend]
    previous = read(identity)
    rotation = d / "ROTATE"
    session = "" if rotation.exists() else previous
    counts = d / "usage.json"
    usage = json.loads(read(counts) or "{}") if session else {}
    if not session:
        intro += "Fresh session. Review recent replies in turns/ before continuing.\n"
    parts = [intro, *ready.values()]
    parts.extend(f"Main window {m.name}\n{m.read_text()}" for m in messages)
    rc, path, new, cached = invoke(d, backend, session, "\n\n".join(parts))
    # As in the original, a failed attempt is inspectable and never auto-dispatched twice.
    with (d / "handled.txt").open("a") as out:
        for key in ready:
            print(key, file=out)
    for m in messages:
        m.replace(d / "inbox/done" / m.name)
    reply = read(path)
    if rc or not reply or not new:
        marker(d, "error", f"rc={rc} inspect {path.stem} in {path.parent}")
        return False
    if new != previous:
        with (d / (identity.name + ".history")).open("a") as out:
            print(time.ctime(), previous, "->", new, file=out)
        write(identity, new)
    turns = usage.get("turns", 0) + 1
    step = cached or 0
    if backend == "neon":
        # A migrated conversation has no baseline for cumulative cache reads.
        baseline = usage.get("cached") if session else 0
        step = step - baseline if baseline is not None else 0
    write(counts, json.dumps(dict(turns=turns, cached=cached)))
    if turns >= 25 or step > 3_000_000:
        rotation.touch()
    elif not session:
        rotation.unlink(missing_ok=True)
    level = attention(reply)
    if level != "none":
        marker(d, level, path)
    return True


def daemon(d):
    recent = []
    errors = 0
    pending = None
    while not (d / "STOP").exists():
        ready = events(d)
        messages = sorted((d / "inbox").glob("*.msg"))
        now = time.monotonic()
        if not ready and not messages:
            pending = None
            time.sleep(PERIOD)
            continue
        if pending is None:
            pending = now
        if now - pending < BATCH:
            time.sleep(BATCH - (now - pending))
            continue
        recent = [t for t in recent if now - t < 3600]
        if len(recent) >= 60:
            marker(d, "ratelimit", "60 batches per hour")
            time.sleep(min(PERIOD, 3600 - (now - recent[0])))
            continue
        recent.append(now)
        pending = None
        errors = 0 if deliver(d, ready, messages) else errors + 1
        if errors >= 3:
            marker(d, "stopped", "Three consecutive failures")
            return
        time.sleep(PERIOD if errors else 5)
    marker(d, "stopped", "STOP")


def acquire(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def control(d, action):
    with (d / "lock").open("a") as lock:
        free = acquire(lock)
        pid = d / "neond.pid"
        stop = d / "STOP"
        if action == "status":
            state = "stopped" if free else "stopping" if stop.exists() else "running"
            print(d, state, read(d / "backend"), "" if free else read(pid))
        elif action == "stop":
            if not free:
                stop.touch()
                print("Stop requested. Check status before restarting.")
        elif not free:
            raise SystemExit("Already running")
        else:
            stop.unlink(missing_ok=True)
            # Keep the lock across exec so simultaneous starts cannot both succeed.
            cmd = ["nohup", "perl", "-MPOSIX", "-e",
                   'defined POSIX::setsid() or die $!; exec @ARGV or die $!',
                   sys.executable, str(Path(__file__).resolve()), "_run", d.name, str(lock.fileno())]
            with (d / "neond.log").open("a") as log:
                child = subprocess.Popen(cmd, cwd=d, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=log, pass_fds=(lock.fileno(),))
                write(pid, str(child.pid))
                print(child.pid)


def watch(d):
    seen = d / "attn-seen.txt"
    while True:
        known = set(read(seen).splitlines())
        for path in sorted((d / "attn").glob("*-*")):
            if not path.name.startswith(".") and path.name not in known:
                print("ATTN", path.name, read(path), flush=True)
                with seen.open("a") as out:
                    print(path.name, file=out)
                return
        time.sleep(60)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("init", "start", "stop", "send", "watch", "status", "_run"):
        command = commands.add_parser(name)
        command.add_argument("instance")
        if name == "init":
            command.add_argument("--project-brief", required=True, type=Path)
        if name == "send":
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument("text", nargs="?")
            source.add_argument("--file", type=Path)
        if name == "_run":
            command.add_argument("fd", type=int)
    args = parser.parse_args()
    d = ROOT / args.instance
    if not re.fullmatch("[a-z0-9][a-z0-9_-]*", args.instance) or d.is_symlink():
        parser.error("Use a lowercase instance name with letters, digits, _ or -")
    if args.action == "init":
        initialize(d, args.project_brief)
    elif not (d / "PROJECT.md").is_file():
        parser.error("Unknown instance")
    elif args.action == "_run":
        with os.fdopen(args.fd, "a") as lock:
            if not os.path.samestat(os.fstat(lock.fileno()), (d / "lock").stat()) or not acquire(lock):
                parser.error("Invalid lock")
            try:
                daemon(d)
            except Exception as exc:
                marker(d, "stopped", repr(exc))
                raise
    elif args.action == "send":
        write(d / "inbox" / f"{time.time_ns()}-{uuid.uuid4().hex}.msg",
              args.file.read_text() if args.file else args.text)
    elif args.action == "watch":
        watch(d)
    else:
        control(d, args.action)


if __name__ == "__main__":
    main()
