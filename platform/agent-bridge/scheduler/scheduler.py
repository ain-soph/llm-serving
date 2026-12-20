"""One window's scheduler. All mutable paths are relative to its private directory.

Which model schedules is data, not code (user 2026-12-20). config.json next to this file holds the
shared default: an ordered list of scheduler entries, all of one shape (name, command templates, output
fields, rotation, quota source, reserve). <instance>/config.json may override it (`sched backend`).
Both are re-read at the start of every turn, so a change applies to the next turn without a restart.
Each turn the scheduler is the first entry whose quota is above its reserve; an entry above the current
one must clear reserve + hysteresis. If no entry qualifies, the last one runs and an alert is raised.
Nothing here refers to a backend by name."""
import argparse
import fcntl
import importlib.machinery
import importlib.util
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
DEFAULTS = HERE / "config.json"
ACTIVE = {"queued", "running", "recovering", "cancelling"}
PERIOD, BATCH = 120, 90
TURN_TIMEOUT = 3600


def write(path, text):
    tmp = path.with_name(".tmp-" + uuid.uuid4().hex)
    tmp.write_text(text)
    tmp.replace(path)


def read(path):
    return path.read_text().strip() if path.exists() else ""


class ConfigError(ValueError):
    pass


def merge(base, override):
    out = dict(base)
    for key, value in override.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def config(d=None):
    """Shared default, then the instance override. An override's `schedulers` list sets the order; each
    of its entries is merged onto the default entry of the same name (or must be complete)."""
    local = d / "config.json" if d else None
    try:
        cfg = json.loads(DEFAULTS.read_text())
        override = json.loads(local.read_text() or "{}") if local and local.exists() else {}
    except (OSError, ValueError) as exc:
        raise ConfigError(f"scheduler config: {exc}") from exc
    if not isinstance(cfg.get("schedulers"), list) or not isinstance(override, dict):
        raise ConfigError(f"scheduler config: {DEFAULTS} needs a schedulers list")
    defaults = {e.get("name"): e for e in cfg["schedulers"] if isinstance(e, dict)}
    entries = override.pop("schedulers", None)
    cfg = merge(cfg, override)
    if entries is not None:
        if not isinstance(entries, list):
            raise ConfigError(f"scheduler config: schedulers in {local} must be a list")
        cfg["schedulers"] = [merge(defaults.get(e.get("name"), {}), e) if isinstance(e, dict) else e
                             for e in entries]
    names = [e.get("name") if isinstance(e, dict) else None for e in cfg["schedulers"]]
    if not names or len(set(names)) != len(names):
        raise ConfigError("scheduler config: the schedulers list must be non-empty with unique names")
    for entry in cfg["schedulers"]:
        if not (isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry.get("command")
                and entry.get("output") in ("json", "jsonl") and isinstance(entry.get("reserve", 0), (int, float))):
            raise ConfigError(f"scheduler entry {entry!r:.80}: needs name, command, output json|jsonl, numeric reserve")
    return cfg


def entries(cfg):
    return {e["name"]: e for e in cfg["schedulers"]}


def session_file(d, entry):
    return d / entry.get("session_file", entry["name"] + ".session")


def initialize(d, project):
    text = project.read_text()
    first = config()["schedulers"][0]["name"]
    d.mkdir(mode=0o700, parents=True)
    for name in ("inbox/done", "turns", "attn"):
        (d / name).mkdir(parents=True)
    for name in ("watch.tsv", "handled.txt", "neond.log"):
        (d / name).touch()
    (d / "PROJECT.md").write_text(text)
    (d / "LEDGER.md").write_text("# 调度台账\n")
    write(d / "backend", first + "\n")


def committed(handoff):
    return bool(re.fullmatch(r"[0-9a-fA-F]{7,40}", str((handoff or {}).get("commit") or "")))


def park_note(handoffs):
    """Parked tasks (user 2026-12-20): a blocked latest handoff waits for a real wake signal; two blocked
    handoffs in a row without a commit trip the circuit breaker. Returns (note, breaker)."""
    if not handoffs or (handoffs[-1] or {}).get("outcome") != "blocked":
        return "", False
    streak = 0
    for handoff in reversed(handoffs):
        if (handoff or {}).get("outcome") != "blocked" or committed(handoff):
            break
        streak += 1
    if streak >= 2:
        return (f"CIRCUIT BREAKER: {streak} blocked handoffs in a row without a commit. Do not continue it; "
                "escalate once (ATTN: user). Continue later only with wakeReason and resetBreaker after the blocker is resolved.\n"), True
    return ("PARKED (blocked): do not continue_collaboration until its wake signal (marker, process exit, event) "
            "is real; then pass that signal as wakeReason. Never continue right after a blocked handoff.\n"), False


_par_audit = []


def par_audit(data):
    """'PAR-AUDIT: <verdict>' for a READY collaboration (bin/par-audit, user 2026-12-20); never raises."""
    try:
        if not _par_audit:
            path = str(HERE.parent / "bin/par-audit")
            loader = importlib.machinery.SourceFileLoader("par_audit", path)
            module = importlib.util.module_from_spec(importlib.util.spec_from_loader("par_audit", loader))
            loader.exec_module(module)
            _par_audit.append(module)
        return _par_audit[0].ready_suffix(data)
    except Exception as exc:
        return f"PAR-AUDIT: unavailable ({type(exc).__name__}: {exc})"[:300]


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
        handoffs = data.get("handoffs") or [{}]
        last = handoffs[-1] or {}
        summary = {k: last.get(k) for k in ("outcome", "summary", "commit", "remaining", "nextAction")}
        note, _ = park_note(handoffs)
        ready[key] = (f"READY {bid} status={status} {topic}\n" + note + json.dumps(summary, ensure_ascii=False)[:1500]
                      + "\n" + par_audit(data))
    return ready


def expand(template, values):
    """Single pass, so placeholders inside substituted values are never expanded again."""
    return re.sub(r"\{(\w+)\}", lambda m: values.get(m[1], m[0]), template)


def provider_quotas(cfg, cwd):
    """llm-collab's quota observations ({"providers": {...}}), or (None, error)."""
    cmd = [expand(x, {"bridge": str(BRIDGE)}) for x in cfg.get("quota_command") or []]
    if not cmd:
        return None, "no quota_command configured"
    try:
        result = subprocess.run(cmd, capture_output=True, cwd=cwd, timeout=int(cfg.get("quota_timeout", 90)),
                                stdin=subprocess.DEVNULL, check=True)
        data = json.loads(result.stdout)
        if not isinstance(data.get("providers"), dict):
            raise ValueError("no providers object")
        return data["providers"], None
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError) as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:300]}"


def choose(cfg, providers, current, error=None):
    """Evaluate the chain. Unknown quota counts as above the reserve. With no quota source at all
    (error), keep the current entry if the chain still has it."""
    chain = cfg["schedulers"]
    names = [e["name"] for e in chain]
    position = names.index(current) if current in names else None
    hysteresis = float(cfg.get("hysteresis", 0))
    rows = []
    for i, entry in enumerate(chain):
        source = (entry.get("quota") or {}).get("source", "none")
        provider = (entry.get("quota") or {}).get("provider")
        reserve = float(entry.get("reserve", 0))
        bar = reserve + (hysteresis if position is not None and i < position else 0)
        observed = (providers or {}).get(provider) if source == "llm-collab" else None
        remaining = observed.get("remainingPercent") if isinstance(observed, dict) else None
        if isinstance(remaining, (int, float)) and math.isfinite(remaining):
            eligible = remaining > bar
            reason = f"{remaining:.1f}% {'>' if eligible else '<='} {bar:g}%"
        else:
            remaining, eligible = None, True
            reason = ("no quota source" if source == "none" else error or
                      f"unknown quota ({(observed or {}).get('unknownReason') or 'not observed'}); treated as above reserve")
        rows.append(dict(name=entry["name"], label=entry.get("label", entry["name"]), provider=provider,
                         reserve=reserve, bar=bar, remainingPercent=remaining,
                         source=(observed or {}).get("source") if observed else source,
                         eligible=eligible, reason=reason))
    if error and position is not None:
        return current, rows, False
    for row in rows:
        if row["eligible"]:
            return row["name"], rows, False
    return names[-1], rows, True


def lookup(data, path):
    for key in path.split("."):
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def invoke(d, entry, session, prompt):
    number = 1 + max((int(f.name.split(".")[0][5:]) for f in (d / "turns").glob("turn-*.*")
                      if f.name.split(".")[0][5:].isdigit()), default=0)
    base = d / "turns" / f"turn-{number:06}"
    base.with_suffix(".in.md").write_text(prompt)
    reply = base.with_suffix(".md")
    output = base.with_suffix("." + entry["output"])
    values = {"bridge": str(BRIDGE), "instance": str(d), "reply_file": str(reply), "session": session}
    resume = [expand(x, values) for x in entry.get("resume", [])] if session else []
    cmd = []
    for item in entry["command"]:
        if item == "{resume}":
            cmd.extend(resume)
            resume = []
        elif item == "{prompt}":
            cmd.append(prompt)
        else:
            cmd.append(expand(item, values))
    cmd.extend(resume)
    env = os.environ.copy()
    for key, value in (entry.get("env") or {}).items():
        optional = value.endswith("?")
        value = expand(value.rstrip("?"), values)
        if not optional or os.path.exists(value):
            env[key] = value
    print(time.ctime(), entry["name"], base, flush=True)
    with output.open("w") as out, base.with_suffix(".err").open("w") as err:
        proc = subprocess.Popen(cmd, cwd=d, env=env, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=err, start_new_session=True)
        try:
            rc = proc.wait(timeout=TURN_TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            rc = 124
    fields = entry.get("fields") or {}
    found = {}
    if entry["output"] == "json":
        try:
            data = json.loads(output.read_text())
        except ValueError:
            data = {}
        found = {name: lookup(data, path) for name, path in fields.items() if isinstance(path, str)}
    else:
        with output.open() as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                for name, match in fields.items():
                    if isinstance(match, dict) and isinstance(event, dict) and event.get("type") == match.get("type"):
                        value = lookup(event, match["path"])
                        found[name] = value if value is not None else found.get(name)
    if "reply" in fields:
        reply.write_text(found.get("reply") or "")
    if found.get("error"):
        rc = rc or 1
    return rc, reply, found.get("session") or session, found.get("cached")


def marker(d, kind, body):
    write(d / "attn" / f"{time.time_ns()}-{kind}", str(body) + "\n")


def attention(reply):
    last = reply.strip().splitlines()[-1] if reply.strip() else ""
    match = re.fullmatch(r"ATTN:\s*(none|user|main)", last)
    return match[1] if match else "user"


def select(d, cfg, backend):
    providers, error = provider_quotas(cfg, d)
    target, rows, exhausted = choose(cfg, providers, backend, error)
    if error:
        print("Quota unavailable, keeping the current scheduler:", error, flush=True)
    for row in rows:
        if row["remainingPercent"] is None and row["reason"] != "no quota source":
            print("Quota unknown for", row["name"], "-", row["reason"], flush=True)
    flag = d / "exhausted"
    if exhausted and not flag.exists():
        flag.touch()
        marker(d, "exhausted", "Every scheduler is at or below its reserve; running the last one: " +
               "; ".join(f"{r['name']} {r['reason']}" for r in rows))
    elif not exhausted:
        flag.unlink(missing_ok=True)
    return target


def deliver(d, ready, messages):
    cfg = config(d)
    known = entries(cfg)
    backend = read(d / "backend")
    target = select(d, cfg, backend)
    intro = (f"Read {HERE / 'BRIEF.md'}, PROJECT.md, LEDGER.md and watch.tsv first. "
             "Read HANDOFF-scheduler.md if present. Work only for this window.\n")
    if target != backend:
        handoff = d / "HANDOFF-scheduler.md"
        old = d / "turns" / f"handoff-{time.time_ns()}.md"
        if handoff.exists():
            handoff.replace(old)
            intro += f"Previous handoff: {old}.\n"
        label = known[target].get("label", target)
        if backend in known:
            rc, path, _, _ = invoke(d, known[backend], read(session_file(d, known[backend])), intro +
                f"Hand off to {label} ({target}). No dispatch or event processing. Update LEDGER.md and watch.tsv. "
                "Write HANDOFF-scheduler.md with active IDs, queue, decisions, blockers and next actions. End ATTN: none.")
        else:
            rc, path = 1, f"backend {backend!r} is not configured"
        # An exhausted provider may be unable to respond. Continue from the ledger.
        warning = " (handoff failed, use ledger)" if rc or not read(handoff) else ""
        (d / "ROTATE").touch()
        write(d / "backend", target)
        marker(d, "switch", f"{backend} -> {target}{warning} {path}")
        backend = target
    entry = known[backend]
    identity = session_file(d, entry)
    previous = read(identity)
    rotation = d / "ROTATE"
    session = "" if rotation.exists() else previous
    counts = d / "usage.json"
    usage = json.loads(read(counts) or "{}") if session else {}
    if not session:
        intro += (f"Fresh session ({entry.get('label', backend)}). "
                  "Review recent replies in turns/ before continuing.\n")
    parts = [intro, *ready.values()]
    parts.extend(f"Main window {m.name}\n{m.read_text()}" for m in messages)
    rc, path, new, cached = invoke(d, entry, session, "\n\n".join(parts))
    # Escalate each circuit breaker once, independent of the scheduler's reply.
    tripped = set(read(d / "breaker.txt").splitlines())
    for key, text in ready.items():
        bid = key.split()[0]
        if "\nCIRCUIT BREAKER:" in text and bid not in tripped:
            marker(d, "breaker", text[:600])
            with (d / "breaker.txt").open("a") as out:
                print(bid, file=out)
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
    if entry.get("cached") == "cumulative":
        # The session reports cache reads summed over all its turns; a migrated one has no baseline.
        baseline = usage.get("cached") if session else 0
        step = step - baseline if baseline is not None else 0
    write(counts, json.dumps(dict(turns=turns, cached=cached)))
    limits = entry.get("rotate") or {}
    if turns >= int(limits.get("turns", 25)) or ("cached" in limits and step >= int(limits["cached"])):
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
        try:
            ok = deliver(d, ready, messages)
        except ConfigError as exc:
            # Nothing was consumed: the batch is retried once the config is fixed.
            marker(d, "error", exc)
            ok = False
        errors = 0 if ok else errors + 1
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
            order = ",".join(e["name"] for e in config(d)["schedulers"])
            print(d, state, read(d / "backend"), "" if free else read(pid), f"(chain {order})")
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


def quota_command(d, args):
    """`sched quota [instance] [--current NAME] [--json]`: the chain decision, without side effects."""
    cfg = config(d)
    current = args.current or (read(d / "backend") if d else "") or None
    providers, error = provider_quotas(cfg, d or HERE)
    choice, rows, exhausted = choose(cfg, providers, current, error)
    result = dict(choice=choice, current=current, exhausted=exhausted, hysteresis=cfg.get("hysteresis", 0),
                  quotaError=error, chain=rows, checkedAt=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return
    for row in rows:
        mark = "->" if row["name"] == choice else "  "
        print(f"{mark} {row['name']:<8} reserve {row['reserve']:g}%  {row['reason']}")
    if error:
        print("quota source failed:", error)
    if exhausted:
        print("every entry is at or below its reserve: the last one runs")


def backend_command(d, args):
    """Show or set this instance's chain. Takes effect at the next turn, no restart."""
    local = d / "config.json"
    if args.reset:
        local.unlink(missing_ok=True)
    changes = args.order or args.reserve or args.hysteresis is not None
    if changes:
        before = read(local)
        override = json.loads(before or "{}")
        current = config(d)
        order = args.order.split(",") if args.order else [e["name"] for e in current["schedulers"]]
        reserves = {e["name"]: e.get("reserve", 0) for e in current["schedulers"]}
        for item in args.reserve:
            name, _, value = item.partition("=")
            reserves[name] = float(value)
        previous = {e.get("name"): e for e in override.get("schedulers", []) if isinstance(e, dict)}
        override["schedulers"] = [dict(previous.get(n, {}), name=n, reserve=reserves.get(n, 0)) for n in order]
        if args.hysteresis is not None:
            override["hysteresis"] = args.hysteresis
        write(local, json.dumps(override, indent=2, ensure_ascii=False) + "\n")
        try:
            config(d)
        except ConfigError as exc:
            if before:
                write(local, before)
            else:
                local.unlink()
            raise SystemExit(str(exc))
    cfg = config(d)
    print(json.dumps(dict(current=read(d / "backend"), hysteresis=cfg.get("hysteresis", 0),
                          chain=[dict(name=e["name"], reserve=e.get("reserve", 0),
                                      provider=(e.get("quota") or {}).get("provider")) for e in cfg["schedulers"]],
                          default=str(DEFAULTS), override=str(local) if local.exists() else None),
                     indent=2, ensure_ascii=False))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("init", "start", "stop", "send", "watch", "status", "backend", "quota", "_run"):
        command = commands.add_parser(name)
        command.add_argument("instance", nargs="?" if name == "quota" else None)
        if name == "init":
            command.add_argument("--project-brief", required=True, type=Path)
        if name == "send":
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument("text", nargs="?")
            source.add_argument("--file", type=Path)
        if name == "backend":
            command.add_argument("--order", help="comma-separated scheduler names, first preferred")
            command.add_argument("--reserve", action="append", default=[], metavar="NAME=PERCENT")
            command.add_argument("--hysteresis", type=float, metavar="POINTS")
            command.add_argument("--reset", action="store_true", help="drop the instance override")
        if name == "quota":
            command.add_argument("--current", help="the scheduler running now (for hysteresis)")
            command.add_argument("--json", action="store_true")
        if name == "_run":
            command.add_argument("fd", type=int)
    args = parser.parse_args()
    if args.action == "quota" and not args.instance:
        quota_command(None, args)
        return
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
    elif args.action == "quota":
        quota_command(d, args)
    elif args.action == "backend":
        try:
            backend_command(d, args)
        except ConfigError as exc:
            raise SystemExit(str(exc))
    else:
        control(d, args.action)


if __name__ == "__main__":
    main()
