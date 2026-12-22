"""One window's scheduler. Shared launcher templates and role routing, private instance state."""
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
sys.path.insert(0, str(HERE))  # isolated Python (-I) excludes the script directory
import routing
from routing import ConfigError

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


def config(d=None, policy=None):
    """Only order, reserves and hysteresis are accepted from legacy sched backend overrides."""
    policy = policy or routing.routes(d)
    cfg = routing.load(DEFAULTS)
    if not isinstance(cfg.get("launchers"), dict):
        raise ConfigError("missing scheduler launchers")
    cfg["schedulers"] = routing.compile_chain(policy, cfg["launchers"])
    cfg["hysteresis"] = policy["hysteresis"]
    local = d / "config.json" if d else None
    if local and local.exists():
        override = routing.load(local)
        if set(override) - {"schedulers", "hysteresis"}:
            raise ConfigError("use routing.json for model overrides")
        if "hysteresis" in override:
            cfg["hysteresis"] = override["hysteresis"]
        if "schedulers" in override:
            defaults = entries(cfg)
            order = override["schedulers"]
            if not isinstance(order, list) or not order:
                raise ConfigError("empty scheduler override")
            chain = []
            for e in order:
                if (not isinstance(e, dict) or set(e) - {"name", "reserve"} or not isinstance(e.get("name"), str)
                        or e["name"] not in defaults):
                    raise ConfigError(f"unknown or disabled scheduler: {e}")
                chain.append(dict(defaults.pop(e["name"]), **e))
            cfg["schedulers"] = chain
    if not routing.percent(cfg["hysteresis"]):
        raise ConfigError("invalid hysteresis")
    for e in cfg["schedulers"]:
        if not (routing.percent(e.get("reserve")) and isinstance(e.get("command"), list)
                and "{model}" in e["command"] and "{prompt}" in e["command"]
                and e.get("output") in ("json", "jsonl")):
            raise ConfigError(f"invalid scheduler template or reserve: {e['name']}")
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
    values = {"bridge": str(BRIDGE), "instance": str(d), "reply_file": str(reply), "session": session,
              "instance_name": d.name, "model": entry["model"], "effort": entry["effort"]}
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
    env = dict(os.environ, LLM_SCHEDULER_INSTANCE=d.name)
    # A daemon started from sched chat must not inherit the chat-only gateway restriction.
    env.pop("LLM_CHAT_INSTANCE", None)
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
        print("Quota unavailable, selected", target, error, flush=True)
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


def signature_for(entry):
    return [entry["quota"]["provider"], entry["model"], entry["effort"]]


def deliver(d, ready, messages):
    cfg = config(d)
    known = entries(cfg)
    backend = read(d / "backend")
    target = select(d, cfg, backend)
    intro = (f'Scheduler for instance "{d.name}". Pass instance="{d.name}", dispatchBy="scheduler" and '
             'routeRole on each start_collaboration. Pass instance and dispatchBy on continuation too. Never name a provider or pick models manually. '
             'For independent review supply authorProvider. Only the daemon consumes inbox files. '
             f"Read {HERE / 'BRIEF.md'}, PROJECT.md, LEDGER.md and watch.tsv first. "
             "Read HANDOFF-scheduler.md if present. Work only for this window.\n")
    if not backend:
        # Newly migrated instances start from the ledger without an outgoing session.
        write(d / "backend", target)
        (d / "ROTATE").touch()
        backend = target
    if target != backend:
        handoff = d / "HANDOFF-scheduler.md"
        old = d / "turns" / f"handoff-{time.time_ns()}.md"
        if handoff.exists():
            handoff.replace(old)
            intro += f"Previous handoff: {old}.\n"
        label = known[target].get("label", target)
        saved = json.loads(read(d / "usage.json") or "{}").get("signature")
        compatible = backend in known and (not saved or saved == signature_for(known[backend]))
        if compatible and not (d / "ROTATE").exists() and read(session_file(d, known[backend])):
            rc, path, _, _ = invoke(d, known[backend], read(session_file(d, known[backend])), intro +
                f"Hand off to {label} ({target}). No dispatch or event processing. Update LEDGER.md and watch.tsv. "
                "Write HANDOFF-scheduler.md with active IDs, queue, decisions, blockers and next actions. End ATTN: none.")
        else:
            rc = 1
            path = f"backend {backend!r} is not configured" if backend not in known else "no live session to hand off"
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
    signature = signature_for(entry)
    if usage.get("signature", signature) != signature:
        session, usage = "", {}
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
        try:
            m.replace(d / "inbox/done" / m.name)
        except FileNotFoundError:
            if not (d / "inbox/done" / m.name).exists():
                marker(d, "error", f"Consumed inbox file missing: {m.name}")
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
    write(counts, json.dumps(dict(turns=turns, cached=cached, signature=signature)))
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
            backend = read(d / "backend")
            label = backend if backend in order.split(",") else "unassigned"
            print(d, state, label, "" if free else read(pid), f"(chain {order})")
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
        override = routing.load(local) if local.exists() else {}
        current = config(d)
        order = args.order.split(",") if args.order else [e["name"] for e in current["schedulers"]]
        reserves = {e["name"]: e.get("reserve", 0) for e in current["schedulers"]}
        for item in args.reserve:
            name, _, value = item.partition("=")
            if name not in order:
                raise ConfigError(f"unknown scheduler in reserve: {name}")
            try:
                reserves[name] = float(value)
            except ValueError as exc:
                raise ConfigError("reserve must be a percentage") from exc
        if args.order or args.reserve:
            # Leave inherited reserves live on an order-only change.
            previous = {e["name"]: e for e in override.get("schedulers", [])}
            explicit = {item.partition("=")[0] for item in args.reserve}
            override["schedulers"] = [dict(name=n, reserve=reserves[n]) if n in explicit
                                      else previous.get(n, {"name": n}) for n in order]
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
    current = read(d / "backend")
    print(json.dumps(dict(current=current if current in entries(cfg) else None, hysteresis=cfg.get("hysteresis", 0),
                          chain=[dict(name=e["name"], reserve=e.get("reserve", 0),
                                      provider=(e.get("quota") or {}).get("provider")) for e in cfg["schedulers"]],
                          default=str(routing.ROUTES), override=str(local) if local.exists() else None),
                     indent=2, ensure_ascii=False))


def instance(name):
    if name is None:
        return None
    if not isinstance(name, str) or not re.fullmatch(routing.NAME, name):
        raise ConfigError("invalid instance")
    d = ROOT / name
    if d.is_symlink() or not (d / "PROJECT.md").is_file():
        raise ConfigError("unknown instance")
    return d


def resolve(request):
    """One quota snapshot drives the route and both scheduler status interfaces."""
    d = instance(request.get("instance"))
    if request.get("dispatchBy") == "scheduler":
        # A role label alone must never restart a stopped workflow.
        if not d or (d / "STOP").exists() or not (d / "lock").exists():
            raise ConfigError("scheduler is stopped")
        with (d / "lock").open("r") as lock:
            if acquire(lock):
                raise ConfigError("scheduler is stopped")
    if "checkOwner" in request or "recordStart" in request:
        bid = request.get("checkOwner", request.get("recordStart"))
        validate_id(bid)
        if "recordStart" in request:
            record_start(d, bid, request["receipt"])
            return {}
        owner = owner_of(bid)
        if owner and (not d or d.name != owner or request.get("dispatchBy") != "scheduler"):
            raise ConfigError("this collaboration belongs to its scheduler")
        receipt = ROOT / ".owners" / (bid + ".json")
        if not owner and receipt.exists():
            window = routing.load(receipt).get("instance")
            if window and (not d or d.name != window or request.get("dispatchBy") != "chat"):
                raise ConfigError("different direct owner; transfer with sched escalate first")
        return {"owner": owner}
    policy = routing.routes(d)
    cfg = config(d, policy)
    providers = routing.providers_for(request.get("observations", {}))
    role = request.get("role")
    if role and role != "scheduler":
        return routing.select_role(policy, role, providers, author=request.get("authorProvider"),
                                   local_block=request.get("localBlock"))
    current = request.get("currentScheduler") or (read(d / "backend") if d else None)
    target, chain, exhausted = choose(cfg, providers, current)
    chat = routing.select_role(policy, "chat", providers)
    return dict(scheduler=entries(cfg)[target]["route"], schedulerName=target,
                schedulerChain=chain, schedulerExhausted=exhausted, chat=chat,
                coordinatorPriority=list(dict.fromkeys(r["provider"] for r in chat["chain"] if r["reason"] != "disabled")),
                coordinatorCandidate=(chat.get("arguments") or {}).get("agents", [None])[0])


def validate_id(bid):
    if not isinstance(bid, str) or not re.fullmatch(r"bridge-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", bid):
        raise ConfigError("invalid collaboration ID")


def owner_of(bid):
    owner = read(ROOT / ".owners" / bid)
    if owner:
        return owner
    for watch in ROOT.glob("[a-z0-9]*/watch.tsv"):
        if any(line.split("\t")[0] == bid for line in read(watch).splitlines()):
            return watch.parent.name
    return ""


def record_start(d, bid, receipt):
    owners = ROOT / ".owners"
    owners.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (owners / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        owner = owner_of(bid)
        if owner and (not d or owner != d.name or receipt["dispatchBy"] != "scheduler"):
            raise ConfigError("existing collaboration belongs to a different owner")
        if receipt["dispatchBy"] == "scheduler":
            if d is None:
                raise ConfigError("missing scheduler")
            write(owners / bid, d.name)
        path = owners / (bid + ".json")
        if not path.exists():
            write(path, json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")


def escalate(d, bid, note):
    """Queue an ownership transfer without launching another writer or consuming events."""
    validate_id(bid)
    if not note.strip():
        raise ConfigError("supply a full collaboration ID and remaining work")
    if not any((BRIDGE / folder / (bid + ".json")).is_file() for folder in ("state", "state/archive")):
        raise ConfigError("unknown collaboration")
    owners = ROOT / ".owners"
    owners.mkdir(exist_ok=True, mode=0o700)
    with (owners / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        claim = owners / bid
        receipt = owners / (bid + ".json")
        if receipt.exists():
            original = routing.load(receipt)
            if original.get("instance") not in (None, d.name) or original.get("dispatchBy") == "scheduler":
                raise ConfigError("not a direct task for this window")
        for watch in ROOT.glob("[a-z0-9]*/watch.tsv"):
            if any(line.split("\t")[0] == bid for line in read(watch).splitlines()):
                raise ConfigError(f"already tracked by {watch.parent.name}")
        if claim.exists() and read(claim) != d.name:
            raise ConfigError("another instance owns this collaboration")
        dest = d / "inbox" / f"transfer-{bid}.msg"
        if dest.exists() or (dest.parent / "done" / dest.name).exists():
            raise ConfigError("transfer already queued or delivered")
        write(claim, d.name)
        write(dest, f"Take ownership of {bid}. Check get_collaboration, checkpoints and running processes. "
              "Track the existing ID in watch.tsv. Do not start a second writer.\n" + note)
    print(dest)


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
    commands.add_parser("_resolve")
    route = commands.add_parser("route")
    route.add_argument("role", choices=routing.ROLES)
    route.add_argument("instance", nargs="?")
    route.add_argument("--author", choices=(*routing.CLOUD, "local"))
    route.add_argument("--offline", action="store_true", help="simulate ready providers without launching clients")
    chat = commands.add_parser("chat")
    chat.add_argument("instance", nargs="?")
    chat.add_argument("--dry-run", action="store_true")
    transfer = commands.add_parser("escalate")
    transfer.add_argument("instance")
    transfer.add_argument("collaboration_id")
    transfer.add_argument("note")
    args = parser.parse_args()
    if args.action == "_resolve":
        print(json.dumps(resolve(json.load(sys.stdin)), ensure_ascii=False))
        return
    if args.action == "chat":
        d = instance(args.instance)
        cfg = config(d)
        providers, error = provider_quotas(cfg, d or HERE)
        if error:
            raise ConfigError(error)
        result = routing.select_role(routing.routes(d), "chat", providers)
        if "blocked" in result:
            raise ConfigError(result["blocked"])
        selection = result["arguments"]
        provider = selection["agents"][0]
        values = dict(bridge=str(BRIDGE), model=selection["models"][provider],
                      effort=selection.get("reasoningEffort", {}).get(provider, ""))
        command = [expand(arg, values) for arg in cfg["chat_launchers"][provider]]
        if args.dry_run:
            print(json.dumps(dict(route=result, command=command)))
            return
        if d:
            os.environ["LLM_CHAT_INSTANCE"] = d.name
            if provider == "codex":
                command.extend(["-c", f'mcp_servers.llm-collab.env.LLM_CHAT_INSTANCE="{d.name}"'])
        os.execvp(command[0], command)
    if args.action == "route":
        d = instance(args.instance)
        if args.offline:
            providers = {p: dict(status="ready", remainingPercent=100) for p in (*routing.CLOUD, "local")}
        else:
            providers, error = provider_quotas(config(d), d or HERE)
            if error:
                raise ConfigError(error)
        result = resolve(dict(role=args.role, instance=args.instance, observations=dict(providers=providers),
                              authorProvider=args.author))
        print(json.dumps(dict(result, simulated=args.offline), ensure_ascii=False, indent=2))
        return
    if args.action == "escalate":
        escalate(instance(args.instance), args.collaboration_id, args.note)
        return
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
    try:
        main()
    except ConfigError as exc:
        raise SystemExit(str(exc))
