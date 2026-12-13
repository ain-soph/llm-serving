"""What local-worker needs to know about one llama-swap model, as JSON on stdout (exit 2 = unknown model).

Reads the live llama-swap config (config.yaml + conf.d/*.yaml, ${env.NAME} filled from the environment, which `run`
sets by sourcing platform/llama-swap/env.sh, as llama-swap and bin/lsw-capacities do). Needs PyYAML: run it with the
repository's .venv Python (-I).

  model_info.py MODEL_ID [--config FILE] [--config-dir DIR]

Output keys: id, gpu_mb (capacities.gpu or null), evict_cost, ttl, resident (in hooks.on_startup.preload), preload,
backend ("strata" when the cmd runs terminal/serve/server.py --engine strata, else "other"), check_endpoint, engine_config, engine_log,
arch, max_context (from the Strata run config, else null), name. With an unknown or unlisted ID: {"error", "models"}.
"""
import json
import os
import re
import shlex
import sys

import yaml

ROOT = os.environ.get("LLM_SERVING") or os.path.expanduser("~/llm-serving")
ENV = re.compile(r"\$\{env\.([A-Za-z_][A-Za-z0-9_]*)\}")


def load(cfg, cdir):
    files = [cfg] if os.path.isfile(cfg) else []
    if os.path.isdir(cdir):
        files += sorted(os.path.join(cdir, f) for f in os.listdir(cdir) if f.endswith((".yaml", ".yml")))
    models, preload = {}, []
    for f in files:
        with open(f) as fh:
            doc = yaml.safe_load(ENV.sub(lambda m: os.environ.get(m.group(1), ""), fh.read())) or {}
        for mid, mc in (doc.get("models") or {}).items():
            models[str(mid)] = mc or {}
        pre = ((doc.get("hooks") or {}).get("on_startup") or {}).get("preload")
        if pre:
            preload = [str(x) for x in pre]
    return models, preload


def strata_config(cmd):
    """The run config of a Strata server.py command line (None for other backends)."""
    try:
        argv = shlex.split(cmd or "")
    except ValueError:
        return None
    if not any(a.endswith("terminal/serve/server.py") for a in argv):
        return None
    for i, a in enumerate(argv[:-1]):
        if a == "--engine" and argv[i + 1] != "strata":
            return None
    for i, a in enumerate(argv[:-1]):
        if a == "--config":
            return argv[i + 1]
    return None


def main():
    args = sys.argv[1:]
    if not args:
        print("usage: model_info.py MODEL_ID [--config FILE] [--config-dir DIR]", file=sys.stderr)
        return 2
    mid = args[0]
    cfg = os.path.join(ROOT, "platform/llama-swap/config.yaml")
    cdir = os.path.join(ROOT, "platform/llama-swap/conf.d")
    rest = args[1:]
    while rest:
        if rest[0] == "--config" and len(rest) > 1:
            cfg = rest[1]
        elif rest[0] == "--config-dir" and len(rest) > 1:
            cdir = rest[1]
        else:
            print(f"unknown argument {rest[0]}", file=sys.stderr)
            return 2
        rest = rest[2:]
    models, preload = load(cfg, cdir)
    listed = sorted(m for m, c in models.items() if not c.get("unlisted"))
    mc = models.get(mid)
    if mc is None or mc.get("unlisted"):
        print(json.dumps({"error": f"unknown model id {mid!r}", "models": listed}))
        return 2
    gpu = (mc.get("capacities") or {}).get("gpu")
    cmd = mc.get("cmd") or ""
    rc = strata_config(cmd)
    out = {
        "id": mid, "name": mc.get("name") or mid,
        "gpu_mb": int(gpu) if gpu not in (None, "") else None,
        "evict_cost": int(mc.get("evict_cost") or 0), "ttl": mc.get("ttl"),
        "resident": mid in preload, "preload": preload,
        "backend": "strata" if rc else "other", "check_endpoint": mc.get("checkEndpoint") or "/health",
        "engine_config": rc, "engine_log": None, "arch": None, "max_context": None,
    }
    if rc and os.path.isfile(rc):
        with open(rc) as fh:
            ec = json.load(fh)
        out["engine_log"] = ec.get("log")
        out["arch"] = ec.get("arch")
        a = [str(x) for x in ec.get("args") or []]
        for i, x in enumerate(a[:-1]):
            if x in ("--max-context", "--ctx-size", "-c") and a[i + 1].isdigit():
                out["max_context"] = int(a[i + 1])
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
