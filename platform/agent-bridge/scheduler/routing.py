"""Role selection shared by the scheduler, CLI and MCP launcher. No provider calls."""
import json
import math
import re
import time
from pathlib import Path

ROUTES = Path(__file__).with_name("routing.json")
CLOUD = ("codex", "antigravity", "claude")
EXECUTORS = ("mechanical", "simple", "implementation", "research", "review")
ROLES = ("chat", "scheduler", "discussion", *EXECUTORS)
NAME = r"[a-z0-9][a-z0-9_-]*"


class ConfigError(ValueError):
    pass


def merge(base, override):
    out = dict(base)
    for key, value in override.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load(path):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ConfigError(f"duplicate key: {key}")
            result[key] = value
        return result
    try:
        obj = json.loads(path.read_text(), object_pairs_hook=unique)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ConfigError(f"{path}: expected an object")
    return obj


def percent(n):
    return type(n) in (float, int) and 0 <= n <= 100 and math.isfinite(n)


def validate(condition, msg):
    if not condition:
        raise ConfigError(msg)


def role_spec(cfg, role):
    return cfg["executors"][role] if role in EXECUTORS else cfg[role]


def names(cfg, role):
    if role == "scheduler":
        return [e["profile"] for e in cfg["schedulers"]]
    return role_spec(cfg, role)["participants" if role == "discussion" else "priority"]


def disabled(cfg, name):
    model = cfg["models"][name]
    return any(k in cfg["disabled"] for k in (name, model["model"], model["provider"])) or "fable" in model["model"].lower()


def validate_routes(cfg):
    validate(set(cfg) == {"chat", "models", "executors", "discussion", "disabled", "schedulers", "hysteresis"},
             "check routing.json keys")
    validate(isinstance(cfg["disabled"], list) and all(isinstance(v, str) for v in cfg["disabled"]), "invalid disabled")
    validate(percent(cfg["hysteresis"]), "invalid hysteresis")
    validate(isinstance(cfg["models"], dict), "invalid models")
    for name, m in cfg["models"].items():
        validate(re.fullmatch(NAME, name) and isinstance(m, dict) and set(m) <= {"provider", "model", "effort", "roles"},
                 f"invalid model profile: {name}")
        provider = m.get("provider")
        validate(provider in (*CLOUD, "local") and isinstance(m.get("model"), str)
                 and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*", m["model"]), f"invalid model: {name}")
        efforts = ["low", "medium", "high", "xhigh"] + (["max"] if provider == "claude" else [])
        validate(m.get("effort") in efforts if provider in ("codex", "claude") else "effort" not in m,
                 f"invalid effort: {name}")
        if "roles" in m:
            validate(isinstance(m["roles"], list) and all(r in ROLES for r in m["roles"]), f"invalid roles: {name}")
    validate(isinstance(cfg["schedulers"], list) and cfg["schedulers"], "empty scheduler chain")
    seen = set()
    for e in cfg["schedulers"]:
        validate(isinstance(e, dict) and set(e) == {"name", "profile", "reserve"} and percent(e["reserve"])
                 and isinstance(e["name"], str) and re.fullmatch(NAME, e["name"]) and e["name"] not in seen,
                 "invalid or duplicate scheduler")
        seen.add(e["name"])
    validate(isinstance(cfg["executors"], dict) and set(cfg["executors"]) == set(EXECUTORS), "invalid executors")
    for role in ROLES:
        if role != "scheduler":
            spec = role_spec(cfg, role)
            required = {"participants", "minimumParticipants"} if role == "discussion" else {"priority"}
            validate(isinstance(spec, dict) and required <= set(spec) <= required | {"reserve"}, f"invalid {role}")
            limits = spec.get("reserve", {})
            validate(isinstance(limits, dict) and all(k in cfg["models"] and percent(v) for k, v in limits.items()),
                     f"invalid {role} reserve")
        order = names(cfg, role)
        validate(isinstance(order, list) and order and all(isinstance(n, str) and n in cfg["models"] for n in order)
                 and len(order) == len(set(order)), f"{role}: unknown or duplicate profile")
        providers = set()
        for key in order:
            m = cfg["models"][key]
            p = m["provider"]
            validate(role in m.get("roles", ROLES) and (p != "local" or role == "mechanical")
                     and (role not in ("chat", "scheduler") or p != "claude"), f"{key} cannot serve as {role}")
            providers.add(p)
        if role == "discussion":
            minimum = cfg[role]["minimumParticipants"]
            validate(type(minimum) is int and 2 <= minimum <= len(providers), "need at least two discussion providers")


def routes(d=None):
    cfg = load(ROUTES)
    if d and (d / "routing.json").exists():
        cfg = merge(cfg, load(d / "routing.json"))
    validate_routes(cfg)
    return cfg


def assignment(models, mode=None):
    providers = [m["provider"] for m in models]
    result = dict(agents=providers, models={m["provider"]: m["model"] for m in models})
    efforts = {m["provider"]: m["effort"] for m in models if "effort" in m}
    if efforts:
        result["reasoningEffort"] = efforts
    if mode:
        result.update(mode=mode, startAgent=providers[0], allowClaudeFable=False)
        if mode == "work":
            result["writer"] = providers[0]
        # No implicit model downgrade outside the configured roster.
        result["modelFallbacks"] = {p: [] for p in providers if p in CLOUD}
        if providers[0] == "local":
            # Our explicit standby replaces the broker's implicit Claude fallback.
            result["l1Fallback"] = False
    return result


def compile_chain(cfg, launchers):
    out = []
    for e in cfg["schedulers"]:
        if disabled(cfg, e["profile"]):
            continue
        m = cfg["models"][e["profile"]]
        p = m["provider"]
        validate(p in launchers, f"missing launcher for {p}")
        suffix = {"codex": ".thread", "antigravity": ".conv"}.get(p, ".session")
        out.append(dict(launchers[p], **e, label=e["profile"], model=m["model"], effort=m.get("effort", ""),
                        quota=dict(source="llm-collab", provider=p), route=assignment([m]),
                        session_file=e["name"] + suffix))
    validate(out, "no enabled scheduler")
    return out


def providers_for(data):
    if "providers" in data:
        return data["providers"]
    out = {}
    for item in data.get("quotas", []) + data.get("executors", []):
        current = [w["remainingPercent"] for w in (item.get("lastReading") or {}).get("windows", [])
                   if (w.get("resetsAt") or 0) > time.time() * 1000 and percent(w.get("remainingPercent"))]
        out[item["provider"]] = dict(item, remainingPercent=min(current)) if current and item["status"] != "unknown" else item
    return out


def select_role(cfg, role, providers, *, author=None, local_block=None):
    validate(role in ROLES and role != "scheduler", "unknown executor role")
    validate(not author or author in (*CLOUD, "local"), "invalid authorProvider")
    validate(role != "review" or author, "review requires authorProvider for independent selection")
    spec = role_spec(cfg, role)
    rows, eligible = [], []
    for key in names(cfg, role):
        m = cfg["models"][key]
        p = m["provider"]
        obs = providers.get(p, {})
        remaining = obs.get("remainingPercent")
        reserve = spec.get("reserve", {}).get(key, 0)
        reason = None
        if disabled(cfg, key):
            reason = "disabled"
        elif role == "review" and p == author:
            reason = "author"
        elif p == "local":
            if local_block or obs.get("status") != "ready":
                reason = local_block or ", ".join(obs.get("reasons", [])) or "local availability unknown"
            elif obs.get("residentModels") and m["model"] not in obs["residentModels"]:
                reason = "model is not resident"
        elif obs.get("status") in ("handoff", "unavailable", "exhausted"):
            reason = obs["status"]
        elif percent(remaining) and remaining <= reserve:
            reason = "at or below reserve"
        elif role == "discussion" and any(cfg["models"][n]["provider"] == p for n in eligible):
            reason = "provider already seated"
        if not reason:
            eligible.append(key)
        rows.append(dict(profile=key, provider=p, remainingPercent=remaining, reserve=reserve,
                         eligible=not reason, reason=reason or ("ready" if percent(remaining) or p == "local" else "quota unknown")))
    selected = eligible if role == "discussion" else eligible[:1]
    usable = len(selected) >= spec.get("minimumParticipants", 1)
    result = dict(role=role, selected=selected if usable else [], chain=rows)
    if not usable:
        result["blocked"] = "insufficient eligible providers"
        return result
    if cfg["models"][selected[0]]["provider"] == "local":
        standby = next((k for k in eligible if cfg["models"][k]["provider"] != "local"), None)
        if standby:
            result["standby"] = standby
    profiles = selected + ([result["standby"]] if "standby" in result else [])
    mode = None if role == "chat" else "review" if role in ("review", "discussion") else "work"
    result["arguments"] = assignment([cfg["models"][n] for n in profiles], mode)
    return result
