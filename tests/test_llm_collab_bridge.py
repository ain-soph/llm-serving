"""llm-collab bridge installer: rendering, backups, idempotence, registration. Temp directories only, no network."""
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import llm_collab_bridge as bridge_mod

FAKE_CLI = textwrap.dedent('''\
    #!{python}
    import json, os, pathlib, sys
    name, args = pathlib.Path(sys.argv[0]).name, sys.argv[1:]
    with open({log!r}, "a") as log:
        log.write(json.dumps([name, *args]) + "\\n")
    home = pathlib.Path(os.environ["HOME"])
    if name == "claude":
        f = home / ".claude.json"
        d = json.loads(f.read_text()) if f.exists() else {{}}
        if args[:2] == ["mcp", "remove"]:
            d.get("mcpServers", {{}}).pop(args[2], None)
        else:
            i = args.index("--")
            d.setdefault("mcpServers", {{}})[args[i - 1]] = {{"type": "stdio", "command": args[i + 1], "args": [], "env": {{}}}}
        f.write_text(json.dumps(d))
    elif name == "codex":
        f = pathlib.Path(os.environ["CODEX_HOME"]) / "config.toml"
        if not f.parent.is_dir():
            sys.exit("CODEX_HOME missing")
        f.write_text('[mcp_servers.{{}}]\\ncommand = "{{}}"\\n'.format(args[2], args[4]))
    elif name == "agy":
        f = home / ".gemini/config/mcp_config.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        d = json.loads(f.read_text()) if f.exists() else {{}}
        if args[1] == "add":
            d.setdefault("mcpServers", {{}})[args[2]] = {{"command": args[3], "disabled": False}}
        else:
            d["mcpServers"][args[2]]["disabled"] = False
        f.write_text(json.dumps(d))
''')


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def make_source(path, branch, entry):
    path.mkdir(parents=True)
    git(path, "init", "--quiet", "--initial-branch", branch)
    (path / "package.json").write_text('{"name": "x", "version": "0.0.0"}\n')
    (path / "package-lock.json").write_text('{"lockfileVersion": 3, "packages": {"": {"name": "x"}}}\n')
    (path / entry).parent.mkdir(parents=True, exist_ok=True)
    (path / entry).write_text("// stub\n")
    git(path, "add", ".")
    git(path, "-c", "user.name=t", "-c", "user.email=t", "-c", "commit.gpgsign=false",
        "commit", "--quiet", "-m", "init")
    return git(path, "rev-parse", "HEAD")


def snapshot(root):
    """Content and mode of every file and link under root (Git object stores included)."""
    out = {}
    for directory, _dirs, files in os.walk(root):
        for name in files:
            path = Path(directory) / name
            rel = str(path.relative_to(root))
            if path.is_symlink():
                out[rel] = ("link", os.readlink(path))
            elif "/.git/" not in f"/{rel}" or rel.endswith(("HEAD", "config")):
                out[rel] = (path.stat().st_mode, path.read_bytes())
    return out


class BridgeInstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="llm collab ")
        base = Path(self.tmp.name)
        self.home, self.log = base / "home", base / "cli.log"
        self.home.mkdir()
        sources = base / "sources"
        self.pins = {
            "llm-collab": {"url": str(sources / "llm-collab"), "branch": "main", "path": "release",
                           "commit": make_source(sources / "llm-collab", "main", "bin/llm-collab.mjs")},
            "local-agent-bridge": {"url": str(sources / "bridge"), "branch": "serving", "path": "runtime/upstream",
                                   "commit": make_source(sources / "bridge", "serving", "src/collaboration-bridge.mjs")},
        }
        bins = base / "bin"
        bins.mkdir()
        self.bins = {}
        for name in ("claude", "codex", "agy"):
            (bins / name).write_text(FAKE_CLI.format(python=sys.executable, log=str(self.log)))
            (bins / name).chmod(0o755)
            self.bins[name] = str(bins / name)
        self.node = bins / "node"
        self.node.write_text("#!/bin/sh\necho Configuration OK.\n")
        self.node.chmod(0o755)
        self.bridge = bridge_mod.bridge_dir(self.home)
        self.backups = self.home / "llm-serving/.backup"
        patches = [patch.object(bridge_mod, "load_pins", lambda sources=None: json.loads(json.dumps(self.pins))),
                   patch.object(bridge_mod, "find_node", lambda bridge: self.node)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def install(self, mode="apply"):
        return bridge_mod.install(self.home, self.backups, mode, bins=self.bins)

    def cli_calls(self):
        return self.log.read_text().splitlines() if self.log.exists() else []

    def test_render_backup_and_idempotence(self):
        self.bridge.mkdir(parents=True)
        (self.bridge / "mcp").write_text("#!/bin/sh\n# private hand-edited wrapper\n")
        (self.bridge / "state").mkdir()
        (self.bridge / "state/bridge-1.json").write_text("{}")
        lines, pending = self.install()
        self.assertTrue(pending)
        for template, name, mode in bridge_mod.MANAGED:
            target = self.bridge / name
            self.assertEqual(target.read_bytes(), (bridge_mod.TEMPLATES / template).read_bytes(), name)
            self.assertEqual(target.stat().st_mode & 0o777, mode, name)
        saved = list((self.backups / "llm-serving/platform/agent-bridge").glob("mcp.*-install-agents"))
        self.assertEqual(len(saved), 1)
        self.assertIn("private hand-edited wrapper", saved[0].read_text())
        self.assertEqual((self.bridge / "state/bridge-1.json").read_text(), "{}")
        self.assertEqual(sorted(os.listdir(self.bridge / "state")), ["bridge-1.json"])
        for name, pin in self.pins.items():
            self.assertEqual(git(self.bridge / pin["path"], "rev-parse", "HEAD"), pin["commit"])
        self.assertTrue(git(self.bridge / "workspace", "remote", "get-url", "origin"))
        self.assertEqual(os.readlink(self.bridge / "node"), os.path.realpath(self.node))
        launcher = str(self.bridge / "mcp")
        claude = json.loads((self.home / ".claude.json").read_text())["mcpServers"]["llm-collab"]
        self.assertEqual(claude["command"], launcher)
        self.assertIn(launcher, (self.home / ".codex/config.toml").read_text())
        agy = json.loads((self.home / ".gemini/config/mcp_config.json").read_text())["mcpServers"]["llm-collab"]
        self.assertEqual(agy["command"], launcher)
        self.assertTrue(any("config check: Configuration OK" in line for line in lines))

        before, calls = snapshot(self.home), len(self.cli_calls())
        lines, pending = self.install()
        self.assertFalse(pending, lines)
        self.assertEqual(snapshot(self.home), before)
        self.assertEqual(len(self.cli_calls()), calls, "second run must not invoke client CLIs")
        self.assertEqual(len(list(self.backups.rglob("*-install-agents"))), 1)
        lines, pending = self.install("check")
        self.assertFalse(pending, lines)

    def test_check_and_dry_run_write_nothing(self):
        self.install()
        (self.bridge / "llm-collab.env").write_text("AGY_MODEL=other\n")
        before = snapshot(self.home)
        for mode in ("check", "dry-run"):
            lines, pending = self.install(mode)
            self.assertTrue(pending)
            self.assertIn("bridge llm-collab.env: would be updated", lines)
            self.assertEqual(snapshot(self.home), before)
        self.install()
        self.assertFalse(self.install("check")[1])

    def test_check_in_place_is_not_pending(self):
        # Production layout: the bridge directory is the checkout itself, so source and target are the same file.
        self.install()
        with patch.object(bridge_mod, "TEMPLATES", self.bridge):
            lines, pending = self.install("check")
        self.assertFalse(pending, lines)
        self.assertIn("bridge mcp: in place", lines)

    def test_registration_updates_foreign_entry(self):
        (self.home / ".claude.json").write_text(json.dumps({"mcpServers": {"llm-collab": {"command": "/old/mcp"}}}))
        lines, _ = self.install()
        self.assertIn("bridge MCP registration in Claude Code: updated (was /old/mcp)", lines)
        calls = [json.loads(c) for c in self.cli_calls()]
        self.assertIn(["claude", "mcp", "remove", "llm-collab", "-s", "user"], calls)

    def test_pin_update_and_dirty_checkout(self):
        self.install()
        source = Path(self.pins["llm-collab"]["url"])
        (source / "README.md").write_text("new\n")
        git(source, "add", ".")
        git(source, "-c", "user.name=t", "-c", "user.email=t", "-c", "commit.gpgsign=false",
            "commit", "--quiet", "-m", "next")
        old, self.pins["llm-collab"]["commit"] = self.pins["llm-collab"]["commit"], git(source, "rev-parse", "HEAD")
        lines, _ = self.install()
        self.assertIn(f"bridge llm-collab (release): updated {old[:12]} -> {self.pins['llm-collab']['commit'][:12]}",
                      lines)
        (self.bridge / "release/package.json").write_text("{}\n")
        self.pins["llm-collab"]["commit"] = old
        with self.assertRaisesRegex(bridge_mod.BridgeError, "local changes"):
            self.install()

    def test_inherited_delegated_client_homes_are_ignored(self):
        # A bridge-delegated session runs with CODEX_HOME=<bridge>/state/codex; HOME is the real home (no --home).
        state = self.bridge / "state"
        (state / "codex").mkdir(parents=True)
        (state / "codex/config.toml").write_text('model = "x"\n')
        inherited = {"HOME": str(self.home), "CODEX_HOME": str(state / "codex"),
                     "CLAUDE_CONFIG_DIR": str(state / "claude")}
        before = snapshot(state)
        with patch.dict(os.environ, inherited):
            env = bridge_mod._client_env(self.home)
            self.assertEqual(env["CODEX_HOME"], str(self.home / ".codex"))
            self.assertNotIn("CLAUDE_CONFIG_DIR", env)
            lines, _ = self.install()
            self.assertIn("bridge MCP registration in Codex: registered", lines)
            self.assertFalse(self.install("check")[1])
        self.assertEqual(snapshot(state), before)
        self.assertIn(str(self.bridge / "mcp"), (self.home / ".codex/config.toml").read_text())
        self.assertIn("llm-collab", json.loads((self.home / ".claude.json").read_text())["mcpServers"])
        custom = self.home / "custom-codex"
        with patch.dict(os.environ, {"HOME": str(self.home), "CODEX_HOME": str(custom)}):
            self.assertEqual(bridge_mod._client_env(self.home)["CODEX_HOME"], str(custom))

    def test_status_after_install(self):
        self.install()
        with patch.dict(os.environ, {"CODEX_HOME": str(self.home / ".codex")}):
            results = bridge_mod.status(self.home)
        self.assertTrue(all(ok for ok, _ in results), results)


class TemplateTests(unittest.TestCase):
    def test_templates_are_path_free(self):
        pattern = re.compile(r"/(?:Users|home)/[^\s/]+/|@[A-Za-z0-9.-]+\.[a-z]{2,}|api_key\s*=")
        # the tracked bridge files (the directory also holds machine state: state/, runtime/, llm-collab.local.env)
        for name in [t for t, _n, _m in bridge_mod.MANAGED] + ["pins.json", "README.md"]:
            self.assertIsNone(pattern.search((bridge_mod.TEMPLATES / name).read_text()), name)
        config = json.loads((bridge_mod.TEMPLATES / "llm-collab.json").read_text())
        for key in ("bridgeRoot", "workspace", "stateDirectory", "productionRoot"):
            self.assertFalse(Path(config[key]).is_absolute(), key)
        pins = json.loads((bridge_mod.TEMPLATES / "pins.json").read_text())
        for pin in pins.values():
            self.assertRegex(pin["commit"], r"^[0-9a-f]{40}$")
            self.assertTrue(pin["url"].startswith("https://github.com/ain-soph/"))

    def test_role_defaults_user_decisions_20261219(self):
        env = (bridge_mod.TEMPLATES / "llm-collab.env").read_text()
        self.assertIn("BRIDGE_CODEX_MODEL='gpt-6.3-astra'", env)
        self.assertIn("BRIDGE_CODEX_REASONING_EFFORT='medium'", env)
        self.assertIn("CLAUDE_CODE_EFFORT_LEVEL='medium'", env)
        self.assertIn("AGY_MODEL='gemini-4-neon-high'", env)
        self.assertIn("LLM_COLLAB_L1_FALLBACK_MODEL='claude-sonnet-5-5'", env)
        self.assertNotIn("gpt-6.2-sol'", env)
        config = json.loads((bridge_mod.TEMPLATES / "llm-collab.json").read_text())
        self.assertNotIn("claudeFable", config)
        self.assertIn("ANTHROPIC_MODEL='claude-opus-5-5'", env)
        rules = (bridge_mod.TEMPLATES / "global-CLAUDE.md").read_text()
        for policy in (rules, (ROOT / "docs/multi-agent.md").read_text(), (bridge_mod.TEMPLATES / "README.md").read_text()):
            self.assertNotIn("所有项目的默认调度器", policy)
            for phrase in ("每个走调度器的 Claude 主窗口（聊天会话）各自运行独立的调度器实例",
                           "自己的会话、规则文件、状态台账、监视列表和收件箱", "不同窗口不共享调度器或子任务",
                           "不得派发、继续或跟踪其他窗口的任务", "换调度器按实例独立进行，只使用本窗口的交接摘要",
                           # User 2026-12-20: ordered scheduler chain with per-entry reserves.
                           "调度器有序清单", "每轮选额度高于自身预留线的第一项",
                           "| 1 | Gemini 4 Neon high（agy） | agy 任一额度窗口（5 小时或每周）剩余 ≤ 20% | 留给重要的多方商讨 |",
                           "| 2 | Claude Opus 5.5 high（原生 Claude Code 协调会话，`claude-opus-5-5`、effort high） | Claude 任一额度窗口剩余 ≤ 10% | 留给用户的对话窗口 |",
                           "| 3 | GPT 6.3 Astra high（codex） | Codex 任一额度窗口剩余 ≤ 5% |",
                           "高出预留线 5 个点", "全部到线时由最后一项继续调度", "team_status.scheduler", "停止新派发",
                           "save_team_handoff", "scheduler/config.json", "sched backend", "sched quota",
                           "不写代码、不做研究", "其他提供方任一窗口 ≤ 3%"):
                self.assertIn(phrase, policy)
            self.assertNotIn("Astra high 按实例独立接手", policy)
        # User 2026-12-20: new conversations do not use the scheduler unless asked.
        for policy in (rules, (ROOT / "docs/multi-agent.md").read_text()):
            for phrase in ("**默认不用调度器**（用户 2026-12-20）", "调度器流程中只有调度器派发任务"):
                self.assertIn(phrase, policy)
        self.assertEqual(config.get("scheduler"), "./scheduler/config.json")
        chain = json.loads((bridge_mod.TEMPLATES / "scheduler/config.json").read_text())
        self.assertEqual([(e["name"], e["reserve"], e["quota"]["provider"]) for e in chain["schedulers"]],
                         [("neon", 20, "antigravity"), ("opus", 10, "claude"), ("astra", 5, "codex")])
        self.assertEqual(chain["hysteresis"], 5)
        self.assertEqual(chain["schedulers"][1]["route"],
                         {"agents": ["claude"], "models": {"claude": "claude-opus-5-5"}, "reasoningEffort": {"claude": "high"}})
        # One shape for every entry: the same keys, nothing special-cased by name.
        shape = {"name", "label", "reserve", "reserve_reason", "quota", "route", "command", "resume", "output",
                 "fields", "cached", "rotate", "session_file"}
        for entry in chain["schedulers"]:
            self.assertLessEqual(shape, set(entry), entry["name"])
        rust = ("所有 Rust 编译（build/test/check/clippy，任何仓库、任何 target 包括 wasm32）一律经 `~/workspace/vera-tools/cargo_run`（vera20k）"
                "或 `cargo_run --slot-only --`（其他仓库）；不得直接调用 cargo/rustc 编译，不得设 VERA20K_BUILD_SLOTS=1 或很短的 --wait-seconds；"
                "优先级按 README 分级（1 上游 PR 验证、2 用户在等/关键路径、3 常规、4 测量批次、5 诊断）。")
        for policy in (rules, (ROOT / "docs/multi-agent.md").read_text()):
            self.assertIn("## Rust 编译（用户 2026-12-20）\n\n" + rust, policy)
            for phrase in ("等待分级与停放", "这类等待不算 blocked，不交接", "只有长等待或无上限的等待才停放",
                           "`wakeReason`", "熔断：连续两次 blocked 交接且无提交", "`resetBreaker: true`"):
                self.assertIn(phrase, policy)
        # User 2026-12-02 / 12-20 (repeatedly): CPU work in parallel, with par-run and the par-audit check.
        brief = (bridge_mod.TEMPLATES / "scheduler/BRIEF.md").read_text()
        for policy in (rules, (ROOT / "docs/multi-agent.md").read_text()):
            self.assertIn("## CPU 并行（用户多次强调）", policy)
            for phrase in ("一次全部提交给 `sim_run`", "测试分组、探针和负载梯度各档同时跑", "用满空闲的 cargo_run 名额",
                           "只有真实的数据依赖才串行，并在汇报里写明原因", "总墙钟时间、任务数、峰值和平均并发度",
                           "`par-run -f jobs.txt`", "`par-audit <协作 ID>`", "SERIAL 的结果不按原样验收",
                           "Rust 编译、CPU 并行规则在任何派发"):
                self.assertIn(phrase, policy)
        for phrase in ("CPU 并行（用户多次强调）", "`PAR-AUDIT:`", "结果不按原样验收", 'wakeReason 写 "par-audit SERIAL"',
                       "LEDGER.md 记下", "par-run"):
            self.assertIn(phrase, brief)
        self.assertNotIn("顾问和审阅", rules)
        self.assertNotIn("Codex Sol", rules)
        self.assertNotIn("claude-fable", rules)
        self.assertIn("`allowClaudeFable` 一律为 `false`", rules)
        self.assertIn("禁用本地 worker", rules)
        self.assertIn("不得递归调用 llm-collab", rules)
        self.assertIn('reasoningEffort:{codex:"medium"}', rules)
        self.assertIn('models:{claude:"claude-sonnet-5-5"}', rules)
        self.assertIn('reasoningEffort:{codex:"high",claude:"high"}', rules)
        self.assertIn('models:{antigravity:"gemini-4-neon-high"}', rules)

    def test_shell_syntax(self):
        for name in ("mcp", "codex-select"):
            subprocess.run(["sh", "-n", str(bridge_mod.TEMPLATES / name)], check=True)

    def test_codex_select_prefers_daemon_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            cask = base / "Caskroom/codex/9.8.7/bin"
            cask.mkdir(parents=True)
            (cask / "codex").write_text("#!/bin/sh\necho cask\n")
            (cask / "codex").chmod(0o755)
            (base / "bin").mkdir()
            (base / "bin/codex").symlink_to(cask / "codex")
            daemon = base / "home/.codex/packages/app-server-daemon/releases/9.8.7-test-arch/bin"

            def run(**extra):
                env = {"PATH": f"{base / 'bin'}:/usr/bin:/bin", "HOME": str(base / "home"), **extra}
                return subprocess.run(["sh", str(bridge_mod.TEMPLATES / "codex-select")], env=env, check=True,
                                      capture_output=True, text=True).stdout.strip()

            self.assertEqual(run(), "cask")
            # The daemon auto-updated past the Homebrew version and pruned the same-version copy: newest release.
            releases = base / "home/.codex/packages/app-server-daemon/releases"
            for name in ("9.9.0-test-arch", "9.10.0-test-arch"):
                (releases / name / "bin").mkdir(parents=True)
                (releases / name / "bin/codex").write_text(f"#!/bin/sh\necho {name}\n")
                (releases / name / "bin/codex").chmod(0o755)
            self.assertEqual(run(), "9.10.0-test-arch")
            # The daemon's current release wins over the newest directory.
            (releases.parent / "current").symlink_to(releases / "9.9.0-test-arch")
            self.assertEqual(run(), "9.9.0-test-arch")
            # A same-version copy still wins over both.
            daemon.mkdir(parents=True)
            (daemon / "codex").write_text("#!/bin/sh\necho daemon\n")
            (daemon / "codex").chmod(0o755)
            self.assertEqual(run(), "daemon")
            self.assertEqual(run(LLM_COLLAB_CODEX_BIN=str(cask / "codex")), "cask")
            # No codex on PATH: the daemon copy is still used.
            (base / "bin/codex").unlink()
            self.assertEqual(run(), "9.9.0-test-arch")


class InstallAgentsCliTests(unittest.TestCase):
    def test_home_override_without_bridge(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            command = [sys.executable, str(ROOT / "tools/install_agents.py"), "--home", str(home), "--no-bridge"]
            self.assertEqual(subprocess.run(command + ["--dry-run"], capture_output=True).returncode, 0)
            self.assertEqual(list(home.iterdir()), [])
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertTrue((home / ".claude/CLAUDE.md").is_file())
            self.assertTrue((home / "llm-serving/platform/agent-bridge/local-worker").is_symlink())
            for name in ("par-run", "par-audit"):
                self.assertEqual((home / ".local/bin" / name).resolve(), ROOT / "platform/agent-bridge/bin" / name)
            self.assertEqual(subprocess.run(command + ["--check"], capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
