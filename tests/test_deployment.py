import importlib.util
import json
import os
import re
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import install_agents
import privacy_check


class FlashNextPrefetchTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        script = runpy.run_path(str(ROOT / "bin/flashnext-prefetch"))
        self.run_once = script["run_once"]
        self.state = script["load_state"]
        self.gib = script["GiB"]
        self.weight = root / "weights.gguf"
        self.weight.touch()
        self.model_log = root / "server.log"
        self.model_log.touch()
        self.now = 1000
        self.mem = {"strict": 10 * self.gib, "level": 95, "total": 96 * self.gib}
        self.scan = Mock(return_value=self.residency(43))
        self.read = Mock(return_value=("done", 43 * self.gib, 60))
        self.running = Mock(return_value=["embeddinggemma-2:ready"])
        self.args = SimpleNamespace(test=False, status=False)
        self.run_once.__globals__.update(
            LOG_DIR=root, STATE=root / "state.json", OFF_FILE=root / "off",
            LOCKS=root / "locks", MODEL_LOG=self.model_log,
            log=Mock(), target_files=lambda: [self.weight], running=self.running,
            gpu_lock_busy=lambda: "", transfer_busy=lambda: "", vm=lambda: self.mem,
            survey=self.scan, prefetch=self.read, still_ok=lambda args, models: "",
            time=SimpleNamespace(time=lambda: self.now),
            subprocess=SimpleNamespace(check_output=lambda *a, **kw: "test-boot"),
        )

    def residency(self, missing):
        return [{"path": self.weight, "size": 55 * self.gib, "missing": missing * self.gib}]

    def advance(self, seconds):
        self.now += seconds
        self.run_once(self.args)

    def test_retained_pages_are_topped_up_then_left_alone(self):
        self.scan.side_effect = [self.residency(43), self.residency(12), self.residency(0)]
        self.read.side_effect = [("done", 43 * self.gib, 60), ("done", 12 * self.gib, 17)]
        self.run_once(self.args)
        self.advance(12 * 3600)
        self.assertEqual(self.state()["parked"]["outcome"], "warm")
        self.assertEqual(self.read.call_count, 2)
        self.assertEqual(self.scan.call_count, 3)

    def test_ineffective_read_only_retries_when_memory_can_cover_the_gap(self):
        self.run_once(self.args)
        self.advance(24 * 3600)
        self.assertEqual(self.state()["parked"]["outcome"], "incomplete prefetch")
        self.assertEqual(self.read.call_count, 1)
        self.assertEqual(self.scan.call_count, 2)
        self.mem["strict"] = 20 * self.gib
        self.advance(3600)
        self.assertEqual(self.read.call_count, 1)
        self.mem["strict"] = 60 * self.gib
        self.advance(15)
        self.assertEqual(self.read.call_count, 2)

    def test_lifecycle_log_rearms_a_model_transition_between_polls(self):
        self.run_once(self.args)
        with self.model_log.open("a") as f:
            f.write("[INFO] <embeddinggemma-2> Health check passed\n")
        self.advance(15)
        self.assertEqual(self.read.call_count, 1)
        with self.model_log.open("a") as f:
            f.write("[INFO] <qwen3.8-flash-next> Health check passed\n")
            f.write("[INFO] <qwen3.8-flash-next> Unloading model, TTL reached\n")
        self.advance(15)
        self.advance(3600)
        self.assertEqual(self.read.call_count, 2)

    def test_aborted_pass_keeps_cooldown_even_if_model_state_changes(self):
        self.read.return_value = ("aborted: gpu-lock in use", self.gib, 1)
        self.run_once(self.args)
        self.running.return_value = []
        self.advance(299)
        self.assertEqual(self.read.call_count, 1)
        self.assertEqual(self.scan.call_count, 2)
        self.advance(1)
        self.assertEqual(self.read.call_count, 2)


class DeploymentTests(unittest.TestCase):
    def test_conf_d_commands_point_into_this_checkout(self):
        # Every script a llama-swap entry starts from ${env.LLM_SERVING} is a tracked file of this repository.
        conf = ROOT / "platform/llama-swap"
        missing = []
        for f in [conf / "config.yaml", *sorted((conf / "conf.d").glob("*.yaml"))]:
            for rel in re.findall(r"\$\{env\.LLM_SERVING\}/(\S+\.(?:py|sh))\b", f.read_text()):
                if not (ROOT / rel).is_file():
                    missing.append(f"{f.name}: {rel}")
        self.assertEqual(missing, [])

    def test_retrieval_models_are_required(self):
        # Every Qwen3 rerank / embedding directory the config points at is checked by doctor (pa1b layout).
        required = json.loads((ROOT / "models.required.json").read_text())
        for name in ("rerank.yaml", "qwen3-embedding.yaml"):
            for directory in re.findall(r"--model \$\{env\.LLM_MODELS\}/(\S+)",
                                        (ROOT / "platform/llama-swap/conf.d" / name).read_text()):
                self.assertIn(directory, required["directories"])
                if directory.startswith(("qwen3-reranker/", "qwen3-embedding/")):
                    marker = "mix.json" if Path(directory).name.startswith("mix-") else "w8a8.json"
                    self.assertIn(f"{directory}/model.safetensors", required["files"])
                    self.assertIn(f"{directory}/{marker}", required["files"])
        listed = [d for d in required["directories"] if d.startswith(("qwen3-reranker/", "qwen3-embedding/"))]
        self.assertEqual(listed, ["qwen3-reranker/mix-0.6b", "qwen3-reranker/mix-4b", "qwen3-reranker/mix-8b",
                                  "qwen3-embedding/zc-0.6b-fp16", "qwen3-embedding/zc-4b-fp16",
                                  "qwen3-embedding/mix-8b"])

    def test_speech_models_are_required(self):
        # ASR / TTS entries load stored 8-bit copies (<name>-q8); doctor checks exactly the directories they read.
        # Exceptions load a Hub checkpoint unchanged (directory = the repo's name), each with the reason it is not 8-bit
        # (precision per layer class by speed, error and space):
        unquantized = {"haas-ja-v1.0-mlx": "BF16 (the official precision), 1.2 GB; no 8-bit copy measured yet"}
        required = json.loads((ROOT / "models.required.json").read_text())
        served = []
        for name in ("asr.yaml", "tts.yaml"):
            served += re.findall(r"--(?:model|aligner) \$\{env\.LLM_MODELS\}/(\S+)",
                                 (ROOT / "platform/llama-swap/conf.d" / name).read_text())
        self.assertTrue(served)
        # the audio-analysis entry names its aligner directories only to archive-restore
        served += re.findall(r"--model (qwen3-forcedaligner\S+)",
                             (ROOT / "platform/llama-swap/conf.d/audio-analysis.yaml").read_text())
        for directory in served:
            self.assertTrue(directory.endswith("-q8") or directory in unquantized, directory)
            self.assertIn(directory, required["directories"])
        speech = ("whisper-", "qwen3-asr", "qwen3-forced", "qwen3-tts", *unquantized)
        listed = [d for d in required["directories"] if d.startswith(speech) and not re.match(r"[^/]+-q8/", d)]
        self.assertEqual(sorted(listed), sorted(set(served)))

    def test_second_batch_asr_models_are_required(self):
        # conf.d/asr-extra.yaml (2026-11-29): every model directory a command line reads is checked by doctor
        required = json.loads((ROOT / "models.required.json").read_text())
        text = (ROOT / "platform/llama-swap/conf.d/asr-extra.yaml").read_text()
        served = re.findall(r"--(?:model|punc|lid|vad) \$\{env\.LLM_MODELS\}/(\S+)", text)
        self.assertEqual(len(set(served)), 6)
        for directory in served:   # listed itself or through a subdirectory (firered-punc/chinese-lert-base)
            self.assertTrue(any(d == directory or d.startswith(directory + "/") for d in required["directories"]),
                            directory)

    def test_privacy_scanner_checks_actual_content(self):
        name = Path("sample.py")
        self.assertEqual(privacy_check.inspect_file(name, b'URL = "http://127.0.0.1:8080"'), [])
        personal_path = b"/" + b"Users" + b"/example/weights"
        self.assertIn("absolute home path", privacy_check.inspect_file(name, personal_path))
        email = b"person" + b"@" + b"example.org"
        self.assertIn("email address", privacy_check.inspect_file(name, email))
        token = b"ghp_" + b"a" * 36
        self.assertIn("credential token", privacy_check.inspect_file(name, token))
        self.assertIn("private literal", privacy_check.inspect_file(name, b"value=private-value", [b"private-value"]))
        self.assertIn("private/runtime file", privacy_check.inspect_file(Path(".local/config/machine.json"), b"{}"))

    def test_privacy_rules_for_the_production_layout(self):
        ok = privacy_check.inspect_file
        self.assertEqual(ok(Path("bin/gpu-lock"), b"#!/bin/zsh\n"), [])
        self.assertEqual(ok(Path("platform/agent-bridge/mcp"), b"#!/bin/sh\n"), [])
        self.assertEqual(ok(Path("platform/agent-bridge/llm-collab.env"), b"X=1\n"), [])
        self.assertEqual(ok(Path("clients/mcp/server.py"), b"x = 1\n"), [])
        self.assertEqual(ok(Path("services/text/strata/configs/a.json.in"), b"{}\n"), [])
        self.assertEqual(ok(Path("platform/launchd/com.local.x.plist.in"), b"<plist/>\n"), [])
        self.assertIn("private/runtime file", ok(Path("clients/mcp/compose.yaml"), b"x: 1\n"))
        self.assertIn("private/runtime file", ok(Path(".local/serving.env"), b"X=1\n"))
        self.assertIn("private/runtime file", ok(Path("platform/agent-bridge/llm-collab.local.env"), b"X=1\n"))
        self.assertIn("unexpected file type", ok(Path("bin/tool"), b"no shebang\n"))
        self.assertIn("unexpected file type", ok(Path("services/x/tool.bin.in"), b"\n"))
        self.assertEqual(ok(Path("standby/tts/indextts/Sources/main.swift"), b"import Foundation\n"), [])
        self.assertEqual(ok(Path("standby/tts/indextts/Package.resolved"), b"{}\n"), [])
        self.assertIn("unexpected file type", ok(Path("services/x/Package.resolved"), b"{}\n"))

    def test_agent_files_pass_privacy_rules(self):
        self.assertEqual(privacy_check.inspect_file(Path("platform/agent-bridge/local-worker/run"), b"#!/bin/zsh\n"), [])
        self.assertEqual(privacy_check.inspect_file(Path("platform/agent-bridge/local-worker/lib/sandbox.sb"), b"(version 1)"), [])
        self.assertIn("unexpected file type", privacy_check.inspect_file(Path("platform/agent-bridge/local-worker/blob"), b"data"))
        self.assertIn("private/runtime file", privacy_check.inspect_file(Path("platform/agent-bridge/local-worker/logs/x.json"), b"{}"))

    def test_router_source_allowlist_keeps_content_checks(self):
        name = Path("platform/agent-bridge/scheduler/gateway.mjs")
        inspect = privacy_check.inspect_file
        self.assertEqual(inspect(name, b"export {}"), [])
        self.assertIn("unexpected file type", inspect(name.with_name("local.mjs"), b"export {}"))
        self.assertIn("credential token", inspect(name, b"ghp_" + b"a" * 36))
        self.assertIn("private literal", inspect(name, b"private-value", [b"private-value"]))

    def test_claude_md_block_merges_without_overwriting(self):
        new = install_agents.block("rules v2")
        self.assertEqual(install_agents.merge(None, new), (new, "created"))
        own = "# my notes\nkeep me\n"
        text, action = install_agents.merge(own, new)
        self.assertEqual(action, "appended")
        self.assertTrue(text.startswith(own) and text.endswith(new))
        self.assertEqual(install_agents.merge(text, new), (text, "unchanged"))
        old = own + "\n" + install_agents.block("rules v1") + "tail\n"
        text, action = install_agents.merge(old, new)
        self.assertEqual((action, text), ("updated", own + "\n" + new + "tail\n"))
        with self.assertRaises(ValueError):
            install_agents.merge(install_agents.BEGIN + "\nhalf", new)

    def test_install_agents_backs_up_and_links(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            target, backups = home / ".claude/CLAUDE.md", home / "backup"
            target.parent.mkdir()
            target.write_text("personal rules\n")
            action, saved = install_agents.install_claude_md(target, backups, home)
            self.assertEqual(action, "appended")
            self.assertEqual(saved.read_text(), "personal rules\n")
            self.assertIn(install_agents.TEMPLATE.read_text().strip(), target.read_text())
            self.assertEqual(install_agents.install_claude_md(target, backups, home), ("unchanged", None))
            worker = home / "serving/local-worker"
            self.assertEqual(install_agents.link_worker(worker, check=True), "linked")
            self.assertFalse(worker.exists())
            self.assertEqual(install_agents.link_worker(worker), "linked")
            self.assertEqual(install_agents.link_worker(worker), "unchanged")
            other = home / "other"
            other.mkdir()
            self.assertEqual(install_agents.link_worker(other), "kept (existing directory)")
            # the deployment itself: the worker directory is this checkout's own
            self.assertEqual(install_agents.link_worker(install_agents.WORKER), "in place")

    def test_claude_md_old_marker_is_replaced_not_duplicated(self):
        new = install_agents.block("rules v2")
        old_block = install_agents.OLD_BEGINS[0] + "\nrules v1\n" + install_agents.END + "\n"
        text, action = install_agents.merge("mine\n\n" + old_block + "tail\n", new)
        self.assertEqual((action, text), ("updated", "mine\n\n" + new + "tail\n"))
        self.assertEqual(text.count("BEGIN llm-serving agents"), 1)
        self.assertEqual(install_agents.merge(text, new), (text, "unchanged"))

    def test_media_stays_local_and_offline_by_default(self):
        path = ROOT / "services/video/h3-video/server.py"
        spec = importlib.util.spec_from_file_location("video_wrapper", path)
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, {"H3_VIDEO_FETCH_HOSTS": "", "H3_VIDEO_SHARE_BASE": "http://127.0.0.1:8080"}):
            spec.loader.exec_module(mod)
        self.assertEqual(mod.FETCH_HOSTS, set())
        self.assertEqual(mod.FFMPEG, "ffmpeg")
        self.assertEqual(mod.FFPROBE, "ffprobe")


if __name__ == "__main__":
    unittest.main()
