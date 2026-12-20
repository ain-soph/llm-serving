"""par-run and par-audit (user 2026-12-20: 「尽量并行来利用CPU」). Synthetic ext.log / sim-jobs.log only."""
import datetime
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BIN = Path(__file__).resolve().parents[1] / "platform/agent-bridge/bin"
loader = importlib.machinery.SourceFileLoader("par_audit", str(BIN / "par-audit"))
pa = importlib.util.module_from_spec(importlib.util.spec_from_loader("par_audit", loader))
loader.exec_module(pa)

T0 = datetime.datetime(2026, 12, 20, 9, 0, 0)  # local time, like ext.log
WS = "/srv/x/workspace/repo/.bridge/writer-checkouts/task-a"


def ext_line(start_min, dur, cwd=WS, queued=0, args="-- test -p crate"):
    end = T0 + datetime.timedelta(minutes=start_min, seconds=dur)
    return (f"{end:%Y-%m-%d %H:%M:%S} pid=1 cwd={cwd} exit=0 {dur}s prio=3(env) queued={queued}s args={args}")


def sim_row(start_min, dur, cwd=WS, slot="3"):
    s = (T0 + datetime.timedelta(minutes=start_min)).astimezone()
    e = s + datetime.timedelta(seconds=dur)
    return "\t".join([s.isoformat(), e.isoformat(), "10", "9", slot, "0", cwd, "/x/sim-bench", "--map a"])


class ParAudit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.ext, self.sim = self.dir / "ext.log", self.dir / "sim-jobs.log"
        self.since = (T0 - datetime.timedelta(minutes=1)).timestamp()
        self.until = (T0 + datetime.timedelta(hours=3)).timestamp()

    def run_audit(self, ext=(), sim=None, roots=(WS,)):
        self.ext.write_text("\n".join(ext) + "\n")
        if sim is not None:
            self.sim.write_text("start_iso\tend_iso\tpid\tppid\tslot\texit\tcwd\tbinary\targs\n" + "\n".join(sim) + "\n")
        elif self.sim.exists():
            self.sim.unlink()
        return pa.audit(pa.load_jobs(self.ext, self.sim), list(roots), self.since, self.until)

    def test_serial_sims_with_idle_machine(self):
        r = self.run_audit(sim=[sim_row(i * 10, 540) for i in range(4)])
        self.assertEqual(r["verdict"], "SERIAL")
        self.assertEqual(r["serial"]["jobs"], 4)
        line = pa.verdict_line(r)
        self.assertTrue(line.startswith("SERIAL (4 jobs one at a time over 39 min, avg concurrency 1; slots idle)"), line)

    def test_task_order_fields(self):
        # 2026-12-20: ext.log gains eff=/task= (and may carry bumped-to=, gpu-yield...); sim-jobs.log gains eff, task columns.
        ext = [ext_line(i, 60, queued=5).replace(" queued=", " eff=302 task=collab:bridge-1 queued=")
               .replace(" args=", " bumped-to=2 gpu-yield-waited args=") for i in (0, 0, 0)]
        r = self.run_audit(ext=ext, sim=[sim_row(0, 600) + "\t901\tcollab:bridge-1" for _ in range(3)])
        self.assertEqual((r["overall"]["jobs"], r["overall"]["peak"]), (6, 6))

    def test_parallel_batch(self):
        r = self.run_audit(sim=[sim_row(0, 600) for _ in range(6)] + [sim_row(11, 300) for _ in range(6)])
        self.assertEqual(r["verdict"], "PARALLEL")
        self.assertEqual((r["overall"]["jobs"], r["overall"]["peak"]), (12, 6))
        self.assertEqual(r["overall"]["avg"], 6.0)
        self.assertTrue(pa.verdict_line(r).startswith("PARALLEL ok (12 jobs, peak 6, avg 6)"))

    def test_serial_is_excused_when_the_machine_was_full(self):
        others = [sim_row(0, 3600, cwd="/srv/x/other/run") for _ in range(28)]
        r = self.run_audit(sim=others + [sim_row(i * 10, 540) for i in range(4)])
        self.assertEqual(r["verdict"], "PARALLEL")
        self.assertEqual(r["kinds"]["sim"]["serial"], 0)

    def test_builds_short_queued_and_maintenance_lines(self):
        ext = [ext_line(i * 5, 200) for i in range(3)]
        self.assertEqual(self.run_audit(ext)["verdict"], "SERIAL")
        # Two serial builds are not enough; short jobs and jobs that waited for a slot never count.
        ext = [ext_line(0, 200), ext_line(5, 200), ext_line(10, 5), ext_line(15, 200, queued=30),
               ext_line(20, 0, args="--trim-cache"), ext_line(21, 0, args="--help")]
        r = self.run_audit(ext)
        self.assertEqual(r["verdict"], "PARALLEL")
        self.assertEqual(r["kinds"]["build"]["jobs"], 4)
        self.assertEqual(r["kinds"]["build"]["serial"], 2)
        # Busy build slots (4 of 5 used by others) excuse serial builds.
        busy = [ext_line(0, 1200, cwd="/srv/x/other") for _ in range(4)]
        self.assertEqual(self.run_audit(busy + [ext_line(i * 5, 200) for i in range(3)])["verdict"], "PARALLEL")

    def test_selection(self):
        repo = "/srv/x/workspace/repo"
        ext = [ext_line(0, 100, cwd=repo + "/sub"), ext_line(0, 100, cwd=WS),  # WS is another writer checkout
               ext_line(0, 100, cwd=repo + "-other"), ext_line(-120, 100, cwd=repo)]  # sibling, before the window
        r = self.run_audit(ext, roots=(repo,))
        self.assertEqual([j["cwd"] for j in r["jobs"]], [repo + "/sub"])
        self.assertEqual(self.run_audit(ext, roots=("/", str(Path.home())))["verdict"], "NO JOBS")
        self.assertIn("sim-jobs.log missing", pa.verdict_line(pa.audit_collaboration(
            {"workspace": repo, "createdAt": "2026-01-01T00:00:00Z", "status": "agreed",
             "updatedAt": "2026-01-01T01:00:00Z"}, ext_log=self.ext, sim_log=self.dir / "none.log")))

    def test_collaboration_window_run_dirs_and_suffix(self):
        data = {"workspace": WS, "createdAt": (T0 - datetime.timedelta(minutes=1)).astimezone().isoformat(),
                "updatedAt": (T0 + datetime.timedelta(hours=1)).astimezone().isoformat(), "status": "agreed",
                "handoffs": [{"artifacts": ["~/workspace/new-ai/runs/ft/x/C/checkpoint.md", "v1/summary.txt",
                                            "/srv/x/runs/top.md"]}]}
        run = str(Path.home() / "workspace/new-ai/runs/ft/x/C")
        self.assertEqual(pa.run_dirs(data), [run])
        self.ext.write_text("\n".join([ext_line(5, 100)] + [ext_line(10 + i * 4, 200, cwd=run) for i in range(3)]) + "\n")
        r = pa.audit_collaboration(data, ext_log=self.ext, sim_log=self.sim)
        self.assertEqual((r["verdict"], r["overall"]["jobs"]), ("SERIAL", 4))
        suffix = pa.ready_suffix(data, ext_log=self.ext, sim_log=self.sim)
        self.assertTrue(suffix.startswith("PAR-AUDIT: SERIAL ("), suffix)
        self.assertIn("par-audit SERIAL", suffix)
        self.assertTrue(pa.ready_suffix({"createdAt": object()}).startswith("PAR-AUDIT: "))
        # Still running: the window ends now, so a just-finished job counts.
        data["status"] = "running"
        self.assertEqual(pa.collaboration_window(data, now=123.0)[1], 123.0)

    def test_cli(self):
        state = self.dir / "state"
        state.mkdir()
        (state / "bridge-abc12345-0000.json").write_text(json.dumps(
            {"workspace": WS, "createdAt": "2026-12-20T00:00:00", "updatedAt": "2026-12-20T23:00:00", "status": "agreed"}))
        self.ext.write_text("\n".join(ext_line(i * 5, 200) for i in range(3)) + "\n")
        base = [sys.executable, str(BIN / "par-audit"), "--state-dir", str(state), "--ext-log", str(self.ext),
                "--sim-log", str(self.sim)]
        out = subprocess.run(base + ["abc12345"], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertTrue(out.stdout.startswith("SERIAL (3 jobs"), out.stdout)
        self.assertEqual(subprocess.run(base + ["bridge-abc12345", "--strict"], capture_output=True).returncode, 3)
        data = json.loads(subprocess.check_output(base + ["--workspace", WS, "--since", "2026-12-20T08:00", "--json"]))
        self.assertEqual((data["verdict"], data["kinds"]["build"]["jobs"]), ("SERIAL", 3))


class ParRun(unittest.TestCase):
    def test_runs_jobs_at_once_and_reports(self):
        with tempfile.TemporaryDirectory() as d:
            jobs = Path(d) / "jobs.txt"
            jobs.write_text("# comment\nsleep 1; echo one\n\nsleep 1; exit 3\nsleep 1\n")
            out = Path(d) / "out"
            p = subprocess.run([sys.executable, str(BIN / "par-run"), "-f", str(jobs), "-o", str(out), "--marker",
                                str(Path(d) / "done")], capture_output=True, text=True)
            self.assertEqual(p.returncode, 1)
            self.assertIn("par-run: 3 jobs, wall ", p.stdout)
            self.assertIn("peak concurrency 3", p.stdout)
            self.assertIn("failures 1 (#002 exit 3)", p.stdout)
            summary = json.loads((out / "summary.json").read_text())
            self.assertLess(summary["wall_seconds"], 2.8)  # concurrent, not 3 s in a row
            self.assertEqual((out / "001.log").read_text(), "one\n")
            self.assertEqual([(out / f"00{i}.exit").read_text() for i in (1, 2, 3)], ["0\n", "3\n", "0\n"])
            self.assertEqual((Path(d) / "done").read_text(), "1\n")
            ok = subprocess.run([sys.executable, str(BIN / "par-run"), "-q", "-j", "1", "-o", str(Path(d) / "o2"),
                                 "true", "true"], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0)
            self.assertIn("peak concurrency 1", ok.stdout)


if __name__ == "__main__":
    unittest.main()
