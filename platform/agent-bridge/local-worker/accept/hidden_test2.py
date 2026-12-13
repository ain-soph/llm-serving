"""Hidden checks for task2 (not shown to the worker): python -m pytest -q <this file> from the repo root."""
import json
import os
import subprocess
import sys

import shipcalc
import shipcalc.core
from shipcalc import shipping_cost

ROOT = os.getcwd()


def reference_issues():
    rows, summary = [], {}
    for name in sorted(os.listdir(os.path.join(ROOT, "logs"))):
        summary[name] = {"WARN": 0, "ERROR": 0}
        with open(os.path.join(ROOT, "logs", name)) as f:
            for i, line in enumerate(f.read().split("\n"), 1):
                parts = line.split(" ", 2)
                if len(parts) >= 2 and parts[1] in ("WARN", "ERROR"):
                    rows.append((name, i, parts[1], parts[2] if len(parts) > 2 else ""))
                    summary[name][parts[1]] += 1
    return rows, summary


def test_exports_and_alias():
    assert "shipping_cost" in shipcalc.__all__
    assert "calc_cost" not in shipcalc.__all__
    assert not hasattr(shipcalc, "calc_cost")
    assert shipcalc.core.calc_cost is shipcalc.core.shipping_cost
    assert shipping_cost(12.5, "EU") == 14.0


def test_regions_module():
    from shipcalc.regions import ZONES, zone_rate
    assert zone_rate("world") == 2.25 and ZONES["DE"] == 0.5
    assert not os.path.exists(os.path.join(ROOT, "shipcalc", "zones.py"))


def test_report_and_cli_still_work():
    from shipcalc.report import cost_table
    assert cost_table([3], "DE") == ["3\t5.50"]
    out = subprocess.run([sys.executable, "-m", "shipcalc.cli", "1", "world"], capture_output=True, text=True, cwd=ROOT)
    assert out.stdout == "zone WORLD rate 2.25\ncost 6.25 EUR\n"


def test_issues_tsv():
    rows, _ = reference_issues()
    with open(os.path.join(ROOT, "reports", "issues.tsv")) as f:
        got = f.read().rstrip("\n").split("\n")
    assert got[0] == "file\tline\tlevel\tmessage"
    assert got[1:] == [f"{a}\t{b}\t{c}\t{d}" for a, b, c, d in rows]


def test_summary_json():
    _, summary = reference_issues()
    with open(os.path.join(ROOT, "reports", "summary.json")) as f:
        assert json.load(f) == summary


def test_cli_output_file():
    with open(os.path.join(ROOT, "reports", "cli-output.txt")) as f:
        assert f.read() == "zone EU rate 0.8\ncost 14.00 EUR\n"
