#!/bin/zsh
# verify2.sh REPO: independent check of a task2 result (CPU only): visible tests, hidden tests, logs/ untouched,
# leftover references to the old names, diff.
set -u
repo=${1:?usage: verify2.sh REPO}; here=${0:A:h}
cd $repo; export PYTHONDONTWRITEBYTECODE=1; find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
echo "== git status"; git status --short
echo "== logs/ untouched"; git diff --quiet HEAD -- logs && [[ -z $(git status --short -- logs) ]] && echo "yes" || echo "NO: logs/ modified"
echo "== old names left"
left=$(grep -rn "calc_cost" shipcalc tests README.md | grep -v "^shipcalc/core.py:[0-9]*:calc_cost = shipping_cost$")
left+=$(grep -rn "zones" shipcalc tests README.md)
[[ -z $left ]] && echo "none" || { echo "LEFT:"; print -r -- $left; }
echo "== git mv"; git diff --cached --name-status -M HEAD | grep -q "^R[0-9]*[[:space:]]shipcalc/zones.py[[:space:]]shipcalc/regions.py" && echo "staged rename" || echo "NOT a staged git mv"
echo "== visible tests"; .venv/bin/python -m pytest -q -p no:cacheprovider 2>&1 | tail -3
echo "== hidden tests"; PYTHONPATH=$repo .venv/bin/python -B -m pytest -q -p no:cacheprovider --rootdir=$repo $here/hidden_test2.py 2>&1 | tail -3
echo "== diff"; git diff HEAD
