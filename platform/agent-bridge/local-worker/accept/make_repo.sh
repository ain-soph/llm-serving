#!/bin/zsh
# make_repo.sh DEST [FIXTURE]: fresh git copy of an acceptance fixture (default fixture/, task 1; fixture2/ for task 2)
# with a local .venv (pytest), outside the worker sandbox.
set -eu
dest=${1:?usage: make_repo.sh DEST [FIXTURE]}; fixture=${2:-${0:A:h}/fixture}
[[ ! -e $dest ]] || { echo "exists: $dest"; exit 2; }
cp -R $fixture $dest
cd $dest
# fixture2's logs are stored as logs.in/*.log.txt (the repository ignores *.log and its privacy check knows .txt);
# the task repo gets logs/*.log
if [[ -d logs.in ]]; then mkdir -p logs; for f in logs.in/*.log.txt; do mv $f logs/${${f:t}%.txt}; done; rmdir logs.in; fi
git init -q && git add -A && git -c user.name=fixture -c user.email=fixture@localhost commit -qm "fixture"
uv venv -q --python 3.12 .venv && VIRTUAL_ENV=$dest/.venv uv pip install -q pytest
echo "$dest ready ($(.venv/bin/python -m pytest --version 2>&1))"
