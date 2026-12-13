This repository is a small Python package `shipcalc` with pytest tests, plus service logs in logs/.
Work through this checklist in order.

1. Rename the function `calc_cost` to `shipping_cost` everywhere: its definition in shipcalc/core.py, every call site
   and import in shipcalc/ and tests/, `__all__` in shipcalc/__init__.py, and the docstrings and README.md text that
   mention it. Then add, at the end of shipcalc/core.py, a backwards-compatible alias `calc_cost = shipping_cost`.
   The alias must not be imported in shipcalc/__init__.py or listed in `__all__`.
2. Rename the module shipcalc/zones.py to shipcalc/regions.py with `git mv`, and update every import of it and every
   mention of zones.py in shipcalc/, tests/ and README.md.
3. Run `.venv/bin/python -m pytest -q` and fix anything you broke until all tests pass.
4. Create the directory reports/ and write reports/issues.tsv: one row for each line of logs/*.log whose level (the
   second whitespace-separated field of the line) is exactly WARN or ERROR. Tab-separated columns: file (base name,
   e.g. api.log), line (1-based line number within that file), level, message (the rest of the line after the level
   and the single space that follows it). The first row is the header `file<TAB>line<TAB>level<TAB>message`.
   Sort the rows by file name, then by line number.
5. Write reports/summary.json: one JSON object mapping every file name in logs/ (also those without issues) to an
   object {"WARN": n, "ERROR": m} with the counts from step 4.
6. Run `.venv/bin/python -m shipcalc.cli 12.5 EU` and save its standard output to reports/cli-output.txt.

Do not edit or delete anything in logs/. Do not commit. Finish with a short report: files changed, the final pytest
summary line, and the number of rows in reports/issues.tsv.
