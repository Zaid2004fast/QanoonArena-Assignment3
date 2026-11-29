# Finishing G19 once all results are on GitHub (no GPU needed)

Run from the repository root on a laptop (Python 3.10+, `pip install -r requirements.txt pytest`).

```bash
git pull
cp course_data/corpus/*.jsonl harness/corpus/

# 1. check that every run is there: 4 versions x 3 seeds (+ 2 ablation runs)
python -m harness.summarize --group G19 --split dev           # prints the 2x2 table and the three effects

# 2. traces: unpack every bundle, then check and merge them into one file for Classroom
python scripts/import_traces.py submission/*.jsonl.gz
python -m harness.trace_export --group G19                    # must say "OK: traces are complete"

# 3. error labels: proposes 60 labelled mistakes spread over the 4 versions
python scripts/label_errors.py --group G19 --split dev --n 60 --out ERRORS_candidates.csv
#    read each row next to its trace / pred file, fix the code if needed, then:
cp ERRORS_candidates.csv ERRORS.csv

# 4. dashboard image and every report table, straight from results/
python scripts/dashboard.py --group G19 --split dev           # -> report/figures/dashboard_dev.png
python scripts/make_report_tables.py --group G19              # -> report/generated/*.tex

# 5. report PDF
cd report && pdflatex section.tex && pdflatex section.tex && cd ..

git add ERRORS.csv report results submission && git commit -m "Final results, tables, dashboard and report" && git push
```

Then fill the red TODOs in `report/section.tex` (effects sentence, two traces, contributions) and the
PENDING rows of `MODEL_CARD.md` from `results/training/G19_A2_training.json`
(adapter link: https://huggingface.co/SyedMuhammadHassan/qanoonarena-G19-A2), recompile, and submit on
Classroom: repo link, `report/section.pdf` + `report/section.tex`, the trace bundle
(`submission/G19_traces.jsonl.gz`), and `report/figures/dashboard_dev.png`.
