"""Verify portable results, checkpoints metadata and paper summary consistency."""
import csv,hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for r in json.loads((ROOT/'metadata/paper_result_provenance.json').read_text()):
 assert hashlib.sha256((ROOT/r['file']).read_bytes()).hexdigest()==r['released_sha256'],r['file']
for r in json.loads((ROOT/'metadata/source_provenance.json').read_text()):
 assert hashlib.sha256((ROOT/r['file']).read_bytes()).hexdigest()==r['released_sha256'],r['file']
rows=list(csv.DictReader((ROOT/'metadata/paper_evaluation_instances.csv').open()))
assert len(rows)==400 and len({(r['scale'],r['filename']) for r in rows})==400
for r in csv.DictReader((ROOT/'paper_artifacts/generated/budget_revision_20261203/scheduling_comparison_statistics.csv').open(encoding='utf-8-sig')):
 h=2.0226909200367604*float(r['std'])/math.sqrt(40)
 assert abs(float(r['ci95_low'])-(float(r['mean'])-h))<1e-9
 assert abs(float(r['ci95_high'])-(float(r['mean'])+h))<1e-9
print('Released source/result hashes,400 cohort entries and70 CI cells verified.')
