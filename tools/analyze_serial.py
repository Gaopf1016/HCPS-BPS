"""Audit completed serial replay and generate final manuscript evidence."""
import csv,hashlib,json,math,statistics
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[1]
ROOT=PACKAGE/'results/raw';P=PACKAGE/'paper_artifacts'
S=ROOT/'eaai_results/exp/efficiency_serial_followup_20261202'
E=ROOT/'eaai_results/exp/gate_capacity_efficiency_20261202'
OUT=P/'generated/serial_final_20261206';OUT.mkdir(exist_ok=True)
def main():
 rows=list(csv.DictReader((S/'serial_runs.csv').open(encoding='utf-8-sig')))
 assert json.loads((S/'status.json').read_text())['state']=='complete'
 assert len(rows)==390 and len({(r['scale'],r['index'],r['repeat'],r['arm']) for r in rows})==390
 source_hashes={};cells={}
 for r in rows:
  scale=int(r['scale']);idx=int(r['index']);rep=int(r['repeat']);arm=r['arm']
  assert r['replay_matched']=='True'
  path=S/f'cases/{scale}/{arm}/index{idx:03d}_r{rep}.json'
  payload=path.read_bytes();d=json.loads(payload)
  assert d['complete'] and d['validation']['valid']
  original=json.loads((E/f'cases/{scale}/{arm}/index{idx:03d}.json').read_text())
  assert d['result']['profit']==original['result']['profit']
  assert d['result']['forwards']==original['result']['forwards']
  assert d['input_sha256']==original['input_sha256'] and d['checkpoint_sha256']==original['checkpoint_sha256']
  source_hashes[str(path.relative_to(ROOT))]=hashlib.sha256(payload).hexdigest()
  cells[scale,idx,rep,arm]=r
 arms=sorted({r['arm'] for r in rows});indices=[0,9,19,34,44]
 summary=[]
 for s in [700,1000,1500]:
  def values(arm,key):
   return [statistics.mean(float(cells[s,i,k,arm][key]) for k in [0,1]) for i in indices]
  base=values('fixed_c8','wall_seconds');basecpu=values('fixed_c8','cpu_seconds')
  for arm in arms:
   v=values(arm,'wall_seconds');cpu=values(arm,'cpu_seconds')
   ratio=statistics.mean(v)/statistics.mean(base)
   influence=[(a-ratio*b)/statistics.mean(base) for a,b in zip(v,base)]
   half=100*2.7764451051977987*statistics.stdev(influence)/math.sqrt(5)
   subset=[json.loads((E/f'cases/{s}/{arm}/index{i:03d}.json').read_text()) for i in indices]
   original_mean=statistics.mean(x['solve_seconds'] for x in subset)
   summary.append(dict(scale=s,arm=arm,n_instances=5,repeats=2,wall_seconds=statistics.mean(v),cpu_seconds=statistics.mean(cpu),rss_mib=statistics.mean(values(arm,'peak_rss_bytes'))/2**20,save_pct=100*(1-ratio),save_ci95_low=100*(1-ratio)-half,save_ci95_high=100*(1-ratio)+half,cpu_save_pct=100*(1-statistics.mean(cpu)/statistics.mean(basecpu)),same_subset_parallel_seconds=original_mean,serial_to_parallel_ratio=statistics.mean(v)/original_mean))
 with (OUT/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 tags=['fixed_c3','fixed_c5','fixed_c8','gate_gap_t0.10','gate_gap_t0.25','gate_gap_t0.50','gate_gap_t0.75','gate_top1_t0.10','gate_top1_t0.25','gate_top1_t0.50']
 labels={'fixed_c3':r'Full $C=3$','fixed_c5':r'Full $C=5$','fixed_c8':r'Full $C=8$'}
 for tag in tags[3:]:labels[tag]=('Ratio' if 'gap' in tag else 'Top-1')+r' $\theta='+tag.rsplit('_t',1)[1]+'$'
 lines=[r'\begin{tabular}{l rr rr rr}',r'\toprule',r' & \multicolumn{2}{c}{700 targets} & \multicolumn{2}{c}{1000 targets} & \multicolumn{2}{c}{1500 targets} \\',r'Operating point & Time (s) & Save (\%) & Time (s) & Save (\%) & Time (s) & Save (\%) \\',r'\midrule']
 for tag in tags:
  rr=[next(r for r in summary if r['scale']==s and r['arm']==tag) for s in [700,1000,1500]]
  lines.append(labels[tag]+' & '+' & '.join(f"{r['wall_seconds']:.1f} & {r['save_pct']:.1f}" for r in rr)+r' \\')
 lines.extend([r'\bottomrule',r'\end{tabular}'])
 (OUT/'serial_confirmation_table.tex').write_text('\n'.join(lines),encoding='utf-8')
 report=dict(completed_at=json.loads((S/'status.json').read_text())['time'],runs=390,quality_mismatches=0,forward_mismatches=0,schedule_failures=0,primary_paper_runs=300,additional_adaptive_runs=90,unit='five instances; two repetitions averaged within instance',interval='paired delta-method ratio-of-means t interval,df4; descriptive small-cohort interval',source_hashes=source_hashes)
 (OUT/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 for s in [700,1000,1500]:
  print(s,json.dumps([r for r in summary if r['scale']==s and r['arm'] in ['fixed_c3','fixed_c8','gate_gap_t0.10','gate_gap_t0.75','gate_top1_t0.25']]))
if __name__=='__main__':main()
