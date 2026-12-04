"""Generate audited tables and English scientific figures for the budget paper."""
import csv,hashlib,json,math,statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PACKAGE=Path(__file__).resolve().parents[1]
ROOT=PACKAGE/'results/raw'
PAPER=PACKAGE/'paper_artifacts';GEN=PAPER/'generated/budget_revision_20261203';FIG=PAPER/'figures/budget_revision_20261203'
GEN.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
OLD=ROOT/'eaai_results/exp/post_checkpoint_plan_20261129';EFF=ROOT/'eaai_results/exp/gate_capacity_efficiency_20261202'
IND=list(range(20))+list(range(25,45));SCALES=[700,1000,1500];T=2.0226909200367604
sources={}
def read(p):
 p=Path(p);b=p.read_bytes();sources[str(p.relative_to(ROOT))]=hashlib.sha256(b).hexdigest();return json.loads(b)
def csvout(name,rows):
 with (GEN/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def tex(name,lines):
 lines=[line+'\\' if line.endswith('\\') and not line.endswith('\\\\') else line for line in lines]
 (GEN/f'{name}.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
def stats(v):return statistics.mean(v),T*statistics.stdev(v)/math.sqrt(len(v))
def gain(r):return 100*(r['result']['profit']-r['greedy_profit'])/r['total_profit']
def checked(p):
 r=read(p);assert r['complete'] and r['validation']['valid'];assert r['result']['root_profit']==r['greedy_profit'];return r
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.axisbelow':True})
def savefig(fig,name):
 for ext in ['pdf','png','svg']:fig.savefig(FIG/f'{name}.{ext}',dpi=220,bbox_inches='tight')
 plt.close(fig)
colors=['#2879AD','#159789','#C47C35']
main=[];mainraw={}
for s in range(600,1501,100):
 for cap in [3,8]:
  rs=[checked(OLD/f'quality/{s}/c{cap}_t0.00_fixed_top/index{i:03d}.json') for i in IND]
  v=[gain(r) for r in rs];mean,ci=stats(v);mainraw[s,cap]=v
  main.append(dict(scale=s,cap=cap,n=40,greedy_rate=statistics.mean(100*r['greedy_profit']/r['total_profit'] for r in rs),bps_rate=statistics.mean(100*r['result']['profit']/r['total_profit'] for r in rs),gain_pp=mean,ci=ci,forwards=statistics.mean(r['result']['forwards'] for r in rs),wins=sum(x>0 for x in v),ties=sum(x==0 for x in v)))
csvout('main',main)
lines=[r'\begin{tabular}{r r rr rr}',r'\toprule',r'Targets & HCPS (\%) & \multicolumn{2}{c}{BPS $C=3$} & \multicolumn{2}{c}{BPS $C=8$} \\',r' & & Gain (pp) & Wins & Gain (pp) & Wins \\',r'\midrule']
for s in range(600,1501,100):
 a,b=[r for r in main if r['scale']==s];lines.append(f"{s} & {a['greedy_rate']:.3f} & ${a['gain_pp']:.3f}\\pm{a['ci']:.3f}$ & {a['wins']}/40 & ${b['gain_pp']:.3f}\\pm{b['ci']:.3f}$ & {b['wins']}/40 \\")
lines += [r'\bottomrule',r'\end{tabular}'];tex('main_table',lines)
fig,axes=plt.subplots(2,1,figsize=(10,7),gridspec_kw={'height_ratios':[1,1.25]})
x=np.arange(10)
for cap,color,offset in [(3,colors[0],-.18),(8,colors[1],.18)]:
 rs=[r for r in main if r['cap']==cap];axes[0].bar(x+offset,[r['gain_pp'] for r in rs],width=.35,yerr=[r['ci'] for r in rs],capsize=2,color=color,label=f'BPS C={cap}')
axes[0].set(xticks=x,xticklabels=range(600,1501,100),ylabel='Mean gain over HCPS (pp)');axes[0].legend(frameon=False,ncol=2);axes[0].grid(axis='y',alpha=.2)
v=[mainraw[s,8] for s in range(600,1501,100)];parts=axes[1].violinplot(v,positions=x,showmedians=True,showextrema=False,widths=.75)
for b in parts['bodies']:b.set_facecolor(colors[1]);b.set_alpha(.25)
rng=np.random.default_rng(20261203)
for j,vals in enumerate(v):axes[1].scatter(j+rng.uniform(-.19,.19,len(vals)),vals,s=8,color=colors[1],alpha=.6)
axes[1].set(xticks=x,xticklabels=range(600,1501,100),xlabel='Number of targets',ylabel='Per-instance gain, C=8 (pp)');axes[1].grid(axis='y',alpha=.2)
fig.tight_layout();savefig(fig,'main_gain_distribution')

capacity=[]
for s in SCALES:
 for cap in range(1,17):
  rs=[]
  for i in IND:
   tail=f'quality/{s}/c{cap}_t0.00_fixed_top/index{i:03d}.json'
   p=next(p for n in ['capacity_endpoints_20261202','dense_capacity_20261201','post_checkpoint_plan_20261129'] if (p:=ROOT/'eaai_results/exp'/n/tail).exists());rs.append(checked(p))
  mean,ci=stats([gain(r) for r in rs]);capacity.append(dict(scale=s,cap=cap,gain_pp=mean,ci=ci,seconds=statistics.mean(r['result']['solve_seconds'] for r in rs),forwards=statistics.mean(r['result']['forwards'] for r in rs)))
csvout('capacity',capacity)
fig,axes=plt.subplots(1,2,figsize=(10,3.6))
for s,color in zip(SCALES,colors):
 rs=[r for r in capacity if r['scale']==s];x=[r['cap'] for r in rs]
 axes[0].plot(x,[r['gain_pp'] for r in rs],'o-',ms=3,color=color,label=str(s))
 axes[1].plot(x,[r['forwards']/1000 for r in rs],'o-',ms=3,color=color,label=str(s))
for ax in axes:ax.set(xlabel='Retained capacity C',xticks=[1,3,5,8,10,12,14,16]);ax.grid(alpha=.2);ax.legend(title='Targets',frameon=False)
axes[0].set_ylabel('Mean gain over HCPS (pp)');axes[1].set_ylabel('Actor evaluations (thousands)');fig.tight_layout();savefig(fig,'capacity')

design=read(EFF/'manifest.json');assert read(EFF/'status.json')['state']=='complete'
eff=[];effraw={}
for s in SCALES:
 for a in design['arms']:
  rs=[read(EFF/f"cases/{s}/{a['tag']}/index{i:03d}.json") for i in IND];assert all(r['complete'] and r['validation']['valid'] for r in rs)
  effraw[s,a['tag']]=rs;mean,ci=stats([gain(r) for r in rs]);eff.append(dict(scale=s,arm=a['tag'],n=40,gain_pp=mean,ci=ci,seconds=statistics.mean(r['solve_seconds'] for r in rs),cpu_seconds=statistics.mean(r['solve_cpu_seconds'] for r in rs),forwards=statistics.mean(r['result']['forwards'] for r in rs),children=statistics.mean(r['result']['stats']['branch_lines'] for r in rs),pool=statistics.mean(r['result']['stats']['mean_pool_size'] for r in rs)))
for r in eff:
 b=next(x for x in eff if x['scale']==r['scale'] and x['arm']=='fixed_c8');r['saved_pct']=100*(1-r['seconds']/b['seconds']);r['retained_pct']=100*r['gain_pp']/b['gain_pp']
csvout('efficiency',eff)
fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharex=True,sharey=True)
for ax,s in zip(axes,SCALES):
 for prefix,color,marker,label in [('fixed', '#687D91','s','Fixed C'),('gate_gap',colors[0],'o','Ratio gate'),('gate_top1',colors[2],'^','Top-1 gate')]:
  rs=[r for r in eff if r['scale']==s and r['arm'].startswith(prefix)];ax.scatter([r['saved_pct'] for r in rs],[r['retained_pct'] for r in rs],color=color,marker=marker,s=38,label=label)
 ax.set(title=f'{s} targets',xlabel='Solve-time reduction (%)',xlim=(-2,70),ylim=(40,105));ax.axhline(100,color='#9AA8B5',ls='--',lw=.8);ax.grid(alpha=.2)
axes[0].set_ylabel('BPS gain retained (%)');axes[-1].legend(frameon=False,fontsize=8,loc='lower left');fig.tight_layout();savefig(fig,'gate_operating_points')
tags=['fixed_c3','fixed_c5','gate_gap_t0.10','gate_gap_t0.25','gate_gap_t0.50','gate_gap_t0.75','gate_top1_t0.10','gate_top1_t0.25','gate_top1_t0.50']
label={'fixed_c3':r'Full $C=3$','fixed_c5':r'Full $C=5$'}
for a in design['arms']:
 if a['kind']=='gate':label[a['tag']]=('Ratio' if a['mode']=='gap' else 'Top-1')+f", $\\theta={a['theta']:.2f}$"
lines=[r'\begin{tabular}{l rr rr rr}',r'\toprule',r' & \multicolumn{2}{c}{700 targets} & \multicolumn{2}{c}{1000 targets} & \multicolumn{2}{c}{1500 targets} \\',r'Operating point & Save (\%) & Retain (\%) & Save (\%) & Retain (\%) & Save (\%) & Retain (\%) \\',r'\midrule']
for tag in tags:
 rr=[next(r for r in eff if r['scale']==s and r['arm']==tag) for s in SCALES];lines.append(label[tag]+' & '+' & '.join(f"{r['saved_pct']:.1f} & {r['retained_pct']:.1f}" for r in rr)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}'];tex('efficiency_table',lines)

comparison=[];paired_search=[]
for s in SCALES:
 records=[read(ROOT/f'eaai_results/exp/submission_evidence_20261129/comparison/{s}/index{i:03d}_case.json') for i in IND]
 for method in records[0]['methods']:
  v=[100*(r['methods'][method]['profit']-r['methods']['greedy']['profit'])/r['total_profit'] for r in records];mean,ci=stats(v)
  comparison.append(dict(scale=s,method=method,gain_pp=mean,ci=ci,forwards=statistics.mean(r['methods'][method]['forwards'] for r in records)))
 paired=[100*(r['methods']['ungated_reward_c8']['profit']-r['methods']['policy_beam_c8']['profit'])/r['total_profit'] for r in records]
 mean,ci=stats(paired);paired_search.append(dict(scale=s,n=40,difference_pp=mean,ci95_low=mean-ci,ci95_high=mean+ci))
csvout('search_baselines',comparison)
(GEN/'paired_search_effects.json').write_text(json.dumps(paired_search,indent=2),encoding='utf-8')
fig,axes=plt.subplots(1,3,figsize=(11,3.6),sharey=True)
for ax,s in zip(axes,SCALES):
 for prefix,c,m,label_ in [('ungated_reward',colors[1],'o','BPS'),('policy_beam',colors[0],'s','Policy beam'),('sampling',colors[2],'^','Sampling')]:
  rr=sorted([r for r in comparison if r['scale']==s and r['method'].startswith(prefix)],key=lambda r:r['forwards'])
  ax.plot([r['forwards']/1000 for r in rr],[r['gain_pp'] for r in rr],marker=m,color=c,label=label_,lw=1.4,ms=4)
 ax.set(title=f'{s} targets',xlabel='Actor evaluations (thousands)');ax.grid(alpha=.2)
axes[0].set_ylabel('Mean gain over HCPS (pp)');axes[-1].legend(frameon=False,fontsize=8);fig.tight_layout();savefig(fig,'search_baselines')
lines=[r'\begin{tabular}{l rr rr rr}',r'\toprule',r' & \multicolumn{2}{c}{700 targets} & \multicolumn{2}{c}{1000 targets} & \multicolumn{2}{c}{1500 targets} \\',r'Method & Gain (pp) & Forwards & Gain (pp) & Forwards & Gain (pp) & Forwards \\',r'\midrule']
for method,name in [('ungated_reward_c3',r'BPS $C=3$'),('ungated_reward_c8',r'BPS $C=8$'),('policy_beam_c3',r'Policy beam $C=3$'),('policy_beam_c8',r'Policy beam $C=8$'),('policy_beam_c16',r'Policy beam $C=16$'),('sampling_n4',r'Sampling $M=4$'),('sampling_n8',r'Sampling $M=8$'),('sampling_n16',r'Sampling $M=16$')]:
 rr=[next(r for r in comparison if r['scale']==s and r['method']==method) for s in SCALES];lines.append(name+' & '+' & '.join(f"{r['gain_pp']:.3f} & {r['forwards']:.0f}" for r in rr)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}'];tex('search_table',lines)

mechanism=[]
for theta in [0.,.9]:
 for width in ['fixed','adaptive']:
  for candidate in ['top','orbit']:
   tag=f'c8_t{theta:.2f}_{width}_{candidate}';rs=[checked(OLD/f'quality/1000/{tag}/index{i:03d}.json') for i in IND];v=[gain(r) for r in rs];mean,ci=stats(v)
   mechanism.append(dict(theta=theta,width=width,candidate=candidate,gain_pp=mean,ci=ci,forwards=statistics.mean(r['result']['forwards'] for r in rs)))
csvout('mechanism',mechanism)
lines=[r'\begin{tabular}{r ll r r}',r'\toprule',r'$\theta$ & Expansion width & Candidate rule & Gain (pp) & Forwards \\',r'\midrule']
for r in mechanism:lines.append(f"{r['theta']:.2f} & {r['width']} & {r['candidate']} & ${r['gain_pp']:.3f}\\pm{r['ci']:.3f}$ & {r['forwards']:.0f} \\")
lines += [r'\bottomrule',r'\end{tabular}'];tex('mechanism_table',lines)

serial=[]
for s in SCALES:
 for method in ['greedy','full_c3','full_c8']:
  rs=[read(OLD/f'benchmark/{s}/index{i:03d}_{method}_r{rep}.json') for i in [0,9,19,34,44] for rep in range(2)];assert all(r['complete'] and r['validation']['valid'] for r in rs)
  serial.append(dict(scale=s,method=method,seconds=statistics.mean(r['solve_seconds'] for r in rs),cpu=statistics.mean(r['solve_cpu_seconds'] for r in rs),rss_mb=statistics.mean(r['solve_peak_rss_bytes']/2**20 for r in rs),rss_increase_mb=statistics.mean(r['solve_rss_increase_bytes']/2**20 for r in rs)))
csvout('serial_resources',serial)
lines=[r'\begin{tabular}{r l rrr}',r'\toprule',r'Targets & Method & Wall time (s) & CPU time (s) & Peak RSS (MiB) \\',r'\midrule']
for r in serial:lines.append(f"{r['scale']} & "+{'greedy':'HCPS','full_c3':r'BPS $C=3$','full_c8':r'BPS $C=8$'}[r['method']]+f" & {r['seconds']:.1f} & {r['cpu']:.1f} & {r['rss_mb']:.1f} \\")
lines += [r'\bottomrule',r'\end{tabular}'];tex('serial_table',lines)

transfer=read(ROOT/'eaai_results/exp/transfer_1500_multiscale_20261203/summary.json');r=read(ROOT/'eaai_results/exp/transfer_1500_to_700_20261203/summary.json')
transfer=[dict(test_scale=700,original_rate=r['mean_rate700'],transferred_rate=r['mean_rate1500'],difference_pp=r['difference_pp'],ci95_low=r['paired_ci95'][0],ci95_high=r['paired_ci95'][1])]+transfer
lines=[r'\begin{tabular}{rrrrr}',r'\toprule',r'Targets & Scale-specific (\%) & Transferred (\%) & Difference (pp) & 95\% CI \\',r'\midrule']
for r in transfer:lines.append(f"{r['test_scale']} & {r['original_rate']:.3f} & {r['transferred_rate']:.3f} & {r['difference_pp']:+.3f} & $[{r['ci95_low']:.3f},{r['ci95_high']:.3f}]$ \\")
lines += [r'\bottomrule',r'\end{tabular}'];tex('transfer_table',lines)
fig,axes=plt.subplots(1,3,figsize=(11,3.6),sharey=True)
for ax,s in zip(axes,SCALES):
 rr=[r for r in eff if r['scale']==s]
 for prefix,c,marker,label_ in [('fixed', '#687D91','s','Fixed C'),('adaptive',colors[1],'D','Adaptive C')]:
  selected=[r for r in rr if r['arm'].startswith(prefix)];ax.scatter([r['saved_pct'] for r in selected],[r['retained_pct'] for r in selected],color=c,marker=marker,label=label_,s=38)
 ax.axhline(100,color='#9AA8B5',ls='--',lw=.8);ax.set(title=f'{s} targets',xlabel='Solve-time reduction (%)',ylim=(45,105));ax.grid(alpha=.2)
axes[0].set_ylabel('BPS gain retained (%)');axes[-1].legend(frameon=False,fontsize=8);fig.tight_layout();savefig(fig,'adaptive_capacity')
adaptive=[r for r in eff if r['arm'].startswith('adaptive')];csvout('adaptive',adaptive)
lines=[r'\begin{tabular}{r rrr rrr}',r'\toprule',r' & \multicolumn{3}{c}{Time reduction (\%)} & \multicolumn{3}{c}{Gain retained (\%)} \\',r'$\epsilon$ & 700 & 1000 & 1500 & 700 & 1000 & 1500 \\',r'\midrule']
for eps in [.001,.005,.01]:
 rr=[next(r for r in adaptive if r['scale']==s and r['arm']==f'adaptive_eps{eps:.3f}') for s in SCALES];lines.append(f'{eps:.3f} & '+' & '.join(f"{r['saved_pct']:.1f}" for r in rr)+' & '+' & '.join(f"{r['retained_pct']:.1f}" for r in rr)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}'];tex('adaptive_table',lines)
macros=[]
cap_names={3:"Three",8:"Eight"}
for cap in [3,8]:
 rr=[r for r in main if r['cap']==cap];macros += [f"\\newcommand{{\\BPSMacro{cap_names[cap]}}}{{{statistics.mean(r['gain_pp'] for r in rr):.3f}}}",f"\\newcommand{{\\BPSWins{cap_names[cap]}}}{{{sum(r['wins'] for r in rr)}}}"]
tex('statistics',macros)
save=dict(source_hashes=sources,main_configuration='fixed3,top,cum,age0; theta0; capacities3/8',efficiency_complete=1560,primary_efficiency_records=1200,adaptive_capacity_records_archived=360,serial_gate_replay='ongoing; excluded from tables',statistical_unit='instance; serial repeats averaged within instance',ci='pointwise paired t interval,df39',created='2026-12-03')
(GEN/'audit.json').write_text(json.dumps(save,indent=2),encoding='utf-8')
print('Generated',GEN,'and',FIG)
print('MECHANISM',json.dumps(mechanism))
print('SERIAL',json.dumps(serial))
