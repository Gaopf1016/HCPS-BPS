"""Plot matched paper search controls with the full measured BPS capacity curve."""
import csv,hashlib,json,math,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
GEN=ROOT/'paper_artifacts/generated/budget_revision_20261203'
FIG=ROOT/'paper_artifacts/figures/budget_revision_20261203'
def plot():
 cap=list(csv.DictReader((GEN/'capacity.csv').open(encoding='utf-8-sig')))
 controls=list(csv.DictReader((GEN/'search_baselines.csv').open(encoding='utf-8-sig')))
 # Confirm the two shared BPS configurations coincide before combining batches.
 for s in [700,1000,1500]:
  for c in [3,8]:
   a=next(r for r in cap if int(r['scale'])==s and int(r['cap'])==c)
   b=next(r for r in controls if int(r['scale'])==s and r['method']==f'ungated_reward_c{c}')
   for k in ['gain_pp','forwards']:assert math.isclose(float(a[k]),float(b[k]),abs_tol=1e-9)
 plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
 fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
 for ax,s in zip(axes,[700,1000,1500]):
  rows=sorted([r for r in cap if int(r['scale'])==s],key=lambda r:int(r['cap']))
  assert [int(r['cap']) for r in rows]==list(range(1,17))
  ax.plot([float(r['forwards'])/1000 for r in rows],[float(r['gain_pp']) for r in rows],'-o',color='#159789',ms=2.8,lw=1.4,label='BPS (C=1–16)',zorder=3)
  for c,offset,align in [(3,(4,-13),'left'),(8,(0,8),'center'),(16,(-4,8),'right')]:
   r=next(r for r in rows if int(r['cap'])==c);xy=(float(r['forwards'])/1000,float(r['gain_pp']))
   ax.scatter(*xy,s=27,color='#159789',edgecolor='white',linewidth=.6,zorder=4)
   ax.annotate(f'C={c}',xy,xytext=offset,textcoords='offset points',ha=align,fontsize=8,color='#087A6E')
  for prefix,color,marker,label in [('policy_beam','#2879AD','s','Policy beam (C=3, 8, 16)'),('sampling','#C47C35','^','Sampling (N=4, 8, 16)')]:
   rows=sorted([r for r in controls if int(r['scale'])==s and r['method'].startswith(prefix)],key=lambda r:float(r['forwards']))
   ax.plot([float(r['forwards'])/1000 for r in rows],[float(r['gain_pp']) for r in rows],marker=marker,color=color,ms=4,lw=1.3,label=label)
  ax.set(title=f'{s} targets',xlabel='Actor evaluations (thousands)')
  ax.grid(alpha=.2);ax.margins(x=.08,y=.12)
 axes[0].set_ylabel('Mean gain over HCPS (pp)')
 h,l=axes[0].get_legend_handles_labels()
 fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=9)
 fig.tight_layout(rect=(0,.09,1,1))
 for ext in ['pdf','png','svg']:fig.savefig(FIG/f'search_baselines.{ext}',dpi=220,bbox_inches='tight')
 plt.close(fig)
 print('Updated search comparison:16 BPS points per scale; shared cap3/8 agree exactly.')
if __name__=='__main__':plot()
