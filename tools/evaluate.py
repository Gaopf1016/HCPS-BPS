"""Portable CPU reproduction of paper search configurations."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/bps'))
import numpy as np
import torch
from config import EAAIConfig
from entity_PPO import PPOEntity
from entity_loader import load_problem
from entity_branch_pool_v2 import BranchPoolV2,line_profit
from entity_bps_common import uncertainty_signals
from search_methods import greedy,policy_beam,sampling,schedule_rows
from validate_schedule import validate
class Gate:
 def __init__(self,theta,mode):self.theta=theta;self.mode=mode
 def score(self,p):
  s=uncertainty_signals(p)
  v={'ratio':1-s['p_ratio'],'top1':1-s['p_top1'],'mix':.5*s['h_norm']+.5*(1-s['p_top1'])}
  return v[self.mode],s
 def accepts_score(self,x):return x>=self.theta
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data-root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
 p.add_argument('--scale',type=int,default=700);p.add_argument('--indices',type=int,nargs='+',default=[0]);p.add_argument('--paper-cohort',action='store_true')
 p.add_argument('--config',type=Path,default=ROOT/'configs/bps_reference.json')
 p.add_argument('--method',choices=['greedy','bps','policy_beam','sampling'],default='bps')
 p.add_argument('--capacity',type=int,default=8);p.add_argument('--samples',type=int,default=16)
 p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():p.error('Output exists; choose another path')
 torch.set_num_threads(1);torch.manual_seed(12345);np.random.seed(12345)
 cfg=EAAIConfig()
 model=PPOEntity(cfg.ppo.state_dim,cfg.ppo.hidden_dim,torch.device('cpu'),cfg.ppo.epochs,cfg.ppo.lr,cfg.ppo.gamma,cfg.ppo.clip_epsilon,cfg.ppo.batch_size,a.scale,cfg.run.front_window_num,hcps=cfg.hcps,n_parallel_workers=0)
 model.load_checkpoint(str(a.checkpoint),load_optimizer=False,load_history=False);model.actor.eval();model.critic.eval()
 folder=a.data_root/'test_date'/f'china_6_{a.scale}'
 names=sorted(x.name for x in folder.iterdir())
 if a.paper_cohort:
  selected=[r for r in csv.DictReader((ROOT/'metadata/paper_evaluation_instances.csv').open(encoding='utf-8')) if int(r['scale'])==a.scale]
  a.indices=[int(r['lexicographic_index']) for r in selected]
  assert [names[i] for i in a.indices]==[r['filename'] for r in selected]
 search=json.loads(a.config.read_text());mode=search.pop('gate','mix');rows=[]
 for i in a.indices:
  problem,name=load_problem(str(folder),i,cfg.run.front_window_num,cfg.hcps)
  raw=json.loads((folder/name).read_text(encoding='utf-8'));total=float(problem.cal_score())
  baseline_start=time.perf_counter()
  g=greedy(problem,model.actor,model.critic);baseline_seconds=time.perf_counter()-baseline_start
  assert validate(raw,g['schedule'],g['profit'],total)['valid']
  start=time.perf_counter()
  if a.method=='greedy':r=g
  elif a.method=='policy_beam':r=policy_beam(problem,model.actor,a.capacity)
  elif a.method=='sampling':r=sampling(problem,model.actor,g,12345,prefixes=(a.samples,))[str(a.samples)]
  else:
   engine=BranchPoolV2(model.actor,torch.device('cpu'),problem.hcps,**search);engine.gate=Gate(search['theta'],mode)
   winner,pool=engine.solve(problem);stats=engine.get_stats()
   r=dict(profit=float(line_profit(winner)),schedule=schedule_rows(winner),forwards=stats['forwards'],stats=stats)
   assert stats['root_profit']==g['profit'] and stats['root_survived']
  elapsed=baseline_seconds if a.method=='greedy' else time.perf_counter()-start
  v=validate(raw,r['schedule'],r['profit'],total);assert v['valid'],v;assert r['profit']>=g['profit']
  rows.append(dict(index=i,name=name,input_sha256=hashlib.sha256((folder/name).read_bytes()).hexdigest(),greedy_profit=g['profit'],total_profit=total,result=r,solve_seconds=elapsed,validation=v))
  print(name,g['profit'],r['profit'],flush=True)
 a.output.parent.mkdir(parents=True,exist_ok=True)
 a.output.write_text(json.dumps(dict(scale=a.scale,method=a.method,config=search,gate=mode,checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),cases=rows),indent=2))
if __name__=='__main__':main()
