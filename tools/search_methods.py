"""Frozen-policy comparison methods; imports the study's unchanged HCPS snapshot.

PLB: cumulative-log-policy beam, top-3 expansion, greedy root protected,
profit-based final selection. Sampling: independent policy rollouts plus greedy.
All counters include the greedy trajectory; all methods share HCPS transitions.
"""
import math
import numpy as np
import torch
from entity_branch_pool_v2 import BranchPoolV2, Line, clone_line_state, line_profit

REFERENCE = {'capacity': 8, 'theta': 0.0, 'w_h': 0.5, 'w_p': 0.5, 'w_r': 0.0, 'branch_width_ratio': 0.5, 'branch_min_width': 2, 'branch_max_width': 8, 'branch_mode': 'fixed', 'fixed_branch_width': 3, 'prune_mode': 'cum', 'min_life': 0, 'pool_mode': 'top', 'pool_rng_seed': 12345}

def forward(actor, features):
    with torch.inference_mode():
        p=actor(torch.as_tensor(features,dtype=torch.float32)).cpu().numpy().reshape(-1)
    if not np.all(np.isfinite(p)) or p.min()<0 or p.sum()<=0:
        raise ValueError('Invalid policy probabilities')
    return p

def schedule_rows(line):
    state=line.state
    chunks=[state.pre_matrix]+[s.time_and_quality_matrix for s in state.sat_subset_dict.values()]
    rows=[]
    for chunk in chunks:
        if chunk is not None and np.asarray(chunk).size:
            rows.extend(np.asarray(chunk).tolist())
    return rows

def greedy(problem, actor, critic):
    """Independent standalone HCPS implementation, not the BPS root."""
    state=clone_line_state(problem)
    _,profit,n=state.solve_problem_ppo(actor,critic,torch.device('cpu'),False)
    return dict(profit=float(profit),n_scheduled=int(n),forwards=int(state._last_policy_forwards),
                schedule=np.vstack([state.finial_matrix,state.pre_matrix]).tolist())

def bps(problem,actor,**overrides):
    kw=dict(REFERENCE,**overrides)
    engine=BranchPoolV2(actor,torch.device('cpu'),problem.hcps,**kw)
    winner,pool=engine.solve(problem)
    if winner is None:raise ValueError('No BPS winner')
    stats=engine.get_stats()
    return dict(profit=float(line_profit(winner)),forwards=int(stats['forwards']),
                root_profit=float(stats['root_profit']),root_survived=bool(stats['root_survived']),
                n_scheduled=len(schedule_rows(winner)),schedule=schedule_rows(winner),stats=stats)

def policy_beam(problem,actor,capacity,width=3):
    """Ordinary policy-likelihood beam with a protected greedy trajectory.

    Expand top-min(3,K) actions at every nontrivial decision, retain by sum log p.
    Completed lines compete in the beam. No heuristic fingerprint merging.
    """
    helper=BranchPoolV2(actor,torch.device('cpu'),problem.hcps,**REFERENCE)
    root=Line(clone_line_state(problem),protected=True,line_id=0)
    lines=[(root,0.)]; next_id=1; forwards=0; rounds=0
    chance=sum(problem.task_chances.values())/max(1,len(problem.task_chances))
    while any(line.alive for line,_ in lines):
        rounds+=1
        if rounds>helper._max_rounds(problem):raise RuntimeError('Beam failed to terminate')
        expanded=[]
        for line,logp in lines:
            if not line.alive:expanded.append((line,logp));continue
            features,mapping=helper._advance_line(line,chance)
            if features is None:expanded.append((line,logp));continue
            if len(features)==1:
                helper._execute_forced(line,*mapping[0]);expanded.append((line,logp));continue
            probs=forward(actor,features);forwards+=1
            argmax=int(np.argmax(probs))
            actions=[argmax]+[int(i) for i in np.argsort(-probs,kind='stable') if int(i)!=argmax][:width-1]
            children=[]
            for action in actions[1:]:
                child=line.clone_for_branch(next_id,rounds);next_id+=1;children.append((child,action))
            helper._execute_step(line,*mapping[argmax])
            expanded.append((line,logp+math.log(max(float(probs[argmax]),1e-30))))
            for child,action in children:
                helper._execute_step(child,*mapping[action])
                expanded.append((child,logp+math.log(max(float(probs[action]),1e-30))))
        protected=[item for item in expanded if item[0].protected]
        assert len(protected)==1
        remaining=sorted((item for item in expanded if not item[0].protected),key=lambda item:(-item[1],item[0].line_id))
        lines=protected+remaining[:capacity-1]
        if len(lines)>capacity:raise AssertionError('Beam capacity violation')
    winner=max((line for line,_ in lines),key=lambda line:(line_profit(line),-line.line_id))
    return dict(profit=float(line_profit(winner)),root_profit=float(line_profit(root)),
                root_survived=True,forwards=forwards,rounds=rounds,
                schedule=schedule_rows(winner),n_scheduled=len(schedule_rows(winner)))

def sampling(problem,actor,greedy_result,seed,prefixes=(4,8,16)):
    """Sample N stochastic complete schedules, in addition to one greedy run.

    Prefix outputs share exactly the first N draws and include greedy forwards.
    """
    import time
    helper=BranchPoolV2(actor,torch.device('cpu'),problem.hcps,**REFERENCE)
    chance=sum(problem.task_chances.values())/max(1,len(problem.task_chances))
    rng=np.random.default_rng(seed);forwards=int(greedy_result['forwards'])
    best=dict(greedy_result);outputs={};start=time.perf_counter()
    for sample in range(1,max(prefixes)+1):
        line=Line(clone_line_state(problem));rounds=0
        while line.alive:
            rounds+=1
            if rounds>helper._max_rounds(problem):raise RuntimeError('Sampling failed to terminate')
            features,mapping=helper._advance_line(line,chance)
            if features is None:break
            if len(features)==1:helper._execute_forced(line,*mapping[0]);continue
            probs=forward(actor,features);forwards+=1
            action=int(rng.choice(len(probs),p=probs.astype(float)/probs.sum(dtype=float)))
            helper._execute_step(line,*mapping[action])
        profit=float(line_profit(line))
        if profit>best['profit']:
            rows=schedule_rows(line);best=dict(profit=profit,schedule=rows,n_scheduled=len(rows))
        if sample in prefixes:
            outputs[str(sample)]=dict(best,forwards=forwards,root_profit=greedy_result['profit'],
                root_survived=True,sampled_rollouts=sample,sampling_seconds=time.perf_counter()-start)
    return outputs
