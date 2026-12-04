import math
import numpy as np
import torch
from entity_hcps_step import clone_problem_state, execute_decision_step, get_candidates
from entity_bps_common import ThresholdGate, select_pool_actions
from logging_setup import get_logger
_logger = get_logger(__name__)

def cliff_branch_width(probs, ratio=0.5, max_width=8, min_width=2):
    p = np.sort(np.asarray(probs, dtype=np.float64).ravel())[::-1]
    K = p.size
    if K < 2:
        return 1
    for i in range(0, K - 1):
        if p[i + 1] < ratio * p[i]:
            return int(max(min_width, min(max_width, i + 1)))
    return int(max(min_width, min(max_width, K)))

class Line:
    __slots__ = ('state', 'cum_reward', 'actions', 'alive', 'n_steps', 'parent_id', 'born_step', 'line_id', 'n_forced', 'protected', 'cum_priority')

    def __init__(self, state, cum_reward=0.0, actions=None, alive=True, n_steps=0, parent_id=None, born_step=0, line_id=0, n_forced=0, protected=False, cum_priority=0.0):
        self.state = state
        self.cum_reward = float(cum_reward)
        self.actions = list(actions) if actions else []
        self.alive = bool(alive)
        self.n_steps = int(n_steps)
        self.parent_id = parent_id
        self.born_step = int(born_step)
        self.line_id = int(line_id)
        self.n_forced = int(n_forced)
        self.protected = bool(protected)
        self.cum_priority = float(cum_priority)

    def clone_for_branch(self, line_id, born_step):
        return Line(state=clone_line_state(self.state), cum_reward=self.cum_reward, actions=list(self.actions), alive=self.alive, n_steps=self.n_steps, parent_id=self.line_id, born_step=born_step, line_id=line_id, n_forced=self.n_forced, protected=False, cum_priority=self.cum_priority)

    def fingerprint(self):
        st = self.state
        h = hash(frozenset(st.task_chances.items()))
        for sub in st.sat_subset_dict.values():
            feats = getattr(sub, 'features', None)
            if not feats:
                continue
            ids = frozenset((int(f.row11[0]) for f in feats))
            h = hash((h, len(ids), ids))
        return h

    def __repr__(self):
        return f'Line(id={self.line_id}, steps={self.n_steps}, cum_reward={self.cum_reward:.4f}, alive={self.alive})'

def line_profit(line):
    st = line.state
    total = 0.0
    pm = getattr(st, 'pre_matrix', None)
    if pm is not None and getattr(pm, 'size', 0):
        total += float(np.sum(pm[:, 7]))
    for sub in getattr(st, 'sat_subset_dict', {}).values():
        tq = getattr(sub, 'time_and_quality_matrix', None)
        if tq is not None and getattr(tq, 'size', 0):
            total += float(np.sum(tq[:, 7]))
    return total

def clone_line_state(problem):
    new = clone_problem_state(problem)
    new.pre_matrix = np.array(problem.pre_matrix, copy=True)
    new.finial_matrix = np.array(problem.finial_matrix, copy=True)
    new.has_finish_dict_in_pre = dict(problem.has_finish_dict_in_pre)
    if getattr(problem, 'absent_conflicts_task_list_set', None):
        new.absent_conflicts_task_list_set = {k: set(v) for k, v in problem.absent_conflicts_task_list_set.items()}
    else:
        new.absent_conflicts_task_list_set = {}
    new.all_per_time_resource = problem.all_per_time_resource
    return new

class Pool:

    def __init__(self, capacity=8, prune_mode='cum', gamma=0.999, min_life=0, tie_rng=None):
        self.capacity = int(capacity)
        self.prune_mode = prune_mode
        self.gamma = float(gamma)
        self.min_life = int(min_life)
        self._tie_rng = tie_rng
        self.lines = []
        self._next_id = 0
        self.n_evictions = 0
        self.n_evicted_dead = 0
        self.overflow_events = 0
        self.evict_gaps = []
        self._pending_gaps = []

    def alloc_id(self):
        i = self._next_id
        self._next_id += 1
        return i

    def add(self, line):
        self.lines.append(line)

    def __len__(self):
        return len(self.lines)

    def alive_lines(self):
        return [ln for ln in self.lines if ln.alive]

    def dead_lines(self):
        return [ln for ln in self.lines if not ln.alive]

    def score(self, line):
        if self.prune_mode == 'prio':
            return line.cum_priority
        if self.prune_mode == 'avg':
            return line.cum_reward / max(line.n_steps, 1)
        if self.prune_mode == 'disc':
            return line.cum_reward * self.gamma ** line.n_steps
        return line.cum_reward

    def enforce_capacity(self):
        evicted = []
        while len(self.lines) > self.capacity:
            self.overflow_events += 1
            victim = self._pick_victim()
            if victim is None:
                break
            self.lines.remove(victim)
            if not victim.alive:
                self.n_evicted_dead += 1
            evicted.append(victim)
            self.n_evictions += 1
        return evicted

    def _pick_victim(self):
        candidates = [ln for ln in self.lines if not ln.protected]
        if not candidates:
            return None
        by_fp = {}
        for ln in candidates:
            by_fp.setdefault(ln.fingerprint(), []).append(ln)
        for _fp, group in by_fp.items():
            if len(group) >= 2:
                return max(group, key=lambda ln: ln.line_id)
        alive = [ln for ln in candidates if ln.alive]
        eligible = [ln for ln in alive if ln.n_steps - ln.born_step >= self.min_life]
        if eligible:
            scores = sorted((self.score(ln) for ln in eligible))
            worst_score = scores[0]
            tied = [ln for ln in eligible if self.score(ln) <= worst_score + 1e-12]
            if len(tied) > 1 and self._tie_rng is not None:
                victim = self._tie_rng.choice(sorted(tied, key=lambda l: l.line_id))
            else:
                victim = tied[0]
            if len(scores) >= 2:
                self.evict_gaps.append(scores[-1] - scores[0])
            return victim
        if alive:
            scores = sorted((self.score(ln) for ln in alive))
            victim = min(alive, key=lambda ln: self.score(ln))
            return victim
        return min(candidates, key=lambda ln: (self.score(ln), ln.line_id))

    def merge_duplicates(self):
        if len(self.lines) < 2:
            return 0
        by_fp = {}
        for ln in self.lines:
            by_fp.setdefault(ln.fingerprint(), []).append(ln)
        n_merged = 0
        for _fp, group in by_fp.items():
            if len(group) < 2:
                continue
            keep = max(group, key=lambda ln: (self.score(ln), 1 if ln.protected else 0, -ln.line_id))
            for ln in group:
                if ln is keep:
                    continue
                if ln.protected:
                    continue
                self.lines.remove(ln)
                n_merged += 1
                self.n_evictions += 1
        return n_merged

    def best(self):
        if not self.lines:
            return None
        return max(self.lines, key=lambda ln: (line_profit(ln), ln.cum_reward, -ln.line_id))

class BranchPoolV2:

    def __init__(self, actor, device, hcps, capacity=8, theta=0.0, w_h=0.5, w_p=0.5, w_r=0.0, branch_width_ratio=0.5, branch_max_width=8, branch_min_width=2, branch_mode='fixed', fixed_branch_width=3, prune_mode='cum', gamma=0.999, pool_mode='top', pool_rng_seed=12345, pool_temperature=1.0, min_life=0, low_threshold=None, gate_mode='score', random_gate_prob=1.0, gate_seed=12345):
        self.actor = actor
        self.device = device
        self.hcps = hcps
        self.gate = ThresholdGate(theta=theta, w_h=w_h, w_p=w_p, w_r=w_r, low_threshold=low_threshold)
        if gate_mode not in ('score', 'random'):
            raise ValueError('gate_mode must be score or random')
        if not 0 <= random_gate_prob <= 1:
            raise ValueError('random_gate_prob must lie in [0, 1]')
        self.gate_mode = gate_mode
        self.random_gate_prob = float(random_gate_prob)
        self._gate_rng = np.random.default_rng(gate_seed)
        self.gate_decisions = []
        self.capacity = int(capacity)
        self.branch_width_ratio = float(branch_width_ratio)
        self.branch_max_width = int(branch_max_width)
        self.branch_min_width = int(branch_min_width)
        self.branch_mode = branch_mode if branch_mode in ('adaptive', 'fixed') else 'adaptive'
        self.fixed_branch_width = int(fixed_branch_width)
        self.prune_mode = prune_mode
        self.gamma = float(gamma)
        self.pool_mode = pool_mode
        self.pool_temperature = float(pool_temperature)
        self.min_life = int(min_life)
        self._rng = np.random.default_rng(pool_rng_seed) if pool_rng_seed is not None else np.random.default_rng()
        self._tie_rng = np.random.default_rng(pool_rng_seed + 1 if pool_rng_seed is not None else None)
        self.n_rounds = 0
        self.n_forwards = 0
        self.n_branch_events = 0
        self.n_branch_lines = 0
        self.n_evict_events = 0
        self.n_dead = 0
        self.x_hist = []
        self.width_hist = []
        self.pool_size_hist = []
        self.h_hist = []
        self.ptop_hist = []
        self.pratio_hist = []
        self.k_hist = []
        self.final_cum_reward = 0.0
        self.n_branch_diverged = 0
        self.n_branch_first_diff = 0
        self.n_merges = 0
        self.evict_gap_hist = []
        self.root_profit = 0.0
        self.winner_profit = 0.0
        self.profit_gain = 0.0
        self.winner_is_root = False
        self.root_survived = False
        self.line_profits = []
        self.pool_overflow_events = 0

    def get_stats(self):
        return {'rounds': self.n_rounds, 'forwards': self.n_forwards, 'branch_events': self.n_branch_events, 'branch_lines': self.n_branch_lines, 'evict_events': self.n_evict_events, 'dead_lines': self.n_dead, 'mean_x': float(np.mean(self.x_hist)) if self.x_hist else 0.0, 'mean_width': float(np.mean(self.width_hist)) if self.width_hist else 0.0, 'mean_pool_size': float(np.mean(self.pool_size_hist)) if self.pool_size_hist else 0.0, 'final_cum_reward': self.final_cum_reward, 'branch_first_diff': self.n_branch_first_diff, 'branch_first_diff_rate': self.n_branch_first_diff / self.n_branch_lines if self.n_branch_lines else 0.0, 'mean_evict_gap': float(np.mean(self.evict_gap_hist)) if self.evict_gap_hist else 0.0, 'zero_gap_evict_rate': float(np.mean([1.0 if g <= 1e-12 else 0.0 for g in self.evict_gap_hist])) if self.evict_gap_hist else 0.0, 'merges': self.n_merges, 'mean_h_norm': float(np.mean(self.h_hist)) if self.h_hist else 0.0, 'mean_p_top1': float(np.mean(self.ptop_hist)) if self.ptop_hist else 0.0, 'mean_p_ratio': float(np.mean(self.pratio_hist)) if self.pratio_hist else 0.0, 'mean_k': float(np.mean(self.k_hist)) if self.k_hist else 0.0, 'median_k': float(np.median(self.k_hist)) if self.k_hist else 0.0, 'width_p25': float(np.percentile(self.width_hist, 25)) if self.width_hist else 0.0, 'width_p50': float(np.percentile(self.width_hist, 50)) if self.width_hist else 0.0, 'width_p75': float(np.percentile(self.width_hist, 75)) if self.width_hist else 0.0, 'width_max': float(np.max(self.width_hist)) if self.width_hist else 0.0, 'pool_size_p50': float(np.percentile(self.pool_size_hist, 50)) if self.pool_size_hist else 0.0, 'pool_size_max': float(np.max(self.pool_size_hist)) if self.pool_size_hist else 0.0, 'x_p25': float(np.percentile(self.x_hist, 25)) if self.x_hist else 0.0, 'x_p50': float(np.percentile(self.x_hist, 50)) if self.x_hist else 0.0, 'x_p75': float(np.percentile(self.x_hist, 75)) if self.x_hist else 0.0, 'gate_trigger_rate': float(np.mean(self.gate_decisions)) if self.gate_decisions else 0.0, 'root_profit': self.root_profit, 'winner_profit': self.winner_profit, 'profit_gain': self.profit_gain, 'winner_is_root': self.winner_is_root, 'root_survived': self.root_survived, 'n_lines_at_end': len(self.line_profits), 'line_profit_spread': float(max(self.line_profits) - min(self.line_profits)) if self.line_profits else 0.0, 'pool_overflow_events': self.pool_overflow_events}

    def _probs(self, pre_windows):
        with torch.no_grad():
            p = self.actor(torch.FloatTensor(pre_windows).to(self.device))
        return p.detach().cpu().numpy().flatten()

    def _branch_width(self, probs):
        if self.branch_mode == 'fixed':
            return max(2, int(self.fixed_branch_width))
        return cliff_branch_width(probs, ratio=self.branch_width_ratio, max_width=self.branch_max_width, min_width=self.branch_min_width)

    def _select_actions(self, probs, n_branch, save_dict):
        return select_pool_actions(probs, n_branch, save_dict=save_dict, mode=self.pool_mode, rng=self._rng, temperature=self.pool_temperature)

    def _advance_line(self, line, chance_per_max):
        state = line.state
        if not state.task_chances:
            line.alive = False
            return (None, None)
        chance_per = sum(state.task_chances.values()) / len(state.task_chances)
        k = chance_per_max / max(chance_per, state.hcps_value('chance_per_min'))
        pre_windows, save_dict = state.get_pre_windows(k)
        if pre_windows is None or len(pre_windows) <= 0:
            line.alive = False
            return (None, None)
        return (pre_windows, save_dict)

    def _execute_step(self, line, trader_name, feature_index):
        state = line.state
        reward, feature, _ = execute_decision_step(state, trader_name, feature_index, state.hcps_value)
        line.cum_reward += float(reward)
        try:
            line.cum_priority += float(feature[6])
        except (TypeError, IndexError, ValueError):
            pass
        line.n_steps += 1
        line.actions.append((trader_name, feature_index))
        return float(reward)

    def _execute_forced(self, line, trader_name, feature_index):
        state = line.state
        sub = state.sat_subset_dict[trader_name]
        feature = sub.features[feature_index].feature
        finish = state.hcps_value('reward_finish')
        max_tran = state.max_tran
        R_Trans = state.hcps_value('reward_trans') * feature[1] / max_tran
        R_chances = state.hcps_value('reward_chances') / feature[2] if state.hcps_value('reward_use_chances') else 0.0
        R_kill = 0.0
        reward = finish * feature[6] + R_kill + R_chances * feature[6] + R_Trans
        reward = state.hcps_value('reward_scale') * reward
        sub.insert_pre_window(feature_index, max_tran, state.task_chances)
        try:
            line.cum_priority += float(feature[6])
        except (TypeError, IndexError, ValueError):
            pass
        line.n_steps += 1
        line.n_forced += 1
        line.actions.append((trader_name, feature_index))

    def solve(self, problem, chance_per_max=None):
        if chance_per_max is None:
            chance_per_max = sum(problem.task_chances.values()) / max(len(problem.task_chances), 1)
        pool = Pool(capacity=self.capacity, prune_mode=self.prune_mode, gamma=self.gamma, min_life=self.min_life, tie_rng=self._tie_rng)
        root = Line(state=clone_line_state(problem), cum_reward=0.0, actions=[], alive=True, n_steps=0, parent_id=None, born_step=0, line_id=pool.alloc_id(), protected=True)
        pool.add(root)
        max_rounds = self._max_rounds(problem)
        while True:
            alive = pool.alive_lines()
            if not alive:
                break
            self.n_rounds += 1
            if self.n_rounds > max_rounds:
                _logger.warning('[BPS-V2] 超过最大轮数 %d，提前结束', max_rounds)
                break
            plans = []
            for ln in alive:
                pre_windows, save_dict = self._advance_line(ln, chance_per_max)
                if pre_windows is None:
                    ln.alive = False
                    self.n_dead += 1
                    continue
                if len(pre_windows) <= 1:
                    tname, fidx = save_dict[0]
                    self._execute_forced(ln, tname, fidx)
                    continue
                probs = self._probs(pre_windows)
                self.n_forwards += 1
                x, _sig = self.gate.score(probs)
                self.x_hist.append(x)
                self.h_hist.append(_sig['h_norm'])
                self.ptop_hist.append(_sig['p_top1'])
                self.pratio_hist.append(_sig['p_ratio'])
                self.k_hist.append(int(probs.size))
                accepts = self._gate_rng.random() < self.random_gate_prob if self.gate_mode == 'random' else self.gate.accepts_score(x)
                self.gate_decisions.append(bool(accepts))
                if not accepts:
                    plans.append((ln, probs, save_dict, None))
                    continue
                width = self._branch_width(probs)
                self.width_hist.append(width)
                if width < 2:
                    plans.append((ln, probs, save_dict, None))
                    continue
                try:
                    actions = self._select_actions(probs, width, save_dict)
                except Exception as e:
                    _logger.warning('[BPS-V2] 候选选择失败: %s', e)
                    actions = []
                if len(actions) < 2:
                    plans.append((ln, probs, save_dict, None))
                    continue
                plans.append((ln, probs, save_dict, actions))
            new_lines = []
            for ln, probs, save_dict, actions in plans:
                if actions is None:
                    idx = int(np.argmax(probs))
                    tname, fidx = save_dict[idx]
                    self._execute_step(ln, tname, fidx)
                    continue
                self.n_branch_events += 1
                children = []
                for idx in actions[1:]:
                    child = ln.clone_for_branch(pool.alloc_id(), self.n_rounds)
                    children.append((child, idx))
                tname, fidx = save_dict[actions[0]]
                self._execute_step(ln, tname, fidx)
                for child, idx in children:
                    tname, fidx = save_dict[idx]
                    self._execute_step(child, tname, fidx)
                    new_lines.append(child)
                    self.n_branch_lines += 1
                    if actions[0] != idx:
                        self.n_branch_first_diff += 1
            for nl in new_lines:
                pool.add(nl)
            n_merged = pool.merge_duplicates()
            if n_merged:
                self.n_merges += n_merged
            if len(pool) > pool.capacity:
                evicted = pool.enforce_capacity()
                self.n_evict_events += 1
                for ev in evicted:
                    _logger.debug('[BPS-V2] 淘汰线 id=%d cum=%.4f steps=%d alive=%s', ev.line_id, ev.cum_reward, ev.n_steps, ev.alive)
            self.pool_size_hist.append(len(pool))
            if not pool.alive_lines():
                break
        winner = pool.best()
        if winner is not None:
            self.final_cum_reward = winner.cum_reward
            self.evict_gap_hist = list(pool.evict_gaps)
            root = next((ln for ln in pool.lines if ln.protected), None)
            if root is not None:
                self.root_profit = float(line_profit(root))
                self.winner_profit = float(line_profit(winner))
                self.profit_gain = self.winner_profit - self.root_profit
                self.winner_is_root = winner.line_id == root.line_id
                self.root_survived = True
            else:
                self.root_profit = 0.0
                self.winner_profit = float(line_profit(winner))
                self.profit_gain = 0.0
                self.winner_is_root = False
                self.root_survived = False
            self.line_profits = [float(line_profit(ln)) for ln in pool.lines]
            self.pool_overflow_events = pool.overflow_events
        return (winner, pool)

    @staticmethod
    def _max_rounds(problem):
        try:
            init_ch = sum(problem.task_chances.values())
            return max(int(init_ch) * 3, 100)
        except Exception:
            return 100

def build_branch_pool_v2(actor, device, hcps, bps_v2_kwargs=None):
    if not bps_v2_kwargs:
        return None
    if not bps_v2_kwargs.get('enabled', False):
        return None
    tb = dict(bps_v2_kwargs)
    return BranchPoolV2(actor=actor, device=device, hcps=hcps, capacity=tb.get('capacity', 8), theta=tb.get('theta', 0.0), w_h=tb.get('w_h', 0.5), w_p=tb.get('w_p', 0.5), w_r=tb.get('w_r', 0.0), branch_width_ratio=tb.get('branch_width_ratio', 0.5), branch_max_width=tb.get('branch_max_width', 8), branch_min_width=tb.get('branch_min_width', 2), branch_mode=tb.get('branch_mode', 'fixed'), fixed_branch_width=tb.get('fixed_branch_width', 3), prune_mode=tb.get('prune_mode', 'cum'), gamma=tb.get('gamma', 0.999), pool_mode=tb.get('pool_mode', 'top'), pool_rng_seed=tb.get('pool_rng_seed', 12345), pool_temperature=tb.get('pool_temperature', 1.0), min_life=tb.get('min_life', 0), low_threshold=tb.get('low_threshold'), gate_mode=tb.get('gate_mode', 'score'), random_gate_prob=tb.get('random_gate_prob', 1.0), gate_seed=tb.get('gate_seed', 12345))
