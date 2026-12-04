import multiprocessing as mp
import os
import sys
import traceback
import numpy as np
import torch
from logging_setup import get_logger
_logger = get_logger(__name__)

def _log_error(msg):
    _logger.error(msg)
_WORKER_NET = {}

def _limit_threads_env():
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = '1'

def _init_worker(device_str: str, log_queue=None):
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    _limit_threads_env()
    if log_queue is not None:
        try:
            from logging_setup import setup_worker_logger
            setup_worker_logger(log_queue)
        except Exception:
            pass

def _seed_worker(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch.default_generator.manual_seed(seed)
    except Exception:
        pass

def _get_worker_net(state_dim, hidden_dim, activation, actor_state, critic_state):
    key = (state_dim, hidden_dim, activation)
    net = _WORKER_NET.get(key)
    if net is None:
        from entity_PPO import PolicyNet, ValueNet
        device = torch.device('cpu')
        actor = PolicyNet(state_dim, hidden_dim, activation=activation).to(device)
        critic = ValueNet(state_dim, hidden_dim, activation=activation).to(device)
        net = (actor, critic)
        _WORKER_NET[key] = net
    actor, critic = net
    actor.load_state_dict(actor_state)
    critic.load_state_dict(critic_state, strict=False)
    return (actor, critic)

def _load_problem(instance_dir, problem_index, front_windows_num, hcps_state):
    if hcps_state is not None:
        from types import SimpleNamespace
        hcps = SimpleNamespace(**hcps_state)
    else:
        hcps = None
    from entity_loader import load_problem
    return load_problem(instance_dir, problem_index, front_windows_num, hcps)

def _worker_rollout(args):
    instance_dir, problem_index, front_windows_num, hcps_state, actor_state, critic_state, state_dim, hidden_dim, activation, train_model, base_seed, worker_id, device_str, bps_v2_state = args
    try:
        _seed_worker((base_seed + problem_index * 7919) % (2 ** 31 - 1))
        actor, critic = _get_worker_net(state_dim, hidden_dim, activation, actor_state, critic_state)
        problem, instanceStr = _load_problem(instance_dir, problem_index, front_windows_num, hcps_state)
        import time
        t0 = time.time()
        pool_v2 = None
        if bps_v2_state and (not train_model):
            from entity_branch_pool_v2 import build_branch_pool_v2
            pool_v2 = build_branch_pool_v2(actor=actor, device=torch.device(device_str), hcps=problem.hcps, bps_v2_kwargs=bps_v2_state)
        if pool_v2 is not None:
            result = problem.solve_problem_bps_v2(actor, torch.device(device_str), pool_v2)
        else:
            result = problem.solve_problem_ppo(actor, critic, torch.device(device_str), train_model=train_model)
        elapsed = time.time() - t0
        features, log_probs, actions, values, rewards = result[0]
        profit = result[1]
        task_num = result[2]
        extra_stats = result[3] if len(result) > 3 else None
        if pool_v2 is None and (not train_model):
            extra_stats = dict(extra_stats or {}, forwards=getattr(problem, '_last_policy_forwards', 0))
        features_out = []
        for f in features:
            if isinstance(f, torch.Tensor):
                features_out.append(f.detach().to('cpu').numpy().astype(np.float32, copy=False))
            else:
                features_out.append(np.asarray(f, dtype=np.float32))
        rollout = (features_out, log_probs, actions, values, rewards)
        bps_stats = pool_v2.get_stats() if pool_v2 is not None else None
        if extra_stats:
            bps_stats = dict(bps_stats or {})
            bps_stats.update(extra_stats)
        return (rollout, profit, task_num, instanceStr, elapsed, None, bps_stats)
    except Exception:
        return (None, None, None, None, 0.0, traceback.format_exc())

class ParallelCollector:

    def __init__(self, n_workers=8, device='cpu', pool_task_timeout=1800.0, max_pool_retries=3):
        self.n_workers = max(1, int(n_workers))
        self.device = device
        self._pool = None
        self._ctx_name = None
        self.pool_task_timeout = float(pool_task_timeout)
        self.max_pool_retries = int(max_pool_retries)
        self._log_queue = None
        self._log_listener = None

    def _ensure_pool(self):
        if self._pool is None:
            _limit_threads_env()
            try:
                ctx = mp.get_context('fork')
                self._ctx_name = 'fork'
            except ValueError:
                ctx = mp.get_context('spawn')
                self._ctx_name = 'spawn'
            self._log_queue = ctx.Queue()
            self._pool = ctx.Pool(processes=self.n_workers, initializer=_init_worker, initargs=(self.device, self._log_queue))
            try:
                from logging_setup import start_queue_listener
                self._log_listener = start_queue_listener(self._log_queue)
            except Exception:
                self._log_listener = None
            _logger.info(f'[Parallel] 进程池已启动: {self.n_workers} workers ({self._ctx_name}, 每 worker 1 线程)')
        return self._pool

    def run(self, instance_dir, problem_indices, actor, critic, front_windows_num, hcps=None, train_model=True, base_seed=42, state_dim=8, hidden_dim=512, activation='tanh', bps_v2_kwargs=None):
        if not problem_indices:
            return []
        actor_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        critic_state = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
        hcps_state = None
        if hcps is not None:
            hcps_state = {k: getattr(hcps, k) for k in ('k_upper_bound', 'mean_transition_time', 'priority_weight', 'earliest_window_bonus', 'resource_pressure_a', 'reward_finish', 'reward_kill', 'reward_chances', 'reward_trans', 'reward_scale', 'duration_norm_base', 'priority_norm_divisor', 'chance_per_min', 'reward_use_chances', 'reward_block', 'feature_per_norm', 'feature_use_sort_num', 'feature_use_budget')}
        payload = []
        bps_v2_state = dict(bps_v2_kwargs) if bps_v2_kwargs and (not train_model) else None
        for i, idx in enumerate(problem_indices):
            payload.append((instance_dir, idx, front_windows_num, hcps_state, actor_state, critic_state, state_dim, hidden_dim, activation, train_model, base_seed, i, self.device, bps_v2_state))
        raw = None
        for attempt in range(1, self.max_pool_retries + 1):
            pool = self._ensure_pool()
            ar = pool.map_async(_worker_rollout, payload, chunksize=1)
            try:
                raw = ar.get(timeout=self.pool_task_timeout)
                break
            except Exception as e:
                _logger.error(f'[Parallel] 采集超时/失败（尝试 {attempt}/{self.max_pool_retries}）: {type(e).__name__}: {e}')
                self._kill_pool()
                if attempt >= self.max_pool_retries:
                    raise
                _logger.warning('[Parallel] 重建进程池并重跑本批任务')
        if raw is None:
            raw = []
        results = []
        for r in raw:
            rollout, profit, task_num, name, elapsed, err = r[:6]
            if err is not None:
                _log_error(f"[Parallel][ERROR] 实例 {(name if name else '?')} 采集失败:\n{err}")
            results.append(r)
        return results

    def _kill_pool(self):
        if self._pool is not None:
            try:
                self._pool.terminate()
            except Exception:
                pass
            try:
                self._pool.join()
            except Exception:
                pass
            self._pool = None

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None
        if self._log_listener is not None:
            try:
                self._log_listener.stop()
            except Exception:
                pass
            self._log_listener = None
        if self._log_queue is not None:
            try:
                self._log_queue.close()
                self._log_queue.join_thread()
            except Exception:
                pass
            self._log_queue = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

def hcps_to_state(hcps):
    if hcps is None:
        return None
    return {k: getattr(hcps, k) for k in ('k_upper_bound', 'mean_transition_time', 'priority_weight', 'earliest_window_bonus', 'resource_pressure_a', 'reward_finish', 'reward_kill', 'reward_chances', 'reward_trans', 'reward_scale', 'duration_norm_base', 'priority_norm_divisor', 'chance_per_min', 'reward_use_chances', 'reward_block', 'feature_per_norm', 'feature_use_sort_num', 'feature_use_budget')}
