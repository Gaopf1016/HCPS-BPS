import copy
import csv
import os
import pickle
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.distributions import Categorical
from entity_loader import load_problem
from logging_setup import get_logger
try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except Exception:
    SummaryWriter = None
    _TB_AVAILABLE = False
_logger = get_logger(__name__)

def _log_warn(msg):
    """警告 → WARNING 级日志（同时落 err 日志文件）。"""
    _logger.warning(msg)

def _log_error(msg):
    """错误 → ERROR 级日志（同时落 err 日志文件）。"""
    _logger.error(msg)

class PPOEntity:

    def __init__(self, state_dim, hidden_dim, device, epochs, lr, gamma, clip_epsilon, batch_size, task_num, front_window_num, gae_lambda=0.95, normalize_advantages=True, activation: str='tanh', hcps=None, curve_dir: str=None, n_parallel_workers: int=0, entropy_coef: float=0.0, tb_log_dir: str=None, tb_run_name: str=None):
        self.front_window_num = front_window_num
        self.actor_optimizer = None
        self.activation = activation
        self.hcps = hcps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.normalize_advantages = normalize_advantages
        self.clip_epsilon = clip_epsilon
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = device
        self.task_num = task_num
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.curve_dir = curve_dir
        self.n_parallel_workers = int(n_parallel_workers)
        self._collector = None
        self.actor = PolicyNet(state_dim, hidden_dim, activation=activation).to(device)
        self.actor.optimizer = optim.AdamW(self.actor.parameters(), betas=(0.99, 0.99), lr=lr)
        self.critic = ValueNet(state_dim, hidden_dim, activation=activation).to(device)
        self.critic.optimizer = optim.AdamW(self.critic.parameters(), betas=(0.99, 0.99), lr=lr)
        self._value_norm_ready = False
        self.value_norm_decay = 0.9
        self.value_norm_min_sigma = 1.0
        self.all_critic_losses = []
        self.all_actor_losses = []
        self.all_klds = []
        self.current_epoch = 0
        self.lr_adjust_count = 0
        self.max_lr_adjustments = 3
        self.min_lr = 1e-06
        self.entropy_coef = float(entropy_coef)
        self.total_problems_trained = 0
        self.writer = None
        if tb_log_dir and _TB_AVAILABLE:
            try:
                os.makedirs(tb_log_dir, exist_ok=True)
                self.writer = SummaryWriter(log_dir=tb_log_dir, comment=tb_run_name or None)
                _logger.info(f'[TensorBoard] 日志目录: {tb_log_dir}')
            except Exception as e:
                _log_error(f'[TensorBoard] 初始化失败（已忽略，不影响训练）: {type(e).__name__}: {e}')
                self.writer = None
        elif tb_log_dir and (not _TB_AVAILABLE):
            _log_warn('[TensorBoard] 未安装 tensorboard，已跳过。安装方式: pip install tensorboard')

    def _tb_scalar(self, tag, value, step=None):
        """写一个 scalar 到 TensorBoard。任何异常都只打印警告。"""
        if self.writer is None:
            return
        try:
            self.writer.add_scalar(tag, float(value), self.current_epoch if step is None else step)
        except Exception as e:
            _log_warn(f'[TensorBoard][WARN] 写入 {tag} 失败（已忽略）: {type(e).__name__}: {e}')

    def _tb_text(self, tag, value, step=None):
        """写一个文本（超参）到 TensorBoard。任何异常都只打印警告。"""
        if self.writer is None:
            return
        try:
            self.writer.add_text(tag, str(value), self.current_epoch if step is None else step)
        except Exception as e:
            _log_warn(f'[TensorBoard][WARN] 写入 {tag} 失败（已忽略）: {type(e).__name__}: {e}')

    def _tb_flush(self):
        if self.writer is None:
            return
        try:
            self.writer.flush()
        except Exception:
            pass

    def close_tensorboard(self):
        """关闭 TensorBoard writer（训练结束时应调用，确保事件落盘）。"""
        if self.writer is not None:
            try:
                self.writer.close()
            except Exception:
                pass
            self.writer = None

    def _curve_path(self, filename):
        """
        训练曲线图片的输出路径。

        优先写在输出目录下的 ``curves/`` 里（可写、与结果同源）；
        找不到可用目录时回退到当前工作目录，避免写到不可写的位置。
        """
        base = getattr(self, 'curve_dir', None)
        if not base:
            return filename
        return os.path.join(base, filename)

    def _safe_plot(self, plot_fn, **kwargs):
        try:
            plot_fn(**kwargs)
        except Exception as e:
            _log_warn(f'[WARN] 训练曲线绘图失败（已忽略，不影响训练）: {type(e).__name__}: {e}')

    def _get_collector(self):
        """惰性创建并行执行器（只在 n_parallel_workers > 0 时启用）。"""
        if self.n_parallel_workers <= 0:
            return None
        if self._collector is None:
            from entity_parallel import ParallelCollector
            self._collector = ParallelCollector(n_workers=self.n_parallel_workers, device='cpu')
        return self._collector

    def close_parallel(self):
        """关闭进程池（训练结束时应调用，避免僵尸进程）。"""
        if self._collector is not None:
            self._collector.close()
            self._collector = None

    def collect_rollouts(self, instance_dir, problem_indices, train_model=True, base_seed=42):
        """
        采集一批 rollout（训练采样或测试 argmax）。

        返回列表，每项为 ``(rollout, profit, task_num, name, elapsed, err)``。
        ``rollout`` 为 ``(features, log_probs, actions, values, rewards)``。

        并行路径（n_parallel_workers > 0）与串行路径**语义一致**：
        都是采样（train_model=True）或 argmax（train_model=False），
        都返回同一套 rollout 数据。
        """
        collector = self._get_collector()
        if collector is None:
            return self._collect_rollouts_serial(instance_dir, problem_indices, train_model, base_seed)
        return collector.run(instance_dir, problem_indices, self.actor, self.critic, front_windows_num=self.front_window_num, hcps=self.hcps, train_model=train_model, base_seed=base_seed, state_dim=self.state_dim, hidden_dim=self.hidden_dim, activation=self.activation)

    def _collect_rollouts_serial(self, instance_dir, problem_indices, train_model=True, base_seed=42):
        results = []
        for i, idx in enumerate(problem_indices):
            seed = (base_seed + i * 7919) % (2 ** 31 - 1)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            try:
                problem, instanceStr = load_problem(instance_dir, idx, self.front_window_num, self.hcps)
                t0 = time.time()
                result = problem.solve_problem_ppo(self.actor, self.critic, self.device, train_model=train_model)
                elapsed = time.time() - t0
                results.append((result[0], result[1], result[2], instanceStr, elapsed, None))
            except Exception:
                import traceback
                results.append((None, None, None, instanceStr, 0.0, traceback.format_exc()))
        return results

    def test_problems_parallel(self, problems_test, instance_dir=None, problem_indices=None):
        """
        并行/串行测试一批问题。

        优先走并行路径（worker 本地加载实例），失败时回退到串行
        （复用主进程已加载的 problem 对象，保证一定能出结果）。

        返回 ``[(finish_num, task_num, all_score, name, solve_time), ...]``。
        ``solve_time`` 是**单个实例的求解耗时**（秒），不含实例加载时间。
        """
        if problem_indices is None:
            problem_indices = list(range(len(problems_test)))
        collector = self._get_collector()
        if collector is not None and instance_dir is not None:
            raw = collector.run(instance_dir, problem_indices, self.actor, self.critic, front_windows_num=self.front_window_num, hcps=self.hcps, train_model=False, base_seed=12345, state_dim=self.state_dim, hidden_dim=self.hidden_dim, activation=self.activation)
            out = []
            ok = True
            for r in raw:
                rollout, profit, task_num, name, elapsed, err = r[:6]
                if err is not None:
                    ok = False
                    break
                out.append((profit, task_num, None, name, elapsed))
            if ok and len(out) == len(problem_indices):
                res = []
                for pos, (finish_num, task_num, _, name, elapsed) in enumerate(out):
                    all_score = problems_test[pos].cal_score()
                    res.append((finish_num, task_num, all_score, name, elapsed))
                return res
            _log_warn('[Parallel] 测试并行路径失败，回退到串行')
        res = []
        for problem in problems_test:
            t0 = time.time()
            finish_num, task_num = self.test_PPO(problem)
            res.append((finish_num, task_num, problem.cal_score(), problem.name, time.time() - t0))
        return res

    def save_checkpoint(self, checkpoint_path: str, save_training_history: bool=True):
        checkpoint = {'actor_state_dict': self.actor.state_dict(), 'critic_state_dict': self.critic.state_dict(), 'actor_optimizer_state_dict': self.actor.optimizer.state_dict(), 'critic_optimizer_state_dict': self.critic.optimizer.state_dict(), 'current_epoch': self.current_epoch, 'total_problems_trained': self.total_problems_trained, 'state_dim': self.state_dim, 'hidden_dim': self.hidden_dim, 'lr': self.lr, 'gamma': self.gamma, 'epochs': self.epochs, 'gae_lambda': self.gae_lambda, 'normalize_advantages': self.normalize_advantages, 'clip_epsilon': self.clip_epsilon, 'batch_size': self.batch_size, 'task_num': self.task_num, 'front_window_num': self.front_window_num, 'activation': self.activation, 'curve_dir': self.curve_dir, 'entropy_coef': self.entropy_coef, 'lr_adjust_count': self.lr_adjust_count, 'value_norm_ready': self._value_norm_ready, 'hcps': {k: getattr(self.hcps, k) for k in ('k_upper_bound', 'mean_transition_time', 'priority_weight', 'earliest_window_bonus', 'resource_pressure_a', 'reward_finish', 'reward_kill', 'reward_chances', 'reward_trans', 'reward_scale', 'duration_norm_base', 'priority_norm_divisor', 'chance_per_min')} if self.hcps is not None else None}
        if save_training_history:
            checkpoint['training_history'] = {'critic_losses': self.all_critic_losses, 'actor_losses': self.all_actor_losses, 'klds': self.all_klds}
        os.makedirs(os.path.dirname(checkpoint_path) if os.path.dirname(checkpoint_path) else '.', exist_ok=True)
        torch.save(checkpoint, checkpoint_path)
        _logger.info(f'[Checkpoint] 已保存至: {checkpoint_path}')
        _logger.info(f'           epoch={self.current_epoch}, problems_trained={self.total_problems_trained}')

    def load_checkpoint(self, checkpoint_path: str, load_optimizer: bool=True, load_history: bool=True) -> dict:
        _logger.info(f'[Checkpoint] 正在加载: {checkpoint_path}')
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        missing, unexpected = self.critic.load_state_dict(checkpoint['critic_state_dict'], strict=False)
        if missing:
            _log_warn(f'[Checkpoint] critic 缺少参数（用初始化值补齐）: {missing}')
        if unexpected:
            _log_warn(f'[Checkpoint] critic 有多余参数（已忽略）: {unexpected}')
        self._value_norm_ready = bool(checkpoint.get('value_norm_ready', False))
        if load_optimizer:
            if 'actor_optimizer_state_dict' in checkpoint:
                self.actor.optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
            if 'critic_optimizer_state_dict' in checkpoint:
                self.critic.optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        if load_history and 'training_history' in checkpoint:
            self.all_critic_losses = checkpoint['training_history'].get('critic_losses', [])
            self.all_actor_losses = checkpoint['training_history'].get('actor_losses', [])
            self.all_klds = checkpoint['training_history'].get('klds', [])
        self.current_epoch = checkpoint.get('current_epoch', 0)
        self.total_problems_trained = checkpoint.get('total_problems_trained', 0)
        self.lr_adjust_count = checkpoint.get('lr_adjust_count', 0)
        info = {'current_epoch': self.current_epoch, 'total_problems_trained': self.total_problems_trained, 'checkpoint_path': checkpoint_path}
        _logger.info(f'[Checkpoint] 加载完成: epoch={self.current_epoch}, problems_trained={self.total_problems_trained}')
        return info

    @staticmethod
    def create_from_checkpoint(checkpoint_path: str, device: str='cpu', load_optimizer: bool=True, load_history: bool=True) -> 'PPOEntity':
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state_dim = checkpoint.get('state_dim', 8)
        hidden_dim = checkpoint.get('hidden_dim', 512)
        lr = checkpoint.get('lr', 0.0003)
        gamma = checkpoint.get('gamma', 0.99)
        clip_epsilon = checkpoint.get('clip_epsilon', 0.2)
        batch_size = checkpoint.get('batch_size', 128)
        task_num = checkpoint.get('task_num', 0)
        front_window_num = checkpoint.get('front_window_num', 'UNKNOWN')
        epochs = checkpoint.get('epochs', 5)
        gae_lambda = checkpoint.get('gae_lambda', 0.95)
        normalize_advantages = checkpoint.get('normalize_advantages', True)
        activation = checkpoint.get('activation', 'tanh')
        curve_dir = checkpoint.get('curve_dir', None)
        entropy_coef = checkpoint.get('entropy_coef', 0.0)
        if 'epochs' not in checkpoint:
            _log_warn(f"[Checkpoint][WARN] 旧检查点缺少 'epochs'，回退为 {epochs}。若 cfg.ppo.epochs 与之不同，续训的实际 epoch 数会被静默改变。")
        hcps_state = checkpoint.get('hcps', None)
        hcps_obj = None
        if isinstance(hcps_state, dict):
            from types import SimpleNamespace
            hcps_obj = SimpleNamespace(**hcps_state)
        ppo = PPOEntity(state_dim=state_dim, hidden_dim=hidden_dim, device=device, epochs=epochs, lr=lr, gamma=gamma, clip_epsilon=clip_epsilon, batch_size=batch_size, task_num=task_num, front_window_num=front_window_num, gae_lambda=gae_lambda, normalize_advantages=normalize_advantages, activation=activation, hcps=hcps_obj, curve_dir=curve_dir, entropy_coef=entropy_coef)
        ppo.load_checkpoint(checkpoint_path, load_optimizer=load_optimizer, load_history=load_history)
        return ppo

    def train_PPO(self, problems_per_batch, problem_seed, problem_path, start_num, end_num, save_file_path, front_windows_num, problems_test, exploration, checkpoint_dir: str=None, checkpoint_interval: int=100, resume_checkpoint_path: str=None, eval_interval: int=50, test_instance_dir: str=None):
        """
        训练 PPO 模型

        Parameters
        ----------
        checkpoint_dir : str, optional
            检查点保存目录，每训练 checkpoint_interval 个问题保存一次
        checkpoint_interval : int
            每多少个训练问题保存一次检查点，默认 100
        resume_checkpoint_path : str, optional
            从检查点恢复训练的路径（用于断点续训）
        eval_interval : int
            每多少个训练问题在测试集上评估一次，默认 50
            （与 config.PPOConfig.log_interval 保持一致）
        test_instance_dir : str, optional
            测试实例目录。并行测试时 worker 会在本地加载实例，z
            避免把 10.5 MB 的 ProblemEnity 逐个 pickle 传输。
            为 None 时测试走串行路径。
        """
        if resume_checkpoint_path and os.path.exists(resume_checkpoint_path):
            _logger.info(f'[Resume] 从检查点恢复: {resume_checkpoint_path}')
            resume_info = self.load_checkpoint(resume_checkpoint_path, load_optimizer=True, load_history=True)
            _logger.info(f"[Resume] 已恢复: epoch={resume_info['current_epoch']}, problems_trained={resume_info['total_problems_trained']}")
        random.seed(problem_seed)
        all_numbers = list(range(start_num, end_num))
        train_problem_num = len(all_numbers)
        random.shuffle(all_numbers)
        random_array = all_numbers * (train_problem_num // len(all_numbers))
        random_array.extend(random.sample(all_numbers, train_problem_num - len(random_array)))
        random.shuffle(random_array)
        start_index = self.total_problems_trained if resume_checkpoint_path else 0
        index_sample = start_index
        while index_sample < train_problem_num:
            batch_indices = []
            for _ in range(problems_per_batch):
                if index_sample >= train_problem_num:
                    break
                batch_indices.append(random_array[index_sample])
                index_sample += 1
            if not batch_indices:
                break
            batch_start_index = index_sample - len(batch_indices)
            if batch_start_index % eval_interval == 0:
                self._run_eval(problems_test, save_file_path, test_instance_dir, batch_start_index)
            t_collect = time.time()
            rollouts = self.collect_rollouts(problem_path, batch_indices, train_model=exploration, base_seed=problem_seed + batch_start_index)
            collect_time = time.time() - t_collect
            buffer_data = self._build_buffer_data(rollouts, exploration)
            self._pending_batch_problems = len(batch_indices)
            self.train_batch(buffer_data)
            self._pending_batch_problems = 0
            self.total_problems_trained += len(batch_indices)
            _logger.info(f"[Batch] 采集 {len(batch_indices)} 问题耗时 {collect_time:.2f}s ({('并行' if self.n_parallel_workers > 0 else '串行')}），累计训练 {self.total_problems_trained} 个问题")
            if checkpoint_dir is not None and self.total_problems_trained % checkpoint_interval == 0:
                checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_p{self.total_problems_trained:06d}.pth')
                self.save_checkpoint(checkpoint_path)
        self.close_parallel()
        self.close_tensorboard()

    def _run_eval(self, problems_test, save_file_path, test_instance_dir, index_sample):
        finish_nums = []
        all_nums = []
        task_numsa = []
        rate = []
        IDs = []
        solve_times = []
        if test_instance_dir is not None and self.n_parallel_workers > 0:
            res = self.test_problems_parallel(problems_test, instance_dir=test_instance_dir, problem_indices=list(range(len(problems_test))))
            for finish_num, task_num, all_score, name, solve_time in (r[:5] for r in res):
                task_numsa.append(task_num)
                finish_nums.append(finish_num)
                all_nums.append(all_score)
                rate.append(f'{100 * finish_num / all_score:.2f}')
                IDs.append(name)
                solve_times.append(solve_time)
        else:
            problem_reset = copy.deepcopy(problems_test)
            for problem in problem_reset:
                t0 = time.time()
                finish_num, task_num = self.test_PPO(problem)
                solve_times.append(time.time() - t0)
                task_numsa.append(task_num)
                finish_nums.append(finish_num)
                all_score = problem.cal_score()
                all_nums.append(all_score)
                rate.append(f'{100 * finish_num / all_score:.2f}')
                IDs.append(problem.name)
        _logger.info('第' + str(index_sample / 10) + '次训练完成:')
        _logger.info('问题 %s', IDs)
        _logger.info('得分: %s', finish_nums)
        _logger.info('总分: %s', all_nums)
        _logger.info('完成数: %s', task_numsa)
        _logger.info('单个平均得分率: %s', rate)
        _logger.info('平均得分: %s', sum(finish_nums) / len(finish_nums))
        _logger.info(f'总体平均得分率: {100 * sum(finish_nums) / sum(all_nums):.2f}')
        _logger.info(f'任务平均收益: {sum(finish_nums) / sum(task_numsa):.2f}')
        _logger.info('求解时间: %s', [f'{t:.2f}' for t in solve_times])
        _logger.info('单个平均求解时间: %s', f'{sum(solve_times) / len(solve_times):.2f}')
        if self.writer is not None and all_nums:
            overall_rate = 100.0 * sum(finish_nums) / sum(all_nums)
            mean_score = sum(finish_nums) / len(finish_nums)
            mean_rate = sum((float(r) for r in rate)) / len(rate)
            mean_solve_time = sum(solve_times) / len(solve_times)
            step = self.total_problems_trained
            self._tb_scalar('eval/score_rate', overall_rate, step)
            self._tb_scalar('eval/mean_score', mean_score, step)
            self._tb_scalar('eval/mean_instance_rate', mean_rate, step)
            self._tb_scalar('eval/solve_time', mean_solve_time, step)
            self._tb_scalar('eval/problems_trained', step, step)
            for i, r in enumerate(rate):
                self._tb_scalar('eval/instance_rate', float(r), step * 1000 + i)
            self._tb_flush()
        with open(save_file_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(finish_nums)
        with open(save_file_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([sum(solve_times) / len(solve_times)])

    def _build_buffer_data(self, rollouts, exploration):
        """
        把采集结果合并成训练数据。

        与 ``solve_problems_batch`` 的 buffer 构建逻辑**完全一致**：
        同样的 GAE 参数、同样的整 batch 优势归一化、同样的 returns 定义。
        并行与串行走的是同一条代码路径，因此数值结果可比。

        这里额外做**价值归一化统计的更新**（PopArt）：
        用本批的折扣回报更新运行统计 (mu, sigma)，并同步调整 critic
        输出层，保证原始价值函数连续。详见 ``_update_value_norm``。
        """
        buffer = []
        for r in rollouts:
            rollout, profit, task_num, name, elapsed, err = r[:6]
            if err is not None:
                _log_error(f'[Parallel][ERROR] 实例 {name} 采集失败，已跳过')
                continue
            rollout = self._restore_rollout(rollout)
            buffer.append(rollout)
            features, log_probs, actions, values, rewards = rollout
            total_return = sum(rewards)
            returns = calculate_returns(rewards, self.gamma)
            returns_tensor = torch.tensor(returns, dtype=torch.float32)
            values_tensor = torch.tensor(values, dtype=torch.float32)
            critic_loss = F.mse_loss(values_tensor, returns_tensor).item()
            _logger.info(f'问题 {name}: 收益={profit}, 回报={total_return:.2f}, Critic Loss={critic_loss:.4f}, Time = {elapsed:.2f}')
        self._update_value_norm(buffer)
        return get_buffer_data(buffer, gamma=self.gamma, lambda_=self.gae_lambda, normalize_advantages=self.normalize_advantages, value_mu=self.critic.value_mu.item(), value_sigma=self.critic.value_sigma.item())

    def _update_value_norm(self, buffer):
        if not buffer:
            return
        rets = []
        for _f, _lp, _a, _v, rewards in buffer:
            rets.extend(calculate_returns(rewards, self.gamma))
        if not rets:
            return
        arr = np.asarray(rets, dtype=np.float64)
        batch_mu = float(arr.mean())
        batch_sigma = float(max(arr.std(), self.value_norm_min_sigma))
        if not self._value_norm_ready:
            self.critic.set_normalization(batch_mu, batch_sigma, preserve_raw=False)
            self._value_norm_ready = True
            _logger.info(f'[ValueNorm] 初始化价值归一化: mu={batch_mu:+.3f}, sigma={batch_sigma:.3f} (目标被拉回 O(1))')
        else:
            d = self.value_norm_decay
            new_mu = d * self.critic.value_mu.item() + (1 - d) * batch_mu
            new_sigma = d * self.critic.value_sigma.item() + (1 - d) * batch_sigma
            new_sigma = max(new_sigma, self.value_norm_min_sigma)
            old_sigma = float(self.critic.value_sigma.item())
            self.critic.set_normalization(new_mu, new_sigma, preserve_raw=True)
            if old_sigma > 0:
                a = old_sigma / new_sigma
                self._rescale_adam_exp_avg_sq(self.critic.optimizer, a * a)
            _logger.info(f'[ValueNorm] 更新价值归一化: mu={new_mu:+.3f}, sigma={new_sigma:.3f} (原始价值保持不变)')

    @staticmethod
    def _rescale_adam_exp_avg_sq(optimizer, factor: float):
        if factor == 1.0:
            return
        for group in optimizer.param_groups:
            for p in group['params']:
                state = optimizer.state.get(p, None)
                if not state:
                    continue
                exp_avg_sq = state.get('exp_avg_sq', None)
                if exp_avg_sq is not None:
                    exp_avg_sq.mul_(factor)

    @staticmethod
    def _restore_rollout(rollout):
        """
        把 rollout 的 features 统一成 float32 torch tensor。

        并行路径为了降低 pickle 开销，把 features 紧凑化成 numpy 数组回传；
        串行路径拿到的本来就是 torch tensor。这里做一次幂等的归一化，
        让下游（``collate_fn`` / ``train_model``）只需要处理一种类型。
        """
        features, log_probs, actions, values, rewards = rollout
        restored = []
        for f in features:
            if isinstance(f, torch.Tensor):
                restored.append(f.detach().to(torch.float32))
            else:
                restored.append(torch.as_tensor(np.asarray(f), dtype=torch.float32))
        return (restored, log_probs, actions, values, rewards)

    def train_batch(self, buffer_data):
        """
        使用经验缓冲区数据训练PPO模型

        参数:
            buffer_data: 经验缓冲区数据，包含状态、动作、优势函数等信息
        """
        sys.stdout.flush()
        dataset = buffer_data
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True, collate_fn=collate_fn, drop_last=False)
        epoch_stats = {'actor_losses': [], 'critic_losses': [], 'critic_losses_norm': [], 'klds': [], 'clip_fractions': [], 'entropies': []}
        _batch_epoch_means = []
        for k in range(self.epochs):
            self.current_epoch += 1
            klds, critic_losses, actor_losses, clip_fractions, entropy_losses, critic_losses_norm = train_model(self.actor, self.critic, dataloader, self.device, self.clip_epsilon, entropy_coef=self.entropy_coef)
            epoch_stats['klds'].extend(klds)
            epoch_stats['critic_losses'].extend(critic_losses)
            epoch_stats['critic_losses_norm'].extend(critic_losses_norm)
            epoch_stats['actor_losses'].extend(actor_losses)
            epoch_stats['clip_fractions'].extend(clip_fractions)
            epoch_stats['entropies'].extend(entropy_losses)
            mean_kld = np.mean(klds)
            mean_actor_loss = np.mean(actor_losses)
            mean_critic_loss = np.mean(critic_losses)
            mean_critic_loss_norm = np.mean(critic_losses_norm)
            mean_clip_fraction = np.mean(clip_fractions)
            mean_entropy = float(np.mean(entropy_losses)) if len(entropy_losses) else 0.0
            self._tb_scalar('train/critic_loss', mean_critic_loss)
            self._tb_scalar('train/critic_loss_norm', mean_critic_loss_norm)
            self._tb_scalar('train/actor_loss', mean_actor_loss)
            self._tb_scalar('train/kl', mean_kld)
            self._tb_scalar('train/clip_fraction', mean_clip_fraction)
            self._tb_scalar('train/entropy', mean_entropy)
            self._tb_scalar('train/lr', self.actor.optimizer.param_groups[0]['lr'])
            self._tb_scalar('value_norm/mu', float(self.critic.value_mu.item()))
            self._tb_scalar('value_norm/sigma', float(self.critic.value_sigma.item()))
            _batch_epoch_means.append({'critic_loss': mean_critic_loss, 'critic_loss_norm': mean_critic_loss_norm, 'actor_loss': mean_actor_loss, 'kl': mean_kld, 'clip_fraction': mean_clip_fraction, 'entropy': mean_entropy})
            if mean_kld > 0.1:
                _logger.warning(f'[KL] 散度过大({mean_kld:.4f}>0.1)，提前终止本批训练 (epoch {self.current_epoch})')
                break
            if mean_kld > 0.05:
                if self.lr_adjust_count < self.max_lr_adjustments:
                    self.lr_adjust_count += 1
                    current_actor_lr = self.actor.optimizer.param_groups[0]['lr']
                    current_critic_lr = self.critic.optimizer.param_groups[0]['lr']
                    new_actor_lr = max(current_actor_lr * 0.9, self.min_lr)
                    new_critic_lr = max(current_critic_lr * 0.9, self.min_lr)
                    for g in self.actor.optimizer.param_groups:
                        g['lr'] = new_actor_lr
                    for g in self.critic.optimizer.param_groups:
                        g['lr'] = new_critic_lr
                    _logger.warning(f'[LR] KL={mean_kld:.4f} 触发降学习率 #{self.lr_adjust_count}/{self.max_lr_adjustments}: Actor LR={new_actor_lr:.2e}, Critic LR={new_critic_lr:.2e}')
                else:
                    _log_warn(f"[LR][WARN] KL={mean_kld:.4f} 持续偏高，但降学习率额度({self.max_lr_adjustments})已用尽，本次不再调整 LR。当前 Actor LR={self.actor.optimizer.param_groups[0]['lr']:.2e}")
            elif mean_kld < 0.01 and k >= self.epochs // 2:
                break
            if self.current_epoch % 100 == 0 and self.current_epoch > 0:
                self._safe_plot(self.plot_training_progress_English, save_path=self._curve_path(f'all_epoch_{self.current_epoch}.png'), show_plot=False)
            if self.current_epoch % 20 == 0:
                self._safe_plot(self.plot_training_simple_English, save_path=self._curve_path(f'epoch_{self.current_epoch}.png'))
        self.all_critic_losses.extend(epoch_stats['critic_losses'])
        self.all_actor_losses.extend(epoch_stats['actor_losses'])
        self.all_klds.extend(epoch_stats['klds'])
        if _batch_epoch_means:
            _prob_step = self.total_problems_trained + getattr(self, '_pending_batch_problems', 0)
            _agg = {k: float(np.mean([m[k] for m in _batch_epoch_means])) for k in _batch_epoch_means[0]}
            self._tb_scalar('by_problem/critic_loss', _agg['critic_loss'], _prob_step)
            self._tb_scalar('by_problem/critic_loss_norm', _agg['critic_loss_norm'], _prob_step)
            self._tb_scalar('by_problem/actor_loss', _agg['actor_loss'], _prob_step)
            self._tb_scalar('by_problem/kl', _agg['kl'], _prob_step)
            self._tb_scalar('by_problem/clip_fraction', _agg['clip_fraction'], _prob_step)
            self._tb_scalar('by_problem/entropy', _agg['entropy'], _prob_step)
            self._tb_scalar('by_problem/problems_trained', _prob_step, _prob_step)
            self._tb_flush()

    def test_PPO(self, problem, reward_block=0.15, reward_use_chances=False):
        """
        Test PPO greedily.

        训练阶段的**测试**路径：给定一个 problem 实例，
        用当前 actor/critic 贪心求解，返回 (profit, task_num)。

        ⚠️ **训练阶段永远不启用 BPS** —— BPS 是**另一条求解路径**
           （多线持续束搜索），属于测试期优化，不参与策略更新。
           见 ``bps/`` 套件。

        Parameters
        ----------
        problem : ProblemEnity
            待求解的问题实例（**会被原地修改**）。
        reward_block : float
            奖励整形里的阻塞惩罚系数。
        reward_use_chances : bool
            是否按剩余完成机会给奖励。
        """
        _, profit, task_num = problem.solve_problem_ppo(self.actor, self.critic, self.device, train_model=False, reward_block=reward_block, reward_use_chances=reward_use_chances)
        return (profit, task_num)

    def plot_training_progress(self, save_path=None, window=50, show_plot=False):
        """
        绘制PPO训练进度图表

        参数:
            save_path: 图片保存路径，如果为None则不保存
            window: 滑动平均窗口大小
            show_plot: 是否显示图表
        """
        if len(self.all_critic_losses) == 0 or len(self.all_actor_losses) == 0 or len(self.all_klds) == 0:
            _log_warn('警告: 训练历史记录为空')
            return
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'PPO训练进度监控 (Epoch {self.current_epoch})', fontsize=16, fontweight='bold')
        critic_losses = self.all_critic_losses
        actor_losses = self.all_actor_losses
        klds = self.all_klds

        def moving_average(data, window_size):
            return np.convolve(data, np.ones(window_size) / window_size, mode='valid')
        axes[0, 0].plot(critic_losses, alpha=0.3, color='blue', label='原始值')
        if len(critic_losses) >= window:
            ma_critic = moving_average(critic_losses, window)
            axes[0, 0].plot(range(window - 1, len(critic_losses)), ma_critic, color='blue', linewidth=2, label=f'{window}步滑动平均')
        axes[0, 0].set_title('Critic损失')
        axes[0, 0].set_xlabel('更新步数')
        axes[0, 0].set_ylabel('损失')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 1].plot(actor_losses, alpha=0.3, color='red', label='原始值')
        if len(actor_losses) >= window:
            ma_actor = moving_average(actor_losses, window)
            axes[0, 1].plot(range(window - 1, len(actor_losses)), ma_actor, color='red', linewidth=2, label=f'{window}步滑动平均')
        axes[0, 1].set_title('Actor损失')
        axes[0, 1].set_xlabel('更新步数')
        axes[0, 1].set_ylabel('损失')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[1, 0].plot(klds, alpha=0.3, color='green', label='原始值')
        if len(klds) >= window:
            ma_kld = moving_average(klds, window)
            axes[1, 0].plot(range(window - 1, len(klds)), ma_kld, color='green', linewidth=2, label=f'{window}步滑动平均')
        axes[1, 0].axhline(y=0.01, color='orange', linestyle='--', label='收敛阈值(0.01)')
        axes[1, 0].axhline(y=0.05, color='red', linestyle='--', label='警告阈值(0.05)')
        axes[1, 0].set_title('KL散度')
        axes[1, 0].set_xlabel('更新步数')
        axes[1, 0].set_ylabel('KL散度')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        def normalize(data):
            if len(data) == 0:
                return []
            data = np.array(data)
            return (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-08)
        if len(critic_losses) > 0 and len(actor_losses) > 0 and (len(klds) > 0):
            min_len = min(len(critic_losses), len(actor_losses), len(klds))
            norm_critic = normalize(critic_losses[:min_len])
            norm_actor = normalize(actor_losses[:min_len])
            norm_kld = normalize(klds[:min_len])
            axes[1, 1].plot(norm_critic, label='Critic损失(归一化)', alpha=0.7)
            axes[1, 1].plot(norm_actor, label='Actor损失(归一化)', alpha=0.7)
            axes[1, 1].plot(norm_kld, label='KL散度(归一化)', alpha=0.7)
            axes[1, 1].set_title('归一化指标对比')
            axes[1, 1].set_xlabel('更新步数')
            axes[1, 1].set_ylabel('归一化值')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        stats_text = f'训练统计:\n'
        stats_text += f'总更新步数: {len(critic_losses)}\n'
        stats_text += f'最终Critic损失: {critic_losses[-1]:.4f}\n' if critic_losses else 'N/A\n'
        stats_text += f'最终Actor损失: {actor_losses[-1]:.4f}\n' if actor_losses else 'N/A\n'
        stats_text += f'最终KL散度: {klds[-1]:.4f}\n' if klds else 'N/A\n'
        plt.figtext(0.02, 0.02, stats_text, fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray'))
        plt.tight_layout()
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            _logger.info(f'训练进度图已保存至: {save_path}')
        if show_plot:
            plt.show()
        else:
            plt.close()

    def plot_training_simple(self, save_path=None):
        """
        简化的训练进度绘图函数

        参数:
            save_path: 图片保存路径
        """
        if len(self.all_critic_losses) == 0 or len(self.all_actor_losses) == 0 or len(self.all_klds) == 0:
            _log_warn('警告: 训练历史记录为空')
            return
        plt.figure(figsize=(12, 8))
        plt.subplot(2, 2, 1)
        plt.plot(self.all_critic_losses)
        plt.title('Critic损失')
        plt.xlabel('更新步数')
        plt.grid(True, alpha=0.3)
        plt.subplot(2, 2, 2)
        plt.plot(self.all_actor_losses)
        plt.title('Actor损失')
        plt.xlabel('更新步数')
        plt.grid(True, alpha=0.3)
        plt.subplot(2, 2, 3)
        plt.plot(self.all_klds)
        plt.axhline(y=0.05, color='r', linestyle='--', label='KL阈值')
        plt.title('KL散度')
        plt.xlabel('更新步数')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.subplot(2, 2, 4)
        plt.plot(self.all_critic_losses, label='Critic损失')
        plt.plot(self.all_actor_losses, label='Actor损失')
        plt.plot(self.all_klds, label='KL散度')
        plt.title('所有指标')
        plt.xlabel('更新步数')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            _logger.info(f'简化训练图已保存至: {save_path}')

    def plot_training_progress_English(self, save_path=None, window=50, show_plot=True):
        """
        Plot PPO training progress charts

        Args:
            save_path: Path to save the image, if None then not saved
            window: Moving average window size
            show_plot: Whether to display the chart
        """
        if len(self.all_critic_losses) == 0 or len(self.all_actor_losses) == 0 or len(self.all_klds) == 0:
            _log_warn('Warning: Training history is empty')
            return
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'PPO Training Progress Monitoring (Epoch {self.current_epoch})', fontsize=16, fontweight='bold')
        critic_losses = self.all_critic_losses
        actor_losses = self.all_actor_losses
        klds = self.all_klds

        def moving_average(data, window_size):
            return np.convolve(data, np.ones(window_size) / window_size, mode='valid')
        axes[0, 0].plot(critic_losses, alpha=0.3, color='blue', label='Raw values')
        if len(critic_losses) >= window:
            ma_critic = moving_average(critic_losses, window)
            axes[0, 0].plot(range(window - 1, len(critic_losses)), ma_critic, color='blue', linewidth=2, label=f'{window}-step moving average')
        axes[0, 0].set_title('Critic Loss')
        axes[0, 0].set_xlabel('Update Steps')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 1].plot(actor_losses, alpha=0.3, color='red', label='Raw values')
        if len(actor_losses) >= window:
            ma_actor = moving_average(actor_losses, window)
            axes[0, 1].plot(range(window - 1, len(actor_losses)), ma_actor, color='red', linewidth=2, label=f'{window}-step moving average')
        axes[0, 1].set_title('Actor Loss')
        axes[0, 1].set_xlabel('Update Steps')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[1, 0].plot(klds, alpha=0.3, color='green', label='Raw values')
        if len(klds) >= window:
            ma_kld = moving_average(klds, window)
            axes[1, 0].plot(range(window - 1, len(klds)), ma_kld, color='green', linewidth=2, label=f'{window}-step moving average')
        axes[1, 0].axhline(y=0.01, color='orange', linestyle='--', label='Convergence threshold (0.01)')
        axes[1, 0].axhline(y=0.05, color='red', linestyle='--', label='Warning threshold (0.05)')
        axes[1, 0].set_title('KL Divergence')
        axes[1, 0].set_xlabel('Update Steps')
        axes[1, 0].set_ylabel('KL Divergence')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        def normalize(data):
            if len(data) == 0:
                return []
            data = np.array(data)
            return (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-08)
        if len(critic_losses) > 0 and len(actor_losses) > 0 and (len(klds) > 0):
            min_len = min(len(critic_losses), len(actor_losses), len(klds))
            norm_critic = normalize(critic_losses[:min_len])
            norm_actor = normalize(actor_losses[:min_len])
            norm_kld = normalize(klds[:min_len])
            axes[1, 1].plot(norm_critic, label='Critic Loss (normalized)', alpha=0.7)
            axes[1, 1].plot(norm_actor, label='Actor Loss (normalized)', alpha=0.7)
            axes[1, 1].plot(norm_kld, label='KL Divergence (normalized)', alpha=0.7)
            axes[1, 1].set_title('Normalized Metrics Comparison')
            axes[1, 1].set_xlabel('Update Steps')
            axes[1, 1].set_ylabel('Normalized Value')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        stats_text = f'Training Statistics:\n'
        stats_text += f'Total Update Steps: {len(critic_losses)}\n'
        stats_text += f'Final Critic Loss: {critic_losses[-1]:.4f}\n' if critic_losses else 'N/A\n'
        stats_text += f'Final Actor Loss: {actor_losses[-1]:.4f}\n' if actor_losses else 'N/A\n'
        stats_text += f'Final KL Divergence: {klds[-1]:.4f}\n' if klds else 'N/A\n'
        plt.figtext(0.02, 0.02, stats_text, fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray'))
        plt.tight_layout()
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        if show_plot:
            plt.show()
        else:
            plt.close()

    def plot_training_simple_English(self, save_path=None):
        """
        Simplified training progress plotting function

        Args:
            save_path: Path to save the image
        """
        if len(self.all_critic_losses) == 0 or len(self.all_actor_losses) == 0 or len(self.all_klds) == 0:
            _log_warn('Warning: Training history is empty')
            return
        plt.figure(figsize=(12, 8))
        plt.subplot(2, 2, 1)
        plt.plot(self.all_critic_losses)
        plt.title('Critic Loss')
        plt.xlabel('Update Steps')
        plt.grid(True, alpha=0.3)
        plt.subplot(2, 2, 2)
        plt.plot(self.all_actor_losses)
        plt.title('Actor Loss')
        plt.xlabel('Update Steps')
        plt.grid(True, alpha=0.3)
        plt.subplot(2, 2, 3)
        plt.plot(self.all_klds)
        plt.axhline(y=0.05, color='r', linestyle='--', label='KL Threshold')
        plt.title('KL Divergence')
        plt.xlabel('Update Steps')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.subplot(2, 2, 4)
        plt.plot(self.all_critic_losses, label='Critic Loss')
        plt.plot(self.all_actor_losses, label='Actor Loss')
        plt.plot(self.all_klds, label='KL Divergence')
        plt.title('All Metrics')
        plt.xlabel('Update Steps')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

    def save_training_history(self, file_path):
        history = {'critic_losses': self.all_critic_losses, 'actor_losses': self.all_actor_losses, 'klds': self.all_klds, 'current_epoch': self.current_epoch}
        os.makedirs(os.path.dirname(file_path) if os.path.dirname(file_path) else '.', exist_ok=True)
        with open(file_path, 'wb') as f:
            pickle.dump(history, f)
        _logger.info(f'训练历史已保存至: {file_path}')

    def save_critic(self, file_path):
        """将训练过程的损失值保存到CSV文件"""
        with open(file_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['epoch', 'Critic_Loss', 'Actor_Loss', 'KLD'])
            min_length = min(len(self.all_critic_losses), len(self.all_actor_losses), len(self.all_klds))
            for step in range(min_length):
                writer.writerow([step, self.all_critic_losses[step], self.all_actor_losses[step], self.all_klds[step]])

def collate_fn(batch):
    features, log_probs, actions, advantages, returns = zip(*batch)
    log_probs = torch.tensor(log_probs, dtype=torch.float32)
    advantages = torch.tensor(advantages, dtype=torch.float32)
    returns = torch.tensor(returns, dtype=torch.float32)
    return (features, log_probs, advantages, actions, returns)

class PolicyNet(nn.Module):

    def __init__(self, dim_in, hidden_dim, activation: str='tanh'):
        super().__init__()
        act = nn.ReLU if str(activation).lower() == 'relu' else nn.Tanh
        self.feature_net = nn.Sequential(nn.Linear(dim_in, hidden_dim), act(), nn.Linear(hidden_dim, hidden_dim), act())
        self.scoring_net = nn.Linear(hidden_dim, 1)
        for layer in self.feature_net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)
        nn.init.orthogonal_(self.scoring_net.weight, gain=0.01)

    def forward(self, x):
        """
        单一样本前向传播

        Args:
            x: 节点特征矩阵 [N, 8]

        Returns:
            prob: 选择每个节点的概率 [N]
        """
        features = self.feature_net(x)
        scores = self.scoring_net(features).squeeze(-1)
        max_scores = torch.max(scores, dim=0)[0]
        stable_scores = scores - max_scores
        prob = F.softmax(stable_scores, dim=0)
        return prob

    def forward_batch(self, inputs):
        """
        批量前向传播 - 处理多个图

        Args:
            inputs: (sizes, x) 元组
                sizes: 每个图的节点数列表 [batch_size]
                x: 拼接后的节点特征 [total_nodes, 8]

        Returns:
            probs: 每个图的节点概率分布列表
        """
        sizes, x = inputs
        features = self.feature_net(x)
        scores = self.scoring_net(features).squeeze(-1)
        scores_split = scores.split(sizes)
        probs = [F.softmax(graph_scores, dim=0) for graph_scores in scores_split]
        return probs

    def get_action(self, x, return_prob=False):
        """
        根据概率分布选择动作

        Args:
            x: 节点特征矩阵 [N, 8]
            return_prob: 是否返回选择概率

        Returns:
            action: 选择的节点索引
            prob: 如果return_prob=True，返回选择概率
        """
        with torch.no_grad():
            probs = self.forward(x)
            action_dist = Categorical(probs)
            action = action_dist.sample()
            if return_prob:
                return (action.item(), probs[action].item())
            else:
                return action.item()

class ValueNet(nn.Module):

    def __init__(self, dim_in, dim, activation: str='tanh'):
        super().__init__()
        act = nn.ReLU if str(activation).lower() == 'relu' else nn.Tanh
        self.critic_agg0 = nn.Sequential(nn.Linear(dim_in, dim), act(), nn.Linear(dim, dim), act())
        self.critic_agg = nn.Sequential(nn.Linear(dim, dim), nn.Identity(), nn.Linear(dim, 1))
        self.register_buffer('value_mu', torch.zeros(()))
        self.register_buffer('value_sigma', torch.ones(()))
        for layer in self.critic_agg0:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)
        for layer in self.critic_agg:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)
        out_layer = self.critic_agg[-1]
        nn.init.orthogonal_(out_layer.weight, gain=0.01)
        nn.init.constant_(out_layer.bias, 0.0)

    def forward(self, x):
        window_emb = self.critic_agg0(x)
        state_vec = window_emb.mean(dim=0)
        w = self.critic_agg(state_vec)[..., 0]
        return self.denormalize(w)

    def forward_normalized(self, x):
        """归一化空间的价值（直接对 (T - mu) / sigma 回归的量）。"""
        window_emb = self.critic_agg0(x)
        state_vec = window_emb.mean(dim=0)
        return self.critic_agg(state_vec)[..., 0]

    def forward_batch(self, inputs):
        sizes, x = inputs
        x = self.critic_agg0(x)
        features_split = x.split(sizes)
        state_vecs = []
        for graph_features in features_split:
            graph_representation = graph_features.mean(dim=0)
            state_vecs.append(graph_representation)
        state_vecs = torch.stack(state_vecs)
        values = self.critic_agg(state_vecs).squeeze(-1)
        return self.denormalize(values)

    def forward_normalized_batch(self, inputs):
        """归一化空间的批量价值（训练时使用）。"""
        sizes, x = inputs
        x = self.critic_agg0(x)
        state_vecs = torch.stack([p.mean(dim=0) for p in x.split(sizes)])
        return self.critic_agg(state_vecs).squeeze(-1)

    def denormalize(self, w):
        """归一化空间 -> 原始空间：V_raw = sigma * w + mu。"""
        return self.value_sigma * w + self.value_mu

    @torch.no_grad()
    def set_normalization(self, mu: float, sigma: float, preserve_raw: bool=True):
        """
        更新价值归一化统计（PopArt 的输出层调整）。

        参数
        ----
        mu, sigma : float
            新的运行统计（回报均值 / 标准差）。
        preserve_raw : bool
            True  —— 调整输出层，使**原始价值预测保持不变**
                     （sigma*w + mu 不变），网络无需重新学习偏移；
                     这是 PopArt 的核心：归一化统计漂移时原始函数连续。
            False —— 首次初始化：直接把输出层偏置清零
                     （归一化空间的均值对应 w = 0），权重保持初始尺度。
                     此时网络本就是随机初始化，没有需要保持的原始函数。
        """
        mu = float(mu)
        sigma = max(float(sigma), 1e-06)
        old_mu = float(self.value_mu.item())
        old_sigma = float(self.value_sigma.item())
        last = self.critic_agg[-1]
        if preserve_raw and old_sigma > 0.0:
            a = old_sigma / sigma
            c = (old_mu - mu) / sigma
            last.weight.mul_(a)
            last.bias.mul_(a).add_(c)
        else:
            last.bias.zero_()
        self.value_mu.fill_(mu)
        self.value_sigma.fill_(sigma)

def solve_problems_batch(problems, actor, critic, ids, device, exploration, gamma=0.99, gae_lambda=0.95, normalize_advantages=True):
    buffer = []
    task_num = []
    critic_losses = []
    episode_returns = []
    episode_lengths = []
    for i, problem in enumerate(problems):
        t1 = time.time()
        result = problem.solve_problem_ppo(actor, critic, device, train_model=exploration)
        t2 = time.time()
        buffer.append(result[0])
        task_num.append(result[1])
        features, log_probs, actions, values, rewards = result[0]
        total_return = sum(rewards)
        episode_length = len(rewards)
        episode_returns.append(total_return)
        episode_lengths.append(episode_length)
        returns = calculate_returns(rewards, gamma)
        returns_tensor = torch.tensor(returns, dtype=torch.float32)
        values_tensor = torch.tensor(values, dtype=torch.float32)
        critic_loss = F.mse_loss(values_tensor, returns_tensor).item()
        critic_losses.append(critic_loss)
        _logger.info(f'问题 {ids[i]}: 收益={task_num[-1]}, 回报={total_return:.2f}, Critic Loss={critic_loss:.4f}, Time = {t2 - t1:.2f}')
    _mu = float(critic.value_mu.item()) if hasattr(critic, 'value_mu') else 0.0
    _sigma = float(critic.value_sigma.item()) if hasattr(critic, 'value_sigma') else 1.0
    return get_buffer_data(buffer, gamma=gamma, lambda_=gae_lambda, normalize_advantages=normalize_advantages, value_mu=_mu, value_sigma=_sigma)

def get_buffer_data(buffer, gamma=0.99, lambda_=0.95, normalize_advantages=True, value_mu: float=0.0, value_sigma: float=1.0):
    """
    从经验回放缓冲区中提取并处理数据

    参数:
        buffer: 经验缓冲区
        gamma: 折扣因子
        lambda_: GAE参数
        normalize_advantages: 是否标准化优势函数
        value_mu, value_sigma: 价值归一化统计（PopArt）。
            ``returns_buffer`` 里存的是**归一化空间**的回归目标
            ``(T - mu) / sigma``，与 critic 的归一化输出同尺度。

    返回:
        处理后的训练数据
    """
    features_buffer = []
    log_probs_buffer = []
    advantages_buffer = []
    returns_buffer = []
    actions_buffer = []
    sigma = max(float(value_sigma), 1e-06)
    mu = float(value_mu)
    for features, log_probs, actions, values, rewards in buffer:
        features_buffer.extend(features)
        log_probs_buffer.extend(log_probs)
        actions_buffer.extend(actions)
        advantages = calculate_advantages(rewards, values, gamma, lambda_, normalize=False)
        advantages_buffer.extend(advantages)
        returns = calculate_returns(rewards, gamma)
        returns_buffer.extend([(r - mu) / sigma for r in returns])
    if normalize_advantages and len(advantages_buffer) > 0:
        advantages_buffer = normalize_advantage_list(advantages_buffer)
    buffer_data = list(zip(features_buffer, log_probs_buffer, actions_buffer, advantages_buffer, returns_buffer))
    return buffer_data

def normalize_advantage_list(advantages):
    """
    整 batch 作用域的优势归一化。

    与逐 episode 归一化的区别：这里用**整个 batch** 的均值/标准差，
    因此不同难度 episode 之间的相对优势幅度得以保留。

    使用 unbiased=False：单样本时 std=0（unbiased 会得到 NaN 并污染整个 batch）；
    分母下限 clamp_min(eps) 防止除零。
    """
    advantages = torch.tensor(advantages, dtype=torch.float32)
    std = advantages.std(unbiased=False)
    return ((advantages - advantages.mean()) / std.clamp_min(1e-06)).tolist()

def calculate_returns(rewards, gamma):
    """计算折扣回报"""
    returns = []
    return_cum = 0
    for reward in reversed(rewards):
        return_cum = reward + gamma * return_cum
        returns.append(return_cum)
    returns.reverse()
    return returns

def calculate_advantages(rewards, values, discount_factor, trace_decay, normalize=False):
    advantages = []
    advantage = 0
    next_value = 0
    for r, v in zip(reversed(rewards), reversed(values)):
        td_error = r + next_value * discount_factor - v
        advantage = td_error + advantage * discount_factor * trace_decay
        next_value = v
        advantages.insert(0, advantage)
    advantages = torch.tensor(advantages)
    if normalize:
        std = advantages.std(unbiased=False)
        advantages = (advantages - advantages.mean()) / std.clamp_min(1e-06)
    return advantages

def train_model(actor, critic, dataloader, device, clip_epsilon, entropy_coef: float=0.0):
    klds = []
    critic_losses = []
    critic_losses_norm = []
    actor_losses = []
    clip_fractions = []
    entropy_losses = []
    for features, old_log_probs, advantages, actions, returns in dataloader:
        features = [x.to(device) for x in features]
        sizes = [len(x) for x in features]
        x = torch.cat(features, dim=0)
        inputs = (sizes, x)
        old_log_probs = old_log_probs.to(device)
        advantages = advantages.to(device)
        returns = returns.to(device)
        critic.optimizer.zero_grad()
        values_new = critic.forward_normalized_batch(inputs)
        critic_loss = F.mse_loss(values_new, returns)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
        critic.optimizer.step()
        sigma = float(getattr(critic, 'value_sigma', 1.0).item() if hasattr(critic, 'value_sigma') else 1.0)
        critic_loss_raw = critic_loss.item() * sigma * sigma
        critic_loss_norm = critic_loss.item()
        actor.optimizer.zero_grad()
        probs_new_full = actor.forward_batch(inputs)
        probs_new_list = []
        action_idx = 0
        for i, graph_probs in enumerate(probs_new_full):
            action_prob = graph_probs[actions[action_idx]]
            probs_new_list.append(action_prob)
            action_idx += 1
        probs_new = torch.stack(probs_new_list)
        log_probs_new = torch.log(probs_new.clamp_min(1e-30))
        log_ratios = log_probs_new - old_log_probs
        ratios = torch.exp(log_ratios)
        surr1 = ratios * advantages
        surr2 = torch.clamp(ratios, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()
        entropy_value = 0.0
        if entropy_coef and entropy_coef > 0.0:
            ent_per_graph = []
            for graph_probs in probs_new_full:
                log_p = torch.log(graph_probs.clamp_min(1e-30))
                ent_per_graph.append(-(graph_probs * log_p).sum())
            entropy_mean = torch.stack(ent_per_graph).mean()
            actor_loss = actor_loss - entropy_coef * entropy_mean
            entropy_value = entropy_mean.item()
        with torch.no_grad():
            approx_kl = (ratios - 1.0 - log_ratios).mean().item()
            clipped = (ratios < 1.0 - clip_epsilon) | (ratios > 1.0 + clip_epsilon)
            clip_fraction = clipped.float().mean().item()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
        actor.optimizer.step()
        klds.append(approx_kl)
        actor_losses.append(actor_loss.item())
        critic_losses.append(critic_loss_raw)
        critic_losses_norm.append(critic_loss_norm)
        clip_fractions.append(clip_fraction)
        entropy_losses.append(entropy_value)
    return (klds, critic_losses, actor_losses, clip_fractions, entropy_losses, critic_losses_norm)
