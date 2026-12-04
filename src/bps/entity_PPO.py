import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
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
    _logger.warning(msg)

def _log_error(msg):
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
            except Exception as e:
                _log_warn(f'[TensorBoard] 初始化失败（已忽略）: {type(e).__name__}: {e}')
                self.writer = None

    def _get_collector(self):
        if self.n_parallel_workers <= 0:
            return None
        if self._collector is None:
            from entity_parallel import ParallelCollector
            self._collector = ParallelCollector(n_workers=self.n_parallel_workers, device='cpu')
        return self._collector

    def close_parallel(self):
        if self._collector is not None:
            self._collector.close()
            self._collector = None

    def test_problems_parallel(self, problems_test, instance_dir=None, problem_indices=None, bps_v2_kwargs=None):
        if problem_indices is None:
            problem_indices = list(range(len(problems_test)))
        collector = self._get_collector()
        if collector is not None and instance_dir is not None:
            raw = collector.run(instance_dir, problem_indices, self.actor, self.critic, front_windows_num=self.front_window_num, hcps=self.hcps, train_model=False, base_seed=12345, state_dim=self.state_dim, hidden_dim=self.hidden_dim, activation=self.activation, bps_v2_kwargs=bps_v2_kwargs)
            out = []
            ok = True
            for r in raw:
                rollout, profit, task_num, name, elapsed, err = r[:6]
                bps_stats = r[6] if len(r) > 6 else None
                if err is not None:
                    ok = False
                    break
                out.append((profit, task_num, None, name, elapsed, bps_stats))
            if ok and len(out) == len(problem_indices):
                res = []
                for pos, (finish_num, task_num, _, name, elapsed, tb) in enumerate(out):
                    all_score = problems_test[pos].cal_score()
                    res.append((finish_num, task_num, all_score, name, elapsed, tb))
                return res
            _log_warn('[Parallel] 测试并行路径失败，回退到串行')
        res = []
        for problem in problems_test:
            t0 = time.time()
            finish_num, task_num = self.test_PPO(problem, bps_v2_kwargs=bps_v2_kwargs)
            res.append((finish_num, task_num, problem.cal_score(), problem.name, time.time() - t0, None))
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

    def test_PPO(self, problem, reward_block=0.15, reward_use_chances=False, bps_v2_kwargs=None):
        if bps_v2_kwargs:
            from entity_branch_pool_v2 import build_branch_pool_v2
            pool_v2 = build_branch_pool_v2(actor=self.actor, device=self.device, hcps=self.hcps, bps_v2_kwargs=bps_v2_kwargs)
            if pool_v2 is not None:
                _, profit, task_num = problem.solve_problem_bps_v2(self.actor, self.device, pool_v2)
                return (profit, task_num)
        _, profit, task_num = problem.solve_problem_ppo(self.actor, self.critic, self.device, train_model=False, reward_block=reward_block, reward_use_chances=reward_use_chances)
        return (profit, task_num)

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
        features = self.feature_net(x)
        scores = self.scoring_net(features).squeeze(-1)
        max_scores = torch.max(scores, dim=0)[0]
        stable_scores = scores - max_scores
        prob = F.softmax(stable_scores, dim=0)
        return prob

    def forward_batch(self, inputs):
        sizes, x = inputs
        features = self.feature_net(x)
        scores = self.scoring_net(features).squeeze(-1)
        scores_split = scores.split(sizes)
        probs = [F.softmax(graph_scores, dim=0) for graph_scores in scores_split]
        return probs

    def get_action(self, x, return_prob=False):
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
        sizes, x = inputs
        x = self.critic_agg0(x)
        state_vecs = torch.stack([p.mean(dim=0) for p in x.split(sizes)])
        return self.critic_agg(state_vecs).squeeze(-1)

    def denormalize(self, w):
        return self.value_sigma * w + self.value_mu

    @torch.no_grad()
    def set_normalization(self, mu: float, sigma: float, preserve_raw: bool=True):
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
