from __future__ import annotations
import os
_LOCAL_DATA_ROOT = os.environ.get('HCPS_DATA_ROOT', 'data')
import os
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class HCPSConfig:
    k_upper_bound: int = 10
    mean_transition_time: float = 35101.0
    priority_weight: float = 50.0
    earliest_window_bonus: float = 50.0
    resource_pressure_a: float = 2.0
    reward_finish: float = 0.5
    reward_kill: float = -0.5
    reward_chances: float = 0.5
    reward_trans: float = -0.1
    reward_scale: float = 0.1
    duration_norm_base: float = 15000.0
    priority_norm_divisor: float = 10.0
    chance_per_min: float = 0.5
    reward_use_chances: bool = False
    reward_block: float = 0.15
    feature_per_norm: str = 'log'
    feature_use_sort_num: bool = False
    feature_use_budget: bool = True

@dataclass
class PPOConfig:
    state_dim: int = 10
    hidden_dim: int = 512
    activation: str = 'tanh'
    epochs: int = 10
    lr: float = 0.0003
    gamma: float = 0.999
    clip_epsilon: float = 0.2
    batch_size: int = 128
    gae_lambda: float = 0.95
    normalize_advantages: bool = True
    entropy_coef: float = 0.0
    exploration: bool = True
    log_interval: int = 50
    use_tensorboard: bool = True
    tb_run_name: str = ''

@dataclass
class BPSV2Config:
    enabled: bool = True
    capacity: int = 8
    theta: float = 0.0
    w_h: float = 0.5
    w_p: float = 0.5
    w_r: float = 0.0
    branch_width_ratio: float = 0.5
    branch_max_width: int = 8
    branch_min_width: int = 2
    branch_mode: str = 'fixed'
    fixed_branch_width: int = 3
    prune_mode: str = 'cum'
    gamma: float = 0.999
    min_life: int = 0
    pool_mode: str = 'top'
    pool_rng_seed: Optional[int] = 12345
    pool_temperature: float = 1.0

    def to_kwargs(self) -> dict:
        d = {'enabled': bool(self.enabled), 'capacity': int(self.capacity), 'theta': float(self.theta), 'w_h': float(self.w_h), 'w_p': float(self.w_p), 'w_r': float(self.w_r), 'branch_width_ratio': float(self.branch_width_ratio), 'branch_max_width': int(self.branch_max_width), 'branch_min_width': int(self.branch_min_width), 'branch_mode': str(self.branch_mode), 'fixed_branch_width': int(self.fixed_branch_width), 'prune_mode': str(self.prune_mode), 'gamma': float(self.gamma), 'min_life': int(self.min_life), 'pool_mode': str(self.pool_mode), 'pool_temperature': float(self.pool_temperature)}
        if self.pool_rng_seed is not None:
            d['pool_rng_seed'] = int(self.pool_rng_seed)
        return d

@dataclass
class PathConfig:
    test_data_root: str = os.path.join(_LOCAL_DATA_ROOT, 'test_date')
    train_data_root: str = os.path.join(_LOCAL_DATA_ROOT, 'train_data')
    data_prefix: str = 'china_6_'
    output_dir: str = field(default_factory=lambda: os.environ.get('EAAI_OUTPUT_DIR', 'outputs'))
    device: str = 'cpu'

    def test_instance_path(self, task_num: int) -> str:
        return os.path.join(self.test_data_root, f'{self.data_prefix}{task_num}')

    def train_instance_path(self, task_num: int) -> str:
        return os.path.join(self.train_data_root, f'{self.data_prefix}{task_num}')

    def resolve_instance_dir(self, task_num: int, is_train: bool=False):
        path = self.train_instance_path(task_num) if is_train else self.test_instance_path(task_num)
        if not os.path.isdir(path):
            available = self.available_scales(is_train)
            avail_txt = ', '.join((str(s) for s in available)) or '（无）'
            raise FileNotFoundError(f"找不到规模 {task_num} 的{('训练' if is_train else '测试')}数据目录：{path}\n  数据集根目录：{(self.train_data_root if is_train else self.test_data_root)}\n  该数据集可用规模：{avail_txt}")
        return path

    def available_scales(self, is_train: bool=False) -> list:
        root = self.train_data_root if is_train else self.test_data_root
        prefix = self.data_prefix
        if not os.path.isdir(root):
            return []
        scales = []
        for name in os.listdir(root):
            if name.startswith(prefix):
                tail = name[len(prefix):]
                if tail.isdigit():
                    scales.append(int(tail))
        return sorted(scales)

    def result_file(self, name_or_tag: str, task_num: int=None, suffix: str='') -> str:
        if task_num is None:
            return os.path.join(self.output_dir, name_or_tag)
        name = f'result_{name_or_tag}_{task_num}{suffix}.csv'
        return os.path.join(self.output_dir, name)

@dataclass
class RunConfig:
    task_nums: List[int] = field(default_factory=lambda: [700, 1000, 1500])
    train_problem_num: int = 1000
    start_problem_num: int = 0
    test_problem_num: int = 20
    problem_seed: int = 42
    front_window_num: str = 'ANTI'
    problems_per_batch: int = 10
    n_parallel_workers: int = 10
    MFE: int = 100

@dataclass
class EAAIConfig:
    hcps: HCPSConfig = field(default_factory=HCPSConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    bps_v2: BPSV2Config = field(default_factory=BPSV2Config)
    paths: PathConfig = field(default_factory=PathConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)
