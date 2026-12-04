"""
main_test.py
EAAI **训练套件** 主实验入口（★ 已冻结）。

职责
----
1. 按规模训练 PPO 策略（训练 + 周期性测试 + 检查点）；
2. 训练结束后在测试集上跑一次评测。

边界
----
* 本套件**只有一条求解路径**：``ProblemEnity.solve_problem_ppo``。
* **不包含**任何搜索/推理期算法（BP* 系列在 ``../bps/`` 套件里）。
* 训练套件与 BPS 套件**互不 import**：两边各有一份独立副本。
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime
from dataclasses import fields
import numpy as np
import torch
from config import EAAIConfig
from entity_loader import load_test_problems
from entity_PPO import PPOEntity
from logging_setup import get_logger, setup_logger
_logger = get_logger(__name__)

def log_warn(msg):
    """警告 → WARNING 级日志。

    同时进控制台与 ``{output_dir}/logs/**/run.err.log``，
    方便事后只挑异常看（详见 logging_setup.py）。
    """
    _logger.warning(msg)

def run_task_num(cfg: EAAIConfig, task_num: int, checkpoint_dir: str=None, checkpoint_interval: int=50, resume_checkpoint_path: str=None, eval_only_checkpoint: str=None) -> dict:
    """
    对单个目标规模执行训练与测试。

    Parameters
    ----------
    cfg : EAAIConfig
        实验配置
    task_num : int
        任务规模
    checkpoint_dir : str, optional
        检查点保存目录，每训练 checkpoint_interval 个问题保存一次
    checkpoint_interval : int
        每多少个问题保存一次检查点，默认 100
    resume_checkpoint_path : str, optional
        从该检查点续训（恢复权重、优化器状态与训练进度）
    eval_only_checkpoint : str, optional
        **只评测模式**：跳过训练，直接加载该检查点的权重做测试。
        用于复现某次训练产出的权重在测试集上的表现。

    Returns
    -------
    dict
        本次实验的汇总指标
    """
    device = torch.device(cfg.paths.device)
    os.makedirs(cfg.paths.output_dir, exist_ok=True)
    tag = f'{cfg.run.front_window_num}_{task_num}'
    _seed = cfg.run.problem_seed % (2 ** 31 - 1)
    random.seed(_seed)
    np.random.seed(_seed % 2 ** 32)
    torch.manual_seed(_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(_seed)
    _logger.info(f'[Seed] 规模 {task_num}: 基础种子={cfg.run.problem_seed}, 实际使用={_seed}')
    test_file_path = cfg.paths.resolve_instance_dir(task_num, is_train=False)
    train_file_path = cfg.paths.resolve_instance_dir(task_num, is_train=True)
    _logger.info(f'[Data] 规模 {task_num}: 测试集={test_file_path}')
    _logger.info(f'[Data] 规模 {task_num}: 训练集={train_file_path}')
    log_root = os.path.join(cfg.paths.output_dir, 'logs')
    setup_logger(log_root, tag=tag)
    if checkpoint_dir is None:
        checkpoint_dir = get_default_checkpoint_dir(cfg.paths.output_dir, task_num, tag)
        _logger.info(f'[Checkpoint] 自动创建检查点目录: {checkpoint_dir}')
    else:
        checkpoint_dir = os.path.join(checkpoint_dir, tag)
        try:
            os.makedirs(checkpoint_dir, exist_ok=True)
            _logger.info(f'[Checkpoint] 检查点目录（按规模隔离）: {checkpoint_dir}')
        except OSError as e:
            log_warn(f'[WARN] 无法创建检查点目录 {checkpoint_dir}: {e}')
    if eval_only_checkpoint:
        try:
            os.makedirs(checkpoint_dir, exist_ok=True)
        except OSError as e:
            log_warn(f'[WARN] 无法创建检查点目录 {checkpoint_dir}: {e}')
    curve_dir = os.path.join(cfg.paths.output_dir, 'curves', tag)
    try:
        os.makedirs(curve_dir, exist_ok=True)
    except OSError:
        curve_dir = None
        log_warn('[WARN] 无法创建训练曲线目录，曲线图将落在当前工作目录')
    tb_log_dir = None
    if cfg.ppo.use_tensorboard:
        run_name = cfg.ppo.tb_run_name or f"{cfg.run.front_window_num}_{task_num}_{time.strftime('%Y%m%d_%H%M%S')}"
        tb_log_dir = os.path.join(cfg.paths.output_dir, 'tb', run_name)
    ppo = PPOEntity(cfg.ppo.state_dim, cfg.ppo.hidden_dim, device, cfg.ppo.epochs, cfg.ppo.lr, cfg.ppo.gamma, cfg.ppo.clip_epsilon, cfg.ppo.batch_size, task_num, cfg.run.front_window_num, gae_lambda=cfg.ppo.gae_lambda, normalize_advantages=cfg.ppo.normalize_advantages, activation=cfg.ppo.activation, hcps=cfg.hcps, curve_dir=curve_dir, n_parallel_workers=cfg.run.n_parallel_workers, entropy_coef=cfg.ppo.entropy_coef, tb_log_dir=tb_log_dir)
    ppo._tb_text('hparams/lr', cfg.ppo.lr)
    ppo._tb_text('hparams/gamma', cfg.ppo.gamma)
    ppo._tb_text('hparams/gae_lambda', cfg.ppo.gae_lambda)
    ppo._tb_text('hparams/clip_epsilon', cfg.ppo.clip_epsilon)
    ppo._tb_text('hparams/entropy_coef', cfg.ppo.entropy_coef)
    ppo._tb_text('hparams/epochs', cfg.ppo.epochs)
    ppo._tb_text('hparams/batch_size', cfg.ppo.batch_size)
    ppo._tb_text('hparams/problems_per_batch', cfg.run.problems_per_batch)
    ppo._tb_text('hparams/n_parallel_workers', cfg.run.n_parallel_workers)
    ppo._tb_text('hparams/seed', cfg.run.problem_seed)
    ppo._tb_text('hparams/task_num', task_num)
    ppo._tb_text('hparams/front_window_num', cfg.run.front_window_num)
    ppo._tb_text('hparams/device', cfg.paths.device)
    ppo._tb_text('hparams/run_name', os.path.basename(tb_log_dir) if tb_log_dir else 'off')
    problems_test = load_test_problems(cfg, task_num)
    save_file_path_this = os.path.join(cfg.paths.output_dir, f'result_RE_{tag}.csv')
    if eval_only_checkpoint:
        _logger.info('[EvalOnly] 跳过训练，直接加载检查点: %s', eval_only_checkpoint)
        ppo.load_checkpoint(eval_only_checkpoint, load_optimizer=False, load_history=False)
    else:
        try:
            with open(save_file_path_this, 'w', newline=''):
                pass
        except OSError as e:
            log_warn(f'[WARN] 无法重置得分曲线文件 {save_file_path_this}: {e}')
        ppo.train_PPO(cfg.run.problems_per_batch, cfg.run.problem_seed, train_file_path, cfg.run.start_problem_num, cfg.run.start_problem_num + cfg.run.train_problem_num, save_file_path_this, cfg.run.front_window_num, problems_test, cfg.ppo.exploration, checkpoint_dir=checkpoint_dir, checkpoint_interval=checkpoint_interval, resume_checkpoint_path=resume_checkpoint_path, eval_interval=cfg.ppo.log_interval, test_instance_dir=test_file_path)
        ppo.save_critic(os.path.join(cfg.paths.output_dir, f'result_RE_{tag}train.csv'))
        final_model_path = os.path.join(checkpoint_dir, 'final_model.pth')
        ppo.save_checkpoint(final_model_path, save_training_history=True)
    problems_test = load_test_problems(cfg, task_num)
    finish_nums, task_numsa, all_nums, rate, IDs = ([], [], [], [], [])
    solve_times = []
    if cfg.run.n_parallel_workers > 0:
        res = ppo.test_problems_parallel(problems_test, instance_dir=test_file_path, problem_indices=list(range(len(problems_test))))
        for finish_num, task_num, all_score, name, solve_time in (r[:5] for r in res):
            task_numsa.append(task_num)
            finish_nums.append(finish_num)
            all_nums.append(all_score)
            rate.append(round(100 * finish_num / all_score, 2))
            IDs.append(name)
            solve_times.append(solve_time)
    else:
        for problem in problems_test:
            t0 = time.time()
            finish_num, task_numa = ppo.test_PPO(problem)
            solve_times.append(time.time() - t0)
            task_numsa.append(task_numa)
            finish_nums.append(finish_num)
            all_nums.append(problem.cal_score())
            rate.append(round(100 * finish_num / all_nums[-1], 2))
            IDs.append(problem.name)
    ppo.close_parallel()
    _logger.info('训练完成:')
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
    with open(os.path.join(cfg.paths.output_dir, f'finish_nums_{tag}.csv'), 'w', newline='') as f:
        csv.writer(f).writerow(finish_nums)
    with open(os.path.join(cfg.paths.output_dir, f'time_{tag}.csv'), 'w', newline='') as f:
        csv.writer(f).writerow([sum(solve_times) / len(solve_times)])
    log_path = os.path.join(checkpoint_dir, 'experiment_log.txt')
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f"实验时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f'任务规模: {task_num}\n')
        f.write(f'标签: {tag}\n')
        f.write(f'平均得分: {sum(finish_nums) / len(finish_nums):.2f}\n')
        f.write(f'完成率: {100 * sum(finish_nums) / sum(all_nums):.2f}%\n')
        f.write(f'检查点目录: {checkpoint_dir}\n')
        f.write(f'训练问题数: {ppo.total_problems_trained}\n')
        f.write(f'训练轮数: {ppo.current_epoch}\n')
    return {'task_num': task_num, 'tag': tag, 'mean_score': sum(finish_nums) / len(finish_nums), 'overall_rate': 100 * sum(finish_nums) / sum(all_nums), 'mean_time': sum(solve_times) / len(solve_times), 'finish_nums': finish_nums, 'checkpoint_dir': checkpoint_dir}

def build_arg_parser() -> argparse.ArgumentParser:
    """为 EAAIConfig 的每个字段生成 CLI 参数，默认值统一来自 config.py。"""
    p = argparse.ArgumentParser(description='EAAI 实验入口。所有配置字段均可从命令行覆盖。', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    cfg = EAAIConfig()
    aliases = {('run', 'task_nums'): '--task-nums', ('run', 'train_problem_num'): '--train-problem-num', ('run', 'start_problem_num'): '--start-problem-num', ('run', 'test_problem_num'): '--test-problem-num', ('run', 'problem_seed'): '--seed', ('run', 'front_window_num'): '--tag', ('run', 'problems_per_batch'): '--problems-per-batch', ('run', 'n_parallel_workers'): '--n-parallel-workers', ('paths', 'test_data_root'): '--test-data-root', ('paths', 'train_data_root'): '--train-data-root', ('paths', 'data_prefix'): '--data-prefix', ('paths', 'output_dir'): '--output-dir', ('paths', 'device'): '--device', ('ppo', 'state_dim'): '--state-dim', ('ppo', 'hidden_dim'): '--hidden-dim', ('ppo', 'epochs'): '--epochs', ('ppo', 'lr'): '--lr', ('ppo', 'gamma'): '--gamma', ('ppo', 'clip_epsilon'): '--clip-epsilon', ('ppo', 'batch_size'): '--batch-size', ('ppo', 'gae_lambda'): '--gae-lambda', ('ppo', 'entropy_coef'): '--entropy-coef', ('ppo', 'normalize_advantages'): '--normalize-advantages', ('ppo', 'exploration'): '--exploration', ('ppo', 'use_tensorboard'): '--tensorboard', ('ppo', 'tb_run_name'): '--tb-run-name'}
    section_types = {'hcps': type(cfg.hcps), 'ppo': type(cfg.ppo), 'paths': type(cfg.paths), 'run': type(cfg.run)}
    for section, section_type in section_types.items():
        group = p.add_argument_group(section.upper() if section != 'run' else '实验规模与调度')
        instance = getattr(cfg, section)
        for field_info in fields(section_type):
            name = field_info.name
            value = getattr(instance, name)
            option = aliases.get((section, name), f"--{section}-{name.lower().replace('_', '-')}")
            kwargs = {'dest': f'{section}__{name}', 'default': None, 'help': f'{section}.{name}（默认取 config.py）'}
            if isinstance(value, bool):
                group.add_argument(option, action=argparse.BooleanOptionalAction, **kwargs)
            elif isinstance(value, list):
                group.add_argument(option, type=type(value[0]) if value else str, nargs='+', **kwargs)
            else:
                group.add_argument(option, type=type(value), **kwargs)
    g = p.add_argument_group('检查点与附加操作')
    g.add_argument('--checkpoint-dir', type=str, default=None, help='检查点保存目录（默认自动创建带时间戳的目录）')
    g.add_argument('--checkpoint-interval', type=int, default=100, help='每多少个训练问题保存一次检查点')
    g.add_argument('--resume-from', type=str, default=None, help='从指定检查点续训（恢复权重、优化器状态与训练进度）')
    g.add_argument('--eval-only-from', type=str, default=None, help='只评测模式：跳过训练，直接加载该检查点的权重做测试。用于复现某次训练的测试结果')
    return p

def config_from_args(args: argparse.Namespace) -> EAAIConfig:
    """按 dataclass 字段映射命令行覆盖项；不提供的字段保持 config.py 默认值。"""
    cfg = EAAIConfig()
    for section in ('hcps', 'ppo', 'paths', 'run'):
        target = getattr(cfg, section)
        for field_info in fields(type(target)):
            value = getattr(args, f'{section}__{field_info.name}')
            if value is not None:
                setattr(target, field_info.name, value)
    if getattr(args, 'ppo__state_dim', None) is None:
        cfg.ppo.state_dim = 10 if cfg.hcps.feature_use_budget else 8
    return cfg

def main():
    args = build_arg_parser().parse_args()
    cfg = config_from_args(args)
    if cfg.run.train_problem_num <= 0 or cfg.run.start_problem_num < 0 or cfg.run.test_problem_num <= 0 or (cfg.run.problems_per_batch <= 0) or (cfg.ppo.epochs <= 0) or (cfg.ppo.batch_size <= 0) or (cfg.ppo.state_dim <= 0) or (cfg.ppo.hidden_dim <= 0) or (cfg.ppo.lr <= 0) or (not 0 <= cfg.ppo.gamma <= 1) or (not 0 <= cfg.ppo.gae_lambda <= 1) or (not 0 < cfg.ppo.clip_epsilon < 1) or (cfg.ppo.log_interval <= 0) or (args.checkpoint_interval <= 0):
        raise SystemExit('训练规模、网络维度、学习率和间隔参数必须为正；gamma/lambda 必须在 [0,1]，clip epsilon 在 (0,1)')
    log_root = os.path.join(cfg.paths.output_dir, 'logs')
    setup_logger(log_root)
    _logger.info('=' * 60)
    _logger.info('EAAI 实验配置')
    _logger.info(f'  规模      : {cfg.run.task_nums}')
    _logger.info(f'  设备      : {cfg.paths.device}')
    _logger.info('=' * 60)
    summary = []
    for task_num in cfg.run.task_nums:
        _logger.info(f'\n>>> 开始处理规模 {task_num} <<<')
        resume_path = args.resume_from
        if resume_path and os.path.exists(resume_path):
            resume_task_num = _read_checkpoint_task_num(resume_path)
            if resume_task_num is not None and resume_task_num != task_num:
                log_warn(f'[Resume][WARN] 检查点的规模为 {resume_task_num}，与当前规模 {task_num} 不符 —— 跳过续训，按新规模从头训练。')
                resume_path = None
        elif resume_path:
            log_warn(f'[Resume][WARN] 检查点不存在: {resume_path} —— 跳过续训。')
            resume_path = None
        eval_only_path = args.eval_only_from
        if eval_only_path and os.path.exists(eval_only_path):
            eval_task_num = _read_checkpoint_task_num(eval_only_path)
            if eval_task_num is not None and eval_task_num != task_num:
                log_warn(f'[EvalOnly][WARN] 检查点的规模为 {eval_task_num}，与当前规模 {task_num} 不符 —— 跳过只评测模式。')
                eval_only_path = None
        elif eval_only_path:
            log_warn(f'[EvalOnly][WARN] 检查点不存在: {eval_only_path} —— 跳过只评测模式。')
            eval_only_path = None
        summary.append(run_task_num(cfg, task_num, checkpoint_dir=args.checkpoint_dir, checkpoint_interval=args.checkpoint_interval, resume_checkpoint_path=resume_path, eval_only_checkpoint=eval_only_path))
    setup_logger(log_root)
    _logger.info('\n' + '=' * 60)
    _logger.info('全部规模完成，汇总：')
    for s in summary:
        _logger.info(f"  {s['task_num']:>5}  平均得分={s['mean_score']:.2f}  完成率={s['overall_rate']:.2f}%  单均耗时={s['mean_time']:.2f}s")
        if 'checkpoint_dir' in s:
            _logger.info(f"         检查点目录: {s['checkpoint_dir']}")
    _logger.info('=' * 60)

def _read_checkpoint_task_num(checkpoint_path: str):
    try:
        import torch
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        return ckpt.get('task_num')
    except Exception as e:
        log_warn(f'[Resume][WARN] 无法读取检查点元信息: {type(e).__name__}: {e}')
        return None

def get_default_checkpoint_dir(output_dir: str, task_num: int, tag: str) -> str:
    """
    获取默认的检查点目录。

    目录结构：output_dir/checkpoints/YYYYMMDD_HHMMSS_tag_tasknum/

    Parameters
    ----------
    output_dir : str
        输出目录
    task_num : int
        任务规模
    tag : str
        实验标签

    Returns
    -------
    str
        检查点目录路径
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    checkpoint_dir = os.path.join(output_dir, 'checkpoints', f'{timestamp}_{tag}_{task_num}')
    return checkpoint_dir
if __name__ == '__main__':
    main()
