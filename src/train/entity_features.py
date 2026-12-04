from __future__ import annotations
from typing import Optional
import numpy as np
BASE_FEATURE_DIM = 8
BUDGET_FEATURE_DIM = 2
FULL_FEATURE_DIM = BASE_FEATURE_DIM + BUDGET_FEATURE_DIM

def compute_budget_features(task_chances: dict, task_dict: dict, init_task_chances: Optional[dict]=None):
    """
    计算 2 维全局预算特征。

    与 ``ProblemEnity.get_pre_windows`` 中的实现**逐行等价**。

    Parameters
    ----------
    task_chances : dict
        当前剩余完成机会 {task_id: chances}
    task_dict : dict
        {task_id(str): TaskEntity}
    init_task_chances : dict, optional
        初始机会字典（用于算「占初始的比例」）。None 时退化为当前值，
        此时比例恒为 1.0。

    Returns
    -------
    (budget_prio, budget_ch) : (float, float)
    """
    init = init_task_chances if init_task_chances else task_chances
    w_rem = w_init = 0.0
    c_rem = c_init = 0.0
    for tid, ch in task_chances.items():
        task = task_dict.get(str(tid))
        prio = task.priority if task is not None else 0
        w_rem += ch * prio
        c_rem += ch
        ch0 = init.get(tid, ch)
        w_init += ch0 * prio
        c_init += ch0
    budget_prio = w_rem / w_init if w_init > 0 else 0.0
    budget_ch = c_rem / c_init if c_init > 0 else 0.0
    return (float(budget_prio), float(budget_ch))

def normalize_feature_matrix(inputs, hcps_value):
    import torch
    cols = inputs.shape[1]

    def _minmax(idx):
        if idx >= cols:
            return
        col = inputs[:, idx]
        lo = col.min()
        hi = col.max()
        if hi - lo == 0:
            inputs[:, idx] = 0
        else:
            inputs[:, idx] = (col - lo) / (hi - lo)
    mode = hcps_value('feature_per_norm')
    if mode == 'log':
        inputs[:, 0] = torch.log(inputs[:, 0] + 1.0)
    elif mode == 'minmax':
        lo = inputs[:, 0].min()
        hi = inputs[:, 0].max()
        inputs[:, 0] = (inputs[:, 0] - lo) / (hi - lo) if hi > lo else torch.zeros_like(inputs[:, 0])
    _minmax(1)
    if cols > 2:
        inputs[:, 2] = 1.0 / inputs[:, 2]
    _minmax(3)
    _minmax(4)
    if cols > 5 and (not hcps_value('feature_use_sort_num')):
        inputs[:, 5] = 0.0
    if cols > 6:
        inputs[:, 6] = inputs[:, 6] / hcps_value('priority_norm_divisor')
    if cols > 7:
        base = hcps_value('duration_norm_base')
        inputs[:, 7] = (inputs[:, 7] - base) / base
    return inputs

def normalize_numpy(raw: np.ndarray, hcps_value, min_max: Optional[np.ndarray]=None, budget: Optional[tuple]=None) -> np.ndarray:
    """
    numpy 版归一化。

    与 :func:`normalize_feature_matrix` **语义等价**，但接受外部提供的
    min/max 统计量 —— 因为解析式估值器只重建**目标轨道**的候选，
    而 minmax 需要**全局**候选集的范围（见
    ``normalize_feature_matrix``）。

    Parameters
    ----------
    raw : np.ndarray, shape (N, 8)
        **未归一化**的原始特征（前 8 维）。
    hcps_value : callable
        同 :func:`normalize_feature_matrix`。
    min_max : np.ndarray, optional
        shape (8, 2)，每列 [min, max]。None 时用 raw 自身的 min/max
        （仅在 raw 已含全局候选时正确）。
    budget : tuple, optional
        (budget_prio, budget_ch)。None 时**不追加**预算维。

    Returns
    -------
    np.ndarray, shape (N, 8) 或 (N, 10)
    """
    if raw.size == 0:
        return raw
    out = raw.astype(float).copy()
    cols = out.shape[1]
    if min_max is None:
        lo = out.min(axis=0)
        hi = out.max(axis=0)
    else:
        lo = min_max[:, 0]
        hi = min_max[:, 1]

    def _minmax(idx):
        if idx >= cols:
            return
        if hi[idx] - lo[idx] == 0:
            out[:, idx] = 0.0
        else:
            out[:, idx] = (out[:, idx] - lo[idx]) / (hi[idx] - lo[idx])
    mode = hcps_value('feature_per_norm')
    if mode == 'log':
        out[:, 0] = np.log(out[:, 0] + 1.0)
    elif mode == 'minmax':
        mlo, mhi = (lo[0], hi[0])
        out[:, 0] = (out[:, 0] - mlo) / (mhi - mlo) if mhi > mlo else np.zeros_like(out[:, 0])
    _minmax(1)
    if cols > 2:
        with np.errstate(divide='ignore', invalid='ignore'):
            out[:, 2] = np.where(out[:, 2] != 0, 1.0 / out[:, 2], 0.0)
    _minmax(3)
    _minmax(4)
    if cols > 5 and (not hcps_value('feature_use_sort_num')):
        out[:, 5] = 0.0
    if cols > 6:
        out[:, 6] = out[:, 6] / hcps_value('priority_norm_divisor')
    if cols > 7:
        base = hcps_value('duration_norm_base')
        out[:, 7] = (out[:, 7] - base) / base
    if budget is not None:
        extra = np.empty((out.shape[0], BUDGET_FEATURE_DIM), dtype=float)
        extra[:, 0] = budget[0]
        extra[:, 1] = budget[1]
        out = np.concatenate([out, extra], axis=1)
    return out
if __name__ == '__main__':
    import torch

    class _Cfg:
        feature_per_norm = 'log'
        feature_use_sort_num = False
        priority_norm_divisor = 10.0
        duration_norm_base = 15000.0

    def _hv(name):
        return getattr(_Cfg, name)
    torch.manual_seed(0)
    x = torch.rand(7, 8) * torch.tensor([200.0, 30000.0, 3.0, 9.0, 5.0, 6.0, 9.0, 20000.0])
    y = x.clone()
    normalize_feature_matrix(y, _hv)
    print('[entity_features] 自检')
    print('  输入形状:', tuple(x.shape), ' -> 输出形状:', tuple(y.shape))
    print('  归一化后列范围:')
    for i in range(y.shape[1]):
        print(f'    col{i}: [{y[:, i].min():.4f}, {y[:, i].max():.4f}]')
    n = normalize_numpy(x.numpy(), _hv, budget=(0.5, 0.25))
    print('  numpy 版形状:', n.shape)
    assert n.shape == (7, 10), 'numpy 版应追加 2 维预算特征'
    print('\n  ✓ 归一化模块自检通过')
