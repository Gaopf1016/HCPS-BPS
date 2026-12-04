"""
entity_loader.py —— 问题实例（数据）的加载与预处理。

职责
----
把「磁盘上的 json 实例文件」变成「可求解的 ``ProblemEnity``」，
供主入口、串行采集与并行 worker 三处共用。

为什么单独成文件
----------------
此前实例加载逻辑在代码库里存在**三份重复实现**：

* ``main_test.generate_problem``      —— 主入口加载测试实例
* ``entity_PPO.generate_problem_this`` —— 串行采集路径
* ``entity_parallel._load_problem``    —— 并行 worker 内部

三份的差异只在「路径拼接方式」与「是否调用 ``pre_work()``」，
解析主体完全相同。重复实现意味着：**改一处忘另一处**就会出现
主进程与 worker 行为不一致的诡异 bug（并行路径最难查）。
本模块把逻辑收敛为唯一事实来源。

对外接口
--------
* :func:`list_instance_files` —— 列出实例目录里的 json 文件（按名排序）
* :func:`build_problem`      —— 构造 ``ProblemEnity``（**不**做预处理）
* :func:`load_problem`       —— 构造 + ``pre_work()`` 预处理
* :func:`load_test_problems` —— 按配置批量加载测试实例

关于 ``pre_work``
-----------------
``ProblemEnity.pre_work()`` 内部已调用 ``pre_quality_min`` 与
``pre_roll_pitch_k_b``，外部**不要**重复调用。

实例下标约定
------------
``problem_index`` 是**按文件名排序后**的下标，因此实例的加载顺序
在不同机器/文件系统上是一致的（不依赖 ``os.listdir`` 的原始顺序）。
"""
from __future__ import annotations
import json
import os
_EPOCH_MS = 1672502400000

def list_instance_files(instance_dir: str) -> list:
    """
    列出实例目录下的文件名（按名排序）。

    参数
    ----
    instance_dir : str
        实例目录，内含若干 json 实例文件

    返回
    ----
    list[str]
        排序后的文件名列表
    """
    return sorted(os.listdir(instance_dir))

def build_problem(instance_dir: str, problem_index: int, front_windows_num: str, hcps=None):
    """
    从数据目录读取第 ``problem_index`` 个实例并构造 ``ProblemEnity``。

    **不**做预处理（不调用 ``pre_work()``）——需要求解时用
    :func:`load_problem`。

    参数
    ----
    instance_dir : str
        数据目录，内含若干 json 实例文件
    problem_index : int
        实例序号（按文件名排序后的下标）
    front_windows_num : str
        前沿窗口标记（如 ``'ANTI'``）
    hcps : object, optional
        HCPS 结构常数容器（需支持 ``getattr(hcps, name)``）；
        None 时 ``ProblemEnity`` 回退到内置默认值

    返回
    ----
    problem : ProblemEnity
    instanceStr : str
        实例文件名
    """
    from entity_Agile_satellite import SatEntity, TaskEntity, TWEntity, ProblemEnity
    instanceStr = list_instance_files(instance_dir)[problem_index]
    biggest_roll = -90
    biggest_pitch = -90
    smallest_roll = 90
    smallest_pitch = 90
    with open(os.path.join(instance_dir, instanceStr), 'r') as json_f:
        df1 = json.load(json_f)
        S = []
        sat_dict = {}
        for satID in df1['new_sat_set']:
            sat = SatEntity(satID['id'], satID['orbit_num'], satID['image_no_per_orbit'], satID['roll_speed'], satID['roll_min'], satID['roll_max'], satID['need_zero'], satID['gap_min'])
            sat_dict[satID['id']] = sat
            S.append(sat)
        T = []
        task_dict = {}
        for task_all in df1['new_task_set']:
            task = TaskEntity(task_all['id'], task_all['priority'], task_all['duration'], task_all['image_quality'])
            task_dict[task_all['id']] = task
            T.append(task)
            for s in sat_dict.values():
                s.task_windows[task_all['id']] = []
        W = []
        tw_dict = {}
        for i in df1['new_windows_set']:
            window = TWEntity(i['id'], task_dict[i['task']], sat_dict[i['satellite']], i['orbit_no'], i['start_time'] - _EPOCH_MS, i['end_time'] - _EPOCH_MS, i['topTime'] - _EPOCH_MS, i['roll_pitch']['startTime'], i['roll_pitch']['topTime'], i['roll_pitch']['endTime'])
            biggest_roll = max(biggest_roll, window.start_theta[0], window.end_theta[0], window.top_theta[0])
            smallest_roll = min(smallest_roll, window.start_theta[0], window.end_theta[0], window.top_theta[0])
            biggest_pitch = max(biggest_pitch, window.start_theta[1], window.end_theta[1], window.top_theta[1])
            smallest_pitch = min(smallest_pitch, window.start_theta[1], window.end_theta[1], window.top_theta[1])
            sat_dict[i['satellite']].windows.append(window)
            task_dict[i['task']].TWS.append(window)
            tw_dict[i['id']] = window
            W.append(window)
    g = abs(biggest_roll - smallest_roll) + abs(biggest_pitch - smallest_pitch)
    if g <= 10:
        max_tran = 11660
    elif g <= 30:
        max_tran = 5000 + 1000 * g / 1.5
    elif g <= 60:
        max_tran = 10000 + 500 * g
    elif g <= 90:
        max_tran = 16000 + 400 * g
    else:
        max_tran = 22000 + 1000 * g / 3.0
    problem = ProblemEnity(S, T, W, sat_dict, task_dict, tw_dict, instanceStr, max_tran, front_windows_num, hcps)
    return (problem, instanceStr)

def load_problem(instance_dir: str, problem_index: int, front_windows_num: str, hcps=None):
    """
    构造 ``ProblemEnity`` 并做预处理（``pre_work()``）。

    这是**求解前**应该用的入口。

    参数 / 返回
    ----------
    同 :func:`build_problem`，但会额外调用 ``problem.pre_work()``。
    """
    problem, instanceStr = build_problem(instance_dir, problem_index, front_windows_num, hcps)
    problem.pre_work()
    return (problem, instanceStr)

def load_test_problems(cfg, task_num: int, count: int=None) -> list:
    """
    加载并预处理一批测试实例。

    参数
    ----
    cfg : EAAIConfig
        实验配置（用到 ``cfg.paths`` / ``cfg.run`` / ``cfg.hcps``）
    task_num : int
        数据规模
    count : int, optional
        加载个数；默认取 ``cfg.run.test_problem_num``

    返回
    ----
    list[ProblemEnity]
        已预处理的实例列表
    """
    if count is None:
        count = cfg.run.test_problem_num
    instance_dir = cfg.paths.resolve_instance_dir(task_num, is_train=False)
    problems = []
    for i in range(count):
        problem, _ = load_problem(instance_dir, i, cfg.run.front_window_num, cfg.hcps)
        problems.append(problem)
    return problems
if __name__ == '__main__':
    import sys
    from logging_setup import get_logger
    _lg = get_logger(__name__)
    if len(sys.argv) < 2:
        _lg.error('用法: python entity_loader.py <实例目录> [实例下标]')
        raise SystemExit(1)
    _dir = sys.argv[1]
    _idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    _lg.info(f'[entity_loader] 实例目录: {_dir}')
    _lg.info(f'[entity_loader] 实例文件数: {len(list_instance_files(_dir))}')
    _p, _name = load_problem(_dir, _idx, 'ANTI')
    _lg.info(f'[entity_loader] 载入 {_name}')
    _lg.info(f'  卫星数={len(_p.sat_subset_dict)}  任务数={len(_p.tasks)}  窗口数={len(_p.windows)}  max_tran={_p.max_tran}')
    _lg.info(f'  初始候选窗口数={len(_p.get_pre_windows(1.0)[0])}')
    _lg.info('\n  ✓ 加载器自检通过')
