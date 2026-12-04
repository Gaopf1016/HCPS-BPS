from __future__ import annotations
import json
import os
_EPOCH_MS = 1672502400000

def list_instance_files(instance_dir: str) -> list:
    return sorted(os.listdir(instance_dir))

def build_problem(instance_dir: str, problem_index: int, front_windows_num: str, hcps=None):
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
    problem, instanceStr = build_problem(instance_dir, problem_index, front_windows_num, hcps)
    problem.pre_work()
    return (problem, instanceStr)

def load_test_problems(cfg, task_num: int, count: int=None) -> list:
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
