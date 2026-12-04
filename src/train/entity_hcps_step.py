"""
entity_hcps_step.py —— HCPS 单步转移与奖励的**唯一事实来源**。

为什么需要这个模块
------------------
「决策步」的语义（插入窗口 -> 消耗完成机会 -> 算即时奖励）
原本内联在 ``solve_problem_ppo`` 里。抽出来单独成模块，是为了
让这段逻辑**只存在一份**，改动 reward 口径时不会漏改。

本文件属于 **train/** 套件（已冻结）。
BPS 套件（``../bps/``）有一份**独立副本**，两边互不 import。

数值一致性
----------
``compute_step_reward`` 的**运算顺序**与重构前的内联实现逐位一致：

    reward = (finish*f6 + R_kill + R_chances*f6) + R_Trans
    reward += R_block
    reward = reward_scale * reward

顺序不同会引入浮点末位差异，进而让「重构前后结果不一致」的排查变得痛苦。
"""
import numpy as np

def compute_step_reward(feature, kill_num, soft_num, max_tran, hcps_value):
    """
    决策步的即时奖励。

    Parameters
    ----------
    feature : sequence
        被选窗口的特征向量（8 维），**必须是插入前**的取值。
    kill_num : int
        **硬击杀**任务的优先级之和（任务彻底失去所有完成机会）。
    soft_num : int
        **软击杀**任务的优先级之和（本次决策消耗了其它任务的一次机会，
        但那些任务还有剩余机会）。
    max_tran : float
        最大转换时间（用于 R_Trans 归一化）。
    hcps_value : callable
        ``name -> value`` 的取值函数（通常是 ``ProblemEnity.hcps_value``）。

    Returns
    -------
    float
        即时奖励。
    """
    finish = hcps_value('reward_finish')
    R_kill = hcps_value('reward_kill') * kill_num
    R_chances = hcps_value('reward_chances') / feature[2] if hcps_value('reward_use_chances') else 0.0
    R_Trans = hcps_value('reward_trans') * feature[1] / max_tran
    R_block = -hcps_value('reward_block') * soft_num
    reward = finish * feature[6] + R_kill + R_chances * feature[6] + R_Trans
    reward += R_block
    return hcps_value('reward_scale') * reward

def execute_decision_step(problem, trader_name, feature_index, hcps_value):
    """
    在 ``problem`` 上**原地**执行一次决策步。

    与 ``solve_problem_ppo`` 里的内联实现逐行等价（顺序也一致）：

    1. 记录被选窗口的「插入前」特征与互斥窗口集合（**深拷贝**，
       因为后续 ``update_pre_window_and_feature`` 会修改原集合）；
    2. 消耗被完成任务的一次完成机会；
    3. 真实插入窗口（触发全量特征重算）；
    4. 按插入前记录的互斥集合，逐个消耗其它任务的机会，区分硬/软击杀；
    5. 更新其它商人的候选（完成任务后它们也要删掉对应窗口）；
    6. 计算即时奖励。

    Parameters
    ----------
    problem : ProblemEnity
        待修改的问题实例（原地修改）。
    trader_name : str
        被选窗口所属的商人（轨道组）名。
    feature_index : int
        被选窗口在该商人 ``features`` 里的下标。
    hcps_value : callable
        ``name -> value`` 的取值函数。

    Returns
    -------
    (reward, feature, finish_task_id)
        即时奖励、插入前的特征向量、完成的任务 ID。
    """
    sub = problem.sat_subset_dict[trader_name]
    feature_entity = sub.features[feature_index]
    feature = feature_entity.feature
    finish_task_id = feature_entity.finish_task_id.copy()
    delete_one_task_ids_set = set(feature_entity.can_not_active_windows_after_pre_window_set)
    problem.task_chances.pop(int(finish_task_id))
    sub.insert_pre_window(feature_index, problem.max_tran, problem.task_chances)
    kill_num = 0
    soft_num = 0
    for delete_one_task_id in delete_one_task_ids_set:
        problem.task_chances[delete_one_task_id] = problem.task_chances[delete_one_task_id] - 1
        if problem.task_chances[delete_one_task_id] == 0:
            kill_num = kill_num + int(problem.task_dict[str(delete_one_task_id)].priority)
        else:
            soft_num = soft_num + int(problem.task_dict[str(delete_one_task_id)].priority)
    problem.update_pre_window_and_feature(finish_task_id, problem.max_tran, trader_name)
    reward = compute_step_reward(feature, kill_num, soft_num, problem.max_tran, hcps_value)
    return (reward, feature, finish_task_id)
