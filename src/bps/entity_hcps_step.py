import copy
import numpy as np

def compute_step_reward(feature, kill_num, soft_num, max_tran, hcps_value):
    finish = hcps_value('reward_finish')
    R_kill = hcps_value('reward_kill') * kill_num
    R_chances = hcps_value('reward_chances') / feature[2] if hcps_value('reward_use_chances') else 0.0
    R_Trans = hcps_value('reward_trans') * feature[1] / max_tran
    R_block = -hcps_value('reward_block') * soft_num
    reward = finish * feature[6] + R_kill + R_chances * feature[6] + R_Trans
    reward += R_block
    return hcps_value('reward_scale') * reward

def compute_forced_reward(feature, max_tran, hcps_value):
    finish = hcps_value('reward_finish')
    R_Trans = hcps_value('reward_trans') * feature[1] / max_tran
    R_chances = hcps_value('reward_chances') / feature[2] if hcps_value('reward_use_chances') else 0.0
    R_kill = 0.0
    reward = finish * feature[6] + R_kill + R_chances * feature[6] + R_Trans
    return hcps_value('reward_scale') * reward

def execute_decision_step(problem, trader_name, feature_index, hcps_value):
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

def execute_forced_step(problem, trader_name, feature_index, hcps_value):
    sub = problem.sat_subset_dict[trader_name]
    feature = sub.features[feature_index].feature
    reward = compute_forced_reward(feature, problem.max_tran, hcps_value)
    sub.insert_pre_window(feature_index, problem.max_tran, problem.task_chances)
    return (reward, feature)

def get_candidates(problem, chance_per_max):
    if not problem.task_chances:
        return (None, {})
    chance_per = sum(problem.task_chances.values()) / len(problem.task_chances)
    k = chance_per_max / max(chance_per, problem.hcps_value('chance_per_min'))
    return problem.get_pre_windows(k)

def _clone_feature_entity(fe):
    g = copy.copy(fe)
    g.can_not_active_windows_after_pre_window_set = set(fe.can_not_active_windows_after_pre_window_set)
    g.feature = list(fe.feature) if fe.feature is not None else None
    g.row11 = np.array(fe.row11, copy=True)
    g.row_new_8 = list(fe.row_new_8)
    return g

def _clone_subset(sub):
    new = copy.copy(sub)
    new.trader_matrix = np.array(sub.trader_matrix, copy=True)
    new.time_and_quality_matrix = np.array(sub.time_and_quality_matrix, copy=True)
    new.task_tw_dict = dict(sub.task_tw_dict)
    new.features = [_clone_feature_entity(f) for f in sub.features]
    return new

def clone_problem_state(problem):
    new = copy.copy(problem)
    new.task_chances = dict(problem.task_chances)
    new.sat_subset_dict = {name: _clone_subset(sub) for name, sub in problem.sat_subset_dict.items()}
    return new
