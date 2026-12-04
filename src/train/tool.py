import random
from datetime import datetime
import numpy as np
from logging_setup import get_logger
_logger = get_logger(__name__)
random.seed(100)
global perfect_matrix
min_tran = 11600

def statistics(task_finish, task_dict):
    fore_task_list = list()
    for task_id_str in task_dict:
        task_id = int(task_id_str)
        if not np.any(task_finish[:, 0] == task_id):
            fore_task_list.append(task_id)
    return fore_task_list

class CheckException(Exception):

    def __init__(self, error_dict):
        self.message = generate_error_message(error_dict)
        super().__init__(self.message)

def initialize_trader_matrix(sat_subset_dict):
    """
    对各组进行初始化，并按得分排序。

    Args:
        sat_subset_dict (dict): 包含交易者数据的字典，键为交易者，值为商人的实例信息。

    Returns:
        dict: 经过处理后的各组数据字典。
    """
    for trader, sat_subset in sat_subset_dict.items():
        data = sat_subset.trader_matrix
        if len(data) > 1:
            min_val = np.min(data[:, 3])
            max_val = np.max(data[:, 3])
            range_val = max_val - min_val
            size_val = len(data)
            normalized_column_3 = -(data[:, 3] - min_val) / range_val * 80 * size_val + 40 * size_val
            data[:, 10] = np.round(normalized_column_3).astype(int)
            max_index = np.argmin(data[:, 2])
            data[max_index][10] += size_val * 40
            sorted_indices = np.argsort(data[:, 10])[::-1]
            data = data[sorted_indices]
            sat_subset_dict[trader].trader_matrix = data

def update_traders(problem, fore_task_list, hind_tw_list, step_jump):
    sat_subset_dict = problem.sat_subset_dict
    for sat_zu, sat_subset in sat_subset_dict.items():
        sat_subset.update_score(fore_task_list, hind_tw_list, step_jump)

def generate_schedule_by_trader_test(sat_subset_dict, tw_dict, max_tran):
    global perfect_matrix
    schedule_matrix_statistics = np.array([]).reshape(0, 7)
    ok_task_id_dict = {}
    hind_tw_list = {}
    sorted_sat_subset_dict = sorted(sat_subset_dict.items(), key=lambda item: item[1].per_time_resource, reverse=True)
    for i, (sat_zu, sat_subset) in enumerate(sorted_sat_subset_dict):
        wait_matrix = sat_subset.trader_matrix
        trader_last_matrix = sat_subset.trader_last
        time_and_quality_matrix = None
        can_use_num = 0.0
        can_not_use_num = 0.0
        ok_use_num = 0.0
        for row_get in wait_matrix:
            tw_get = tw_dict.get(str(row_get[1]))
            time_and_quality_matrix, can_use = judge_use(row_get, tw_get, time_and_quality_matrix, ok_task_id_dict, hind_tw_list, max_tran)
            if can_use == 1:
                can_use_num += 1
            elif can_use == -1:
                can_not_use_num += 1
            else:
                ok_use_num += 1
        sat_subset_dict[sat_zu].insert_parameter(ok_use_num, can_use_num, can_not_use_num)
        for row_get in trader_last_matrix:
            tw_get = tw_dict.get(str(row_get[1]))
            time_and_quality_matrix, a = judge_use(row_get, tw_get, time_and_quality_matrix, ok_task_id_dict, hind_tw_list, max_tran)
        if len(wait_matrix) == 0 or can_use_num == len(wait_matrix):
            delete_list = set()
            if time_and_quality_matrix is not None:
                perfect_matrix = np.vstack([perfect_matrix, time_and_quality_matrix])
                for row in time_and_quality_matrix:
                    delete_list.add(row[0])
                for i_hand in range(i + 1, len(sorted_sat_subset_dict)):
                    new = sat_subset_dict[sorted_sat_subset_dict[i_hand][0]]
                    if new.delete_list(delete_list):
                        new_tuple = (sorted_sat_subset_dict[i_hand][0], new)
                        sorted_sat_subset_dict[i_hand] = new_tuple
                for i_fore in range(i):
                    new_key = sorted_sat_subset_dict[i_fore][0]
                    if new_key in sat_subset_dict:
                        new = sat_subset_dict[new_key]
                        new.delete_list(delete_list)
                del sat_subset_dict[sat_zu]
        elif time_and_quality_matrix is not None:
            schedule_matrix_statistics = np.vstack([schedule_matrix_statistics, time_and_quality_matrix])
    schedule_matrix_statistics = np.vstack([schedule_matrix_statistics, perfect_matrix])
    return (schedule_matrix_statistics, hind_tw_list)

def generate_schedule_by_trader_test_DQN(sat_subset_dict, tw_dict, max_tran):
    global perfect_matrix
    schedule_matrix_statistics = np.array([]).reshape(0, 7)
    ok_task_id_dict = {}
    hind_tw_list = {}
    sorted_sat_subset_dict = sorted(sat_subset_dict.items(), key=lambda item: item[1].per_time_resource, reverse=True)
    for i, (sat_zu, sat_subset) in enumerate(sorted_sat_subset_dict):
        wait_matrix = sat_subset.trader_matrix
        trader_last_matrix = sat_subset.trader_last
        time_and_quality_matrix = None
        can_use_num = 0.0
        can_not_use_num = 0.0
        ok_use_num = 0.0
        for row_get in wait_matrix:
            tw_get = tw_dict.get(str(row_get[1]))
            time_and_quality_matrix, can_use = judge_use(row_get, tw_get, time_and_quality_matrix, ok_task_id_dict, hind_tw_list, max_tran)
            if can_use == 1:
                can_use_num += 1
            elif can_use == -1:
                can_not_use_num += 1
            else:
                ok_use_num += 1
        sat_subset_dict[sat_zu].insert_parameter(ok_use_num, can_use_num, can_not_use_num)
        for row_get in trader_last_matrix:
            tw_get = tw_dict.get(str(row_get[1]))
            time_and_quality_matrix, a = judge_use(row_get, tw_get, time_and_quality_matrix, ok_task_id_dict, hind_tw_list, max_tran)
        if len(wait_matrix) == 0 or can_use_num == len(wait_matrix):
            delete_list = set()
            if time_and_quality_matrix is not None:
                perfect_matrix = np.vstack([perfect_matrix, time_and_quality_matrix])
                for row in time_and_quality_matrix:
                    delete_list.add(row[0])
                for i_hand in range(i + 1, len(sorted_sat_subset_dict)):
                    new = sat_subset_dict[sorted_sat_subset_dict[i_hand][0]]
                    if new.delete_list(delete_list):
                        new_tuple = (sorted_sat_subset_dict[i_hand][0], new)
                        sorted_sat_subset_dict[i_hand] = new_tuple
                for i_fore in range(i):
                    new_key = sorted_sat_subset_dict[i_fore][0]
                    if new_key in sat_subset_dict:
                        new = sat_subset_dict[new_key]
                        new.delete_list(delete_list)
                del sat_subset_dict[sat_zu]
        elif time_and_quality_matrix is not None:
            schedule_matrix_statistics = np.vstack([schedule_matrix_statistics, time_and_quality_matrix])
    schedule_matrix_statistics = np.vstack([schedule_matrix_statistics, perfect_matrix])
    return (schedule_matrix_statistics, hind_tw_list)

def generate_schedule_by_trader_test_init(sat_subset_dict, tw_dict, max_tran):
    global perfect_matrix
    schedule_matrix_statistics = np.array([]).reshape(0, 7)
    ok_task_id_dict = {}
    hind_tw_list = {}
    sorted_sat_subset_dict = sorted(sat_subset_dict.items(), key=lambda item: item[1].per_time_resource, reverse=True)
    for i, (sat_zu, sat_subset) in enumerate(sorted_sat_subset_dict):
        wait_matrix = sat_subset.trader_matrix
        trader_last_matrix = sat_subset.trader_last
        time_and_quality_matrix = None
        can_use_num = 0.0
        can_not_use_num = 0.0
        ok_use_num = 0.0
        for row_get in wait_matrix:
            tw_get = tw_dict.get(str(row_get[1]))
            time_and_quality_matrix, can_use = judge_use(row_get, tw_get, time_and_quality_matrix, {}, {}, max_tran)
            if can_use == 1:
                can_use_num += 1
            elif can_use == -1:
                can_not_use_num += 1
            else:
                ok_use_num += 1
        sat_subset_dict[sat_zu].insert_parameter(ok_use_num, can_use_num, can_not_use_num)
        for row_get in trader_last_matrix:
            tw_get = tw_dict.get(str(row_get[1]))
            time_and_quality_matrix, a = judge_use(row_get, tw_get, time_and_quality_matrix, ok_task_id_dict, hind_tw_list, max_tran)
        if len(wait_matrix) == 0 or can_use_num == len(wait_matrix):
            delete_list = set()
            if time_and_quality_matrix is not None:
                perfect_matrix = np.vstack([perfect_matrix, time_and_quality_matrix])
                for row in time_and_quality_matrix:
                    delete_list.add(row[0])
                for i_hand in range(i + 1, len(sorted_sat_subset_dict)):
                    new = sat_subset_dict[sorted_sat_subset_dict[i_hand][0]]
                    if new.delete_list(delete_list):
                        new_tuple = (sorted_sat_subset_dict[i_hand][0], new)
                        sorted_sat_subset_dict[i_hand] = new_tuple
                for i_fore in range(i):
                    new_key = sorted_sat_subset_dict[i_fore][0]
                    if new_key in sat_subset_dict:
                        new = sat_subset_dict[new_key]
                        new.delete_list(delete_list)
                del sat_subset_dict[sat_zu]
        elif time_and_quality_matrix is not None:
            schedule_matrix_statistics = np.vstack([schedule_matrix_statistics, time_and_quality_matrix])
    schedule_matrix_statistics = np.vstack([schedule_matrix_statistics, perfect_matrix])
    return (schedule_matrix_statistics, hind_tw_list)

def judge_use(row_get, tw_get, matrix_get, ok_task_id_dict, hind_tw_list, max_tran):
    """
    计算窗口考虑已安排任务和转换时间后的最早可用时间区间
    Args:
        row_get (matrix): 需要判断的任务
        tw_get (TWEntity): row_get对应的窗口信息
        matrix_get (matrix): 已经安排了的方案矩阵
        ok_task_id_dict (dict): 已经完成的任务字典
        hind_tw_list (dict): 记录窗口后延参数的字典
    Returns:
        matrix_get (matrix): 已经安排了的方案矩阵，如果当前任务可以安排就加上去了，不行就不加了
        status (int): 表示窗口的安排状态：0表示可以安排但已经安排过了，1表示可以安排，-1表示安排不了
    """
    if matrix_get is None:
        if row_get[0] in ok_task_id_dict:
            twid = ok_task_id_dict[row_get[0]]
            if twid in hind_tw_list:
                hind_tw_list[row_get[1]] = max(hind_tw_list[twid] / 2, 1)
                hind_tw_list[twid] = hind_tw_list[twid] + 2
            else:
                hind_tw_list[twid] = 2
                hind_tw_list[row_get[1]] = 1
            return (None, 0)
        else:
            bst, bet, roll, pitch, yaw = calculate_best_time_window(tw_get.EVT, tw_get, row_get[4])
            initial_row = np.array([row_get[0], row_get[1], bst, bet, roll, pitch, yaw, row_get[5]])
            matrix_get = initial_row.reshape(1, -1)
            ok_task_id_dict[row_get[0]] = row_get[1]
            return (matrix_get, 1)
    else:
        AEVT, ALVT = find_real(matrix_get, row_get[4], tw_get, max_tran)
        if ALVT - AEVT > row_get[4]:
            if row_get[0] in ok_task_id_dict:
                twid = ok_task_id_dict[row_get[0]]
                if twid in hind_tw_list:
                    hind_tw_list[row_get[1]] = max(hind_tw_list[twid] / 2, 1)
                    hind_tw_list[twid] = hind_tw_list[twid] + 1
                else:
                    hind_tw_list[twid] = 1
                status = 0
            else:
                ok_task_id_dict[row_get[0]] = row_get[1]
                bst, bet, roll, pitch, yaw = calculate_best_time_window(AEVT, tw_get, row_get[4])
                row_new = [row_get[0], row_get[1], bst, bet, roll, pitch, yaw, row_get[5]]
                matrix_get = binary_search_insert(matrix_get, row_new)
                status = 1
            return (matrix_get, status)
        else:
            return (matrix_get, -1)

def judge_use_pre(row_get, tw_get, matrix_get, ok_task_id_dict, hind_tw_list, max_tran):
    """
    计算窗口考虑已安排任务和转换时间后的最早可用时间区间
    Args:
        row_get (matrix): 需要判断的任务
        tw_get (TWEntity): row_get对应的窗口信息
        matrix_get (matrix): 已经安排了的方案矩阵
        ok_task_id_dict (dict): 已经完成的任务字典
        hind_tw_list (dict): 记录窗口后延参数的字典
    Returns:
        matrix_get (matrix): 已经安排了的方案矩阵，如果当前任务可以安排就加上去了，不行就不加了
        status (int): 表示窗口的安排状态：0表示可以安排但已经安排过了，1表示可以安排，-1表示安排不了
    """
    if matrix_get is None:
        if row_get[0] in ok_task_id_dict:
            twid = ok_task_id_dict[row_get[0]]
            if twid in hind_tw_list:
                hind_tw_list[row_get[1]] = max(hind_tw_list[twid] / 2, 1)
                hind_tw_list[twid] = hind_tw_list[twid] + 2
            else:
                hind_tw_list[twid] = 2
                hind_tw_list[row_get[1]] = 1
            return (None, 0)
        else:
            bst, bet, roll, pitch, yaw = calculate_best_time_window(tw_get.EVT, tw_get, row_get[4])
            initial_row = np.array([row_get[0], row_get[1], bst, bet, roll, pitch, yaw, row_get[5]])
            matrix_get = initial_row.reshape(1, -1)
            ok_task_id_dict[row_get[0]] = row_get[1]
            return (matrix_get, 1)
    else:
        AEVT, ALVT = find_real(matrix_get, row_get[4], tw_get, max_tran)
        if ALVT - AEVT > row_get[4]:
            if row_get[0] in ok_task_id_dict:
                twid = ok_task_id_dict[row_get[0]]
                if twid in hind_tw_list:
                    hind_tw_list[row_get[1]] = max(hind_tw_list[twid] / 2, 1)
                    hind_tw_list[twid] = hind_tw_list[twid] + 1
                else:
                    hind_tw_list[twid] = 1
                status = 0
            else:
                ok_task_id_dict[row_get[0]] = row_get[1]
                bst, bet, roll, pitch, yaw = calculate_best_time_window(AEVT, tw_get, row_get[4])
                row_new = [row_get[0], row_get[1], bst, bet, roll, pitch, yaw, row_get[5]]
                matrix_get = binary_search_insert(matrix_get, row_new)
                status = 1
            return (matrix_get, status)
        else:
            return (matrix_get, -1)

def binary_search_insert(matrix_get, row_new):
    start = 0
    end = len(matrix_get)
    while start < end:
        mid = (start + end) // 2
        if matrix_get[mid, 2] < row_new[2]:
            start = mid + 1
        else:
            end = mid
    return np.insert(matrix_get, start, row_new, axis=0)

def binary_search_insert_ppo(matrix_get, row_new):
    start = 0
    end = len(matrix_get)
    while start < end:
        mid = (start + end) // 2
        if matrix_get[mid, 2] < row_new[2]:
            start = mid + 1
        else:
            end = mid
    return start

def find_real(matrix, dur, tw, max_tran):
    """
            计算窗口考虑已安排任务和转换时间后的最早可用时间区间
                Args:
                    matrix (matrix): 已经安排的任务
                    dur (float): 任务持续时间
                    tw (TWEntity): 窗口信息
                Returns:
                    AEVT (float): 最早可用时间区间开始时间
                    ALVT (float): 最早可用时间区间结束时间
    """
    EVT = tw.EVT
    LVT = tw.LVT
    list1 = []
    for row in matrix:
        if row[3] + max_tran > EVT or row[2] - max_tran < LVT:
            list1.append(row.copy())
    if len(list1) == 0:
        return (EVT, LVT)
    row1 = list1[0]
    if row1[2] - min_tran - EVT > dur:
        if row1[2] > LVT:
            tran = cal_tran(tw, LVT - dur / 2, row1[4], row1[5])
            if LVT + tran < row1[2]:
                return (EVT, LVT)
            else:
                ok_time = min(dichotomy_end(max(row1[2] - max_tran, EVT), LVT, tw, row1, dur), row1[2] - min_tran)
                if ok_time - EVT > dur:
                    return (EVT, ok_time)
        else:
            ok_time = min(dichotomy_end(max(EVT, row1[2] - max_tran), row1[2], tw, row1, dur), row1[2] - min_tran)
            if ok_time - EVT > dur:
                return (EVT, ok_time)
    for i in range(1, len(list1)):
        row1 = list1[i - 1]
        row2 = list1[i]
        if row2[2] - row1[3] > 2 * min_tran + dur and row2[2] - EVT > dur + min_tran and (LVT - row1[3] > dur + min_tran):
            if row1[3] < EVT:
                tran = cal_tran(tw, EVT + dur / 2, row1[4], row1[5])
                if row1[3] + tran < EVT:
                    ok_left = EVT
                else:
                    ok_left = max(dichotomy_start(EVT, min(row1[3] + max_tran, LVT), tw, row1, dur), row1[3] + min_tran)
            else:
                ok_left = max(dichotomy_start(row1[3], min(row1[3] + max_tran, LVT), tw, row1, dur), row1[3] + min_tran)
            if row2[2] > LVT:
                tran = cal_tran(tw, LVT - dur / 2, row2[4], row2[5])
                if LVT + tran < row2[2]:
                    ok_right = LVT
                else:
                    ok_right = min(dichotomy_end(max(row2[2] - max_tran, EVT), LVT, tw, row2, dur), row2[2] - min_tran)
            else:
                ok_right = min(dichotomy_end(max(row2[2] - max_tran, EVT), row2[2], tw, row2, dur), row2[2] - min_tran)
            if ok_right - ok_left > dur:
                return (ok_left, ok_right)
    row3 = list1[-1]
    if row3[3] + min_tran + dur < LVT:
        if row3[3] < EVT:
            tran = cal_tran(tw, EVT + dur / 2, row3[4], row3[5])
            if row3[3] + tran < EVT:
                return (EVT, LVT)
            else:
                ok_time = max(dichotomy_start(EVT, min(LVT, row3[3] + max_tran), tw, row3, dur), row3[3] + min_tran)
                if LVT - ok_time > dur:
                    return (ok_time, LVT)
        else:
            ok_time = max(dichotomy_start(row3[3], min(LVT, row3[3] + max_tran), tw, row3, dur), row3[3] + min_tran)
            if LVT - ok_time > dur:
                return (ok_time, LVT)
    return (0.0, 0.0)

def cal_tran(tw, time, roll0, pitch0):
    """
        计算转换时间
            Args:
                tw (TWEntity): 窗口信息
                time (float): 所求时间
                roll0 (float): 对比的窗口的roll
                pitch0 (float): 对比的窗口的pitch
            Returns:
                tran (float): 转换时间
    """
    if time < tw.top_time:
        k_roll = tw.k_left_roll
        b_roll = tw.b_left_roll
        k_pitch = tw.k_left_pitch
        b_pitch = tw.b_left_pitch
    else:
        k_roll = tw.k_right_roll
        b_roll = tw.b_right_roll
        k_pitch = tw.k_right_pitch
        b_pitch = tw.b_right_pitch
    roll = k_roll * time + b_roll
    pitch = k_pitch * time + b_pitch
    g = abs(roll0 - roll) + abs(pitch0 - pitch)
    if g <= 10:
        return 11660
    elif g <= 30:
        return 5000 + 1000 * g / 1.5
    elif g <= 60:
        return 10000 + 500 * g
    elif g <= 90:
        return 16000 + 400 * g
    else:
        return 22000 + 1000 * g / 3.0

def dichotomy_start(left, right, tw, row, dur):
    """
        二分查找最佳时间（右）
        左边界一定不可行，此函数为向右寻早最佳时间，精度为1秒
            Args:
                left (float): 左边界
                right (float): 右边界
                tw (TWEntity): 窗口信息
                row (matrix): 已经确定的窗口信息，在此窗口的右侧寻早最佳时间
                dur (float): 任务持续时间
            Returns:
                left (float): 左侧的最佳时间
    """
    row_end = row[3]
    roll = row[4]
    pitch = row[5]
    half = dur / 2.0
    while True:
        if right - left < 1000:
            return right
        t_middle = (left + right) / 2.0
        tran = cal_tran(tw, t_middle + half, roll, pitch)
        if t_middle - row_end > tran:
            right = t_middle
        else:
            left = t_middle

def dichotomy_end(left, right, tw, row, dur):
    """
        二分查找最佳时间（左）
        右边界一定不可行，此函数为向左寻早最佳时间，精度为1秒
            Args:
                left (float): 左边界
                right (float): 右边界
                tw (TWEntity): 窗口信息
                row (matrix): 已经确定的窗口信息，在此窗口的左侧寻早最佳时间
                dur (float): 任务持续时间
            Returns:
                left (float): 左侧的最佳时间
    """
    row_start = row[2]
    roll = row[4]
    pitch = row[5]
    half = dur / 2.0
    while True:
        if right - left < 1000:
            return left
        t_middle = (left + right) / 2.0
        tran = cal_tran(tw, t_middle - half, roll, pitch)
        if row_start - t_middle > tran:
            left = t_middle
        else:
            right = t_middle

def calculate_best_time_window(AEVT, tw, dur):
    bst = AEVT
    bet = AEVT + dur
    middle_new = (bst + bet) / 2
    if middle_new < tw.top_time:
        k_roll = tw.k_left_roll
        b_roll = tw.b_left_roll
        k_pitch = tw.k_left_pitch
        b_pitch = tw.b_left_pitch
    else:
        k_roll = tw.k_right_roll
        b_roll = tw.b_right_roll
        k_pitch = tw.k_right_pitch
        b_pitch = tw.b_right_pitch
    roll = k_roll * middle_new + b_roll
    pitch = k_pitch * middle_new + b_pitch
    yaw = 0.0
    return (bst, bet, roll, pitch, yaw)

def judge_true_global_best_schedule(global_best_schedule, problem):
    """
        对结果进行检验。
            Args:
                global_best_schedule (np_matrix): 待检测方案，n*7：（任务id, 窗口id, 开始时间, 结束时间, roll, pitch, yaw）
                problem (Problem):问题，提取约束条件
            Returns:
                str: 是否检验通过。
    """
    try:
        error_mes = {}
        task_id_column = global_best_schedule[:, 0]
        if len(task_id_column) != len(np.unique(task_id_column)):
            unique_items, counts = np.unique(task_id_column, return_counts=True)
            duplicate_items = unique_items[counts > 1]
            error_mes['重复完成'] = duplicate_items
        for row in global_best_schedule:
            tw = problem.tw_dict[str(int(row[1]))]
            task = problem.task_dict[str(int(row[0]))]
            middle_time = (row[2] + row[3]) / 2
            if row[2] < tw.EVT or row[3] > tw.LVT:
                if '小窗口不在大窗口内' in error_mes:
                    error_mes['小窗口不在大窗口内'] = np.vstack([error_mes['小窗口不在大窗口内'], row])
                else:
                    error_mes['小窗口不在大窗口内'] = row
            if abs(row[3] - row[2] - task.dur) > 1e-05:
                if '持续时间异常' in error_mes:
                    error_mes['持续时间异常'] = np.vstack([error_mes['持续时间异常'], row])
                else:
                    error_mes['持续时间异常'] = row
            if middle_time > tw.top_time:
                k_roll = (tw.end_theta[0] - tw.top_theta[0]) / (tw.LVT - tw.top_time)
                k_pitch = (tw.end_theta[1] - tw.top_theta[1]) / (tw.LVT - tw.top_time)
                roll_real = tw.top_theta[0] + k_roll * (middle_time - tw.top_time)
                pitch_real = tw.top_theta[1] + k_pitch * (middle_time - tw.top_time)
            else:
                k_roll = (tw.start_theta[0] - tw.top_theta[0]) / (tw.EVT - tw.top_time)
                k_pitch = (tw.start_theta[1] - tw.top_theta[1]) / (tw.EVT - tw.top_time)
                roll_real = tw.top_theta[0] + k_roll * (middle_time - tw.top_time)
                pitch_real = tw.top_theta[1] + k_pitch * (middle_time - tw.top_time)
            if abs(row[4] - roll_real) > 1e-05 or abs(row[5] - pitch_real) > 1e-05:
                if 'roll，pitch角度计算错误' in error_mes:
                    error_mes['roll，pitch角度计算错误'] = np.vstack([error_mes['roll，pitch角度计算错误'], row])
                else:
                    error_mes['roll，pitch角度计算错误'] = row
        dict_test = {'sat1': np.empty((0, 8)), 'sat2': np.empty((0, 8)), 'sat3': np.empty((0, 8)), 'sat4': np.empty((0, 8)), 'sat5': np.empty((0, 8)), 'sat6': np.empty((0, 8))}
        for row in global_best_schedule:
            tw = problem.tw_dict[str(int(row[1]))]
            dict_test[tw.satmes.id] = np.vstack((dict_test[tw.satmes.id], row))
        for key, value in dict_test.items():
            sorted_matrix = value[value[:, 2].argsort()]
            for i, row in enumerate(sorted_matrix[:-1]):
                row_next = sorted_matrix[i + 1]
                roll1, roll2, pitch1, pitch2 = (row[4], row_next[4], row[5], row_next[5])
                g = abs(roll1 - roll2) + abs(pitch1 - pitch2)
                if g <= 10:
                    tran = 11660
                elif g <= 30:
                    tran = 5000 + 1000 * g / 1.5
                elif g <= 60:
                    tran = 10000 + 500 * g
                elif g <= 90:
                    tran = 16000 + 400 * g
                else:
                    tran = 22000 + 1000 * g / 3.0
                if tran > row_next[2] - row[3]:
                    if '转换时间错误' in error_mes:
                        error_mes['转换时间错误'] = np.vstack([error_mes['转换时间错误'], row, row_next])
                    else:
                        error_mes['转换时间错误'] = np.vstack([row, row_next])
        if len(error_mes.keys()) != 0:
            raise CheckException(error_mes)
    except CheckException as e:
        _logger.error(e.message)

def generate_error_message(error_dict):
    error_message = ''
    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    for error_type, matrix in error_dict.items():
        rows = matrix.shape[0]
        if error_type == '转换时间错误':
            rows = rows / 2
        error_message += f"{current_time}: '{error_type}' 错误数： {rows}。\n"
    return error_message
