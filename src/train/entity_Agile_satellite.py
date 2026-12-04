import os
import copy
from datetime import datetime
import pandas as pd
import plotly.graph_objects as go
import torch
from torch import multiprocessing
from torch.distributions import Categorical
from tool import judge_use, dichotomy_start, cal_tran, dichotomy_end, binary_search_insert_ppo, judge_true_global_best_schedule, calculate_best_time_window, CheckException, generate_error_message
multiprocessing.set_sharing_strategy('file_system')
from collections import OrderedDict
import datetime
from sortedcontainers import SortedDict
import random
import numpy as np
from logging_setup import get_logger
from entity_features import compute_budget_features, normalize_feature_matrix
from entity_hcps_step import execute_decision_step
_logger = get_logger(__name__)
random.seed(100)
np.random.seed(100)
min_tran = 11600

class TaskEntity:

    def __init__(self, taskID, priority, dur, quality_min):
        self.taskID = taskID
        self.est = 0
        self.let = 0
        self.dur = dur
        self.theta_max = 0
        self.priority = priority
        self.m = 0
        self.TWS = []
        self.tw_result = 0
        self.quality_min = quality_min
        self.can_use_tws = []

class TWEntity:

    def __init__(self, TWID, taskID, satellite_id, orbit_no, EVT, LVT, top_time, start_theta, top_theta, end_theta):
        self.TWID = TWID
        self.task = taskID
        self.satmes = satellite_id
        self.orbit_no = orbit_no
        self.EVT = EVT
        self.LVT = LVT
        self.top_time = top_time
        self.end_theta = end_theta
        self.top_theta = top_theta
        self.start_theta = start_theta
        self.conflicts = 0
        self.conflicts_tw_set = set()
        self.cut_conflict_start = EVT
        self.cut_conflict_end = LVT
        self.only_useful_dur = self.cut_conflict_end - self.cut_conflict_start
        self.k_left_roll = 0.0
        self.k_right_roll = 0.0
        self.b_left_roll = 0.0
        self.b_right_roll = 0.0
        self.k_left_pitch = 0.0
        self.k_right_pitch = 0.0
        self.b_left_pitch = 0.0
        self.b_right_pitch = 0.0
        self.conflicts_matrix = ''

def cal_conflict_nums(windows, absent_conflicts_task, max_tran):
    for i, tw1 in enumerate(windows):
        for tw2 in windows[i + 1:]:
            if not (tw1.LVT + max_tran < tw2.EVT or tw2.LVT + max_tran < tw1.EVT):
                tw1.conflicts += 1
                tw1.conflicts_tw_set.add(tw2.TWID)
                tw2.conflicts_tw_set.add(tw1.TWID)
                tw2.conflicts += 1
                if tw1.cut_conflict_start != 0:
                    cal_only_time(tw1, tw2)
                if tw2.cut_conflict_start != 0:
                    cal_only_time(tw2, tw1)
    for tw in windows:
        if tw.only_useful_dur > tw.task.dur + max_tran:
            if tw.task.taskID not in absent_conflicts_task:
                absent_conflicts_task[tw.task.taskID] = set()
            absent_conflicts_task[tw.task.taskID].add(tw.TWID)

def cal_only_time(window1, window2):
    if window1.cut_conflict_start > window2.EVT and window1.cut_conflict_end < window2.LVT:
        window1.cut_conflict_start = 0
        window1.cut_conflict_end = 0
        window1.only_useful_dur = 0
    elif window1.cut_conflict_end < window2.EVT or window2.LVT < window1.cut_conflict_start:
        return
    elif window1.cut_conflict_start < window2.EVT and (window1.cut_conflict_end < window2.LVT or window2.EVT - window1.cut_conflict_start > window1.cut_conflict_end - window2.LVT):
        window1.cut_conflict_end = window2.EVT
    else:
        window1.cut_conflict_start = window2.LVT
    window1.only_useful_dur = window1.cut_conflict_end - window1.cut_conflict_start

class SatEntity:

    def __init__(self, satellite_id, orbit_num, image_no_per_orbit, roll_speed, roll_min, roll_max, need_zero, gap_min):
        self.id = satellite_id
        self.orbit_num = orbit_num
        self.image_no_per_orbit = image_no_per_orbit
        self.roll_speed = roll_speed
        self.roll_min = roll_min
        self.roll_max = roll_max
        self.need_zero = need_zero
        self.gap_min = gap_min
        self.windows = list()
        self.active_windows = SortedDict()
        self.not_active_windows = SortedDict()
        self.orbit_usage = OrderedDict()
        self.task_windows = {}
        self.can_see_tasks = set()
        self.conflict_tws = {}
        self.last_dict = {}
        self.conflict_matrix_dict = {}

def add_window(self, window):
    self.windows.append(window)

def maneuver_time(self, window1, window2):
    return abs(window1.roll - window2.roll) / self.roll_speed

def zero_time(self, window):
    return abs(window.roll) / self.roll_speed

def roll_conflict(self, window1, window2):
    if window1.start_time > window2.start_time:
        window1, window2 = (window2, window1)
    gap = window2.start_time - window1.end_time
    gap_need = max(self.gap_min, self.maneuver_time(window1, window2)) * 1000
    return gap <= gap_need

def zero_possible_pair(self, window1, window2):
    if window1.start_time > window2.start_time:
        window1, window2 = (window2, window1)
    gap = (window2.start_time - window1.end_time).microseconds
    gap_need = max(self.gap_min, self.zero_time(window1) + self.zero_time(window2)) * 1000
    return gap > gap_need

def zero_possible_sequence(self, windows):
    if not windows:
        return True
    window_prev = windows[0]
    possible_prev = True
    for window in windows[1:]:
        possible = self.zero_possible_pair(window_prev, window)
        if not possible and (not possible_prev):
            return False
        else:
            possible_prev = possible
            window_prev = window
    return True

def can_activate_window(self, window):
    if window.orbit_no not in self.orbit_usage:
        if len(self.orbit_usage) == self.orbit_num:
            return False
    elif self.orbit_usage[window.orbit_no] == self.image_no_per_orbit:
        return False
    pos = self.active_windows.bisect(window.key)
    values = self.active_windows.values()
    if pos > 0 and self.roll_conflict(window, values[pos - 1]):
        return False
    if pos < len(self.active_windows) and self.roll_conflict(window, values[pos]):
        return False
    if self.need_zero:
        short_sequence = list()
        for i in list(range(pos - 2, pos + 2)):
            if i == pos:
                short_sequence.append(window)
            if i >= 0 and i < len(values):
                short_sequence.append(values[i])
        if not self.zero_possible_sequence(short_sequence):
            return False
    return True

def activate_window(self, window):
    self.active_windows[window.key] = window
    del self.not_active_windows[window.priority_starttime_key]
    self.orbit_usage[window.orbit_no] = self.orbit_usage.get(window.orbit_no, 0) + 1

def deactivate_window(self, window):
    del self.active_windows[window.key]
    self.not_active_windows[window.priority_starttime_key] = window
    if self.orbit_usage[window.orbit_no] == 1:
        del self.orbit_usage[window.orbit_no]
    else:
        self.orbit_usage[window.orbit_no] -= 1

def __str__(self):
    return str(self.__dict__)

class ScheduleEntity:

    def __init__(self, TWID, taskID, sat_id, sat_orbit_num):
        self.TWID = TWID
        self.task = taskID
        self.sat_id = sat_id
        self.sat_orbit_num = sat_orbit_num
        self.bst = 0
        self.bet = 0
        self.roll = 0
        self.pitch = 0
        self.yaw = 0

def plot_with_matrix(last_matrix, trader_matrix, title):
    """
            展示两个矩阵的时间窗口，用不同颜色区分，中间用参考线分隔

            参数:
                title: 图表标题
            """
    title = title + '窗口示意图'
    save_path = os.path.join(os.environ.get('EAAI_OUTPUT_DIR', 'outputs'), 'html', title + '.html')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    columns = ['任务id', '窗口id', '开始时间', '结束时间', '任务持续时间', '任务优先级', '冲突窗口个数', '同一任务有几个窗口', '独属时间', '所属任务是否一定保障', '得分']

    def is_empty_matrix(matrix):
        return matrix is None or len(matrix) == 0 or (hasattr(matrix, 'shape') and matrix.shape[0] == 0)

    def safe_dataframe_from_matrix(matrix, columns, source_name):
        if is_empty_matrix(matrix):
            return None
        if len(matrix.shape) == 1:
            matrix = matrix.reshape(1, -1)
        n_cols = matrix.shape[1]
        n_columns = len(columns)
        if n_cols < n_columns:
            new_matrix = np.full((matrix.shape[0], n_columns), np.nan)
            new_matrix[:, :n_cols] = matrix
            matrix = new_matrix
        elif n_cols > n_columns:
            matrix = matrix[:, :n_columns]
        df = pd.DataFrame(matrix, columns=columns)
        df['来源'] = source_name
        return df
    df1 = safe_dataframe_from_matrix(trader_matrix, columns, '不一定保障的窗口')
    df2 = safe_dataframe_from_matrix(last_matrix, columns, '必定保障的窗口')
    if df1 is None and df2 is None:
        _logger.warning('两个矩阵都为空，无法绘制图表')
        return None
    if df1 is not None and df2 is not None:
        df_combined = pd.concat([df1, df2], ignore_index=True)
        has_both_matrices = True
    elif df1 is not None:
        df_combined = df1
        has_both_matrices = False
    else:
        df_combined = df2
        has_both_matrices = False
    base_timestamp = 1672502400000
    df_combined['开始时间'] = pd.to_numeric(df_combined['开始时间'], errors='coerce')
    df_combined['结束时间'] = pd.to_numeric(df_combined['结束时间'], errors='coerce')
    df_combined = df_combined.dropna(subset=['开始时间', '结束时间'])
    if len(df_combined) == 0:
        _logger.warning('没有有效的时间数据，无法绘制图表')
        return None
    df_combined['开始时间'] = pd.to_datetime(df_combined['开始时间'] + base_timestamp, unit='ms')
    df_combined['结束时间'] = pd.to_datetime(df_combined['结束时间'] + base_timestamp, unit='ms')
    df_combined['任务id'] = df_combined['任务id'].astype(str).str.split('.').str[0]
    df_combined['窗口id'] = df_combined['窗口id'].astype(str).str.split('.').str[0]
    df_combined['任务窗口'] = 'T' + df_combined['任务id'] + '-W' + df_combined['窗口id']
    df_combined['y_position'] = 0
    sources = df_combined['来源'].unique()
    if len(sources) == 2:
        current_mask = df_combined['来源'] == '不一定保障的窗口'
        last_mask = df_combined['来源'] == '必定保障的窗口'
        df_combined.loc[current_mask, 'y_position'] = range(current_mask.sum())
        df_combined.loc[last_mask, 'y_position'] = range(current_mask.sum(), current_mask.sum() + last_mask.sum())
    else:
        df_combined['y_position'] = range(len(df_combined))
    fig = go.Figure()

    def get_color_by_priority_and_type(row):
        if row.get('所属任务是否一定保障', 0) == 1:
            return 'green'
        else:
            priority = int(row.get('任务优先级', 1))
            priority = max(1, min(10, priority))
            blue_shades = ['#E6F3FF', '#CCE7FF', '#B3DBFF', '#99CFFF', '#80C3FF', '#66B7FF', '#4DABFF', '#339FFF', '#1A93FF', '#0080FF']
            return blue_shades[priority - 1]
    for _, row in df_combined.iterrows():
        color = get_color_by_priority_and_type(row)
        if row.get('所属任务是否一定保障', 0) == 1:
            legend_group = '必定保障'
            show_legend = False
        else:
            priority = int(row.get('任务优先级', 1))
            legend_group = f'不一定保障 (优先级{priority})'
            show_legend = False
        fig.add_trace(go.Scatter(x=[row['开始时间'], row['结束时间']], y=[row['y_position'], row['y_position']], mode='lines', line=dict(width=15, color=color), name=legend_group, legendgroup=legend_group, hoverinfo='text', hovertext=f"来源: {row['来源']}<br>任务ID: {row['任务id']}<br>窗口ID: {row['窗口id']}<br>开始: {row['开始时间'].strftime('%Y-%m-%d %H:%M:%S')}<br>结束: {row['结束时间'].strftime('%Y-%m-%d %H:%M:%S')}<br>持续时间（ms）: {row.get('任务持续时间', 'N/A')}<br>优先级: {row.get('任务优先级', 'N/A')}<br>冲突窗口: {row.get('冲突窗口个数', 'N/A')}<br>独属时间（ms）: {row.get('独属时间', 'N/A')}<br>所属任务的窗口总数: {row.get('同一任务有几个窗口', 'N/A')}<br>保障类型: {('必定保障' if row.get('所属任务是否一定保障', 0) == 1 else '不一定保障')}<br>得分: {row.get('得分', 'N/A')}", hoverlabel=dict(bgcolor='rgba(255,255,255,0.9)', bordercolor='rgba(128,128,128,0.5)', font=dict(color='black', size=12, family='Arial')), showlegend=False))
    if has_both_matrices and len(sources) == 2:
        current_count = len(df_combined[df_combined['来源'] == '不一定保障的窗口'])
        if current_count > 0:
            separator_y = current_count - 0.5
            fig.add_hline(y=separator_y, line_dash='dash', line_color='red', annotation_text='分割线', annotation_position='top left')
    for priority in range(1, 11):
        color = get_color_by_priority_and_type({'任务优先级': priority, '所属任务是否一定保障': 0})
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=10, color=color), name=f'不一定保障 (优先级{priority})', showlegend=True))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=10, color='green'), name='必定保障', showlegend=True))
    fig.update_layout(title=dict(text=title, x=0.5, font=dict(size=20)), height=max(600, len(df_combined) * 30), xaxis_title='时间', yaxis_title='时间窗口', hovermode='closest', legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1))
    y_ticks = []
    y_labels = []
    for i, row in df_combined.iterrows():
        y_ticks.append(row['y_position'])
        y_labels.append(f"T{row['任务id']}-W{row['窗口id']}")
    fig.update_yaxes(tickvals=y_ticks, ticktext=y_labels)
    fig.update_layout(xaxis=dict(rangeselector=dict(buttons=list([dict(count=1, label='1分钟', step='minute', stepmode='backward'), dict(count=5, label='5分钟', step='minute', stepmode='backward'), dict(count=10, label='10分钟', step='minute', stepmode='backward'), dict(count=30, label='30分钟', step='minute', stepmode='backward'), dict(count=60, label='60分钟', step='minute', stepmode='backward'), dict(count=2, label='2小时', step='hour', stepmode='backward'), dict(step='all', label='全部')])), rangeslider=dict(visible=True), type='date'))
    fig.write_html(save_path)

class ProblemEnity:

    def __init__(self, satellites, tasks, windows, sat_dict, task_dict, tw_dict, instanceStr, max_tran, front_windows_num, hcps=None):
        self.name = instanceStr
        self.hcps = hcps
        self.satellites = satellites
        self.tasks = tasks
        self.windows = windows
        self.sat_dict = sat_dict
        self.task_dict = task_dict
        self.tw_dict = tw_dict
        self.sat_subset_dict = {}
        self.best_result = []
        self.best_person = []
        self.best_F = 0.0
        self.best_F_num = 0
        self.prime_F = []
        self.prime_F_num = []
        self.absent_conflicts_task_list_set = {}
        self.all_per_time_resource = 0.0
        self.task_chances = {}
        for task in self.tasks:
            self.task_chances[int(task.taskID)] = len(task.TWS)
        self._init_task_chances = dict(self.task_chances)
        self.max_tran = max_tran
        self.has_finish_dict_in_pre = {}
        self.pre_matrix = np.array([]).reshape(0, 8)
        self.finial_matrix = np.array([]).reshape(0, 8)
        self.front_windows_num = front_windows_num
    _HCPS_DEFAULTS = {'k_upper_bound': 10, 'mean_transition_time': 35101.0, 'priority_weight': 50.0, 'earliest_window_bonus': 50.0, 'resource_pressure_a': 2.0, 'reward_finish': 0.5, 'reward_kill': -0.5, 'reward_chances': 0.5, 'reward_trans': -0.1, 'reward_scale': 0.1, 'duration_norm_base': 15000.0, 'priority_norm_divisor': 10.0, 'chance_per_min': 0.5, 'reward_use_chances': False, 'reward_block': 0.15, 'feature_per_norm': 'log', 'feature_use_sort_num': False, 'feature_use_budget': True}

    def hcps_value(self, name):
        """读取一个 HCPS 常数：优先取 self.hcps，其次取内置默认值。"""
        default = ProblemEnity._HCPS_DEFAULTS.get(name)
        if self.hcps is None:
            return default
        value = getattr(self.hcps, name, None)
        return default if value is None else value

    def pre_work(self):
        """
        预处理问题,计算所有卫星子问题的冲突矩阵,划分小组
        """
        self.pre_quality_min()
        self.pre_roll_pitch_k_b()
        self.cal_conflict_tw_dict()
        self.cal_conflict_matrix_dict()
        self.cal_all_per_time_resource()
        self.initialize_trader_matrix_this()
        self.cal_monopoly_task()
        self.merge()
        self.cal_per_time_resource()

    def plotfig(self):
        """
        绘制所有卫星子问题的交易矩阵和最后矩阵
        """
        for sat_subset in self.sat_subset_dict.values():
            save_file_name = 'Problem_' + self.name + '_Trader_' + sat_subset.trader_name
            sat_subset.plot_trader_matrix_and_last(save_file_name)

    def plotfig_from_sat(self):
        """
        绘制所有卫星子问题的交易矩阵和最后矩阵
        """
        sats = ['sat1', 'sat2', 'sat3', 'sat4', 'sat5', 'sat6']

        def is_empty_matrix(matrix):
            return matrix is None or len(matrix) == 0 or (hasattr(matrix, 'shape') and matrix.shape[0] == 0)
        for sat in sats:
            trader_matrix = np.array([]).reshape(0, 11)
            last_matrix = np.array([]).reshape(0, 11)
            for sat_subset in self.sat_subset_dict.values():
                if sat in sat_subset.trader_name:
                    if not is_empty_matrix(sat_subset.trader_matrix):
                        trader_matrix = np.vstack((trader_matrix, sat_subset.trader_matrix))
                    if not is_empty_matrix(sat_subset.trader_last):
                        last_matrix = np.vstack((last_matrix, sat_subset.trader_last))
            save_file_name = 'Problem_' + self.name + '_' + sat
            plot_with_matrix(last_matrix, trader_matrix, save_file_name)
            _logger.debug('已绘制 %s', save_file_name)

    def cal_score(self):
        """
        计算问题的总得分
        """
        all_score = 0
        for task in self.tasks:
            all_score += task.priority
        return all_score

    def cal_conflict_matrix_dict(self):
        """
        计算所有卫星子问题的冲突矩阵,划分小组
        """
        for sat in self.satellites:
            for tws_dict in sat.conflict_tws:
                matrix = []
                matrix_last = []
                for tw in sat.conflict_tws[tws_dict]:
                    if tw.task.taskID in self.absent_conflicts_task_list_set:
                        matrix_last.append([tw.task.taskID, tw.TWID, tw.EVT, tw.LVT, tw.task.dur, tw.task.priority, tw.conflicts, len(tw.task.TWS), tw.only_useful_dur, 1, 0])
                    else:
                        matrix.append([tw.task.taskID, tw.TWID, tw.EVT, tw.LVT, tw.task.dur, tw.task.priority, tw.conflicts, len(tw.task.TWS), tw.only_useful_dur, 0, 0])
                sat.conflict_matrix_dict[tws_dict] = np.array(matrix).astype(float).astype(int)
                sat.last_dict[tws_dict] = np.array(matrix_last).astype(float).astype(int)
                self.sat_subset_dict[tws_dict] = SatSubsetEntity(tws_dict, np.array(matrix).astype(float).astype(int), np.array(matrix_last).astype(float).astype(int), self.tw_dict, self.hcps)

    def initialize_trader_matrix_this(self):
        """
        对各组进行初始化，并按得分排序。

        Args:
            sat_subset_dict (dict): 包含交易者数据的字典，键为交易者，值为商人的实例信息。

        Returns:
            dict: 经过处理后的各组数据字典。
        """
        for trader, sat_subset in self.sat_subset_dict.items():
            sat_subset.update_score()

    def initialize_trader_matrix_epoch_in(self):
        """
        对各组进行迭代中的修改分数。

        Args:
            sat_subset_dict (dict): 包含交易者数据的字典，键为交易者，值为商人的实例信息。

        Returns:
            dict: 经过处理后的各组数据字典。
        """
        for trader, sat_subset in self.sat_subset_dict.items():
            if len(sat_subset.trader_matrix) > 1:
                sat_subset.trader_matrix[:, 10] = sat_subset.trader_matrix[:, 10] + sat_subset.trader_matrix[:, 5] * 50
                sorted_indices = np.argsort(sat_subset.trader_matrix[:, 10])[::-1]
                sat_subset.trader_matrix = sat_subset.trader_matrix[sorted_indices]

    def cal_conflict_tw_dict(self):
        """
          计算所有卫星子问题的冲突矩阵,划分小组
        """
        absent_conflicts_task_list = {}
        for sat in self.satellites:
            tws_dict = {}
            sat.windows = sorted(sat.windows, key=lambda window: window.EVT)
            name_of_group = 1
            list_tws = []
            current_group_end_time = sat.windows[0].LVT
            for tw in sat.windows:
                if tw.task.taskID in self.has_finish_dict_in_pre:
                    continue
                if tw.EVT > current_group_end_time + self.max_tran:
                    cal_conflict_nums(list_tws.copy(), absent_conflicts_task_list, self.max_tran)
                    tws_dict[sat.id + '_' + str(name_of_group)] = list_tws.copy()
                    name_of_group += 1
                    list_tws = []
                list_tws.append(tw)
                current_group_end_time = max(current_group_end_time, tw.LVT)
            cal_conflict_nums(list_tws.copy(), absent_conflicts_task_list, self.max_tran)
            tws_dict[sat.id + '_' + str(name_of_group)] = list_tws.copy()
            sat.conflict_tws = tws_dict
        self.absent_conflicts_task_list_set = absent_conflicts_task_list

    def clear_dominant_task(self):
        test_i = 0
        while True:
            for trader in self.sat_subset_dict.values():
                for row_get in trader.trader_last:
                    if str(row_get[0]) in self.absent_conflicts_task_list_set and str(row_get[1]) in self.absent_conflicts_task_list_set[str(row_get[0])]:
                        tw_get = self.tw_dict.get(str(row_get[1]))
                        bst, bet, roll, pitch, yaw = calculate_best_time_window(tw_get.cut_conflict_start, tw_get, row_get[4])
                        row_new = [row_get[0], row_get[1], bst, bet, roll, pitch, yaw, row_get[5]]
                        self.pre_matrix = np.vstack([self.pre_matrix, row_new])
                        self.has_finish_dict_in_pre[tw_get.task.taskID] = tw_get.TWID
            self.cal_conflict_tw_dict()
            self.cal_conflict_matrix_dict()
            _logger.debug('迭代 %d, pre_matrix 大小=%d', test_i, len(self.pre_matrix))
            if self.absent_conflicts_task_list_set == {}:
                _logger.debug('冲突集合已空, pre_matrix 大小=%d', len(self.pre_matrix))
                break
            test_i = test_i + 1

    def cal_monopoly_task(self):
        """
        垄断池加入小组
        """
        ok_task_id_dict = {}
        hind_tw_list = {}
        has_one = True
        while has_one:
            has_one = False
            sorted_sat_subset_dict = sorted(self.sat_subset_dict.items(), key=lambda item: item[1].per_time_resource, reverse=True)
            if len(sorted_sat_subset_dict) == 0:
                continue
            for i, (sat_zu, sat_subset) in enumerate(sorted_sat_subset_dict):
                wait_matrix = sat_subset.trader_matrix
                trader_last_matrix = sat_subset.trader_last
                time_and_quality_matrix = None
                can_use_num = 0.0
                can_not_use_num = 0.0
                ok_use_num = 0.0
                for row_get in wait_matrix:
                    tw_get = self.tw_dict.get(str(row_get[1]))
                    time_and_quality_matrix, can_use = judge_use(row_get, tw_get, time_and_quality_matrix, {}, {}, self.max_tran)
                    if can_use == 1:
                        can_use_num += 1
                    elif can_use == -1:
                        can_not_use_num += 1
                    else:
                        ok_use_num += 1
                for row_get in trader_last_matrix:
                    tw_get = self.tw_dict.get(str(row_get[1]))
                    time_and_quality_matrix, a = judge_use(row_get, tw_get, time_and_quality_matrix, ok_task_id_dict, hind_tw_list, self.max_tran)
                if len(wait_matrix) == 0 or can_use_num == len(wait_matrix):
                    has_one = True
                    delete_list = set()
                    if time_and_quality_matrix is not None:
                        self.pre_matrix = np.vstack([self.pre_matrix, time_and_quality_matrix])
                        for row in time_and_quality_matrix:
                            delete_list.add(row[0])
                        for i_hand in range(i + 1, len(sorted_sat_subset_dict)):
                            if sorted_sat_subset_dict[i_hand][0] in self.sat_subset_dict:
                                new = self.sat_subset_dict[sorted_sat_subset_dict[i_hand][0]]
                                if new.delete_list(delete_list):
                                    new_tuple = (sorted_sat_subset_dict[i_hand][0], new)
                                    sorted_sat_subset_dict[i_hand] = new_tuple
                        for i_fore in range(i):
                            new_key = sorted_sat_subset_dict[i_fore][0]
                            if new_key in self.sat_subset_dict:
                                new = self.sat_subset_dict[new_key]
                                new.delete_list(delete_list)
                    del self.sat_subset_dict[sat_zu]
        for row in self.pre_matrix:
            finsih_task_id = int(row[0])
            if finsih_task_id in self.task_chances:
                self.task_chances.pop(finsih_task_id)

    def solve_problem_ppo(self, actor, critic, device, train_model, reward_finish=0.5, reward_kill=-0.5, reward_chances=0.5, reward_trans=-0.1, reward_scale=0.1, chance_per_min=0.5, reward_block=0.15, reward_use_chances=False):
        """
        求解问题（**纯 PPO 路径**）。

        参数
        ----
        reward_block : float
            软击杀惩罚系数（与 ``hcps_value('reward_block')`` 同步）。
        reward_use_chances : bool
            是否启用 R_chances 项（与 ``hcps_value('reward_use_chances')`` 同步）。

        说明
        ----
        本方法**只做 PPO**：训练时从策略分布采样，测试时取 argmax。

        训练套件**不包含任何搜索/推理期算法** —— 搜索期算法在
        ``../bps/`` 套件里（独立的求解路径），两边互不 import。
        """
        with torch.no_grad():
            features = list()
            log_probs = list()
            values = list()
            actions = list()
            rewards = list()
            rewards_test = []
            chance_per_max = sum(self.task_chances.values()) / len(self.task_chances)
            ks = []
            update_num = 0
            while True:
                if len(self.task_chances) == 0:
                    break
                chance_per = sum(self.task_chances.values()) / len(self.task_chances)
                k = chance_per_max / max(chance_per, self.hcps_value('chance_per_min'))
                pre_windows, save_dict = self.get_pre_windows(k)
                update_num += 1
                if pre_windows is None:
                    break
                if len(pre_windows) > 1:
                    inputs = torch.FloatTensor(pre_windows).to(device)
                    prob = actor(inputs)
                    value = critic(inputs)
                    if not train_model:
                        action = torch.argmax(prob)
                    else:
                        dist = Categorical(prob)
                        action = dist.sample()
                    index = action.item()
                    features.append(pre_windows)
                    log_probs.append(torch.log(prob[action].clamp_min(1e-30)).item())
                    values.append(value.item())
                    actions.append(action.item())
                    trader_name, feature_index = save_dict[index]
                    reward, feature, finish_task_id = execute_decision_step(self, trader_name, feature_index, self.hcps_value)
                    ks.append(k)
                    rewards.append(reward)
                else:
                    trader_name, feature_index = save_dict[0]
                    feature = self.sat_subset_dict[trader_name].features[feature_index].feature
                    per = feature[0]
                    R_Trans = self.hcps_value('reward_trans') * feature[1] / self.max_tran
                    R_chances = self.hcps_value('reward_chances') / feature[2] if self.hcps_value('reward_use_chances') else 0.0
                    finish = self.hcps_value('reward_finish')
                    R_kill = 0.0
                    reward = finish * feature[6] + R_kill + R_chances * feature[6] + R_Trans
                    reward = self.hcps_value('reward_scale') * reward
                    self.sat_subset_dict[trader_name].insert_pre_window(feature_index, self.max_tran, self.task_chances)
                    value_single = critic(torch.FloatTensor(pre_windows).to(device))
                    features.append(pre_windows)
                    log_probs.append(0.0)
                    values.append(value_single.item())
                    actions.append(0)
                    rewards.append(reward)
        self.get_result()
        task_num = len(self.finial_matrix) + len(self.pre_matrix)
        ma = np.vstack([self.finial_matrix, self.pre_matrix])
        profit = np.sum(ma[:, 7])
        judge_true_global_best_schedule(ma, self)
        return ((features, log_probs, actions, values, rewards), int(profit), task_num)

    def get_pre_windows(self, K):
        """
        获取所有卫星子问题的预备窗口特征
        """
        pre_windows = []
        save_dict = {}
        row_shape = 0
        for trader_name, trader in self.sat_subset_dict.items():
            for feature_index, feature_entity in enumerate(trader.features):
                pre_windows.append(feature_entity.get_feature(trader.per_time_resource, self.task_chances))
                save_dict[row_shape] = (trader_name, feature_index)
                row_shape = row_shape + 1
        if not pre_windows:
            return (None, save_dict)
        inputs = torch.FloatTensor(pre_windows)
        if self.hcps_value('feature_use_budget'):
            init = getattr(self, '_init_task_chances', None) or self.task_chances
            budget_prio, budget_ch = compute_budget_features(self.task_chances, self.task_dict, init)
            extra = torch.full((inputs.shape[0], 2), float(budget_prio), dtype=inputs.dtype)
            extra[:, 1] = float(budget_ch)
            inputs = torch.cat([inputs, extra], dim=1)
        if len(pre_windows) > 1:
            normalize_feature_matrix(inputs, self.hcps_value)
            return (inputs, save_dict)
        else:
            if self.hcps_value('feature_use_budget'):
                pre_windows[0] = [1, 0, 1, 0, 0, 0, 1, 1, 0, 0]
            else:
                pre_windows[0] = [1, 0, 1, 0, 0, 0, 1, 1]
            inputs = torch.FloatTensor(pre_windows)
            return (inputs, save_dict)

    def get_result(self):
        """
        合并所有卫星子问题的最终窗口
        """
        for trader_name, trader in self.sat_subset_dict.items():
            if len(trader.time_and_quality_matrix) > 0:
                self.finial_matrix = np.vstack([self.finial_matrix, trader.time_and_quality_matrix])

    def update_pre_window_and_feature(self, finish_task_id, max_tran, trader_name_pass):
        """
        更新所有卫星子问题的预备窗口特征
        """
        for trader_name, trader in self.sat_subset_dict.items():
            if trader_name != trader_name_pass:
                if finish_task_id in trader.task_tw_dict:
                    trader.delete_one_window(finish_task_id, max_tran)

    def cal_per_time_resource(self):
        """
        更新所有卫星子问题的当前资源配给率
        """
        for trader_name, trader in self.sat_subset_dict.items():
            trader.update_per_time_resource()

    def merge(self):
        """
        合并保障和待保障
        """
        for trader, sat_subset in self.sat_subset_dict.items():
            if len(sat_subset.trader_last) > 0:
                sat_subset.trader_matrix = np.vstack([sat_subset.trader_matrix, sat_subset.trader_last])
            sat_subset.cal_task_tw_dict()
            sat_subset.init_features(self.max_tran)

    def pre_roll_pitch_k_b(self):
        """
        计算所有任务的转换时间和持续时间快速计算的系数
        """
        for tw in self.windows:
            if tw.EVT != tw.top_time:
                tw.k_left_roll = (tw.start_theta[0] - tw.top_theta[0]) / (tw.EVT - tw.top_time)
                tw.b_left_roll = -tw.top_time * tw.k_left_roll + tw.top_theta[0]
                tw.k_left_pitch = (tw.start_theta[1] - tw.top_theta[1]) / (tw.EVT - tw.top_time)
                tw.b_left_pitch = -tw.top_time * tw.k_left_pitch + tw.top_theta[1]
            if tw.LVT != tw.top_time:
                tw.k_right_roll = (tw.end_theta[0] - tw.top_theta[0]) / (tw.LVT - tw.top_time)
                tw.b_right_roll = -tw.top_time * tw.k_right_roll + tw.top_theta[0]
                tw.k_right_pitch = (tw.end_theta[1] - tw.top_theta[1]) / (tw.LVT - tw.top_time)
                tw.b_right_pitch = -tw.top_time * tw.k_right_pitch + tw.top_theta[1]

    def pre_quality_min(self):
        """
        计算所有任务的图像质量约束,TW处理
        """
        for task in self.tasks:
            tws_to_remove = []
            for i, tw in enumerate(task.TWS):
                factor = (10 - task.quality_min) / 9
                tw.EVT = tw.top_time - factor * (tw.top_time - tw.EVT)
                tw.LVT = tw.top_time + factor * (tw.LVT - tw.top_time)
                if tw.LVT - tw.EVT < task.dur:
                    tws_to_remove.append(i)
            for index in reversed(tws_to_remove):
                del task.TWS[index]

    def cal_all_per_time_resource(self):
        """
        计算所有任务的总资源占用
        """
        Time_score = 0
        Time_need = 0
        for subset in self.sat_subset_dict.values():
            if len(subset.trader_matrix) == 0:
                continue
            min_time = min(subset.trader_matrix[:, 2])
            max_time = max(subset.trader_matrix[:, 3])
            Time_score += max_time - min_time
        for task in self.tasks:
            Time_need += task.dur
        tran_need = (len(self.tasks) - len(self.pre_matrix) - len(self.sat_subset_dict)) * self.hcps_value('mean_transition_time')
        Time_need += tran_need
        self.all_per_time_resource = Time_score / Time_need
        for subset in self.sat_subset_dict.values():
            subset.all_per_time_resource = self.all_per_time_resource

class LocalBestEnity:

    def __init__(self, index, local_best_F, local_best_person):
        self.index = index
        self.local_best_person = local_best_person
        self.local_best_F = local_best_F
_FRP_CACHE = None
_FRP_STATS = {'calls': 0, 'hits': 0}
_FRP_CACHE_ENABLED = True
_FRP_CACHE_MAX = 20000

def _frp_cache_reset():
    """开始一次新的缓存作用域。

    ⚠️ 注意：**不**重置 ``_FRP_STATS`` ——
    统计量必须是**全程累计**的，否则每次插入都把它清零，
    最后只能看到「最后一次插入」的命中情况（毫无意义）。
    """
    global _FRP_CACHE
    if not _FRP_CACHE_ENABLED:
        _FRP_CACHE = None
        return
    _FRP_CACHE = {}

def _frp_cache_clear():
    """结束缓存作用域（丢弃缓存）。"""
    global _FRP_CACHE
    _FRP_CACHE = None

def set_frp_cache_enabled(flag):
    """全局开关记忆化（A/B 基准测试用）。"""
    global _FRP_CACHE_ENABLED
    _FRP_CACHE_ENABLED = bool(flag)
_JUDGE_CACHE = None
_JUDGE_STATS = {'calls': 0, 'hits': 0}
_JUDGE_CACHE_MAX = 60000
_MATRIX_ROWS_CACHE = {}
_MATRIX_ROWS_CACHE_MAX = 4000

def _judge_cache_reset():
    """开启 judge 缓存作用域。"""
    global _JUDGE_CACHE
    if not _FRP_CACHE_ENABLED:
        _JUDGE_CACHE = None
        return
    _JUDGE_CACHE = {}

def _judge_cache_clear():
    """结束 judge 缓存作用域。"""
    global _JUDGE_CACHE
    _JUDGE_CACHE = None

def find_real_ppo(matrix, dur, tw, max_tran):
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
    cache = _FRP_CACHE
    if cache is not None:
        _FRP_STATS['calls'] += 1
        key = _frp_key(matrix, dur, tw, max_tran)
        if key is not None:
            hit = cache.get(key)
            if hit is not None:
                _FRP_STATS['hits'] += 1
                return hit
            val = _find_real_ppo_uncached(matrix, dur, tw, max_tran)
            cache[key] = val
            if len(cache) >= _FRP_CACHE_MAX:
                cache.clear()
            cache[key] = val
            return val
    return _find_real_ppo_uncached(matrix, dur, tw, max_tran)

def _frp_key(matrix, dur, tw, max_tran):
    """构造 find_real_ppo 的缓存 key（失败返回 None）。"""
    try:
        mk = matrix.tobytes()
        tk = (tw.EVT, tw.LVT, tw.top_time, tw.k_left_roll, tw.b_left_roll, tw.k_left_pitch, tw.b_left_pitch, tw.k_right_roll, tw.b_right_roll, tw.k_right_pitch, tw.b_right_pitch)
        return (mk, dur, max_tran, tk)
    except (AttributeError, TypeError, ValueError):
        return None

def _matrix_rows(matrix):
    """
    把 numpy 矩阵转成「行列表」（每行是 Python list）。

    为什么需要这个函数
    ------------------
    ``matrix.tolist()`` 每次调用都要**重新转换整个矩阵**。
    实测 ``_find_real_ppo_uncached`` 被调用 104 万次，
    每次都转一次 -> 710 万次 ``tobytes``/转换调用。

    而**同一个 matrix 对象**在作用域内会被反复查询
    （``insert_pre_window`` 里对每个冲突窗口查一次，
     它们共享同一个 ``pre_time_and_quality_matrix``）。

    → 按 ``id(matrix)`` 缓存转换结果。

    ⚠️ 安全性
    ---------
    1. 缓存**值里持有 matrix 的引用** -> 对象不会被回收
       -> id 不会被复用 -> 不会误命中别的矩阵。（id() 做 key 的标准前提）
    2. matrix 在作用域内**内容不变** ——
       ``np.insert`` / 切片赋值都产生**新**数组，不会原地改。
       （``insert_pre_window`` 里改的是 ``self.time_and_quality_matrix``
        这个**属性**，是重新绑定，不是原地改内容。）
    3. 缓存有界，满了就清空。

    ⚠️ 数值**逐位不变**：tolist 只是把 numpy 标量转成等值 Python float。
    """
    key = id(matrix)
    cached = _MATRIX_ROWS_CACHE.get(key)
    if cached is not None and cached[0] is matrix:
        return cached[1]
    rows = matrix.tolist()
    if len(_MATRIX_ROWS_CACHE) >= _MATRIX_ROWS_CACHE_MAX:
        _MATRIX_ROWS_CACHE.clear()
    _MATRIX_ROWS_CACHE[key] = (matrix, rows)
    return rows

def _find_real_ppo_uncached(matrix, dur, tw, max_tran):
    """find_real_ppo 的真实实现（不含缓存）。"""
    EVT = tw.EVT
    LVT = tw.LVT
    if len(matrix) == 0:
        return (EVT, LVT)
    list1 = []
    ap = list1.append
    for row in _matrix_rows(matrix):
        if row[3] + max_tran > EVT or row[2] - max_tran < LVT:
            ap(row)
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

def judge_use_ppo(row_get, tw_get, matrix_get, max_tran):
    """
        计算窗口考虑已安排任务和转换时间后的最早可用时间区间
        Args:
            row_get (matrix): 需要判断的任务
            tw_get (TWEntity): row_get对应的窗口信息
            matrix_get (matrix): 已经安排了的方案矩阵
        Returns:
            row_new (matrix): 新的任务信息
            index (int): 新任务插入的位置
            useful (bool): 表示窗口的安排状态：True表示可以安排，False表示安排不了

        """
    AEVT, ALVT = find_real_ppo(matrix_get, row_get[4], tw_get, max_tran)
    if ALVT - AEVT >= row_get[4]:
        bst, bet, roll, pitch, yaw = calculate_best_time_window(AEVT, tw_get, row_get[4])
        row_new = [row_get[0], row_get[1], bst, bet, roll, pitch, yaw, row_get[5]]
        index = binary_search_insert_ppo(matrix_get, row_new)
        return (row_new, index, True)
    return (None, None, False)

def just_judge_use_ppo(row_get, tw_get, matrix_get, max_tran):
    """
        计算窗口考虑已安排任务和转换时间后的最早可用时间区间
        Args:
            row_get (matrix): 需要判断的任务
            tw_get (TWEntity): row_get对应的窗口信息
            matrix_get (matrix): 已经安排了的方案矩阵
        Returns:
            matrix_get (matrix): 已经安排了的方案矩阵，如果当前任务可以安排就加上去了，不行就不加了
            status (int): 表示窗口的安排状态：0表示可以安排但已经安排过了，1表示可以安排，-1表示安排不了
        """
    cache = _JUDGE_CACHE
    if cache is not None:
        _JUDGE_STATS['calls'] += 1
        key = _judge_key(row_get, tw_get, matrix_get, max_tran)
        if key is not None:
            hit = cache.get(key)
            if hit is not None:
                _JUDGE_STATS['hits'] += 1
                return hit
            val = _just_judge_use_ppo_uncached(row_get, tw_get, matrix_get, max_tran)
            if len(cache) >= _JUDGE_CACHE_MAX:
                cache.clear()
            cache[key] = val
            return val
    return _just_judge_use_ppo_uncached(row_get, tw_get, matrix_get, max_tran)

def _judge_key(row_get, tw_get, matrix_get, max_tran):
    """
    构造 just_judge_use_ppo 的缓存 key。

    key = (row 内容, matrix 内容, max_tran)

    为什么**不**把 tw 放进 key
    ------------------------
    ``tw_get`` 永远是从 ``row_get`` 查出来的：
        ``tw_get = tw_dict.get(str(row_get[1]))``
    （见 ``insert_pre_window`` 与 ``delete_one_window``）
    而 ``tw_dict`` 在整个求解期间**不变**（``EVT/LVT/k_*/b_*`` 只在
    ``pre_roll_pitch_k_b`` / ``pre_quality_min`` 里算一次，
    都在 ``pre_work`` 阶段完成，求解中不再改动）。

    ⇒ **row 的内容（含窗口 id）唯一决定 tw**，
      所以 (row, matrix, max_tran) 已经**完备**地决定了返回值。

    ⚠️ 这里如果把 tw 的几何参数也放进 key，命中率会**下降**
    （实测 80.5% -> 70.2%）—— 因为不同 tw 对象的参数在浮点层面
    可能极微小地不同，而它们其实等价。**不放反而更准更快**。
    """
    try:
        return (row_get.tobytes(), matrix_get.tobytes(), max_tran)
    except (AttributeError, TypeError, ValueError):
        return None

def _just_judge_use_ppo_uncached(row_get, tw_get, matrix_get, max_tran):
    """just_judge_use_ppo 的真实实现（不含缓存）。"""
    AEVT, ALVT = find_real_ppo(matrix_get, row_get[4], tw_get, max_tran)
    if ALVT - AEVT >= row_get[4]:
        return True
    return False

class SatSubsetEntity:

    def __init__(self, trader_name, trader_matrix, trader_last, tw_dict, hcps=None):
        self.front_windows_num = 0
        self.trader_name = trader_name
        self.hcps = hcps
        self.trader_matrix = trader_matrix
        self.trader_last = trader_last
        self.tw_dict = tw_dict
        self.max_tran = 0.0
        self.per_time_resource = self.calculate_per_time_resource(trader_matrix)
        self.front_windows_num = self.cal_front_windows_num()
        self.time_and_quality_matrix = np.array([]).reshape(0, 8)
        self.has_pre_window = False
        self.features = []
        self.task_tw_dict = {}
        self.all_per_time_resource = 0.0

    def hcps_value(self, name):
        """读取一个 HCPS 常数：优先取 self.hcps，其次取内置默认值。"""
        default = ProblemEnity._HCPS_DEFAULTS.get(name)
        if self.hcps is None:
            return default
        value = getattr(self.hcps, name, None)
        return default if value is None else value

    def calculate_per_time_resource(self, trader_matrix):
        """
        计算每时间单位资源量,当前最大的tran。

        参数:
            trader_matrix: 交易者矩阵，可以是空数组、一维数组或二维数组

        返回:
            计算得到的每时间单位资源量
        """
        if trader_matrix.size == 0:
            return 10
        elif len(trader_matrix.shape) == 2:
            return (np.max(trader_matrix[:, 3]) - np.min(trader_matrix[:, 2])) / (np.sum(trader_matrix[:, 4]) + self.hcps_value('mean_transition_time') * (len(trader_matrix) - 1))
        elif len(trader_matrix.shape) == 1:
            return (trader_matrix[3] - trader_matrix[2]) / trader_matrix[4]

    def update_per_time_resource(self):
        """
        更新轨道的per资源占用率

        返回:
            更新轨道的per资源占用率
        """
        if self.trader_matrix.size == 0:
            self.per_time_resource = 10
        elif len(self.trader_matrix.shape) == 2:
            self.per_time_resource = (np.max(self.trader_matrix[:, 3]) - np.min(self.trader_matrix[:, 2])) / (np.sum(self.trader_matrix[:, 4]) + self.hcps_value('mean_transition_time') * (len(self.trader_matrix) - 1))
        elif len(self.trader_matrix.shape) == 1:
            self.per_time_resource = (self.trader_matrix[3] - self.trader_matrix[2]) / self.trader_matrix[4]

    def cal_front_windows_num(self):
        """
        计算前沿窗口个数

        返回
        ----
        前沿窗口个数（截断到 1..10）
        """
        num = 1.0 / self.per_time_resource
        return min(int(num) + 1, self.hcps_value('k_upper_bound'))

    def cal_task_tw_dict(self):
        """
        计算任务-时间窗口字典

        返回:
            任务-时间窗口字典
        """
        for i in range(len(self.trader_matrix)):
            self.task_tw_dict[self.trader_matrix[i][0]] = self.trader_matrix[i][1]

    def init_features(self, max_tran):
        """
        初始化特征
        Args:
            max_tran: 最大转换时间参数

        Returns:
            更新了特征矩阵
        """
        for i in range(self.front_windows_num):
            if i < len(self.trader_matrix):
                row_11 = self.trader_matrix[i]
                tw_get = self.tw_dict.get(str(row_11[1]))
                bst, bet, roll, pitch, yaw = calculate_best_time_window(tw_get.EVT, tw_get, row_11[4])
                row_new = [row_11[0], row_11[1], bst, bet, roll, pitch, yaw, row_11[5]]
                can_not_active_windows_after_pre_window_set = set()
                pre_time_and_quality_matrix = np.insert(self.time_and_quality_matrix, 0, row_new, axis=0)
                for row_get in self.trader_matrix:
                    if row_get[0] == row_11[0]:
                        continue
                    if str(row_get[1]) in self.tw_dict[str(row_11[1])].conflicts_tw_set:
                        tw_get_one = self.tw_dict.get(str(row_get[1]))
                        useful = just_judge_use_ppo(row_get, tw_get_one, pre_time_and_quality_matrix, max_tran)
                        if not useful:
                            can_not_active_windows_after_pre_window_set.add(row_get[0])
                self.features.append(FeatureEntity(row_11, row_new, 0, row_11[6], i, 0, can_not_active_windows_after_pre_window_set, tw_get, row_11[5], row_11[4]))

    def update_score(self):
        """
        更新得分
        初始化会用到
        插入窗口会用到，来一组新特征的时候更新

        返回:
            更新排序
        """
        data = self.trader_matrix
        front_K = self.front_windows_num
        if len(data) > 1:
            min_val = np.min(data[:, 3])
            max_val = np.max(data[:, 3])
            range_val = max_val - min_val
            size_val = len(data)
            normalized_column_3 = -(data[:, 3] - min_val) / range_val * 100 * size_val + 50 * size_val
            data[:, 10] = np.round(normalized_column_3).astype(int)
            k_from_all_per_time_resource = np.exp(self.hcps_value('resource_pressure_a') * (1 - self.all_per_time_resource))
            data[:, 10] = data[:, 10] + data[:, 5] * self.hcps_value('priority_weight') * k_from_all_per_time_resource * front_K
            max_index = np.argmin(data[:, 2])
            data[max_index][10] += size_val * self.hcps_value('earliest_window_bonus')
            sorted_indices = np.argsort(data[:, 10])[::-1]
            data = data[sorted_indices]
            self.trader_matrix = data

    def get_output_list(self):
        """
        获取输出列表

        返回:
            输出列表
        """
        output_list = []
        for row in self.trader_matrix:
            output_list.append([row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9], row[10]])
        return output_list

    def delete_list(self, delete_list):
        """
        删除列表中的一些VTWs（垄断池的删除，这部分已经固定下来了，且OW已经在最终的计划中了）
        Args:
            delete_list: 删除的窗口的ID的列表

        Returns:
            是否有删除动作
        """
        if len(self.trader_matrix) == 0 and len(self.trader_last) == 0:
            return False
        deleted = False
        if len(self.trader_matrix) != 0:
            mask = np.array([row[0] not in delete_list for row in self.trader_matrix])
            if not mask.all():
                self.trader_matrix = self.trader_matrix[mask]
                deleted = True
        if len(self.trader_last) != 0:
            mask2 = np.array([row[0] not in delete_list for row in self.trader_last])
            if not mask2.all():
                self.trader_last = self.trader_last[mask2]
                deleted = True
        return deleted

    def insert_pre_window(self, feature_index, max_tran, task_chances):
        """
        本组的第feature_index个特征被选中，执行插入动作
        Args:
            feature_index: 特征索引
            max_tran: 最大转换时间参数

        Returns:
            1. 插入前一个窗口到计划里
            2. 删除trader_matrix矩阵中的对应的VTW
            3. 插入此窗口后，有些窗口不能再被激活了，delete掉（已经在特征实体计算过了）
            4. 特征清零，重新计算一次（插入窗口后，更改的信息比较多，不易修改，清空重新生成）
        """
        feature_entity = self.features[feature_index]
        self.time_and_quality_matrix = np.insert(self.time_and_quality_matrix, feature_entity.insert_index, feature_entity.row_new_8, axis=0)
        _frp_cache_reset()
        try:
            self._insert_pre_window_body(feature_index, max_tran, task_chances, feature_entity)
        finally:
            pass

    def _insert_pre_window_body(self, feature_index, max_tran, task_chances, feature_entity):
        """``insert_pre_window`` 的主体（在记忆化作用域内运行）。"""
        self.trader_matrix = self.trader_matrix[self.trader_matrix[:, 1] != feature_entity.row11[1]]
        if len(feature_entity.can_not_active_windows_after_pre_window_set) != 0:
            delete_row_ids = list(feature_entity.can_not_active_windows_after_pre_window_set)
            mask = np.isin(self.trader_matrix[:, 0], delete_row_ids)
            self.trader_matrix = self.trader_matrix[~mask]
            for delete_task in feature_entity.can_not_active_windows_after_pre_window_set:
                if delete_task in self.task_tw_dict:
                    self.task_tw_dict.pop(delete_task)
        features_new = []
        if self.trader_matrix.shape[0] != 0:
            self.update_per_time_resource()
            self.update_chance(task_chances)
            K_new = self.cal_front_windows_num()
            if self.front_windows_num != K_new:
                self.front_windows_num = K_new
                self.update_score()
            for i in range(self.front_windows_num):
                if i < self.trader_matrix.shape[0]:
                    row_11 = self.trader_matrix[i]
                    tw_get = self.tw_dict.get(str(row_11[1]))
                    next_pre_window_row, index, useful = judge_use_ppo(row_11, tw_get, self.time_and_quality_matrix, max_tran)
                    if not useful:
                        _logger.warning('排程异常：互斥窗口已删除，但仍找到不可安排的 OW (task=%s, row=%s)', tw_get.task.taskID, row_11)
                    if index == 0:
                        tran_1 = 0
                    else:
                        tran_1 = next_pre_window_row[2] - self.time_and_quality_matrix[index - 1][3]
                    if index == len(self.time_and_quality_matrix):
                        tran_2 = 0
                    else:
                        tran_2 = self.time_and_quality_matrix[index][2] - next_pre_window_row[3]
                    tran = tran_1 + tran_2
                    conflict_num = 0
                    can_not_active_windows_after_pre_window_set = set()
                    pre_time_and_quality_matrix = np.insert(self.time_and_quality_matrix, index, next_pre_window_row, axis=0)
                    conflicts_tw_set = self.tw_dict[str(row_11[1])].conflicts_tw_set
                    tw_dict = self.tw_dict
                    trader_matrix = self.trader_matrix
                    add_set = can_not_active_windows_after_pre_window_set.add
                    _conflict_rows = []
                    _cr_append = _conflict_rows.append
                    for _i, _row_get in enumerate(trader_matrix):
                        if _row_get[0] == row_11[0]:
                            continue
                        if str(_row_get[1]) in conflicts_tw_set:
                            _cr_append(_i)
                    for _i in _conflict_rows:
                        row_get = trader_matrix[_i]
                        conflict_num += 1
                        tw_get_one = tw_dict.get(str(row_get[1]))
                        useful = just_judge_use_ppo(row_get, tw_get_one, pre_time_and_quality_matrix, max_tran)
                        if not useful:
                            add_set(row_get[0])
                    features_new.append(FeatureEntity(row_11, next_pre_window_row, tran, conflict_num, i, index, can_not_active_windows_after_pre_window_set, tw_get, row_11[5], row_11[4]))
        self.features = features_new

    def delete_one_window(self, finish_task_id, max_tran):
        """
        没被选到，但是另外一个被选到的窗口执行了，通过检索发现：
          被完成的任务在这个小组里也有一个可执行的窗口
        所以要删除这个窗口，更新特征
        Returns：
        1. 删除这个窗口
        2. 如果在特征序列里，删除这个特征，补充一个新的
        3. 更新特征序列里的参数。
        """
        self.trader_matrix = np.delete(self.trader_matrix, np.where(self.trader_matrix[:, 0] == finish_task_id)[0][0], axis=0)
        self.update_per_time_resource()
        K_ = self.cal_front_windows_num()
        self.front_windows_num = K_
        for i in range(len(self.features)):
            if self.features[i].finish_task_id == finish_task_id:
                for j in range(len(self.features) - 1):
                    if j >= i:
                        self.features[j] = self.features[j + 1]
                self.features.remove(self.features[-1])
                break
        if self.trader_matrix.shape[0] >= K_ >= len(self.features):
            for i in range(K_ - len(self.features)):
                row_11 = self.trader_matrix[len(self.features)]
                tw_get = self.tw_dict.get(str(row_11[1]))
                next_pre_window_row, index, useful = judge_use_ppo(row_11, tw_get, self.time_and_quality_matrix, max_tran)
                if not useful:
                    _logger.warning('排程异常：互斥窗口已删除，但仍找到不可安排的 OW (task=%s, row=%s)', tw_get.task.taskID if tw_get else '?', row_11)
                if index == 0:
                    tran_1 = 0
                else:
                    tran_1 = next_pre_window_row[2] - self.time_and_quality_matrix[index - 1][3]
                if index == len(self.time_and_quality_matrix):
                    tran_2 = 0
                else:
                    tran_2 = self.time_and_quality_matrix[index][2] - next_pre_window_row[3]
                tran = tran_1 + tran_2
                conflict_num = 0
                can_not_active_windows_after_pre_window_set = set()
                pre_time_and_quality_matrix = np.insert(self.time_and_quality_matrix, index, next_pre_window_row, axis=0)
                conflicts_tw_set = self.tw_dict[str(row_11[1])].conflicts_tw_set
                tw_dict = self.tw_dict
                trader_matrix = self.trader_matrix
                add_set = can_not_active_windows_after_pre_window_set.add
                _conflict_rows = []
                _cr_append = _conflict_rows.append
                for _i, _row_get in enumerate(trader_matrix):
                    if _row_get[0] == row_11[0]:
                        continue
                    if str(_row_get[1]) in conflicts_tw_set:
                        _cr_append(_i)
                for _i in _conflict_rows:
                    row_get = trader_matrix[_i]
                    conflict_num += 1
                    tw_get_one = tw_dict.get(str(row_get[1]))
                    useful = just_judge_use_ppo(row_get, tw_get_one, pre_time_and_quality_matrix, max_tran)
                    if not useful:
                        add_set(row_get[0])
                self.features.append(FeatureEntity(row_11, next_pre_window_row, tran, conflict_num, i, index, can_not_active_windows_after_pre_window_set, tw_get, row_11[5], row_11[4]))
        if K_ < len(self.features):
            self.features = self.features[:K_]
        for i in range(len(self.features)):
            self.features[i].update_self(i, finish_task_id, self.task_tw_dict[finish_task_id])
        self.task_tw_dict.pop(finish_task_id)

    def update_feature(self):
        if not self.has_pre_window:
            self.pre_window_feature = None
        else:
            self.update_per_time_resource()
            if self.insert_index == 0:
                tran = 0
            else:
                tran = self.pre_one_window_7[2] - self.time_and_quality_matrix[self.insert_index - 1][3]
            chance = self.pre_window_row_11[7]
            con_num = self.pre_window_row_11[6]
            only = self.pre_window_row_11[8]
            a = len(self.can_not_active_windows_after_pre_window_set)
            self.pre_window_feature = [self.per_time_resource, tran, chance, con_num, a]

    def delete_one_tw(self, finish_task_id):
        delete_row = self.trader_matrix[self.trader_matrix[:, 0] == finish_task_id]
        delete_tw = self.tw_dict.get(str(delete_row[0][1]))
        self.trader_matrix = self.trader_matrix[self.trader_matrix[:, 0] != finish_task_id]
        if finish_task_id in self.can_not_active_windows_after_pre_window_set:
            self.can_not_active_windows_after_pre_window_set.remove(finish_task_id)
        if self.pre_window_row_11[1] in delete_tw.conflicts_tw_set:
            self.pre_window_row_11[6] -= 1

    def delete_one_chance(self, delete_task_ids):
        for i in range(len(self.trader_matrix)):
            if self.trader_matrix[i][0] in delete_task_ids:
                self.trader_matrix[i][7] = self.trader_matrix[i][7] - 1
        if self.pre_window_row_11[0] in delete_task_ids:
            self.pre_window_row_11[7] = self.pre_window_row_11[7] - 1

    def update_chance(self, task_chances):
        for i in range(len(self.trader_matrix)):
            self.trader_matrix[i][7] = task_chances[int(self.trader_matrix[i][0])]

    def plot_trader_matrix_and_last(self, title):
        """
        展示两个矩阵的时间窗口，用不同颜色区分，中间用参考线分隔

        参数:
            title: 图表标题
        """
        title = title + '窗口示意图'
        save_path = os.path.join(os.environ.get('EAAI_OUTPUT_DIR', 'outputs'), 'html', title + '.html')
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        columns = ['任务id', '窗口id', '开始时间', '结束时间', '任务持续时间', '任务优先级', '冲突窗口个数', '同一任务有几个窗口', '独属时间', '所属任务是否一定保障', '得分']

        def is_empty_matrix(matrix):
            return matrix is None or len(matrix) == 0 or (hasattr(matrix, 'shape') and matrix.shape[0] == 0)

        def safe_dataframe_from_matrix(matrix, columns, source_name):
            if is_empty_matrix(matrix):
                return None
            if len(matrix.shape) == 1:
                matrix = matrix.reshape(1, -1)
            n_cols = matrix.shape[1]
            n_columns = len(columns)
            if n_cols < n_columns:
                new_matrix = np.full((matrix.shape[0], n_columns), np.nan)
                new_matrix[:, :n_cols] = matrix
                matrix = new_matrix
            elif n_cols > n_columns:
                matrix = matrix[:, :n_columns]
            df = pd.DataFrame(matrix, columns=columns)
            df['来源'] = source_name
            return df
        df1 = safe_dataframe_from_matrix(self.trader_matrix, columns, '不一定保障的窗口')
        df2 = safe_dataframe_from_matrix(self.trader_last, columns, '必定保障的窗口')
        if df1 is None and df2 is None:
            _logger.warning('两个矩阵都为空，无法绘制图表')
            return None
        if df1 is not None and df2 is not None:
            df_combined = pd.concat([df1, df2], ignore_index=True)
            has_both_matrices = True
        elif df1 is not None:
            df_combined = df1
            has_both_matrices = False
        else:
            df_combined = df2
            has_both_matrices = False
        base_timestamp = 1672502400000
        df_combined['开始时间'] = pd.to_numeric(df_combined['开始时间'], errors='coerce')
        df_combined['结束时间'] = pd.to_numeric(df_combined['结束时间'], errors='coerce')
        df_combined = df_combined.dropna(subset=['开始时间', '结束时间'])
        if len(df_combined) == 0:
            _logger.warning('没有有效的时间数据，无法绘制图表')
            return None
        df_combined['开始时间'] = pd.to_datetime(df_combined['开始时间'] + base_timestamp, unit='ms')
        df_combined['结束时间'] = pd.to_datetime(df_combined['结束时间'] + base_timestamp, unit='ms')
        df_combined['任务id'] = df_combined['任务id'].astype(str).str.split('.').str[0]
        df_combined['窗口id'] = df_combined['窗口id'].astype(str).str.split('.').str[0]
        df_combined['任务窗口'] = 'T' + df_combined['任务id'] + '-W' + df_combined['窗口id']
        df_combined['y_position'] = 0
        sources = df_combined['来源'].unique()
        if len(sources) == 2:
            current_mask = df_combined['来源'] == '不一定保障的窗口'
            last_mask = df_combined['来源'] == '必定保障的窗口'
            df_combined.loc[current_mask, 'y_position'] = range(current_mask.sum())
            df_combined.loc[last_mask, 'y_position'] = range(current_mask.sum(), current_mask.sum() + last_mask.sum())
        else:
            df_combined['y_position'] = range(len(df_combined))
        fig = go.Figure()

        def get_color_by_priority_and_type(row):
            if row.get('所属任务是否一定保障', 0) == 1:
                return 'green'
            else:
                priority = int(row.get('任务优先级', 1))
                priority = max(1, min(10, priority))
                blue_shades = ['#E6F3FF', '#CCE7FF', '#B3DBFF', '#99CFFF', '#80C3FF', '#66B7FF', '#4DABFF', '#339FFF', '#1A93FF', '#0080FF']
                return blue_shades[priority - 1]
        for _, row in df_combined.iterrows():
            color = get_color_by_priority_and_type(row)
            if row.get('所属任务是否一定保障', 0) == 1:
                legend_group = '必定保障'
                show_legend = False
            else:
                priority = int(row.get('任务优先级', 1))
                legend_group = f'不一定保障 (优先级{priority})'
                show_legend = False
            fig.add_trace(go.Scatter(x=[row['开始时间'], row['结束时间']], y=[row['y_position'], row['y_position']], mode='lines', line=dict(width=15, color=color), name=legend_group, legendgroup=legend_group, hoverinfo='text', hovertext=f"来源: {row['来源']}<br>任务ID: {row['任务id']}<br>窗口ID: {row['窗口id']}<br>开始: {row['开始时间'].strftime('%Y-%m-%d %H:%M:%S')}<br>结束: {row['结束时间'].strftime('%Y-%m-%d %H:%M:%S')}<br>持续时间（ms）: {row.get('任务持续时间', 'N/A')}<br>优先级: {row.get('任务优先级', 'N/A')}<br>冲突窗口: {row.get('冲突窗口个数', 'N/A')}<br>独属时间（ms）: {row.get('独属时间', 'N/A')}<br>所属任务的窗口总数: {row.get('同一任务有几个窗口', 'N/A')}<br>保障类型: {('必定保障' if row.get('所属任务是否一定保障', 0) == 1 else '不一定保障')}<br>得分: {row.get('得分', 'N/A')}", hoverlabel=dict(bgcolor='rgba(255,255,255,0.9)', bordercolor='rgba(128,128,128,0.5)', font=dict(color='black', size=12, family='Arial')), showlegend=False))
        if has_both_matrices and len(sources) == 2:
            current_count = len(df_combined[df_combined['来源'] == '不一定保障的窗口'])
            if current_count > 0:
                separator_y = current_count - 0.5
                fig.add_hline(y=separator_y, line_dash='dash', line_color='red', annotation_text='分割线', annotation_position='top left')
        for priority in range(1, 11):
            color = get_color_by_priority_and_type({'任务优先级': priority, '所属任务是否一定保障': 0})
            fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=10, color=color), name=f'不一定保障 (优先级{priority})', showlegend=True))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=10, color='green'), name='必定保障', showlegend=True))
        fig.update_layout(title=dict(text=title, x=0.5, font=dict(size=20)), height=max(600, len(df_combined) * 30), xaxis_title='时间', yaxis_title='时间窗口', hovermode='closest', legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1))
        y_ticks = []
        y_labels = []
        for i, row in df_combined.iterrows():
            y_ticks.append(row['y_position'])
            y_labels.append(f"T{row['任务id']}-W{row['窗口id']}")
        fig.update_yaxes(tickvals=y_ticks, ticktext=y_labels)
        fig.update_layout(xaxis=dict(rangeselector=dict(buttons=list([dict(count=1, label='1分钟', step='minute', stepmode='backward'), dict(count=5, label='5分钟', step='minute', stepmode='backward'), dict(count=10, label='10分钟', step='minute', stepmode='backward'), dict(count=30, label='30分钟', step='minute', stepmode='backward'), dict(count=60, label='60分钟', step='minute', stepmode='backward'), dict(count=2, label='2小时', step='hour', stepmode='backward'), dict(step='all', label='全部')])), rangeslider=dict(visible=True), type='date'))
        fig.write_html(save_path)

    def plot_time_and_quality_matrix(self, title):
        title = title + '调度方案示意图'
        save_path = os.path.join(os.environ.get('EAAI_OUTPUT_DIR', 'outputs'), 'html', title + '.html')
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        columns = ['任务id', '窗口id', '开始时间', '结束时间', '任务持续时间', '任务优先级', '冲突窗口个数', '同一任务有几个窗口', '独属时间', '所属任务是否一定保障', '得分']

        def is_empty_matrix(matrix):
            return matrix is None or len(matrix) == 0 or (hasattr(matrix, 'shape') and matrix.shape[0] == 0)

        def safe_dataframe_from_matrix(matrix, columns, source_name):
            if is_empty_matrix(matrix):
                return None
            if len(matrix.shape) == 1:
                matrix = matrix.reshape(1, -1)
            n_cols = matrix.shape[1]
            n_columns = len(columns)
            if n_cols < n_columns:
                new_matrix = np.full((matrix.shape[0], n_columns), np.nan)
                new_matrix[:, :n_cols] = matrix
                matrix = new_matrix
            elif n_cols > n_columns:
                matrix = matrix[:, :n_columns]
            df = pd.DataFrame(matrix, columns=columns)
            df['来源'] = source_name
            return df
        df1 = safe_dataframe_from_matrix(self.trader_matrix, columns, '不一定保障的窗口')
        df2 = safe_dataframe_from_matrix(self.trader_last, columns, '必定保障的窗口')
        if df1 is None and df2 is None:
            _logger.warning('两个矩阵都为空，无法绘制图表')
            return None
        if df1 is not None and df2 is not None:
            df_combined = pd.concat([df1, df2], ignore_index=True)
            has_both_matrices = True
        elif df1 is not None:
            df_combined = df1
            has_both_matrices = False
        else:
            df_combined = df2
            has_both_matrices = False
        base_timestamp = 1672502400000
        df_combined['开始时间'] = pd.to_numeric(df_combined['开始时间'], errors='coerce')
        df_combined['结束时间'] = pd.to_numeric(df_combined['结束时间'], errors='coerce')
        df_combined = df_combined.dropna(subset=['开始时间', '结束时间'])
        if len(df_combined) == 0:
            _logger.warning('没有有效的时间数据，无法绘制图表')
            return None
        df_combined['开始时间'] = pd.to_datetime(df_combined['开始时间'] + base_timestamp, unit='ms')
        df_combined['结束时间'] = pd.to_datetime(df_combined['结束时间'] + base_timestamp, unit='ms')
        df_combined['任务id'] = df_combined['任务id'].astype(str).str.split('.').str[0]
        df_combined['窗口id'] = df_combined['窗口id'].astype(str).str.split('.').str[0]
        df_combined['任务窗口'] = 'T' + df_combined['任务id'] + '-W' + df_combined['窗口id']
        df_combined['y_position'] = 0
        sources = df_combined['来源'].unique()
        if len(sources) == 2:
            current_mask = df_combined['来源'] == '不一定保障的窗口'
            last_mask = df_combined['来源'] == '必定保障的窗口'
            df_combined.loc[current_mask, 'y_position'] = range(current_mask.sum())
            df_combined.loc[last_mask, 'y_position'] = range(current_mask.sum(), current_mask.sum() + last_mask.sum())
        else:
            df_combined['y_position'] = range(len(df_combined))
        fig = go.Figure()

        def get_color_by_priority_and_type(row):
            if row.get('所属任务是否一定保障', 0) == 1:
                return 'green'
            else:
                priority = int(row.get('任务优先级', 1))
                priority = max(1, min(10, priority))
                blue_shades = ['#E6F3FF', '#CCE7FF', '#B3DBFF', '#99CFFF', '#80C3FF', '#66B7FF', '#4DABFF', '#339FFF', '#1A93FF', '#0080FF']
                return blue_shades[priority - 1]
        for _, row in df_combined.iterrows():
            color = get_color_by_priority_and_type(row)
            if row.get('所属任务是否一定保障', 0) == 1:
                legend_group = '必定保障'
                show_legend = False
            else:
                priority = int(row.get('任务优先级', 1))
                legend_group = f'不一定保障 (优先级{priority})'
                show_legend = False
            fig.add_trace(go.Scatter(x=[row['开始时间'], row['结束时间']], y=[row['y_position'], row['y_position']], mode='lines', line=dict(width=15, color=color), name=legend_group, legendgroup=legend_group, hoverinfo='text', hovertext=f"来源: {row['来源']}<br>任务ID: {row['任务id']}<br>窗口ID: {row['窗口id']}<br>开始: {row['开始时间'].strftime('%Y-%m-%d %H:%M:%S')}<br>结束: {row['结束时间'].strftime('%Y-%m-%d %H:%M:%S')}<br>持续时间（ms）: {row.get('任务持续时间', 'N/A')}<br>优先级: {row.get('任务优先级', 'N/A')}<br>冲突窗口: {row.get('冲突窗口个数', 'N/A')}<br>独属时间（ms）: {row.get('独属时间', 'N/A')}<br>所属任务的窗口总数: {row.get('同一任务有几个窗口', 'N/A')}<br>保障类型: {('必定保障' if row.get('所属任务是否一定保障', 0) == 1 else '不一定保障')}<br>得分: {row.get('得分', 'N/A')}", hoverlabel=dict(bgcolor='rgba(255,255,255,0.9)', bordercolor='rgba(128,128,128,0.5)', font=dict(color='black', size=12, family='Arial')), showlegend=False))
        if has_both_matrices and len(sources) == 2:
            current_count = len(df_combined[df_combined['来源'] == '不一定保障的窗口'])
            if current_count > 0:
                separator_y = current_count - 0.5
                fig.add_hline(y=separator_y, line_dash='dash', line_color='red', annotation_text='分割线', annotation_position='top left')
        for priority in range(1, 11):
            color = get_color_by_priority_and_type({'任务优先级': priority, '所属任务是否一定保障': 0})
            fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=10, color=color), name=f'不一定保障 (优先级{priority})', showlegend=True))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=10, color='green'), name='必定保障', showlegend=True))
        fig.update_layout(title=dict(text=title, x=0.5, font=dict(size=20)), height=max(600, len(df_combined) * 30), xaxis_title='时间', yaxis_title='时间窗口', hovermode='closest', legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1))
        y_ticks = []
        y_labels = []
        for i, row in df_combined.iterrows():
            y_ticks.append(row['y_position'])
            y_labels.append(f"T{row['任务id']}-W{row['窗口id']}")
        fig.update_yaxes(tickvals=y_ticks, ticktext=y_labels)
        fig.update_layout(xaxis=dict(rangeselector=dict(buttons=list([dict(count=1, label='1分钟', step='minute', stepmode='backward'), dict(count=5, label='5分钟', step='minute', stepmode='backward'), dict(count=10, label='10分钟', step='minute', stepmode='backward'), dict(count=30, label='30分钟', step='minute', stepmode='backward'), dict(count=60, label='60分钟', step='minute', stepmode='backward'), dict(count=2, label='2小时', step='hour', stepmode='backward'), dict(step='all', label='全部')])), rangeslider=dict(visible=True), type='date'))
        fig.write_html(save_path)

class FeatureEntity:

    def __init__(self, row11, row_new_8, tran, conflict_num, sort_num, insert_index, can_not_active_windows_after_pre_window_set, tw_get, priority, duration):
        self.row11 = row11
        self.row_new_8 = row_new_8
        self.tran = tran
        self.conflict_num = conflict_num
        self.kill_num = len(can_not_active_windows_after_pre_window_set)
        self.sort_num = sort_num
        self.insert_index = insert_index
        self.can_not_active_windows_after_pre_window_set = can_not_active_windows_after_pre_window_set
        self.finish_task_id = row11[0]
        self.tw_get = tw_get
        self.feature = []
        self.priority = priority
        self.duration = duration

    def get_feature(self, per_time_resource, chance_dict):
        """
        计算特征实体的特征向量
        :param per_time_resource: 当前时间窗口的资源配给率
        :param chance_dict: 任务ID到完成机会的映射字典
        :return: 特征向量
        """
        task_id = self.row11[0]
        chance = chance_dict.get(task_id)
        self.feature = [per_time_resource, self.tran, chance, self.conflict_num, self.kill_num, self.sort_num, self.priority, self.duration]
        return self.feature

    def update_self(self, sort_num, finish_task_id_to_delete, tw_id):
        """
        更新特征实体
        :param sort_num: 新的排序号
        :param finish_task_id_to_delete: 要删除的任务ID
        :param tw_id: 要检查冲突的窗口ID
        """
        self.sort_num = sort_num
        if finish_task_id_to_delete in self.can_not_active_windows_after_pre_window_set:
            self.can_not_active_windows_after_pre_window_set.remove(finish_task_id_to_delete)
            self.kill_num = len(self.can_not_active_windows_after_pre_window_set)
        if str(tw_id) in self.tw_get.conflicts_tw_set:
            self.conflict_num -= 1
