from __future__ import annotations
import copy
import pickle
import numpy as np
_FEATURE_FIELDS = ('row11', 'row_new_8', 'tran', 'conflict_num', 'kill_num', 'sort_num', 'insert_index', 'can_not_active_windows_after_pre_window_set', 'finish_task_id', 'feature', 'priority', 'duration')

def _pack_feature(fe):
    tw = getattr(fe, 'tw_get', None)
    tw_id = None
    if tw is not None:
        tw_id = getattr(tw, 'TWID', None)
    out = {}
    for f in _FEATURE_FIELDS:
        if not hasattr(fe, f):
            continue
        v = getattr(fe, f)
        if f == 'row11':
            out[f] = np.array(v, copy=True) if v is not None else None
        elif f == 'row_new_8':
            out[f] = list(v) if v is not None else None
        elif f == 'can_not_active_windows_after_pre_window_set':
            out[f] = set(v)
        elif f == 'feature':
            out[f] = list(v) if v is not None else None
        else:
            out[f] = v
    out['_tw_id'] = tw_id
    return out

def _unpack_feature(d, tw_lookup):
    from entity_Agile_satellite import FeatureEntity
    fe = FeatureEntity.__new__(FeatureEntity)
    for f in _FEATURE_FIELDS:
        if f in d:
            setattr(fe, f, d[f])
    tw_id = d.get('_tw_id')
    if tw_id is not None:
        fe.tw_get = tw_lookup(tw_id)
    else:
        fe.tw_get = None
    return fe
_SUB_FIELDS = ('trader_name', 'trader_matrix', 'trader_last', 'front_windows_num', 'per_time_resource', 'time_and_quality_matrix', 'has_pre_window', 'all_per_time_resource', 'max_tran')

def _pack_subset(sub):
    out = {}
    for f in _SUB_FIELDS:
        if not hasattr(sub, f):
            continue
        v = getattr(sub, f)
        if isinstance(v, np.ndarray):
            out[f] = np.array(v, copy=True)
        else:
            out[f] = v
    out['_task_tw_dict'] = dict(getattr(sub, 'task_tw_dict', {}) or {})
    out['_features'] = [_pack_feature(f) for f in getattr(sub, 'features', []) or []]
    return out

def _unpack_subset(d, tw_lookup, tw_dict):
    from entity_Agile_satellite import SatSubsetEntity
    sub = SatSubsetEntity.__new__(SatSubsetEntity)
    for f in _SUB_FIELDS:
        if f in d:
            setattr(sub, f, d[f])
    sub.tw_dict = tw_dict
    sub.task_tw_dict = dict(d.get('_task_tw_dict', {}))
    sub.features = [_unpack_feature(f, tw_lookup) for f in d.get('_features', [])]
    return sub
_PROB_FIELDS = ('name', 'max_tran', 'front_windows_num', 'all_per_time_resource', 'best_F', 'best_F_num')

def pack_state(state):
    out = {}
    for f in _PROB_FIELDS:
        if hasattr(state, f):
            out[f] = getattr(state, f)
    out['_task_chances'] = dict(state.task_chances)
    out['_init_task_chances'] = dict(getattr(state, '_init_task_chances', {}) or {})
    out['_has_finish_dict_in_pre'] = dict(state.has_finish_dict_in_pre)
    out['_absent_conflicts'] = {k: set(v) for k, v in getattr(state, 'absent_conflicts_task_list_set', {}).items()}
    out['_pre_matrix'] = np.array(state.pre_matrix, copy=True)
    out['_finial_matrix'] = np.array(state.finial_matrix, copy=True)
    out['_subs'] = {name: _pack_subset(sub) for name, sub in state.sat_subset_dict.items()}
    return out

def unpack_state(d, local_problem):
    from entity_Agile_satellite import ProblemEnity

    def tw_lookup(tw_id):
        return local_problem.tw_dict.get(str(tw_id))
    new = ProblemEnity.__new__(ProblemEnity)
    new.satellites = local_problem.satellites
    new.tasks = local_problem.tasks
    new.windows = local_problem.windows
    new.sat_dict = local_problem.sat_dict
    new.task_dict = local_problem.task_dict
    new.tw_dict = local_problem.tw_dict
    new.hcps = local_problem.hcps
    new.name = d.get('name', local_problem.name)
    new.max_tran = d.get('max_tran', local_problem.max_tran)
    new.front_windows_num = d.get('front_windows_num', local_problem.front_windows_num)
    new.best_result = []
    new.best_person = []
    new.best_F = d.get('best_F', 0.0)
    new.best_F_num = d.get('best_F_num', 0)
    new.prime_F = []
    new.prime_F_num = []
    new.all_per_time_resource = d.get('all_per_time_resource', 0.0)
    new.task_chances = dict(d['_task_chances'])
    new._init_task_chances = dict(d.get('_init_task_chances', {}))
    new.has_finish_dict_in_pre = dict(d['_has_finish_dict_in_pre'])
    new.absent_conflicts_task_list_set = {k: set(v) for k, v in d.get('_absent_conflicts', {}).items()}
    new.pre_matrix = d['_pre_matrix']
    new.finial_matrix = d['_finial_matrix']
    new.sat_subset_dict = {}
    for name, sd in d['_subs'].items():
        sub = _unpack_subset(sd, tw_lookup, local_problem.tw_dict)
        sub.hcps = local_problem.hcps
        new.sat_subset_dict[name] = sub
    return new

def pack_line(line):
    return {'state': pack_state(line.state), 'cum_reward': line.cum_reward, 'actions': list(line.actions), 'alive': line.alive, 'n_steps': line.n_steps, 'parent_id': line.parent_id, 'born_step': line.born_step, 'line_id': line.line_id, 'n_forced': line.n_forced, 'protected': line.protected, 'cum_priority': line.cum_priority}

def unpack_line(d, local_problem):
    from entity_branch_pool_v2 import Line
    return Line(state=unpack_state(d['state'], local_problem), cum_reward=d['cum_reward'], actions=d['actions'], alive=d['alive'], n_steps=d['n_steps'], parent_id=d['parent_id'], born_step=d['born_step'], line_id=d['line_id'], n_forced=d['n_forced'], protected=d['protected'], cum_priority=d['cum_priority'])

def state_size(line):
    return len(pickle.dumps(pack_line(line), protocol=pickle.HIGHEST_PROTOCOL))
