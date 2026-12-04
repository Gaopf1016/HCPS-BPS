import math
import numpy as np
from logging_setup import get_logger
_logger = get_logger(__name__)

def uncertainty_signals(probs):
    probs = np.asarray(probs, dtype=np.float64)
    K = probs.size
    if K <= 1:
        return {'h_norm': 0.0, 'p_top1': 1.0, 'p_ratio': 1.0}
    p = np.maximum(probs, 1e-12)
    h = float(-(p * np.log(p)).sum())
    h_norm = h / math.log(K)
    srt = np.sort(probs)[::-1]
    p1 = float(srt[0])
    p2 = float(srt[1])
    return {'h_norm': h_norm, 'p_top1': p1, 'p_ratio': p2 / p1 if p1 > 0 else 1.0}

class ThresholdGate:

    def __init__(self, theta=0.0, w_h=0.5, w_p=0.5, w_r=0.0, invert=False, low_threshold=None):
        self.theta = float(theta)
        self.w_h = float(w_h)
        self.w_p = float(w_p)
        self.w_r = float(w_r)
        self.invert = bool(invert)
        self.low_threshold = None if low_threshold is None else float(low_threshold)
        if self.low_threshold is not None and (not 0 <= self.low_threshold <= 1):
            raise ValueError('low_threshold must lie in [0, 1]')

    def score(self, probs):
        sig = uncertainty_signals(probs)
        x = self.w_h * sig['h_norm'] + self.w_p * (1.0 - sig['p_top1']) + self.w_r * (1.0 - sig['p_ratio'])
        if self.invert:
            x = 1.0 - x
        return (x, sig)

    def should_expand(self, probs):
        x, sig = self.score(probs)
        return (self.accepts_score(x), x, sig)

    def accepts_score(self, x):
        return x >= self.theta or (self.low_threshold is not None and x < self.low_threshold)
POOL_MODES = ('top', 'orbit', 'sample', 'orbit_sample')

def select_pool_actions(probs, n_branch, save_dict=None, mode='top', rng=None, temperature=1.0):
    probs = np.asarray(probs, dtype=np.float64)
    K = probs.size
    if K == 0 or n_branch <= 0:
        return []
    mode = mode if mode in POOL_MODES else 'top'
    order = np.argsort(-probs, kind='stable')
    argmax_action = int(np.argmax(probs))
    n_branch = min(int(n_branch), K)
    picked = [argmax_action]
    if n_branch <= 1:
        return picked

    def _orbit_of(c):
        key = save_dict.get(c) if save_dict else None
        return key[0] if key is not None else None
    if mode in ('sample', 'orbit_sample'):
        if rng is None:
            rng = np.random.default_rng()
        logits = np.log(np.maximum(probs, 1e-12)) / max(temperature, 1e-06)
        gumbel = -np.log(-np.log(rng.random(K)))
        sample_order = np.argsort(-(logits + gumbel))
        ranked = [int(c) for c in sample_order]
        if mode == 'sample':
            return [argmax_action] + [c for c in ranked if c != argmax_action][:n_branch - 1]
        if save_dict is None:
            return [argmax_action] + [c for c in ranked if c != argmax_action][:n_branch - 1]
        seen_orbits = {_orbit_of(argmax_action)}
        picked = [argmax_action]
        for c in ranked:
            if c in picked:
                continue
            t = _orbit_of(c)
            if t in seen_orbits:
                continue
            picked.append(c)
            seen_orbits.add(t)
            if len(picked) >= n_branch:
                break
        if len(picked) < n_branch:
            for c in ranked:
                if c not in picked:
                    picked.append(c)
                    if len(picked) >= n_branch:
                        break
        return picked
    if mode == 'top' or save_dict is None:
        for r in range(1, K):
            picked.append(int(order[r]))
            if len(picked) >= n_branch:
                break
        return picked
    seen_orbits = {_orbit_of(argmax_action)}
    for r in range(1, K):
        c = int(order[r])
        t = _orbit_of(c)
        if t in seen_orbits:
            continue
        picked.append(c)
        seen_orbits.add(t)
        if len(picked) >= n_branch:
            break
    if len(picked) < n_branch:
        for r in range(1, K):
            c = int(order[r])
            if c not in picked:
                picked.append(c)
                if len(picked) >= n_branch:
                    break
    return picked
