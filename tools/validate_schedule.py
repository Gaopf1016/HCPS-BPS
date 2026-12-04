import math
EPOCH=1672502400000
def validate(raw, rows, profit, denominator):
    """No use of the solver's validator (which logs rather than raises)."""
    tasks = {int(t['id']): t for t in raw['new_task_set']}
    windows = {int(w['id']): w for w in raw['new_windows_set']}
    errors = []
    seen = set()
    by_sat = {}
    total = 0.0
    tol = 1e-05
    if denominator != sum((t['priority'] for t in tasks.values())):
        errors.append('denominator')
    for row in rows:
        tid, wid = (int(row[0]), int(row[1]))
        start, end, roll, pitch = row[2:6]
        if not all((math.isfinite(x) for x in row)):
            errors.append('nonfinite')
            continue
        if tid in seen:
            errors.append('duplicate_target')
        seen.add(tid)
        if tid not in tasks or wid not in windows:
            errors.append('unknown_id')
            continue
        t = tasks[tid]
        w = windows[wid]
        if int(w['task']) != tid:
            errors.append('window_target')
        if row[7] != t['priority']:
            errors.append('profit_priority')
        total += t['priority']
        if abs(end - start - t['duration']) > tol:
            errors.append('duration')
        factor = (10 - t['image_quality']) / 9
        raw_start = w['start_time'] - EPOCH
        raw_end = w['end_time'] - EPOCH
        peak = w['topTime'] - EPOCH
        a = peak - factor * (peak - raw_start)
        b = peak + factor * (raw_end - peak)
        if start < a - tol or end > b + tol:
            errors.append('visibility')
        mid = (start + end) / 2
        key = 'startTime' if mid <= peak else 'endTime'
        endpoint = a if mid <= peak else b
        peak_pose = w['roll_pitch']['topTime']
        edge = w['roll_pitch'][key]
        for actual, edge_angle, peak_angle in zip((roll, pitch), edge, peak_pose):
            expected = peak_angle + (edge_angle - peak_angle) * (mid - peak) / (endpoint - peak) if endpoint != peak else peak_angle
            if abs(actual - expected) > tol:
                errors.append('attitude')
        by_sat.setdefault(w['satellite'], []).append(row)
    for satellite, observations in by_sat.items():
        observations.sort(key=lambda row: row[2])
        for a, b in zip(observations, observations[1:]):
            angle = abs(a[4] - b[4]) + abs(a[5] - b[5])
            tau = 11660 if angle <= 10 else 5000 + 1000 * angle / 1.5 if angle <= 30 else 10000 + 500 * angle if angle <= 60 else 16000 + 400 * angle if angle <= 90 else 22000 + 1000 * angle / 3
            if b[2] - a[3] < tau - tol:
                errors.append('transition')
    if total != profit or abs(sum((row[7] for row in rows)) - profit) > tol:
        errors.append('profit_total')
    return dict(valid=not errors, error_counts={k: errors.count(k) for k in sorted(set(errors))}, n=len(rows), profit_from_raw_priorities=total)
