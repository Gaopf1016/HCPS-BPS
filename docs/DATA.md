# Dataset

The full release contains 15 scales (100, 200, ..., 1500 targets), 1000 training and
100 test JSON instances per scale: 16500 instances total. Archives retain `train_data/`
and `test_date/` directories. See DATASET_DESCRIPTION.json, FIELD_DICTIONARY.json,
DATA_QUALITY_REPORT.json and the full training membership manifest in the Zenodo package.

The scenario contains six simulated satellites constructed from public AS-01 orbital
parameters with RAAN and mean-anomaly offsets. The six satellites are a synthetic
constellation, not six independently documented operational AS-01 satellites.
The author reports a prior comparison with STK; no quantitative flight-validation claim is made.

Window records contain target line-of-sight angles. Maximum satellite pointing angle is
45 degrees and payload half field of view is 7 degrees. The scheduler directly uses
line-of-sight angles to estimate attitude transition time, a conservative manoeuvre-cost approximation.

Top-level JSON collections are `new_task_set`, `new_sat_set` and `new_windows_set`.
Retained VTW fields: id, task, satellite, orbit_no, start_time, end_time, topTime, roll_pitch.
Angles are degrees; timestamps and observation duration are milliseconds; gap_min is seconds.
The field dictionary contains further distinctions and metadata limitations.
Priority is the scheduling profit; do not substitute similarly named weight metadata.

Structural/numerical auditing covers all instances; it is not an independent orbit-propagation validation.
The benchmark supports reproduction on supplied files. Performance on other satellite constellations,
request distributions and operational settings remains outside this benchmark's scope.
