# HCPS + Branch Pool Search

Documentation updated on 2026-12-13; scientific release: 0.3.1-prepublication. Code: MIT. Data, models and results:
CC BY 4.0. The cleaned data and ten checkpoints are unchanged.

## Current method

The current HCPS uses ten input features. Training code and data are released with
the exact inference checkpoints. BPS main configurations use full activation
(theta=0), capacity 3 or 8, fixed branch width 3, probability-ranked alternatives,
cumulative scheduling reward, minimum age 0, protected greedy root, seed 12345.
The default capacity8 is a quality reference. Capacity and threshold are configurable.
The ratio gate is 1-p2/p1; the top1 gate is 1-p1. All triggers use >= theta.
The two-component mix gate is retained for the eight-cell mechanism experiment.

## Install and reproduce

    python -m pip install -r requirements.txt
    python tools/evaluate.py --data-root assets --checkpoint assets/checkpoints/scale_700/final_model.pth --scale 700 --indices 0 --config configs/full_c8.json --output outputs/smoke.json
    python tools/evaluate.py --data-root assets --checkpoint assets/checkpoints/scale_700/final_model.pth --scale 700 --paper-cohort --config configs/full_c3.json --output outputs/700_c3.json
    python tools/plot_release.py
    python tools/check_release.py

Extract ZIPs into assets/ retaining train_data/, test_date/ and checkpoints/.
Data cover 15 scales, 100 to 1500 in steps of100, with 1000 train and100 test
instances per scale. Ten checkpoints cover 600 to1500.
The evaluator is CPU, single-thread, serial and foreground. --method accepts
greedy, bps, policy_beam and sampling; --capacity/--samples configure the latter
two controls. It independently validates every schedule and checks the BPS root
against standalone HCPS. Existing output files are never overwritten.

## Training

    python src/train/main_test.py --help
    python src/train/main_test.py --task-nums 700 --train-data-root assets/train_data --test-data-root assets/test_date --output-dir outputs/training700 --device cpu --train-problem-num 1000 --test-problem-num 40 --n-parallel-workers 5 --no-tensorboard

Training and inference use separate processes. The inference targets are the
released hash-verified checkpoints. Training settings are recorded in
metadata/checkpoint_training_metadata.json.

## Paper experiments and files

Ten-scale full cap3/8; three-scale cap1..16; ratio/top1 gate budget grid;
policy-beam and stochastic-sampling controls; 1000-target eight-cell mechanism
control; completed serial reference and eight-scale HCPS transfer.
results/raw/ contains portable records with schedules where recorded.
metadata/paper_evaluation_instances.csv lists the exact ordered40-case cohort.
metadata/paper_result_provenance.json records source/export hashes.
paper_artifacts/ contains quantitative figures, tables and source summaries.
tools/plot_release.py regenerates the quantitative figures/tables from released
records. Table2 traditional-control summaries are supplied as CSV with SD and CI.

The serial replay is complete:390 executions, all exact profit/forward matches and valid schedules. The paper reports300 gate/fixed-capacity executions;90 adaptive-capacity executions are supporting records. Serial repeats are averaged within instance; current serial seconds are not pooled with earlier timing batches.
Gain confidence intervals are pointwise paired t intervals over40 instances.
Resource repeats are averaged within instance. Reused cases are not additional
independent samples. Traditional control summaries use the author-confirmed
same40-case cohort; their mean CIs are derived from reported SD.
Five-worker gate-study timing is distinguished from serial resource measurements.

## Version and licensing

This updates the previous staged package in place. Previous configurations and
exploratory results have been moved outside the public tree to a local archive.
The frozen solver's executable statements are preserved, with portable paths,
explicit paper defaults and development comments removed. Framework artwork
and the manuscript are maintained separately from quantitative reproduction.
Repository: https://github.com/Gaopf1016/HCPS-BPS
Dataset DOI: https://doi.org/10.5281/zenodo.24834816
Authors: Pengfei Gao, Yajing Xu, Bo Xiao, Kangning Du, Peiran Song. Bo Xiao is the corresponding author.
The accompanying manuscript is being prepared for journal submission; an article DOI will be added when available.

Final paper resources: paper_artifacts/generated/serial_final_20261206/. Search comparison includes BPS capacities1–16; cap3/8/16 are highlighted. tools/plot_release.py regenerates quantitative assets and runs tools/analyze_serial.py. Previous serial resources in budget_revision_20261203 are historical inputs, not the final Table7.
