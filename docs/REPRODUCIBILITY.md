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


Final paper resources: paper_artifacts/generated/serial_final_20261206/. Search comparison includes BPS capacities1–16; cap3/8/16 are highlighted. tools/plot_release.py regenerates quantitative assets and runs tools/analyze_serial.py. Previous serial resources in budget_revision_20261203 are historical inputs, not the final Table7.
