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
