for liq_dataflow.
please fully understand all the code
Then let's refine it.
1. I want to execute it at the root directory
2. I only have one model, please move the content of liq_dataflow/models/trend_risk_factor to a new directory liq_dataflow/detrend_model
3. move all content under liq_dataflow/data/trf_new to liq_dataflow/data
4. for visualization, only keep the 3M png file, and the html file for all the time period.
Keep files like rpn_features-3M-2025-12-24-06.png;rpn_dominance-3M-2025-12-24-06.png
rpn_dominance-latest.html; rpn_features-latest.html.
5. for liq_dataflow/data/trf_new/features/rpn_dominance-latest.html, refine it:
the time selector is not clear; overlapping exist; the file works slow i the browser;
6. for liq_dataflow/data/trf_new/features/rpn_features-latest.html, refine it:
make the frequency hourly.
7. Add code design for each module.

8. Add feature description for the feature I generated.
include raw data source from glass node, process method, paramter, financial meaning.


for liq_dataflow/data/features/rpn_dominance-latest.html
the background fillment is overlapping, at the same time we can only have one dominance
you can refer to liq_dataflow/data/features/rpn_dominance-3M-2025-12-28-07.png

for liq_dataflow/data/features/rpn_features-latest.html
the data point is jumping, I can't see the data for each hour

for liq_pressure_hmm
please fully understand all the code
Then let's refine it.
1. I want to execute at the root dir.
2. the input would come from liq_dataflow/data/features/features_rpn.csv, liq_dataflow/data/raw/BTC_price_10m.csv
add a dirctory feature to save the merged file liq_pressure_hmm/input/BTC_price_lld_10m.csv
3. add a config file for liq_pressure_hmm/feature_plie_HMM.py
4. for visualization, you can refer to liq_pressure_hmm/vis_HMM.py, but change the output to html file
with time selecter, mouse interaction, add legend, with technology style, beautuful
5. add code design 
6. add manual
5. add a directory docs, save code design and manual

for liq_exp_moe
please fully understand all the code
Then let's refine it.
1. I want to execute at the root dir. the executions I always exdcute is in liq_exp_moe/example_run.py
2. The input should come from liq_pressure_hmm/output/hmm_state.csv
3. add config file for execution
4. update docs


for fhmv_refine
please understand my code and docs 

I have just run python -m fhmv_refine.cli_train --csv ./fhmv_refine/input/period_records.csv --asof 2025-01-01T00:00:00Z --out ./fhmv_refine/models/fhmv_status_20250101.pkl --config ./fhmv_refine/configs/feature_engineering.example.json --train_lookback_days 0 --out_features ./fhmv_refine/feature/train_features.parquet --log_path ./fhmv_refine/log/train.log
and do predictions and anlysis

in fhmv_refine/analysis
why the status are all NEUTRAL not match with regime_summary_csv: fhmv_refine/analysis/regime_summary.csv

please check if there is anything wrong with prediction or analysis

