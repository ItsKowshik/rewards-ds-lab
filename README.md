# rewards-ds-lab

Three small projects on the work a data scientist does at a rewards or offers product: test an offer, predict user value, and build the data the models depend on.

All data is synthetic, and that is deliberate. With real logs you never learn the true effect of an offer, so you cannot tell whether your analysis is right. Here the true effect of every user is stored, and each method is graded against it. Nothing here claims to describe a real company.

```
pip install -r requirements.txt
python 01_ab_testing/run.py
python 02_user_value_model/run.py
python 03_sql_pipeline/run_pipeline.py
pytest -q
```

## 1. A/B testing and uplift (`01_ab_testing`)

An offer is randomised across 60,000 users. Outcome is 14-day net revenue.

| Question | Result |
|---|---|
| Is assignment clean? | Clean run: p = 1.0. With 3% of treated users silently missing from the log, the SRM check gives p = 0.00014, so the result would be rejected. |
| Effect of the offer | Estimate 0.131 (SE 0.0085). True effect in this population: 0.139. |
| Variance reduction | CUPED on pre-period revenue cut the standard error by 14.8% (0.0085 to 0.0073) and left the estimate unchanged (0.1306 vs 0.1305). |
| Sample size | For a minimum detectable effect of 0.05, 6,883 users per arm, or 4,998 with CUPED. |
| Peeking | In an A/A test with 10 looks, stopping at the first p < 0.05 gives a 19.8% false positive rate. One look at the end gives 5.0%. |
| Targeting | A T-learner's predicted uplift correlates 0.725 with the true per-user effect. Treating only users with positive predicted uplift (77.6% of users) earns 0.1495 per user. Treat everyone: 0.1395. Perfect targeting: 0.1581. |

Findings worth stating plainly:
- Targeting helps but not by much. It recovers about 54% of the gap between treating everyone and perfect targeting. The offer helps lapsing users and costs more than it earns for heavy users, but noise limits how well a model can separate them.
- My first version compared the estimate to the wrong "true" effect (0.222 vs 0.171) because revenue is clipped at zero. Truth is now computed from both potential outcomes on the metric being analysed. A test checks that the 95% interval covers the truth about 95% of the time across 150 repeated experiments.

## 2. User value model (`02_user_value_model`)

Predict revenue in weeks 3 to 6 from a user's first two weeks. Later signup cohorts monetise slightly less, as often happens in real products.

| Split | Model | R2 | Spearman | Bias (pred minus actual) |
|---|---|---|---|---|
| Random | Ridge | 0.472 | 0.684 | 0.014 |
| Random | Gradient boosting | 0.459 | 0.695 | 0.012 |
| Past cohorts to later cohorts | Ridge | 0.421 | 0.694 | 0.246 |
| Past cohorts to later cohorts | Gradient boosting | 0.438 | 0.707 | 0.252 |

- The random split shows almost no bias. The time split shows the model over-predicts later cohorts by about 0.25 on a mean of roughly 1.35, close to 19%. Ranking quality (Spearman) barely moves, so the model still orders users well but its dollar values would mislead a budget.
- Gradient boosting is not clearly better than ridge here. The data has no strong interactions, so I would ship the simpler model.
- The top predicted decile holds 28.2% of later-cohort revenue.
- Calibration table and plot are in `calibration.csv` and `calibration.png`.

## 3. SQL pipeline (`03_sql_pipeline`)

A raw event log (140,478 rows) with injected faults goes through four SQL files in SQLite: staging, daily metrics, day-N retention, and a per-user feature table.

- Removed 150 duplicate event ids. Rejected 80 rows with no user, 40 with future timestamps and 25 negative payouts. Rejects go to a `rejected_events` table with a reason instead of vanishing.
- Row counts reconcile: raw minus duplicates equals staged plus rejected. A test enforces it.
- Features only use the first 14 days after install, so the model table cannot leak later behaviour.

## Limits

- Synthetic data. Effects, noise and drift are my choices, so the numbers show that the methods work, not what a real product would see.
- One simulated experiment per figure above. The coverage test is the repeated check.
- Natural next step: rerun project 1 on a public uplift dataset such as the Criteo uplift data, where the truth is unknown.
