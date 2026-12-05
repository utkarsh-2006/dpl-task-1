# HANDOFF: DPL Task 1, Poisoned Fraud Detection (Kaggle)

Read this first. It covers the task, the code, what has been tried and what each attempt scored, the current submission state, and what to do next.

## 1. Task
- **Competition:** Kaggle community competition "DPL Task 1: Poisoned Fraud Detection" (`dpl-2026-task-1`). The user's team is 2 people.
- **Goal:** for each `record_id` in `test.csv`, predict `fraud_prob` in [0, 1]. The metric is **ROC AUC**, so only the ranking matters.
- **Submission format:** a CSV with exactly the `record_id` rows of `sample_submission.csv`, in that order, and columns `record_id,fraud_prob`. No NaN or inf values.
- **Rules:**
  - Every **final** submission must be produced by a saved Kaggle notebook (Code tab) without manual edits.
  - Features must be **strictly causal**: point-in-time only, with no future timestamps.
  - 15 submissions per day.
- **Leaderboard:** the public score uses about 50% of test; the final ranking uses the other 50%. The public half holds only about 95 fraud cases, so **any public AUC has about ±0.03 noise** (Hanley-McNeil estimate). Treat public differences under about 0.03 as ties.

## 2. Data (in `d:\dpl\`)

| file | rows | columns |
|---|---|---|
| train.csv | 39,974 | record_id, event_time_utc, user_id, device_id, amount_inr, tx_region, channel, ip_risk_score, is_fraud |
| test.csv | 20,026 | the same columns without is_fraud |
| users.csv | 4,500 | user_id, kyc_tier, account_age_days, home_region, typical_spend_inr |
| devices.csv | 6,500 | device_id, os_family, is_emulator_flag, device_age_days |

- **Time windows:** train covers 2026-10-01 to 10-20 and test covers 10-21 to 10-30.
- **Labels:** the fraud rate is 0.95% (378 positives).
- **Users:** 34.7% of test users never appear in train (cold start). Every test user and device appears in users.csv and devices.csv.
- **Drift:** the train and test feature distributions are essentially identical (channel, region, amount and IP medians all match).

## 3. Environment
- Windows. Use the PowerShell tool for commands; Python is on PATH and has pandas, numpy, sklearn and lightgbm.
- The pipeline finds its data through `DPL_DATA` (environment variable). On Kaggle it globs `/kaggle/input/**/train.csv`.
- **Run a notebook locally without overwriting `d:\dpl\submission.csv`:** cd to a scratch folder first, then:
  ```powershell
  $env:DPL_DATA="d:\dpl"; python -c "import json;nb=json.load(open(r'd:\dpl\<NB>.ipynb',encoding='utf-8'));exec('\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'))"
  ```
- **Research scripts:** files in `research\` take the data dir as their argument (`python research\exp4.py d:\dpl`). They `exec` `dpl_task1_notebook.py` up to the marker `# ## 3.` or `# ## 5.` to reuse its feature frame (`df`, `tr`, `te`, `y`, `cuts`, `rank`, `rule_score`, ...).

## 4. Pipeline (shared by every version)
`dpl_task1_notebook.py` is the v1 source, and it is identical to `dpl-task1-fraud.ipynb`. Its steps:
1. Concatenate train and test, left-join users and devices, sort by `event_time_utc` then `record_id`.
2. **Causal features per user and per device:**
   - `*_gap_prev`: time since the previous transaction
   - `*_cnt_1h`, `*_cnt_24h`: earlier events in the window, excluding the current row (via searchsorted)
   - `*_amt_sum_24h`
   - `*_amt_ratio`, `*_amt_z`, `*_amt_over_max`: amount against the entity's expanding prior mean, std and max
   - `*_is_first`
3. **Profile features:**
   - `amt_over_typical` = amount / typical_spend_inr, and its log
   - `region_mismatch` (tx_region ≠ home_region), `is_intl`, `usr_region_change`, `usr_new_device`, `hour`
   - KYC indicator columns
4. **Cold-start fallbacks:** `usr_amt_ratio_f` / `usr_amt_over_max_f` fall back to `amt_over_typical`, and `usr_amt_z_f` falls back to 0.
5. **Validation:** a rolling out-of-time split. The cuts sit at train time quantiles 0.55, 0.70, 0.85 and max; each fold trains on everything before its cut and validates on the next block. There is also a cold-start check on the last fold.
6. **Output:** scores are converted to ranks, and `submission.csv` is written with asserts on row order and finiteness.

## 5. Findings (all evidence-backed)
- **No leaks:** record_id has AUC 0.48. Fraud does not repeat by user or device: a user with a prior fraud has a lower later fraud rate. Devices are shared at random (median about 9 users per device), so device history is noise.
- **Train single-feature AUCs:**
  - amount vs baseline: 0.58–0.59, and stronger late in train (0.62)
  - `ip_risk_score`: 0.55, weaker late (0.53)
  - region_mismatch: 0.52. It is true for 75% of rows anyway.
  - velocity/burst/gap/new-device/hour/emulator/device_age: all about 0.50
- **Shape of the amount signal:** the fraud rate is flat across the bottom 90% of `amt_over_typical`, then about 2.3× higher in the top decile.
- **Trained models lose to fixed rules on the time folds**, because the label noise gets memorised:

| model | mean AUC on time folds |
|---|---|
| LightGBM with about 55 features | about 0.55 |
| naive-Bayes binned features | 0.58–0.60 |
| spline logistic regression | 0.567 |
| regularised logistic regression | 0.606 |
| **rank-sum rule (no fitting)** | **0.62** |

- **The poison, as revealed by leaderboard probes** (single-signal rank submissions, uncorrelated with each other):

| probe | train AUC | public AUC |
|---|---|---|
| `probe_ip.csv` (IP only) | ~0.55 | **0.5577** |
| `probe_amount.csv` (4 amount-ratio ranks) | ~0.62 | **0.5292** |
| `probe_velocity.csv` (bursts, gaps, region change, new device, intl) | ~0.50 | **0.5059** |

  → The amount signal that dominates train mostly does **not** carry over to test. IP holds. Velocity has no signal anywhere.

## 6. Versions and submission state

| version | file | logic | time-fold AUC | public |
|---|---|---|---|---|
| v1 | `dpl-task1-fraud.ipynb` (Kaggle: notebookf213e9ea67 v4) | 0.5·rank(rule: amt_over_typical, usr_amt_ratio_f, ip) + 0.5·rank(logistic regression) | 0.616 | **0.54051** |
| v2 | `dpl-task1-fraud-v2.ipynb` | rank-sum of 4 amount ranks + 1 IP rank | 0.622 | not submitted (deliberately: amount-heavy) |
| probes | `dpl-task1-probes.ipynb` (= v2 + probe files), CSVs in `probes\` | single signals | — | see section 5 |
| **v3** | `dpl-task1-fraud-v3.ipynb` → `submission.csv` (copy in `v3\submission_v3.csv`) | rank(amount block) + 1·rank(ip) | 0.603 | **0.5572** (Kaggle notebookf213e9ea67 v7) |
| **v3b** | same notebook → `submission_v3b.csv` (copy in `v3\`) | rank(amount block) + 2·rank(ip) | 0.580 | **0.5621** (v7, Notebook tab → submission_v3b.csv). Best so far |

| v4 | `dpl-task1-fraud-v4.ipynb` (= v3 + one cell) → `submission.csv` (copies in `v4\`) | rank(ip) + amount tail (top 10% only) + 0.3·weak (account_age, not VERIFIED_PLUS, region_mismatch) | 0.588 | pending |
| v4b | same → `submission_v4b.csv` | rank(ip) + amount tail | 0.582 | pending |
| v4c | same → `submission_v4c.csv` | v3b + 0.5·weak | 0.585 | pending |
| v5 | `dpl-task1-fraud-v5.ipynb` (= v4 + one cell) → `submission_v5.csv`; submission.csv is still v4 | v4 with ip → rank(ip + usr_ip_dev), usr_ip_dev = ip − user's prior mean ip (causal) | 0.5915 | pending |
| v5b | same notebook → `submission_v5b.csv` | v5 with amount tail from top 15% and 0.5·weak (leans a bit more on amount: risky if amount is the poison) | 0.598 | pending |

- `d:\dpl\submission.csv` currently holds the **v1** output.
| **final combo** | `dpl-task1-final.ipynb` (= v5 + combo cell) → `submission.csv` | average rank of v4, v4b, v5, v5b | 0.5908 | **0.588696** (Kaggle notebookf213e9ea67 v11). Best so far |

- Submissions used 2026-12-05: 7 (v1, 3 probes, v3, v3b, final combo). Finals: **final combo + v3b**.
- **Submissions used:** 4 of 15 today (v1 and the 3 probes). The probes were uploaded as CSVs, so they are **not** valid finals.
- **Plan for finals:** select **v3 and v3b**, both submitted through the v3 notebook. They are not on Kaggle yet: the user still needs to import, Save Version, and submit.
- **Other teams on public:** 0.549 and 0.533. The realistic final target is about 0.55–0.57.

- 2026-12-05 pairwise segment screen (exp8): every stable high-risk cell is "amount top decile & X"; no new independent signal. Users' first transaction is slightly low-risk (weak). Data looks exhausted beyond IP + amount tail + weak profile block.
- 2026-12-05 more research, none beat the final combo on time folds (0.5908):
  - user-novelty features (exp12/13): new channel/region/device for user ~0.50–0.52; `hour_dev` 0.529; `usr_ip_z` 0.555; `amt_ratio_chan` 0.595. Adding them to the combo: ±0.0005 (noise).
  - poison hunt (exp14): Poisson scan of 2,351 one/two-way train cells. No suspiciously-low-fraud cell survives Bonferroni (no evidence of fraud→legit flips). The excess-fraud cells are all "amount top quintile" (strongest with region_mismatch=1: 100 frauds vs 56 expected).
  - amount×region_mismatch gating (exp15): inconsistent between halves; gating the tail on mismatch lowers folds (0.5875).
  - isolation forest (label-free, exp16): 0.52. Not useful.
  - **poison-removed probe** (`dpl-task1-final.ipynb` last cell → `submission_clean.csv`; submission.csv is still the combo): combo with amount tail zeroed where region_mismatch=1 and region_mismatch dropped from the weak block. Time folds 0.5405 (scored on poisoned labels, so a drop is expected); rank corr with combo 0.905. Public result decides: ≥ 0.62 → poison hypothesis confirmed, make it a final; < 0.56 → the pattern is real fraud, keep the combo.
  - **clean probe public = 0.540038** (Kaggle v12): the poison hypothesis is wrong; amount tail × region_mismatch is real fraud on test. Time folds tracked public well (clean 0.5405→0.540, combo 0.5908→0.5887).
  - exp17: 81-point grid around v5b (tail threshold, tail weight, weak weight, mismatch boost) is a flat plateau at 0.598; v5b is already at the top. Next submit: `submission_v5b.csv` (v12 output).
- Validate any output file with `python research\check_sub.py d:\dpl <csv>`.

## 7. Open questions
- How much competition time is left is unknown; ask the user.
- The public scores for v3 and v3b are unknown until the user submits.

## 8. Ideas not yet tried, in priority order
1. **After the v3/v3b scores arrive:** if IP-heavy clearly wins (by more than 0.03), consider an IP-only final. probe_ip is reproducible via the probes notebook, so submit it through Notebook → `probe_ip.csv` if it is chosen.
2. **IP refinements** that need no fitting: IP rank within channel or region, IP × amount product instead of sum. Validate on the time folds **and** treat public results as ±0.03 noisy.
3. **Cheap probes for the remaining weak signals:** kyc_tier (VERIFIED_PLUS has lower fraud), account_age_days, region_mismatch×channel (CARD/WALLET). They are weak (about 0.52 in train), so a probe can't separate them from noise. Low value.
4. **Don't:** train flexible models on the labels; use future or test-window aggregates (this breaks the causal rule); or tune weights on the public leaderboard beyond coarse choices. The private half is the other 50%.

## 9. Working with the user
- The user writes short, informal messages and mostly works through the Kaggle web UI, sending screenshots.
- Give **numbered click-by-click Kaggle steps**:
  - Code → New Notebook → File → Import Notebook
  - Add Input → search "DPL Task 1" → ⊕ on the competition (trophy icon)
  - Save Version → Save & Run All
  - submission.csv: the side-panel **Submit**
  - any other output file: the competition page's **Submit Prediction** → Notebook tab (pick the file) or File Upload
- The editor's side-panel Submit always sends `submission.csv`.
- Before calling any output file correct, verify it locally (row order matches the sample, finite values in [0, 1]).
