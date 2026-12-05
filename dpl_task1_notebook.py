# %% [markdown]
# # DPL Task 1 — Poisoned Fraud Detection (robust, causal pipeline)
#
# **What the data shows**
# * Train covers Oct 1–20, test covers Oct 21–30. About 35% of test users never appear in train (cold start).
# * Fraud rate is about 0.95% (378 positives). Every raw column is close to random on its own (AUC 0.50–0.56).
# * Complex models (LightGBM with 55 features) score **worse** out-of-time (about 0.55) than one causal
#   feature (amount vs the user's own baseline, about 0.62). The labels are noisy ("poisoned"), so
#   flexible models learn the noise.
#
# **Approach:** strictly point-in-time features → a few robust, stable signals → a rank-based
# rule score blended with a heavily regularized logistic regression → rolling out-of-time validation.

# %%
import os, glob, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")

def find_data_dir():
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    return os.path.dirname(hits[0]) if hits else "."

DATA = os.environ.get("DPL_DATA") or find_data_dir()
train   = pd.read_csv(f"{DATA}/train.csv")
test    = pd.read_csv(f"{DATA}/test.csv")
users   = pd.read_csv(f"{DATA}/users.csv")
devices = pd.read_csv(f"{DATA}/devices.csv")
sub     = pd.read_csv(f"{DATA}/sample_submission.csv")
print(train.shape, test.shape, users.shape, devices.shape, sub.shape)
print("fraud rate:", train.is_fraud.mean().round(4))

# %% [markdown]
# ## 1. Join and sort chronologically (train + test together, so test rows can use train history)

# %%
df = pd.concat([train.assign(_is_train=1), test.assign(_is_train=0)], ignore_index=True)
df = df.merge(users, on="user_id", how="left").merge(devices, on="device_id", how="left")
df["_t"] = pd.to_datetime(df["event_time_utc"], utc=True)
df = df.sort_values(["_t", "record_id"]).reset_index(drop=True)
df["_ts"] = df["_t"].astype("int64") // 10**9
ts = df["_ts"].values
amt = df["amount_inr"].values.astype(float)

# %% [markdown]
# ## 2. Point-in-time features (only past rows are used for each transaction)

# %%
def past_window(key, window_s, values=None):
    """Count (or sum) of PREVIOUS events for the same key inside the window. Excludes the current row."""
    out = np.zeros(len(df))
    for _, idx in df.groupby(key, sort=False).indices.items():
        idx = np.sort(idx); t = ts[idx]
        left = np.searchsorted(t, t - window_s, side="left"); pos = np.arange(len(idx))
        if values is None:
            out[idx] = pos - left
        else:
            cs = np.concatenate([[0], np.cumsum(values[idx])]); out[idx] = cs[pos] - cs[left]
    return out

a = pd.Series(amt, index=df.index)
for key, p in [("user_id", "usr"), ("device_id", "dev")]:
    g = df.groupby(key, sort=False)
    n = g.cumcount()
    df[f"{p}_is_first"] = (n == 0).astype(int)
    df[f"{p}_gap_prev"] = g["_ts"].diff()
    df[f"{p}_cnt_1h"] = past_window(key, 3600)
    df[f"{p}_cnt_24h"] = past_window(key, 86400)
    df[f"{p}_amt_sum_24h"] = past_window(key, 86400, amt)
    csum = a.groupby(df[key]).cumsum() - a
    csq = (a ** 2).groupby(df[key]).cumsum() - a ** 2
    mean_prev = csum / n.replace(0, np.nan)
    std_prev = np.sqrt(np.clip(csq / n.replace(0, np.nan) - mean_prev ** 2, 0, None))
    df[f"{p}_amt_ratio"] = a / (mean_prev + 1)
    df[f"{p}_amt_z"] = (a - mean_prev) / (std_prev + 1)
    df[f"{p}_amt_over_max"] = a / (a.groupby(df[key]).transform(lambda s: s.shift().cummax()) + 1)

# user-profile baselines (users.csv)
df["amt_over_typical"] = amt / (df["typical_spend_inr"] + 1)
df["log_amt_over_typical"] = np.log1p(df["amt_over_typical"])
df["region_mismatch"] = (df["tx_region"] != df["home_region"]).astype(int)
df["is_intl"] = (df["tx_region"] == "INTL").astype(int)
prev_region = df.groupby("user_id")["tx_region"].shift()
df["usr_region_change"] = (prev_region.notna() & (prev_region != df["tx_region"])).astype(int)
df["usr_new_device"] = (~df.duplicated(["user_id", "device_id"])).astype(int) * (1 - df["usr_is_first"])
df["hour"] = df["_t"].dt.hour
df["log_amt"] = np.log1p(amt)
df["kyc_basic"] = (df["kyc_tier"] == "BASIC").astype(int)
df["kyc_plus"] = (df["kyc_tier"] == "VERIFIED_PLUS").astype(int)

# cold start: with no history, fall back to the users.csv baseline
df["usr_amt_ratio_f"] = df["usr_amt_ratio"].fillna(df["amt_over_typical"])
df["usr_amt_z_f"] = df["usr_amt_z"].fillna(0)
df["usr_amt_over_max_f"] = df["usr_amt_over_max"].fillna(df["amt_over_typical"])

tr = df[df._is_train == 1].reset_index(drop=True)
te = df[df._is_train == 0].reset_index(drop=True)
y = tr["is_fraud"].astype(int).values
print("test users unseen in train:", f"{(~te.user_id.isin(set(tr.user_id))).mean():.1%}")

# %% [markdown]
# ## 3. Feature screening: single-feature AUC, early half vs late half (stability check)

# %%
cands = ["usr_amt_ratio_f", "amt_over_typical", "usr_amt_over_max_f", "usr_amt_z_f", "log_amt",
         "ip_risk_score", "dev_amt_ratio", "dev_amt_z", "account_age_days", "region_mismatch",
         "is_intl", "usr_region_change", "usr_new_device", "usr_cnt_1h", "usr_cnt_24h",
         "dev_cnt_24h", "usr_gap_prev", "dev_gap_prev", "device_age_days", "is_emulator_flag",
         "kyc_basic", "kyc_plus", "hour"]
half = (tr._ts < tr._ts.median()).values
rows = []
for c in cands:
    s = tr[c].astype(float).fillna(-1)
    rows.append((c, roc_auc_score(y, s), roc_auc_score(y[half], s[half]), roc_auc_score(y[~half], s[~half])))
print(pd.DataFrame(rows, columns=["feature", "auc_all", "auc_early", "auc_late"])
        .assign(strength=lambda d: (d.auc_all - 0.5).abs()).sort_values("strength", ascending=False)
        .round(3).to_string(index=False))

# %% [markdown]
# ## 4. Models: rule score, regularized logistic regression, blend
# Rolling out-of-time validation: train on everything before each cut, score the next block.

# %%
LR_FEATS = ["log_amt_over_typical", "usr_amt_ratio_f", "usr_amt_over_max_f", "usr_amt_z_f", "log_amt",
            "ip_risk_score", "dev_amt_ratio", "account_age_days", "region_mismatch", "usr_is_first",
            "kyc_plus"]

def rank(s):
    return pd.Series(np.asarray(s, float)).rank(pct=True).values

def rule_score(d):
    # no fitting at all, so label noise cannot hurt it
    return rank(d["amt_over_typical"]) + rank(d["usr_amt_ratio_f"]) + rank(d["ip_risk_score"])

def lr_fit_predict(dtr, ytr, dte):
    Xtr = dtr[LR_FEATS].astype(float); med = Xtr.median()
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced"))
    m.fit(Xtr.fillna(med), ytr)
    return m.predict_proba(dte[LR_FEATS].astype(float).fillna(med))[:, 1]

def blend(dtr, ytr, dte, w=0.5):
    return w * rank(rule_score(dte)) + (1 - w) * rank(lr_fit_predict(dtr, ytr, dte))

cuts = list(np.quantile(tr._ts, [0.55, 0.70, 0.85])) + [tr._ts.max() + 1]
res = {"rule": [], "logreg": [], "blend": []}
for i in range(3):
    f = (tr._ts < cuts[i]).values; v = ((tr._ts >= cuts[i]) & (tr._ts < cuts[i + 1])).values
    res["rule"].append(roc_auc_score(y[v], rule_score(tr[v])))
    res["logreg"].append(roc_auc_score(y[v], lr_fit_predict(tr[f], y[f], tr[v])))
    res["blend"].append(roc_auc_score(y[v], blend(tr[f], y[f], tr[v])))
    # cold-start check on the last fold
    if i == 2:
        cold = ~tr.loc[v, "user_id"].isin(set(tr.loc[f, "user_id"])).values
        p = blend(tr[f], y[f], tr[v])
        if cold.sum() and len(np.unique(y[v][cold])) == 2:
            print(f"last fold: cold-start AUC {roc_auc_score(y[v][cold], p[cold]):.3f} (n={cold.sum()}), "
                  f"warm AUC {roc_auc_score(y[v][~cold], p[~cold]):.3f}")
for k, v in res.items():
    print(f"{k:7s} folds {np.round(v, 3)}  mean {np.mean(v):.4f}")

# %% [markdown]
# ## 5. Fit on all train → score test → submission.csv

# %%
test_score = blend(tr, y, te)
pred = pd.Series(test_score, index=te["record_id"].values)
submission = sub[["record_id"]].copy()
submission["fraud_prob"] = submission["record_id"].map(pred).astype(float)
submission["fraud_prob"] = submission["fraud_prob"].fillna(submission["fraud_prob"].median()).clip(0, 1)
assert len(submission) == len(sub) and submission.record_id.equals(sub.record_id)
assert np.isfinite(submission.fraud_prob).all() and submission.fraud_prob.between(0, 1).all()
submission.to_csv("submission.csv", index=False)
print(submission.shape); print(submission.describe())
