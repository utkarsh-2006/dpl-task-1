# %% [markdown]
# # DPL Task 1 — Poisoned Fraud Detection
# End-to-end pipeline: join users/devices → strictly causal point-in-time features →
# shortcut/leak screening → adversarial drift check → time-aware validation (incl. cold-start) →
# LightGBM seed ensemble → submission.csv

# %%
import os, glob, warnings, re
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 200)

SEEDS = [42, 7, 2026]
VALID_FRAC = 0.20          # last 20% of train (by time) = validation
ADV_DROP = True            # drop features that make train vs test trivially separable
ADV_AUC_LIMIT = 0.75
MAX_ADV_DROPS = 6
SHORTCUT_AUC = 0.97        # single-feature AUC above this in train = suspicious shortcut

def find_data_dir():
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    return os.path.dirname(hits[0]) if hits else "."

DATA = os.environ.get("DPL_DATA") or find_data_dir()
print("DATA:", DATA)
train   = pd.read_csv(f"{DATA}/train.csv")
test    = pd.read_csv(f"{DATA}/test.csv")
users   = pd.read_csv(f"{DATA}/users.csv")
devices = pd.read_csv(f"{DATA}/devices.csv")
sub     = pd.read_csv(f"{DATA}/sample_submission.csv")
for n, d in [("train", train), ("test", test), ("users", users), ("devices", devices)]:
    print(n, d.shape, list(d.columns))

# %% [markdown]
# ## 1. Column discovery

# %%
TARGET, ID, TIME = "is_fraud", "record_id", "event_time_utc"

def pick(df, cands):
    low = {c.lower(): c for c in df.columns}
    for c in cands:
        if c in low:
            return low[c]
    for c in df.columns:
        if any(k in c.lower() for k in cands):
            return c
    return None

USER = pick(train, ["user_id", "customer_id", "account_id", "user"])
DEV  = pick(train, ["device_id", "device"])
AMT  = pick(train, ["amount", "tx_amount", "transaction_amount", "amt"])
IPC  = next((c for c in train.columns if c.lower() in ("ip", "ip_address", "ip_id", "ip_hash", "ip_addr")), None)
CHAN = pick(train, ["channel"])
print(dict(USER=USER, DEV=DEV, AMT=AMT, IP=IPC, CHANNEL=CHAN))

# %% [markdown]
# ## 2. Shortcut / post-event column screening (the "poison")

# %%
LEAK_WORDS = ["chargeback", "refund", "dispute", "review", "label", "fraud", "outcome",
              "investig", "resolution", "confirmed", "reported", "reversal", "settle",
              "post_", "_after", "case_", "analyst", "manual"]

def is_datetime_like(s):
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return False
    sample = s.dropna().astype(str).head(200)
    if len(sample) == 0:
        return False
    return pd.to_datetime(sample, errors="coerce", utc=True).notna().mean() > 0.9

protected = {TARGET, ID, TIME, USER, DEV}
drop_cols, reasons = [], {}
y_all = train[TARGET].astype(int)

for c in train.columns:
    if c in protected or c not in test.columns and c != TARGET:
        if c not in protected:
            drop_cols.append(c); reasons[c] = "not in test"
        continue
    lc = c.lower()
    if any(w in lc for w in LEAK_WORDS):
        drop_cols.append(c); reasons[c] = "post-event name"; continue
    if is_datetime_like(train[c]):
        drop_cols.append(c); reasons[c] = "extra timestamp (post-event risk)"; continue
    tr_na, te_na = train[c].isna().mean(), test[c].isna().mean()
    if te_na > 0.95 and tr_na < 0.5:
        drop_cols.append(c); reasons[c] = f"missing in test ({te_na:.0%})"; continue
    if test[c].nunique(dropna=True) <= 1 and train[c].nunique(dropna=True) > 1:
        drop_cols.append(c); reasons[c] = "constant in test"; continue
    # single-feature AUC on train → near-perfect = shortcut
    s = train[c]
    if not pd.api.types.is_numeric_dtype(s):
        s = s.map(train.groupby(c)[TARGET].mean())
    s = pd.to_numeric(s, errors="coerce")
    if s.notna().mean() > 0.5 and s.nunique() > 1:
        m = s.notna()
        a = roc_auc_score(y_all[m], s[m])
        if max(a, 1 - a) > SHORTCUT_AUC:
            drop_cols.append(c); reasons[c] = f"shortcut (train AUC {max(a,1-a):.3f})"

print("Dropped columns:")
for c in drop_cols:
    print(f"  {c:30s} -> {reasons[c]}")

# %% [markdown]
# ## 3. Join users + devices

# %%
df = pd.concat([train.assign(_is_train=1), test.assign(_is_train=0)], ignore_index=True)
df = df.drop(columns=[c for c in drop_cols if c in df.columns])
df["_t"] = pd.to_datetime(df[TIME], utc=True, errors="coerce")

if USER and USER in users.columns:
    u = users.copy()
    u.columns = [c if c == USER else f"u_{c}" for c in u.columns]
    df = df.merge(u.drop_duplicates(USER), on=USER, how="left")
if DEV and DEV in devices.columns:
    d = devices.copy()
    d.columns = [c if c == DEV else f"d_{c}" for c in d.columns]
    df = df.merge(d.drop_duplicates(DEV), on=DEV, how="left")

# drop leak-named columns that may come from users/devices too
for c in list(df.columns):
    if (c.startswith("u_") or c.startswith("d_")) and any(w in c.lower() for w in LEAK_WORDS):
        print("drop joined leak-like col:", c); df.drop(columns=c, inplace=True)

# user date columns → account age at transaction time (causal)
for c in [c for c in df.columns if c.startswith("u_") or c.startswith("d_")]:
    if is_datetime_like(df[c]):
        dt = pd.to_datetime(df[c], utc=True, errors="coerce")
        df[f"{c}_age_days"] = (df["_t"] - dt).dt.total_seconds() / 86400
        df.drop(columns=c, inplace=True)

df = df.sort_values(["_t", ID]).reset_index(drop=True)
df["_ts"] = df["_t"].astype("int64") // 10**9

# %% [markdown]
# ## 4. Point-in-time (strictly causal) features

# %%
df["hour"] = df["_t"].dt.hour
df["dow"] = df["_t"].dt.dayofweek
df["is_night"] = df["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)

ts = df["_ts"].values.astype(np.int64)
amt = pd.to_numeric(df[AMT], errors="coerce").fillna(0).values if AMT else None
if AMT:
    df["log_amt"] = np.log1p(np.clip(amt, 0, None))
    df["amt_round"] = (np.mod(amt, 100) == 0).astype(int)

def past_window(key, window_s, values=None):
    """count (or sum of values) of PREVIOUS events of the same key within window. Excludes self."""
    out = np.zeros(len(df))
    for _, idx in df.groupby(key, sort=False).indices.items():
        idx = np.sort(idx)
        t = ts[idx]
        left = np.searchsorted(t, t - window_s, side="left")
        pos = np.arange(len(idx))
        if values is None:
            out[idx] = pos - left
        else:
            cs = np.concatenate([[0], np.cumsum(values[idx])])
            out[idx] = cs[pos] - cs[left]
    return out

def add_entity_feats(key, p):
    if key is None or key not in df.columns:
        return
    g = df.groupby(key, sort=False)
    df[f"{p}_gap_prev"] = g["_ts"].diff()                         # secs since previous tx
    df[f"{p}_gap_prev2"] = df["_ts"] - g["_ts"].shift(2)
    df[f"{p}_n_prior_cap"] = np.minimum(g.cumcount(), 20)         # capped -> less drift
    df[f"{p}_is_first"] = (g.cumcount() == 0).astype(int)        # cold start flag
    for w, name in [(600, "10m"), (3600, "1h"), (86400, "24h"), (7 * 86400, "7d")]:
        df[f"{p}_cnt_{name}"] = past_window(key, w)
    df[f"{p}_burst_ratio"] = (df[f"{p}_cnt_1h"] + 1) / (df[f"{p}_cnt_7d"] / 168 + 1)
    if AMT:
        a = pd.Series(amt, index=df.index)
        csum = a.groupby(df[key]).cumsum() - a
        csq = (a ** 2).groupby(df[key]).cumsum() - a ** 2
        n = g.cumcount()
        mean_prev = csum / n.replace(0, np.nan)
        std_prev = np.sqrt(np.clip(csq / n.replace(0, np.nan) - mean_prev ** 2, 0, None))
        df[f"{p}_amt_mean_prev"] = mean_prev
        df[f"{p}_amt_ratio"] = a / (mean_prev + 1)
        df[f"{p}_amt_z"] = (a - mean_prev) / (std_prev + 1)
        df[f"{p}_amt_max_prev"] = a.groupby(df[key]).transform(lambda s: s.shift().cummax())
        df[f"{p}_amt_over_max"] = a / (df[f"{p}_amt_max_prev"] + 1)
        df[f"{p}_amt_sum_24h"] = past_window(key, 86400, amt)
        df[f"{p}_amt_sum_1h"] = past_window(key, 3600, amt)

add_entity_feats(USER, "usr")
add_entity_feats(DEV, "dev")
if IPC and IPC in df.columns:
    add_entity_feats(IPC, "ip")

def distinct_so_far(key, other):
    """number of distinct `other` values seen for `key` up to and including this row."""
    pair_new = ~df.duplicated([key, other])
    return pair_new.groupby(df[key]).cumsum()

if USER and DEV:
    df["usr_n_devices"] = np.minimum(distinct_so_far(USER, DEV), 20)
    df["dev_n_users"] = np.minimum(distinct_so_far(DEV, USER), 20)
    df["usr_new_device"] = (~df.duplicated([USER, DEV])).astype(int) * (1 - df["usr_is_first"])
if USER and CHAN:
    df["usr_new_channel"] = (~df.duplicated([USER, CHAN])).astype(int) * (1 - df["usr_is_first"])
if USER and IPC:
    df["usr_new_ip"] = (~df.duplicated([USER, IPC])).astype(int) * (1 - df["usr_is_first"])
    df["ip_n_users"] = np.minimum(distinct_so_far(IPC, USER), 20)

# regional / geo mismatches: tx column vs user/device profile column with same "kind"
GEO = ["country", "region", "state", "city", "geo", "location", "currency", "timezone", "language"]
tx_geo = [c for c in df.columns if not c.startswith(("u_", "d_")) and any(k in c.lower() for k in GEO)]
prof_geo = [c for c in df.columns if c.startswith(("u_", "d_")) and any(k in c.lower() for k in GEO)]
for tc in tx_geo:
    for pc in prof_geo:
        kt = [k for k in GEO if k in tc.lower()]; kp = [k for k in GEO if k in pc.lower()]
        if set(kt) & set(kp) or not (kt and kp):
            df[f"mm_{tc}_{pc}"] = (df[tc].astype(str) != df[pc].astype(str)).astype(int)
    if USER:  # tx geo differs from user's previous tx geo
        prev = df.groupby(USER)[tc].shift()
        df[f"usr_geo_change_{tc}"] = (prev.notna() & (prev.astype(str) != df[tc].astype(str))).astype(int)
        df[f"usr_new_{tc}"] = (~df.duplicated([USER, tc])).astype(int) * (1 - df["usr_is_first"])

# amount vs user's declared typical spend (users.csv baseline)
spend = [c for c in df.columns if c.startswith("u_") and "spend" in c.lower()]
if AMT:
    for c in spend:
        df[f"amt_over_{c}"] = amt / (pd.to_numeric(df[c], errors="coerce") + 1)
        if "usr_amt_mean_prev" in df:
            df[f"hist_mean_over_{c}"] = df["usr_amt_mean_prev"] / (df[c] + 1)

# interactions with given risk columns
riskc = [c for c in df.columns if "risk" in c.lower() and pd.api.types.is_numeric_dtype(df[c])]
trustc = [c for c in df.columns if "trust" in c.lower() and pd.api.types.is_numeric_dtype(df[c])]
for r in riskc:
    for t in trustc:
        df[f"{r}_x_inv_{t}"] = df[r] * (1 - df[t] / (df[t].abs().max() + 1e-9))
velc = [c for c in df.columns if "count_1h" in c.lower() and pd.api.types.is_numeric_dtype(df[c])]
for v in velc:
    if "usr_cnt_1h" in df:
        df[f"{v}_minus_obs"] = df[v] - df["usr_cnt_1h"]   # logged velocity vs observed velocity
print("feature frame:", df.shape)

# %% [markdown]
# ## 5. Feature matrix

# %%
EXCLUDE = {TARGET, ID, TIME, USER, DEV, IPC, "_t", "_ts", "_is_train"}
EXCLUDE |= {c for c in df.columns if c.endswith("_amt_mean_prev")}  # absolute levels drift; keep ratios
feats = [c for c in df.columns if c not in EXCLUDE]

for c in feats:
    if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
        vc = df[c].value_counts()
        if df[c].nunique() > 200:   # high-cardinality → frequency encode
            df[c] = df[c].map(vc).astype(float)
        else:
            df[c] = df[c].astype(str).astype("category")
cat_feats = [c for c in feats if str(df[c].dtype) == "category"]

tr = df[df["_is_train"] == 1].reset_index(drop=True)
te = df[df["_is_train"] == 0].reset_index(drop=True)
y = tr[TARGET].astype(int).values
print(f"{len(feats)} features ({len(cat_feats)} categorical); train {tr.shape}, test {te.shape}; fraud rate {y.mean():.4f}")

# %% [markdown]
# ## 6. Adversarial validation (train vs test drift)

# %%
def adv_auc(cols):
    X = pd.concat([tr[cols], te[cols]], ignore_index=True)
    z = np.r_[np.zeros(len(tr)), np.ones(len(te))]
    rng = np.random.RandomState(0); m = rng.rand(len(X)) < 0.7
    mdl = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, verbose=-1)
    mdl.fit(X[m], z[m])
    a = roc_auc_score(z[~m], mdl.predict_proba(X[~m])[:, 1])
    imp = pd.Series(mdl.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
    return a, imp

a, imp = adv_auc(feats)
print(f"adversarial AUC: {a:.3f}"); print(imp.head(10))
if ADV_DROP:
    # drop the top drifting feature only if it actually reduces train/test separability
    for _ in range(MAX_ADV_DROPS):
        if a < ADV_AUC_LIMIT:
            break
        worst = imp.index[0]
        trial = [f for f in feats if f != worst]
        a2, imp2 = adv_auc(trial)
        if a - a2 < 0.01:
            print(f"  dropping {worst} barely changes adv AUC ({a:.3f}->{a2:.3f}); stop (drift is time-intrinsic)")
            break
        print(f"  drop drifting feature: {worst}  adv AUC {a:.3f} -> {a2:.3f}")
        feats, a, imp = trial, a2, imp2
        cat_feats = [c for c in cat_feats if c != worst]

# %% [markdown]
# ## 7. Time-aware validation (out-of-time + cold-start)

# %%
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=50,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
              max_cat_to_onehot=8, verbose=-1)

cut = tr["_ts"].quantile(1 - VALID_FRAC)
fit_m, val_m = (tr["_ts"] < cut).values, (tr["_ts"] >= cut).values
best_iters, val_pred = [], np.zeros(val_m.sum())
for s in SEEDS:
    dtr = lgb.Dataset(tr.loc[fit_m, feats], y[fit_m], categorical_feature=cat_feats)
    dva = lgb.Dataset(tr.loc[val_m, feats], y[val_m], categorical_feature=cat_feats)
    m = lgb.train({**PARAMS, "seed": s}, dtr, 5000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    best_iters.append(m.best_iteration)
    val_pred += pd.Series(m.predict(tr.loc[val_m, feats], num_iteration=m.best_iteration)).rank().values / len(SEEDS)

yv = y[val_m]
print(f"Out-of-time AUC: {roc_auc_score(yv, val_pred):.4f}  | best iters {best_iters}")
if USER:
    seen = set(tr.loc[fit_m, USER])
    cold = ~tr.loc[val_m, USER].isin(seen).values
    if cold.sum() > 0 and len(np.unique(yv[cold])) == 2:
        print(f"Cold-start users AUC: {roc_auc_score(yv[cold], val_pred[cold]):.4f} (n={cold.sum()})")
        print(f"Warm users AUC:       {roc_auc_score(yv[~cold], val_pred[~cold]):.4f} (n={(~cold).sum()})")
    print(f"Test users unseen in train: {(~te[USER].isin(set(tr[USER]))).mean():.1%}")

imp_df = pd.Series(m.feature_importance("gain"), index=feats).sort_values(ascending=False)
print(imp_df.head(25))

# %% [markdown]
# ## 8. Refit on full train → predict test → submission.csv

# %%
n_iter = int(np.mean(best_iters) * (1 + VALID_FRAC))
test_pred = np.zeros(len(te))
dall = lgb.Dataset(tr[feats], y, categorical_feature=cat_feats)
for s in SEEDS:
    m = lgb.train({**PARAMS, "seed": s}, dall, max(n_iter, 100))
    p = m.predict(te[feats])
    test_pred += pd.Series(p).rank(pct=True).values / len(SEEDS)   # rank-average seeds (AUC metric)

pred = pd.Series(np.clip(test_pred, 0, 1), index=te[ID].values)
submission = sub[[ID]].copy()
submission["fraud_prob"] = submission[ID].map(pred).fillna(float(np.median(test_pred))).astype(float)
assert len(submission) == len(sub) and submission["fraud_prob"].between(0, 1).all()
assert np.isfinite(submission["fraud_prob"]).all()
submission.to_csv("submission.csv", index=False)
print(submission.shape); print(submission.head())
