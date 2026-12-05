exec(open(r"d:\dpl\research\exp9.py", encoding="utf-8").read().split("# leak-ish")[0])
from sklearn.ensemble import IsolationForest
tr2 = df[df["is_fraud"].notna()]; yy = tr2.is_fraud.astype(int).values
F = ["amt_over_typical", "usr_amt_ratio_f", "usr_amt_z_f", "ip_risk_score", "usr_ip_dev", "usr_gap_prev", "usr_cnt_24h",
     "dev_cnt_24h", "account_age_days", "device_age_days", "region_mismatch", "is_intl", "usr_new_device", "hour"]
X = df[F].astype(float).rank(pct=True).fillna(0.5).values   # unsupervised: no labels used
s = -IsolationForest(n_estimators=300, random_state=0).fit(X).score_samples(X)
df["iso"] = s; t = df[df["is_fraud"].notna()]
half = (t._ts < t._ts.median()).values
print("isolation forest AUC all %.3f early %.3f late %.3f" % (roc_auc_score(yy, t.iso), roc_auc_score(yy[half], t.iso[half]), roc_auc_score(yy[~half], t.iso[~half])))
