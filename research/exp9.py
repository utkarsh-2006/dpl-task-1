"""IP relative to the entity's own history (causal) + leftover leak checks."""
import os, sys
os.chdir(sys.argv[1]); os.environ["DPL_DATA"] = sys.argv[1]
exec(open("dpl_task1_notebook.py", encoding="utf-8").read().split("# ## 5.")[0])
from sklearn.metrics import roc_auc_score as A

# causal expanding prior mean/max of ip per user and per device (df is time-sorted)
for k, key in [("usr", "user_id"), ("dev", "device_id")]:
    g = df.groupby(key)["ip_risk_score"]
    prev_sum = g.cumsum() - df["ip_risk_score"]; n = g.cumcount()
    m = (prev_sum / n.replace(0, np.nan))
    df[f"{k}_ip_dev"] = (df["ip_risk_score"] - m).fillna(0)
    df[f"{k}_ip_over_max"] = (df["ip_risk_score"] - g.transform(lambda s: s.shift().cummax())).fillna(0)
    df[f"{k}_ip_prevmean"] = m.fillna(df["ip_risk_score"].mean())
# leak-ish checks
df["dup_amt_user"] = df.groupby(["user_id", "amount_inr"]).cumcount()
df["amt_cents"] = (df["amount_inr"] * 100 % 100).round()
df["ip_digits"] = df["ip_risk_score"].astype(str).str.len()
trm = df["is_fraud"].notna().values
t = df[trm]; yy = t["is_fraud"].astype(int).values
half = (t._ts < t._ts.median()).values
for c in ["ip_risk_score", "usr_ip_dev", "usr_ip_over_max", "usr_ip_prevmean", "dev_ip_dev", "dev_ip_over_max",
          "dev_ip_prevmean", "dup_amt_user", "amt_cents", "ip_digits"]:
    x = t[c].astype(float).fillna(0)
    print(f"{c:18s} all {A(yy, x):.3f} early {A(yy[half], x[half]):.3f} late {A(yy[~half], x[~half]):.3f}")
