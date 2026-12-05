import os, sys
os.chdir(sys.argv[1]); os.environ["DPL_DATA"] = sys.argv[1]
exec(open("dpl_task1_notebook.py", encoding="utf-8").read().split("# ## 5.")[0])
from sklearn.metrics import roc_auc_score as A
t = tr.copy(); t["y"] = y
t["day"] = t._t.dt.day
print("rate by channel\n", t.groupby("channel").y.agg(["mean", "size"]))
print("rate by region\n", t.groupby("tx_region").y.agg(["mean", "size"]))
print("rate by kyc\n", t.groupby("kyc_tier").y.agg(["mean", "size"]))
print("rate by os\n", t.groupby("os_family").y.agg(["mean", "size"]))
print("rate by day\n", t.groupby("day").y.mean().round(4).to_dict())
# IP AUC and amount AUC inside segments: where is the signal consistent?
for col in ["channel", "tx_region", "kyc_tier", "os_family"]:
    for k, g in t.groupby(col):
        if g.y.sum() >= 15:
            print(col, k, int(g.y.sum()), "ip", round(A(g.y, g.ip_risk_score), 3),
                  "amt", round(A(g.y, g.amt_over_typical), 3))
# IP value distribution: discrete? fraud rate by IP decile
t["ipq"] = pd.qcut(t.ip_risk_score.rank(method="first"), 10, labels=False)
print("ip deciles", t.groupby("ipq").y.mean().round(4).tolist())
print("ip uniques", t.ip_risk_score.nunique(), t.ip_risk_score.describe().round(3).to_dict())
# other numerics
for c in ["account_age_days", "device_age_days", "typical_spend_inr", "amount_inr", "hour", "is_emulator_flag", "region_mismatch", "is_intl"]:
    print(c, round(A(t.y, t[c].fillna(-1)), 3))
