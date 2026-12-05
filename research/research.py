import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as AUC
D = sys.argv[1]
tr = pd.read_csv(f"{D}/train.csv"); te = pd.read_csv(f"{D}/test.csv")
u = pd.read_csv(f"{D}/users.csv"); d = pd.read_csv(f"{D}/devices.csv")
for x in (tr, te): x["t"] = pd.to_datetime(x.event_time_utc)
y = tr.is_fraud
def a(s, name):
    s = pd.Series(s).astype(float).fillna(-999)
    print(f"  {name:40s} AUC {AUC(y, s):.3f}")

print("== record_id leak check ==")
a(tr.record_id.str[4:].astype(int), "record_id number")

print("== fraud clustering by entity (whole train, NOT causal, just diagnostic) ==")
for k in ["user_id", "device_id"]:
    g = tr.groupby(k).is_fraud.agg(["sum", "size"])
    print(k, "entities w/ fraud:", (g["sum"] > 0).sum(), "of", len(g), "| max frauds/entity", g["sum"].max())
    print("  dist of fraud counts:", g["sum"].value_counts().sort_index().to_dict())

print("== causal: prior fraud of same user/device in train -> later fraud? ==")
s = tr.sort_values("t").reset_index(drop=True); ys = s.is_fraud
for k in ["user_id", "device_id"]:
    prior = s.groupby(k).is_fraud.cumsum() - s.is_fraud
    print(k, "rate | prior fraud>0:", ys[prior > 0].mean().round(4), "n", (prior > 0).sum(),
          "| prior=0:", ys[prior == 0].mean().round(4))

print("== device sharing ==")
al = pd.concat([tr, te])
nu = al.groupby("device_id").user_id.nunique(); nd = al.groupby("user_id").device_id.nunique()
a(tr.device_id.map(nu), "users per device (all data)")
a(tr.user_id.map(nd), "devices per user (all data)")
print("  users/device dist:", nu.value_counts().sort_index().head(10).to_dict())
own = al.groupby("device_id").user_id.agg(lambda x: x.value_counts().index[0])
a((tr.user_id != tr.device_id.map(own)).astype(int), "device not owned by its main user")

print("== duplicates / near-dups ==")
print("  exact dup (user,amount):", tr.duplicated(["user_id", "amount_inr"], keep=False).sum())
dup = tr.duplicated(["user_id", "device_id", "amount_inr"], keep=False)
print("  dup (user,dev,amount):", dup.sum(), "fraud rate", y[dup].mean() if dup.any() else None)

print("== amount patterns ==")
cents = (tr.amount_inr * 100).round().astype(int) % 100
a((cents == 0).astype(int), "amount whole rupees")
a((tr.amount_inr % 100 == 0).astype(int), "amount multiple of 100")
a(tr.amount_inr.astype(str).str.len(), "amount string length")
print("  fraud amount quantiles:", tr.amount_inr[y == 1].quantile([.1, .5, .9]).round(0).tolist(),
      "nonfraud:", tr.amount_inr[y == 0].quantile([.1, .5, .9]).round(0).tolist())
ip = tr.ip_risk_score
print("  ip quantiles fraud:", ip[y == 1].quantile([.1, .5, .9, .99]).round(3).tolist(),
      "nonfraud:", ip[y == 0].quantile([.1, .5, .9, .99]).round(3).tolist())
a((ip > ip.quantile(.99)).astype(int), "ip top1%")

print("== time patterns ==")
a(tr.t.dt.second, "second"); a(tr.t.dt.minute, "minute"); a(tr.t.dt.dayofweek, "dow")
print("  fraud by day:", tr.groupby(tr.t.dt.day).is_fraud.mean().round(4).to_dict())

print("== categorical rates ==")
m = tr.merge(u, on="user_id", how="left").merge(d, on="device_id", how="left")
for c in ["channel", "tx_region", "home_region", "kyc_tier", "os_family", "is_emulator_flag"]:
    print(" ", c, m.groupby(c).is_fraud.agg(["mean", "size"]).round(4).to_dict("index"))
m["mm"] = (m.tx_region != m.home_region).astype(int)
print("  channel x mismatch:", m.groupby(["channel", "mm"]).is_fraud.mean().round(4).to_dict())

print("== label poison: segment fraud rate early vs late ==")
early = m.t < m.t.median()
for c in ["channel", "tx_region", "kyc_tier", "os_family"]:
    print(" ", c, pd.concat([m[early].groupby(c).is_fraud.mean(), m[~early].groupby(c).is_fraud.mean()],
                            axis=1, keys=["early", "late"]).round(4).to_dict("index"))

print("== test drift ==")
for c in ["channel", "tx_region"]:
    print(" ", c, pd.concat([tr[c].value_counts(normalize=True), te[c].value_counts(normalize=True)],
                            axis=1, keys=["tr", "te"]).round(3).to_dict("index"))
print("  amount median tr/te:", tr.amount_inr.median(), te.amount_inr.median(),
      "| ip median:", tr.ip_risk_score.median(), te.ip_risk_score.median())
print("  test users in users.csv:", te.user_id.isin(u.user_id).mean(), "test devices in devices.csv:", te.device_id.isin(d.device_id).mean())
