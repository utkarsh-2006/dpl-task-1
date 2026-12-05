"""User-novelty features (causal): first time this user uses this channel/region/device, hour deviation, same-channel amount ratio."""
exec(open(r"d:\dpl\research\exp9.py", encoding="utf-8").read().split("# leak-ish")[0])
from sklearn.metrics import roc_auc_score as A
for c in ["channel", "tx_region", "device_id", "os_family"]:
    df[f"new_{c}"] = (df.groupby(["user_id", c]).cumcount() == 0).astype(int) * (df.groupby("user_id").cumcount() > 0)
h = df["hour"].astype(float); g = df.groupby("user_id")["hour"]
pm = (g.cumsum() - h) / g.cumcount().replace(0, np.nan)
df["hour_dev"] = (h - pm).abs().fillna(0)
gc = df.groupby(["user_id", "channel"])["amount_inr"]
pmc = (gc.cumsum() - df["amount_inr"]) / gc.cumcount().replace(0, np.nan)
df["amt_ratio_chan"] = (df["amount_inr"] / pmc).fillna(df["amt_over_typical"])
gr = df.groupby("user_id")["ip_risk_score"]
df["usr_ip_z"] = ((df["ip_risk_score"] - gr.transform(lambda s: s.shift().expanding().mean())) /
                  gr.transform(lambda s: s.shift().expanding().std())).replace([np.inf, -np.inf], np.nan).fillna(0)
df["usr_n_prev"] = df.groupby("user_id").cumcount()
df["acct_age_at_tx"] = df["account_age_days"]
t = df[df["is_fraud"].notna()]; yy = t["is_fraud"].astype(int).values; half = (t._ts < t._ts.median()).values
for c in ["new_channel", "new_tx_region", "new_device_id", "new_os_family", "hour_dev", "amt_ratio_chan", "usr_ip_z",
          "usr_ip_dev", "usr_n_prev"]:
    x = t[c].astype(float).fillna(0)
    print(f"{c:16s} all {A(yy, x):.3f} early {A(yy[half], x[half]):.3f} late {A(yy[~half], x[~half]):.3f}")
