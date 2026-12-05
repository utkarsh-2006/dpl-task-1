import os, sys, numpy as np, pandas as pd
os.chdir(sys.argv[1]); os.environ["DPL_DATA"] = sys.argv[1]
exec(open("dpl_task1_notebook.py", encoding="utf-8").read().split("# ## 3.")[0])  # builds df, tr, te
from sklearn.metrics import roc_auc_score as AUC
def a(s, name, d=tr, yy=None):
    yy = d.is_fraud.values if yy is None else yy
    s = pd.Series(np.asarray(s, float)).fillna(-999)
    print(f"  {name:45s} AUC {AUC(yy, s):.3f}")

print("== cold start / account age ==")
first_day = df.groupby("user_id")._t.transform("min")
tr_first = tr.user_id.map(df.groupby("user_id")._t.min())
print("  fraud rate on user's 1st tx:", tr[tr.usr_is_first == 1].is_fraud.mean().round(4), "n", tr.usr_is_first.sum(),
      "| later:", tr[tr.usr_is_first == 0].is_fraud.mean().round(4))
a(tr.account_age_days, "account_age_days")
print("  fraud by account_age bins:", tr.groupby(pd.qcut(tr.account_age_days, 6)).is_fraud.mean().round(4).tolist())
seen = set(tr.user_id)
print("  account_age median: train users", tr.account_age_days.median(),
      "| test seen users", te[te.user_id.isin(seen)].account_age_days.median(),
      "| test NEW users", te[~te.user_id.isin(seen)].account_age_days.median())
print("  typical_spend median: test seen", te[te.user_id.isin(seen)].typical_spend_inr.median(),
      "new", te[~te.user_id.isin(seen)].typical_spend_inr.median())
print("  amt_over_typical median: train", tr.amt_over_typical.median().round(3), "test seen",
      te[te.user_id.isin(seen)].amt_over_typical.median().round(3), "test new", te[~te.user_id.isin(seen)].amt_over_typical.median().round(3))
print("  ip median test seen/new:", te[te.user_id.isin(seen)].ip_risk_score.median(), te[~te.user_id.isin(seen)].ip_risk_score.median())
print("  mismatch rate test seen/new:", te[te.user_id.isin(seen)].region_mismatch.mean().round(3), te[~te.user_id.isin(seen)].region_mismatch.mean().round(3),
      "| train", tr.region_mismatch.mean().round(3))
print("  test txns per user: seen", te[te.user_id.isin(seen)].groupby("user_id").size().mean().round(2),
      "new", te[~te.user_id.isin(seen)].groupby("user_id").size().mean().round(2))

print("== amount shape ==")
print("  fraud rate by amt_over_typical decile:", tr.groupby(pd.qcut(tr.amt_over_typical, 10)).is_fraud.mean().round(4).tolist())
print("  fraud rate by ip decile:", tr.groupby(pd.qcut(tr.ip_risk_score, 10)).is_fraud.mean().round(4).tolist())
print("  fraud rate by amount decile:", tr.groupby(pd.qcut(tr.amount_inr, 10)).is_fraud.mean().round(4).tolist())
print("  fraud rate by typical_spend decile:", tr.groupby(pd.qcut(tr.typical_spend_inr, 10)).is_fraud.mean().round(4).tolist())
a(tr.typical_spend_inr, "typical_spend_inr")

print("== impossible travel / velocity interactions ==")
prev_reg = df.groupby("user_id").tx_region.shift()
df["travel"] = ((prev_reg.notna()) & (prev_reg != df.tx_region)).astype(int)
df["travel_fast"] = df.travel * (df.usr_gap_prev < 3600).astype(int)
df["intl_fast"] = df.is_intl * (df.usr_gap_prev < 6 * 3600).astype(int)
t2 = df[df._is_train == 1]
for c in ["travel", "travel_fast", "intl_fast"]:
    print(f"  {c}: rate when 1 = {t2[t2[c]==1].is_fraud.mean():.4f} (n={t2[c].sum()}), when 0 = {t2[t2[c]==0].is_fraud.mean():.4f}")
print("  gap_prev deciles:", t2.groupby(pd.qcut(t2.usr_gap_prev, 10, duplicates='drop')).is_fraud.mean().round(4).tolist())
print("  user cnt_24h:", t2.groupby(t2.usr_cnt_24h.clip(0, 5)).is_fraud.agg(['mean','size']).round(4).to_dict('index'))
print("  new device for user:", t2.groupby("usr_new_device").is_fraud.agg(['mean','size']).round(4).to_dict('index'))
print("  hour:", t2.groupby(t2.hour // 3).is_fraud.mean().round(4).to_dict())

print("== does signal differ for warm vs cold-like rows in train? (first 3 txns of user vs rest) ==")
n_prior = df.groupby("user_id").cumcount()
t2 = t2.assign(n_prior=n_prior[df._is_train == 1].values)
for nm, msk in [("first<=2", t2.n_prior <= 2), ("later", t2.n_prior > 2)]:
    s = t2[msk]
    print(f"  {nm} n={len(s)} rate={s.is_fraud.mean():.4f}", end=" ")
    for c in ["amt_over_typical", "usr_amt_ratio_f", "ip_risk_score", "region_mismatch"]:
        print(f"{c}={AUC(s.is_fraud, s[c].fillna(0)):.3f}", end=" ")
    print()
