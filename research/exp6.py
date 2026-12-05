import os, sys
os.chdir(sys.argv[1]); os.environ["DPL_DATA"] = sys.argv[1]
exec(open("dpl_task1_notebook.py", encoding="utf-8").read().split("# ## 5.")[0])
from sklearn.metrics import roc_auc_score as A
t = tr.copy(); t["y"] = y
t["aq"] = pd.qcut(t.amt_over_typical.rank(method="first"), 10, labels=False)
t["ipq"] = pd.qcut(t.ip_risk_score.rank(method="first"), 5, labels=False)
print("rate amt decile x ip quintile (x1000)")
print((t.pivot_table(index="aq", columns="ipq", values="y", aggfunc="mean") * 1000).round(1))
hi = t.aq == 9
print("IP AUC in top amt decile", round(A(t.y[hi], t.ip_risk_score[hi]), 3), int(t.y[hi].sum()))
print("IP AUC in rest", round(A(t.y[~hi], t.ip_risk_score[~hi]), 3), int(t.y[~hi].sum()))
# frauds: amount round numbers? cents?
f = t[t.y == 1]
for name, d in [("fraud", f), ("all", t)]:
    a = d.amount_inr
    print(name, "frac integer", round((a == a.round()).mean(), 3), "frac mult100", round((a % 100 == 0).mean(), 3),
          "median amt", round(a.median(), 1), "amt/typ>3", round((d.amt_over_typical > 3).mean(), 3))
# is the fraud amount relation via typical_spend (user profile) or raw amount?
for c in ["amount_inr", "typical_spend_inr", "amt_over_typical", "account_age_days"]:
    print(c, "auc", round(A(t.y, t[c]), 3))
# Fraud users: are fraud users clustered (same user many frauds)?
print("frauds per fraud-user", f.user_id.value_counts().value_counts().to_dict())
# hour-of-day and the minute/second patterns
print("fraud sec==0 frac", round((f._t.dt.second == 0).mean(), 3), "all", round((t._t.dt.second == 0).mean(), 3))
# test-side distribution of amt_over_typical vs train
print("test amt_over_typical q", te.amt_over_typical.quantile([.5, .9, .99]).round(2).tolist(),
      "train", t.amt_over_typical.quantile([.5, .9, .99]).round(2).tolist())
