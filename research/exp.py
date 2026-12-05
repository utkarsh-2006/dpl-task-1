import os, sys
os.chdir(sys.argv[1]); os.environ["DPL_DATA"] = sys.argv[1]
src = open("dpl_task1_notebook.py", encoding="utf-8").read().split("# ## 5.")[0]
exec(src)  # features + rank/rule_score/cuts, no submission written

def folds(score_fn):
    out = []
    for i in range(3):
        f = (tr._ts < cuts[i]).values; v = ((tr._ts >= cuts[i]) & (tr._ts < cuts[i + 1])).values
        out.append(roc_auc_score(y[v], score_fn(tr[f], y[f], tr[v])))
    return np.round(out, 3), round(float(np.mean(out)), 4)

R = lambda d, c: np.nan_to_num(rank(d[c]), nan=0.5)
variants = {
    "base_rule": lambda a, b, d: rule_score(d),
    "amt_only3": lambda a, b, d: R(d, "amt_over_typical") + R(d, "usr_amt_ratio_f") + R(d, "usr_amt_z_f"),
    "amt3+ip.5": lambda a, b, d: R(d, "amt_over_typical") + R(d, "usr_amt_ratio_f") + R(d, "usr_amt_z_f") + 0.5 * R(d, "ip_risk_score"),
    "amt4+ip": lambda a, b, d: R(d, "amt_over_typical") + R(d, "usr_amt_ratio_f") + R(d, "usr_amt_z_f") + R(d, "usr_amt_over_max_f") + R(d, "ip_risk_score"),
    "rule+dev": lambda a, b, d: rule_score(d) + 0.5 * R(d, "dev_amt_ratio"),
    "rule+mm": lambda a, b, d: rule_score(d) + 0.5 * R(d, "region_mismatch"),
    "max_amt+ip": lambda a, b, d: np.maximum(R(d, "amt_over_typical"), R(d, "usr_amt_ratio_f")) + 0.5 * R(d, "ip_risk_score"),
}
for k, fn in variants.items():
    print(f"{k:12s}", *folds(fn))
