import os, sys
os.chdir(sys.argv[1]); os.environ["DPL_DATA"] = sys.argv[1]
exec(open("dpl_task1_notebook.py", encoding="utf-8").read().split("# ## 5.")[0])
def folds(fn):
    out = []
    for i in range(3):
        v = ((tr._ts >= cuts[i]) & (tr._ts < cuts[i + 1])).values
        out.append(roc_auc_score(y[v], fn(tr[v])))
    return np.round(out, 3), round(float(np.mean(out)), 4)
R = lambda d, c: np.nan_to_num(rank(d[c]), nan=0.5)
amt = lambda d: rank(R(d, "amt_over_typical") + R(d, "usr_amt_ratio_f") + R(d, "usr_amt_z_f") + R(d, "usr_amt_over_max_f"))
ip = lambda d: R(d, "ip_risk_score")
# tail: only the top of the amount block counts, flat below (no noise added to IP ordering there)
tail = lambda d, q=0.9: np.clip(amt(d) - q, 0, None) / (1 - q)
weak = lambda d: rank(R(d, "account_age_days") + (1 - d["kyc_plus"].values) + d["region_mismatch"].values)
C = {
    "v3b amt+2ip": lambda d: amt(d) + 2 * ip(d),
    "ip only": ip,
    "ip + tail90": lambda d: ip(d) + tail(d),
    "ip + 0.5 tail90": lambda d: ip(d) + 0.5 * tail(d),
    "ip + tail80": lambda d: ip(d) + tail(d, 0.8),
    "ip + 0.5 tail80": lambda d: ip(d) + 0.5 * tail(d, 0.8),
    "v3b + 0.5weak": lambda d: amt(d) + 2 * ip(d) + 0.5 * weak(d),
    "ip+tail90+0.3weak": lambda d: ip(d) + tail(d) + 0.3 * weak(d),
    "weak only": weak,
}
for k, fn in C.items():
    print(f"{k:22s}", *folds(fn))
base = rank(amt(te) + 2 * ip(te))
for k, fn in C.items():
    print(f"spearman vs v3b on test {k:22s}", round(np.corrcoef(base, rank(fn(te)))[0, 1], 3))
