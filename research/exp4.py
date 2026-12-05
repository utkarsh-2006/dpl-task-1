import os, sys
os.chdir(sys.argv[1]); os.environ["DPL_DATA"] = sys.argv[1]
exec(open("dpl_task1_notebook.py", encoding="utf-8").read().split("# ## 5.")[0])
def folds(fn):
    out = []
    for i in range(3):
        f = (tr._ts < cuts[i]).values; v = ((tr._ts >= cuts[i]) & (tr._ts < cuts[i + 1])).values
        out.append(roc_auc_score(y[v], fn(tr[v])))
    return np.round(out, 3), round(float(np.mean(out)), 4)
R = lambda d, c: np.nan_to_num(rank(d[c]), nan=0.5)
amt = lambda d: rank(R(d, "amt_over_typical") + R(d, "usr_amt_ratio_f") + R(d, "usr_amt_z_f") + R(d, "usr_amt_over_max_f"))
ip = lambda d: R(d, "ip_risk_score")
for name, fn in {
    "ip only": ip, "amount block only": amt,
    "v2 (amt 4 : ip 1)": lambda d: 4 * amt(d) + ip(d),
    "v3 equal (amt 1 : ip 1)": lambda d: amt(d) + ip(d),
    "v3b ip-heavy (amt 1 : ip 2)": lambda d: amt(d) + 2 * ip(d),
    "v3c (amt 1 : ip 3)": lambda d: amt(d) + 3 * ip(d),
}.items():
    print(f"{name:30s}", *folds(fn))
