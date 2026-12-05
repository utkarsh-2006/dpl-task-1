exec(open(r"d:\dpl\research\exp12.py", encoding="utf-8-sig").read().split("t = df[df")[0])
tr2 = df[df["is_fraud"].notna()]
R = lambda d, c: np.nan_to_num(rank(d[c]), nan=0.5)
def make(ipcols=("ip_risk_score", "usr_ip_dev"), amtcols=("amt_over_typical", "usr_amt_ratio_f", "usr_amt_z_f", "usr_amt_over_max_f"), hour=False):
    ip = lambda d: rank(sum(R(d, c) for c in ipcols))
    amt = lambda d: rank(sum(R(d, c) for c in amtcols))
    tail = lambda d, q: np.clip(amt(d) - q, 0, None) / (1 - q)
    weak = lambda d: rank(R(d, "account_age_days") + (1 - d["kyc_plus"].values) + d["region_mismatch"].values + (R(d, "hour_dev") if hour else 0))
    ip1 = lambda d: R(d, "ip_risk_score")
    tail0 = lambda d, q: np.clip(rank(sum(R(d, c) for c in ("amt_over_typical", "usr_amt_ratio_f", "usr_amt_z_f", "usr_amt_over_max_f"))) - q, 0, None) / (1 - q)
    # same 4-way combo structure as the submitted final
    return lambda d: (rank(ip1(d) + tail(d, .9) + 0.3 * weak(d)) + rank(ip1(d) + tail(d, .9))
                      + rank(ip(d) + tail(d, .9) + 0.3 * weak(d)) + rank(ip(d) + tail(d, .85) + 0.5 * weak(d)))
AMT = ("amt_over_typical", "usr_amt_ratio_f", "usr_amt_z_f", "usr_amt_over_max_f")
C = {"final combo": make(),
     "+ ip_z": make(ipcols=("ip_risk_score", "usr_ip_dev", "usr_ip_z")),
     "+ hour_dev": make(hour=True),
     "+ amt_chan": make(amtcols=AMT + ("amt_ratio_chan",)),
     "+ all three": make(ipcols=("ip_risk_score", "usr_ip_dev", "usr_ip_z"), amtcols=AMT + ("amt_ratio_chan",), hour=True)}
base = None
for k, fn in C.items():
    f = np.array([roc_auc_score(tr2.is_fraud.values[v].astype(int), fn(tr2[v])) for v in
                  [((tr2._ts >= cuts[i]) & (tr2._ts < cuts[i + 1])).values for i in range(3)]])
    base = f if base is None else base
    print(f"{k:12s}", np.round(f, 3), round(f.mean(), 4), "wins all 3 folds" if (f > base).all() else "")

