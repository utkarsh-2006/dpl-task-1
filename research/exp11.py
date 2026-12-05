exec(open(r"d:\dpl\research\exp9.py", encoding="utf-8").read().split("# leak-ish")[0])
tr2 = df[df["is_fraud"].notna()]
R = lambda d, c: np.nan_to_num(rank(d[c]), nan=0.5)
amt = lambda d: rank(R(d, "amt_over_typical") + R(d, "usr_amt_ratio_f") + R(d, "usr_amt_z_f") + R(d, "usr_amt_over_max_f"))
tail = lambda d, q=0.9: np.clip(amt(d) - q, 0, None) / (1 - q)
weak = lambda d: rank(R(d, "account_age_days") + (1 - d["kyc_plus"].values) + d["region_mismatch"].values)
ip2 = lambda d: rank(R(d, "ip_risk_score") + R(d, "usr_ip_dev"))
first = lambda d: d["usr_is_first"].fillna(0).values
C = {
 "v5": lambda d: ip2(d) + tail(d) + 0.3 * weak(d),
 "v5 tail85": lambda d: ip2(d) + tail(d, .85) + 0.3 * weak(d),
 "v5 tail95": lambda d: ip2(d) + tail(d, .95) + 0.3 * weak(d),
 "v5 weak.5": lambda d: ip2(d) + tail(d) + 0.5 * weak(d),
 "v5 weak.15": lambda d: ip2(d) + tail(d) + 0.15 * weak(d),
 "v5 -first": lambda d: ip2(d) + tail(d) + 0.3 * weak(d) - 0.2 * first(d),
 "v5 +ipmax": lambda d: rank(R(d, "ip_risk_score") + R(d, "usr_ip_dev") + 0.5 * R(d, "usr_ip_over_max")) + tail(d) + 0.3 * weak(d),
 "v5 ipXtail": lambda d: ip2(d) * (1 + tail(d)) + 0.3 * weak(d),
}
base = None
for k, fn in C.items():
    f = np.array([roc_auc_score(tr2.is_fraud.values[v].astype(int), fn(tr2[v])) for v in
         [((tr2._ts >= cuts[i]) & (tr2._ts < cuts[i + 1])).values for i in range(3)]])
    base = f if base is None else base
    print(f"{k:12s}", np.round(f, 3), round(f.mean(), 4), "wins all folds" if (f > base).all() else "")
