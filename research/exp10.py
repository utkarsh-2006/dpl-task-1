exec(open(r"d:\dpl\research\exp9.py", encoding="utf-8").read().split("# leak-ish")[0])
tr2 = df[df["is_fraud"].notna()]; te2 = df[df["is_fraud"].isna()]
R = lambda d, c: np.nan_to_num(rank(d[c]), nan=0.5)
amt = lambda d: rank(R(d, "amt_over_typical") + R(d, "usr_amt_ratio_f") + R(d, "usr_amt_z_f") + R(d, "usr_amt_over_max_f"))
tail = lambda d: np.clip(amt(d) - 0.9, 0, None) / 0.1
weak = lambda d: rank(R(d, "account_age_days") + (1 - d["kyc_plus"].values) + d["region_mismatch"].values)
ip = lambda d: R(d, "ip_risk_score")
ip2 = lambda d: rank(R(d, "ip_risk_score") + R(d, "usr_ip_dev"))
ip3 = lambda d: rank(R(d, "ip_risk_score") + R(d, "usr_ip_dev") + R(d, "dev_ip_dev"))
C = {"v4": lambda d: ip(d) + tail(d) + 0.3 * weak(d),
     "v4 ip2": lambda d: ip2(d) + tail(d) + 0.3 * weak(d),
     "v4 ip3": lambda d: ip3(d) + tail(d) + 0.3 * weak(d),
     "ip only": ip, "ip2 only": ip2, "ip3 only": ip3}
for k, fn in C.items():
    f = [roc_auc_score(tr2.is_fraud.values[v].astype(int), fn(tr2[v])) for v in
         [((tr2._ts >= cuts[i]) & (tr2._ts < cuts[i + 1])).values for i in range(3)]]
    print(f"{k:10s}", np.round(f, 3), round(float(np.mean(f)), 4), "corr w/ v4 on test", round(np.corrcoef(rank(C["v4"](te2)), rank(fn(te2)))[0, 1], 3))
