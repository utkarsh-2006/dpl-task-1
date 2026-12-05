exec(open(r"d:\dpl\research\exp9.py", encoding="utf-8").read().split("# leak-ish")[0])
tr2 = df[df["is_fraud"].notna()].copy(); te2 = df[df["is_fraud"].isna()]
tr2["y"] = tr2.is_fraud.astype(int)
tr2["amt_top"] = tr2.amt_over_typical > df.amt_over_typical.quantile(0.8)
tr2["half"] = np.where(tr2._ts < tr2._ts.median(), "early", "late")
print((tr2.pivot_table(index=["amt_top", "region_mismatch"], columns="half", values="y", aggfunc=["mean", "sum", "size"])).round(4))
R = lambda d, c: np.nan_to_num(rank(d[c]), nan=0.5)
amt = lambda d: rank(R(d, "amt_over_typical") + R(d, "usr_amt_ratio_f") + R(d, "usr_amt_z_f") + R(d, "usr_amt_over_max_f"))
tail = lambda d, q: np.clip(amt(d) - q, 0, None) / (1 - q)
weak = lambda d: rank(R(d, "account_age_days") + (1 - d["kyc_plus"].values) + d["region_mismatch"].values)
ip1 = lambda d: R(d, "ip_risk_score"); ip2 = lambda d: rank(R(d, "ip_risk_score") + R(d, "usr_ip_dev"))
def combo(mm):
    T = (lambda d, q: tail(d, q) * d["region_mismatch"].values) if mm else tail
    return lambda d: (rank(ip1(d) + T(d, .9) + .3 * weak(d)) + rank(ip1(d) + T(d, .9)) + rank(ip2(d) + T(d, .9) + .3 * weak(d)) + rank(ip2(d) + T(d, .85) + .5 * weak(d)))
for k, fn in {"final combo": combo(False), "combo, tail only if region_mismatch": combo(True)}.items():
    f = np.array([roc_auc_score(tr2.y.values[v], fn(tr2[v])) for v in [((tr2._ts >= cuts[i]) & (tr2._ts < cuts[i + 1])).values for i in range(3)]])
    print(f"{k:38s}", np.round(f, 3), round(f.mean(), 4))
