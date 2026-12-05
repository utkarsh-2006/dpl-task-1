exec(open(r"d:\dpl\research\exp12.py", encoding="utf-8-sig").read().split("t = df[df")[0])
tr2 = df[df["is_fraud"].notna()]; Y = tr2.is_fraud.astype(int).values
masks = [((tr2._ts >= cuts[i]) & (tr2._ts < cuts[i + 1])).values for i in range(3)]
R = lambda d, c: np.nan_to_num(rank(d[c]), nan=0.5)
amt = lambda d: rank(R(d, "amt_over_typical") + R(d, "usr_amt_ratio_f") + R(d, "usr_amt_z_f") + R(d, "usr_amt_over_max_f"))
ip2 = lambda d: rank(R(d, "ip_risk_score") + R(d, "usr_ip_dev"))
weak = lambda d: rank(R(d, "account_age_days") + (1 - d["kyc_plus"].values) + d["region_mismatch"].values)
def v(q=.85, wt=1.0, ww=.5, mmb=0.0):
    def f(d):
        t = np.clip(amt(d) - q, 0, None) / (1 - q)
        return ip2(d) + wt * t * (1 + mmb * d["region_mismatch"].values) + ww * weak(d)
    return f
def sc(fn):
    a = np.array([roc_auc_score(Y[m], fn(tr2[m])) for m in masks]); return a, a.mean()
base, bm = sc(v())
print("v5b", np.round(base, 3), round(bm, 4))
res = []
for q in [.8, .85, .9]:
    for wt in [.7, 1.0, 1.5]:
        for ww in [.3, .5, .8]:
            for mmb in [0, .5, 1.0]:
                a, m = sc(v(q, wt, ww, mmb)); res.append((q, wt, ww, mmb, *np.round(a, 3), round(m, 4), round(a.min(), 3)))
r = pd.DataFrame(res, columns=["q", "w_tail", "w_weak", "mm_boost", "f1", "f2", "f3", "mean", "worst"])
print(r.sort_values("mean", ascending=False).head(10).to_string(index=False))
print("\nmean by mm_boost:", r.groupby("mm_boost")["mean"].mean().round(4).to_dict())
print("mean by q:", r.groupby("q")["mean"].mean().round(4).to_dict())
print("mean by w_tail:", r.groupby("w_tail")["mean"].mean().round(4).to_dict())
print("mean by w_weak:", r.groupby("w_weak")["mean"].mean().round(4).to_dict())
