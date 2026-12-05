import os, sys, itertools
os.chdir(sys.argv[1]); os.environ["DPL_DATA"] = sys.argv[1]
exec(open("dpl_task1_notebook.py", encoding="utf-8").read().split("# ## 5.")[0])
t = tr.copy(); t["y"] = y
half = t._ts < t._ts.median()
t["amt_hi"] = (t.amt_over_typical > t.amt_over_typical.quantile(0.9)).astype(int)
t["ip_hi"] = (t.ip_risk_score > t.ip_risk_score.median()).astype(int)
t["young_acct"] = (t.account_age_days < t.account_age_days.median()).astype(int)
t["new_dev"] = t.usr_new_device.fillna(0).astype(int)
t["night"] = t.hour.isin([0, 1, 2, 3, 4, 5]).astype(int)
cats = ["channel", "tx_region", "kyc_tier", "os_family", "amt_hi", "ip_hi", "young_acct", "new_dev", "night",
        "region_mismatch", "is_emulator_flag", "usr_is_first"]
base = t.y.mean(); rows = []
for a, b in itertools.combinations(cats, 2):
    for (va, vb), g in t.groupby([a, b]):
        if len(g) < 400: continue
        e, l = g[half.loc[g.index]], g[~half.loc[g.index]]
        le, ll = e.y.mean() / base, l.y.mean() / base
        n = int(g.y.sum())
        rows.append((f"{a}={va} & {b}={vb}", len(g), n, round(le, 2), round(ll, 2), round(min(le, ll) if le > 1 else -max(le, ll), 2)))
r = pd.DataFrame(rows, columns=["cell", "n", "frauds", "lift_early", "lift_late", "stable"])
r = r[(r.frauds >= 12)]
print("stable HIGH-risk cells (lift>1 in both halves)")
print(r[(r.lift_early > 1.3) & (r.lift_late > 1.3)].sort_values("stable", ascending=False).head(20).to_string(index=False))
print("stable LOW-risk cells")
print(r[(r.lift_early < 0.75) & (r.lift_late < 0.75)].sort_values("stable").head(12).to_string(index=False))
