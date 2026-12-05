import json, sys
src, dst = sys.argv[1], sys.argv[2]
nb = json.load(open(src, encoding="utf-8"))
code = """# v5: v4 with IP also measured against the user's own past IP (causal: prior transactions only)
g = df.groupby("user_id")["ip_risk_score"]
prev_mean = (g.cumsum() - df["ip_risk_score"]) / g.cumcount().replace(0, np.nan)
usr_ip_dev = pd.Series((df["ip_risk_score"] - prev_mean).fillna(0).values, index=df["record_id"].values)
tr["usr_ip_dev"] = tr["record_id"].map(usr_ip_dev).values
te["usr_ip_dev"] = te["record_id"].map(usr_ip_dev).values
assert tr["usr_ip_dev"].notna().all() and te["usr_ip_dev"].notna().all()
ip2 = lambda d: rank(R(d, "ip_risk_score") + R(d, "usr_ip_dev"))
v5 = lambda d: ip2(d) + tail(d) + 0.3 * weak(d)
f = [roc_auc_score(y[v], v5(tr[v])) for v in [((tr._ts >= cuts[i]) & (tr._ts < cuts[i + 1])).values for i in range(3)]]
print("v5 time folds", np.round(f, 3), round(float(np.mean(f)), 4))
save("submission_v5.csv", v5(te))
"""
nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)})
json.dump(nb, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", dst)
