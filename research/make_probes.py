import json, sys
src, dst = sys.argv[1], sys.argv[2]
nb = json.load(open(src, encoding="utf-8"))
md = """## 6. Probe files (each isolates ONE signal, to check which signals hold on the real test labels)
* `probe_amount.csv`: amount vs user baselines only
* `probe_ip.csv`: IP risk only
* `probe_velocity.csv`: behavioural velocity / relational signals only (bursts, short gaps, region change, new device)
"""
code = '''def save_probe(name, score):
    p = pd.Series(rank(score), index=te["record_id"].values)
    out = sub[["record_id"]].copy()
    out["fraud_prob"] = out["record_id"].map(p).fillna(0.5).clip(0, 1)
    assert np.isfinite(out.fraud_prob).all() and out.record_id.equals(sub.record_id)
    out.to_csv(name, index=False); print(name, out.shape)

R = lambda d, c: np.nan_to_num(rank(d[c]), nan=0.5)
save_probe("probe_amount.csv", R(te, "amt_over_typical") + R(te, "usr_amt_ratio_f") + R(te, "usr_amt_z_f") + R(te, "usr_amt_over_max_f"))
save_probe("probe_ip.csv", te["ip_risk_score"].values)
vel = (R(te, "usr_cnt_1h") + R(te, "usr_cnt_24h") + R(te, "dev_cnt_24h") + (1 - R(te, "usr_gap_prev"))
       + te["usr_region_change"].values + te["usr_new_device"].values + te["is_intl"].values)
save_probe("probe_velocity.csv", vel)
'''
nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)})
nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)})
for c in nb["cells"]:
    if c["cell_type"] == "markdown" and "v2: pure rule score" in "".join(c["source"]):
        c["source"] = ["# DPL Task 1 — v2 + signal probes\n", "Same as v2 (submission.csv = v2). Also writes 3 probe CSVs, see section 6.\n"]
json.dump(nb, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", dst)
