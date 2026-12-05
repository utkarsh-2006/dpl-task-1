import json, sys
src, dst = sys.argv[1], sys.argv[2]
nb = json.load(open(src, encoding="utf-8"))
md = """## v4 candidates (no fitting)
* amount only counts in its top 10% tail (train fraud rate is flat below it), so it no longer adds noise to the IP ordering
* weak but time-stable profile signals: account age, not VERIFIED_PLUS, region mismatch

| file | score |
|---|---|
| `submission.csv` (v4) | rank(ip) + amount tail + 0.3 * weak |
| `submission_v4b.csv` | rank(ip) + amount tail |
| `submission_v4c.csv` | v3b + 0.5 * weak |
"""
code = '''R = lambda d, c: np.nan_to_num(rank(d[c]), nan=0.5)
ip = lambda d: R(d, "ip_risk_score")
tail = lambda d, q=0.9: np.clip(amount_block(d) - q, 0, None) / (1 - q)
weak = lambda d: rank(R(d, "account_age_days") + (1 - d["kyc_plus"].values) + d["region_mismatch"].values)

def save(name, score):
    p = pd.Series(rank(score), index=te["record_id"].values)
    out = sub[["record_id"]].copy()
    out["fraud_prob"] = out["record_id"].map(p).fillna(0.5).clip(0, 1)
    assert np.isfinite(out.fraud_prob).all() and out.record_id.equals(sub.record_id)
    out.to_csv(name, index=False); print(name, out.shape)

for name, fn in {"v4": lambda d: ip(d) + tail(d) + 0.3 * weak(d),
                 "v4b": lambda d: ip(d) + tail(d),
                 "v4c": lambda d: amount_block(d) + 2 * ip(d) + 0.5 * weak(d)}.items():
    f = [roc_auc_score(y[v], fn(tr[v])) for v in
         [((tr._ts >= cuts[i]) & (tr._ts < cuts[i + 1])).values for i in range(3)]]
    print(name, "time folds", np.round(f, 3), round(float(np.mean(f)), 4))

save("submission.csv", ip(te) + tail(te) + 0.3 * weak(te))
save("submission_v4b.csv", ip(te) + tail(te))
save("submission_v4c.csv", amount_block(te) + 2 * ip(te) + 0.5 * weak(te))
'''
nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)})
nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)})
for c in nb["cells"]:
    if c["cell_type"] == "markdown" and "v3: amount block" in "".join(c["source"]):
        c["source"] = ["# DPL Task 1 — v4: IP + amount tail + weak profile signals\n",
                       "Builds on v3 (v3/v3b still written first). The final cell overwrites `submission.csv` with v4.\n"]
json.dump(nb, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", dst)
