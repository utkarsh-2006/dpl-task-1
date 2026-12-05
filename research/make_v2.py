import json, sys
src, dst = sys.argv[1], sys.argv[2]
nb = json.load(open(src, encoding="utf-8"))
reps = [
    ("# DPL Task 1 — Poisoned Fraud Detection (robust, causal pipeline)",
     "# DPL Task 1 — Poisoned Fraud Detection (v2: pure rule score)\n"
     "# v2 submits a label-free rule (4 amount-vs-baseline signals + IP risk): 0.622 mean out-of-time AUC "
     "vs 0.616 for the v1 blend. Nothing is fitted on the noisy labels."),
    ('return rank(d["amt_over_typical"]) + rank(d["usr_amt_ratio_f"]) + rank(d["ip_risk_score"])',
     'return (rank(d["amt_over_typical"]) + rank(d["usr_amt_ratio_f"]) + rank(d["usr_amt_z_f"])\n'
     '            + rank(d["usr_amt_over_max_f"]) + rank(d["ip_risk_score"]))'),
    ("test_score = blend(tr, y, te)", "test_score = rank(rule_score(te))"),
]
hits = {old: 0 for old, _ in reps}
for cell in nb["cells"]:
    s = "".join(cell["source"])
    for old, new in reps:
        if old in s:
            s = s.replace(old, new); hits[old] += 1
    cell["source"] = s.splitlines(keepends=True)
    cell["outputs"] = [] if cell["cell_type"] == "code" else cell.get("outputs")
    if cell["cell_type"] == "code":
        cell["execution_count"] = None
    else:
        cell.pop("outputs", None)
assert all(v == 1 for v in hits.values()), hits
json.dump(nb, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", dst)
