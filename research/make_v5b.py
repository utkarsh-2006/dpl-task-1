import json, sys
p = r"d:\dpl\dpl-task1-fraud-v5.ipynb"
nb = json.load(open(p, encoding="utf-8"))
code = """# v5b: amount tail from top 15% instead of 10%, weak block 0.5 (small tweaks, same ideas)
v5b = lambda d: ip2(d) + tail(d, 0.85) + 0.5 * weak(d)
f = [roc_auc_score(y[v], v5b(tr[v])) for v in [((tr._ts >= cuts[i]) & (tr._ts < cuts[i + 1])).values for i in range(3)]]
print("v5b time folds", np.round(f, 3), round(float(np.mean(f)), 4))
save("submission_v5b.csv", v5b(te))
"""
nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)})
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
