import json
p = r"d:\dpl\dpl-task1-fraud-v5.ipynb"
nb = json.load(open(p, encoding="utf-8"))
code = """# FINAL: one file = average rank of v4, v4b, v5, v5b (overwrites submission.csv)
v4 = lambda d: ip(d) + tail(d) + 0.3 * weak(d)
v4b = lambda d: ip(d) + tail(d)
combo = lambda d: rank(v4(d)) + rank(v4b(d)) + rank(v5(d)) + rank(v5b(d))
f = [roc_auc_score(y[v], combo(tr[v])) for v in [((tr._ts >= cuts[i]) & (tr._ts < cuts[i + 1])).values for i in range(3)]]
print("combo time folds", np.round(f, 3), round(float(np.mean(f)), 4))
save("submission.csv", combo(te))
"""
nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)})
json.dump(nb, open(r"d:\dpl\dpl-task1-final.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
