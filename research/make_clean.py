import json
nb = json.load(open(r"d:\dpl\dpl-task1-final.ipynb", encoding="utf-8"))
code = """# CLEAN: remove the suspected poison pattern (fake fraud labels on high-amount + out-of-home-region rows).
# Poisson scan of train: that cell has ~100 frauds vs ~56 expected; public probe says amount barely works on test.
# -> amount tail only counts when the transaction is in the user's home region, and region_mismatch leaves the weak block.
mm = lambda d: d["region_mismatch"].values
weak_c = lambda d: rank(R(d, "account_age_days") + (1 - d["kyc_plus"].values))
tail_c = lambda d, q: tail(d, q) * (1 - mm(d))
clean = lambda d: (rank(ip(d) + tail_c(d, .9) + 0.3 * weak_c(d)) + rank(ip(d) + tail_c(d, .9))
                   + rank(ip2(d) + tail_c(d, .9) + 0.3 * weak_c(d)) + rank(ip2(d) + tail_c(d, .85) + 0.5 * weak_c(d)))
f = [roc_auc_score(y[v], clean(tr[v])) for v in [((tr._ts >= cuts[i]) & (tr._ts < cuts[i + 1])).values for i in range(3)]]
print("clean time folds (poisoned labels, expected to drop)", np.round(f, 3), round(float(np.mean(f)), 4))
save("submission_clean.csv", clean(te))
print("rank corr with combo on test", round(np.corrcoef(rank(combo(te)), rank(clean(te)))[0, 1], 3))
"""
nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)})
json.dump(nb, open(r"d:\dpl\dpl-task1-final.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
