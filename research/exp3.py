import os, sys
os.chdir(sys.argv[1]); os.environ["DPL_DATA"] = sys.argv[1]
exec(open("dpl_task1_notebook.py", encoding="utf-8").read().split("# ## 5.")[0])
from sklearn.preprocessing import SplineTransformer

def folds(fn, cold=False):
    out = []
    for i in range(3):
        f = (tr._ts < cuts[i]).values; v = ((tr._ts >= cuts[i]) & (tr._ts < cuts[i + 1])).values
        out.append(roc_auc_score(y[v], fn(tr[f], y[f], tr[v])))
    return np.round(out, 3), round(float(np.mean(out)), 4)

R = lambda d, c: np.nan_to_num(rank(d[c]), nan=0.5)
AMT = ["amt_over_typical", "usr_amt_ratio_f", "usr_amt_z_f", "usr_amt_over_max_f"]
def v2(a, b, d): return sum(R(d, c) for c in AMT) + R(d, "ip_risk_score")

def nb(feats, nbins=10, k=50):
    """Naive-Bayes style: per-feature binned log-odds (smoothed toward prior), summed."""
    def fn(dtr, ytr, dte):
        p0 = ytr.mean(); lo0 = np.log(p0 / (1 - p0)); s = np.zeros(len(dte))
        for c in feats:
            x = dtr[c].astype(float); xt = dte[c].astype(float)
            if x.nunique() <= 5:
                b, bt = x, xt
            else:
                edges = np.unique(np.quantile(x.dropna(), np.linspace(0, 1, nbins + 1)))
                edges[0], edges[-1] = -np.inf, np.inf
                b, bt = pd.cut(x, edges, labels=False), pd.cut(xt, edges, labels=False)
            g = pd.DataFrame({"b": b.values, "y": ytr}).groupby("b").y.agg(["sum", "size"])
            p = (g["sum"] + k * p0) / (g["size"] + k)
            s += (np.log(p / (1 - p)) - lo0).reindex(bt.values).fillna(0).values
        return s
    return fn

def spline_lr(feats, C=0.05):
    def fn(dtr, ytr, dte):
        X = dtr[feats].astype(float); med = X.median()
        m = make_pipeline(SplineTransformer(n_knots=5, degree=2, knots="quantile"), StandardScaler(),
                          LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
        m.fit(X.fillna(med), ytr); return m.predict_proba(dte[feats].astype(float).fillna(med))[:, 1]
    return fn

def tail(a, b, d):  # most extreme amount deviation + ip
    return np.maximum.reduce([R(d, c) for c in AMT]) ** 4 + 0.5 * R(d, "ip_risk_score")

def blend(*fs, w=None):
    w = w or [1] * len(fs)
    return lambda a, b, d: sum(wi * rank(f(a, b, d)) for wi, f in zip(w, fs))

tr["chan_mm"] = ((tr.channel.isin(["CARD", "WALLET"])) & (tr.region_mismatch == 1)).astype(int)
base = AMT + ["ip_risk_score"]
cands = {
    "v2 rank-sum": v2,
    "nb amt+ip": nb(base),
    "nb amt+ip+kyc+intl": nb(base + ["kyc_plus", "is_intl"]),
    "nb +chan_mm": nb(base + ["kyc_plus", "is_intl", "chan_mm"]),
    "nb 5 bins": nb(base + ["kyc_plus", "is_intl"], nbins=5),
    "nb 20 bins": nb(base + ["kyc_plus", "is_intl"], nbins=20, k=100),
    "spline LR": spline_lr(base + ["kyc_plus", "is_intl"]),
    "tail": tail,
    "blend v2+nb": blend(v2, nb(base + ["kyc_plus", "is_intl"])),
    "blend v2+nb+spline": blend(v2, nb(base + ["kyc_plus", "is_intl"]), spline_lr(base + ["kyc_plus", "is_intl"])),
}
for k, fn in cands.items():
    print(f"{k:22s}", *folds(fn))
