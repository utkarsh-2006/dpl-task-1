"""Poison hunt: find train segments whose fraud count is far from what the clean-ish score expects."""
import itertools
from scipy.stats import poisson
exec(open(r"d:\dpl\research\exp9.py", encoding="utf-8").read().split("# leak-ish")[0])
d = df.copy()
for c in ["amount_inr", "ip_risk_score", "amt_over_typical", "account_age_days", "device_age_days", "typical_spend_inr", "usr_ip_dev"]:
    d[c + "_q"] = pd.qcut(d[c].rank(method="first"), 5, labels=False)
d["hour_q"] = d["hour"] // 4
d["dow"] = d["_t"].dt.dayofweek
d["min_mod"] = d["_t"].dt.minute % 10
d["sec0"] = (d["_t"].dt.second == 0).astype(int)
d["amt_dec"] = ((d["amount_inr"] * 100).round() % 100 == 0).astype(int)
cats = ["channel", "tx_region", "kyc_tier", "os_family", "is_emulator_flag", "region_mismatch", "hour_q", "dow",
        "home_region"] + [c for c in d.columns if c.endswith("_q") and c != "hour_q"]
tr_ = d[d["is_fraud"].notna()].copy(); te_ = d[d["is_fraud"].isna()]
tr_["y"] = tr_["is_fraud"].astype(int)
# expected rate from a simple smooth score: fraud rate by ip quintile x amt top decile (weak model) -> use global rate for neutrality
p = tr_.y.mean()
rows = []
for k in [1, 2]:
    for cols in itertools.combinations(cats, k):
        for key, g in tr_.groupby(list(cols)):
            n = len(g); obs = int(g.y.sum()); exp_ = n * p
            if exp_ < 4: continue
            lo = poisson.cdf(obs, exp_); hi = poisson.sf(obs - 1, exp_)
            nte = int((te_[list(cols)] == pd.Series(key if isinstance(key, tuple) else (key,), index=list(cols))).all(axis=1).sum())
            rows.append((" & ".join(f"{c}={v}" for c, v in zip(cols, key if isinstance(key, tuple) else (key,))), n, obs, round(exp_, 1), lo, hi, nte))
r = pd.DataFrame(rows, columns=["cell", "n_train", "fraud", "expected", "p_low", "p_high", "n_test"])
ntests = len(r)
print("cells tested:", ntests, " Bonferroni threshold:", 0.05 / ntests)
print("\nSUSPICIOUSLY LOW fraud (possible fraud->legit flips):")
print(r.sort_values("p_low").head(12).to_string(index=False))
print("\nSUSPICIOUSLY HIGH fraud (possible injected fraud labels):")
print(r.sort_values("p_high").head(12).to_string(index=False))
