"""Validate submission CSVs against the competition rules. Usage: python check_sub.py <data_dir> <csv>..."""
import sys
import numpy as np, pandas as pd

data, files = sys.argv[1], sys.argv[2:]
sample = pd.read_csv(f"{data}/sample_submission.csv")
ok_all = True
for f in files:
    s = pd.read_csv(f)
    p = pd.to_numeric(s.get("fraud_prob"), errors="coerce") if "fraud_prob" in s else None
    checks = {
        "columns == record_id,fraud_prob": list(s.columns) == ["record_id", "fraud_prob"],
        "rows == sample (20026)": len(s) == len(sample),
        "record_id same order as sample": s["record_id"].equals(sample["record_id"]),
        "no duplicate record_id": not s["record_id"].duplicated().any(),
        "fraud_prob numeric, no NaN/null": p is not None and p.notna().all(),
        "fraud_prob finite (no inf)": p is not None and np.isfinite(p).all(),
        "fraud_prob within [0, 1]": p is not None and p.between(0, 1).all(),
        "not constant (rankable)": p is not None and p.nunique() > 1000,
    }
    bad = [k for k, v in checks.items() if not v]
    ok_all &= not bad
    print(f"{'PASS' if not bad else 'FAIL'} {f}  min={p.min():.4f} max={p.max():.4f} unique={p.nunique()}"
          + ("" if not bad else f"  failed: {bad}"))
sys.exit(0 if ok_all else 1)
