"""Sanity check of metric.py: GT vs itself should be 1.0, empty should be 0.0."""
import sys, time
import pandas as pd
sys.path.insert(0, sys.argv[2]); import metric
sol = pd.read_csv(sys.argv[1], dtype={"id": str}).head(int(sys.argv[3])); sol["Usage"] = "Public"
t = time.time(); print("GT vs GT:", metric.score(sol, sol[["id", "curves"]].copy(), "id"), f"{time.time() - t:.1f}s")
print("empty:", metric.score(sol, pd.DataFrame({"id": sol["id"], "curves": "[]"}), "id"))
