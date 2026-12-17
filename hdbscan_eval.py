"""HDBSCAN on the same held-out test set as the baselines, plus failure inspection.
Clusters and cluster labels come from training rows only. Each test row joins the
cluster of its nearest training row (Hamming). Run split_and_reduce.py first."""
import time
import numpy as np
import pandas as pd
import hdbscan
from sklearn.neighbors import NearestNeighbors

def run(name, target, min_cluster_size=100):
    tr = pd.read_csv(f"data/mushroom_{name}_train.csv")
    te = pd.read_csv(f"data/mushroom_{name}_test.csv")
    cats = {c: sorted(tr[c].astype(str).unique()) for c in tr.columns if c != target}
    encode = lambda d: np.column_stack(
        [pd.Categorical(d[c].astype(str), categories=v).codes for c, v in cats.items()]).astype(float)
    A, B = encode(tr), encode(te)

    start = time.time()
    labels = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=3,
                             metric="hamming").fit_predict(A)
    nn = NearestNeighbors(n_neighbors=1, metric="hamming").fit(A)
    majority = tr.assign(c=labels).groupby("c")[target].agg(lambda x: x.mode()[0])
    fit_time = time.time() - start

    start = time.time()
    cluster = labels[nn.kneighbors(B)[1][:, 0]]   # -1 = noise
    pred = majority.loc[cluster].to_numpy()
    pred_time = time.time() - start

    res = te.assign(cluster=cluster, predicted=pred, correct=pred == te[target])
    print(f"\n=== {target}, min_cluster_size={min_cluster_size} ===")
    print(f"test accuracy {res.correct.mean():.4f} | clusters {labels.max() + 1} | "
          f"train {fit_time:.2f}s | predict {pred_time:.2f}s")
    return res

for name in ["poisonous", "habitat"]:
    res = run(name, name)
    table = res.groupby("cluster").correct.agg(["size", "mean"]).sort_values("mean")
    print("\nTest accuracy by cluster (-1 = noise):\n", table.round(3))
    print("\nThree misclassified mushrooms:\n", res[~res.correct].head(3).T)

print("\nSensitivity to min_cluster_size (illustration only, not used for tuning)")
for name in ["poisonous", "habitat"]:
    for size in [10, 50, 200]:
        run(name, name, size)
