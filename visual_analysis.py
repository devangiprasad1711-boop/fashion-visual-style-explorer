"""Shared logic for both apps. Run directly to reproduce the experiments."""
import glob, pathlib
import numpy as np, pandas as pd

def load():
    df = pd.read_csv("metadata.csv")
    feats = {pathlib.Path(f).stem[4:]: np.load(f) for f in sorted(glob.glob("emb_*.npy"))}
    return df, feats

def similar(X, q, k=12, pool=None):
    pool = np.arange(len(X)) if pool is None else np.asarray(pool)
    s = X[pool] @ q
    top = np.argsort(-s)[:k]
    return pool[top], s[top]

def arrange(X, idx, mode, start=None):
    idx = list(idx)
    if mode == "original" or not idx: return idx
    if mode == "random": return list(np.random.default_rng(42).permutation(idx))
    S = X[idx] @ X[idx].T                       # similarity: greedy nearest-neighbour chain
    cur = idx.index(start) if start in idx else 0
    order, used = [cur], np.zeros(len(idx), bool); used[cur] = True
    for _ in range(len(idx)-1):
        cur = int(np.where(used, -np.inf, S[cur]).argmax()); used[cur] = True; order.append(cur)
    return [idx[i] for i in order]

def neighbours(X, sender, k=10):
    S = X @ X.T
    S[sender[:,None] == sender[None,:]] = -np.inf   # skip same uploader (same background)
    return np.argsort(-S, axis=1)[:,:k]

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df, feats = load(); out = pathlib.Path("results"); out.mkdir(exist_ok=True)
    lab = df.category.to_numpy(); cats = df.category.value_counts().index
    scores = {}
    for name,X in feats.items():
        nb = neighbours(X, df.sender_id.to_numpy())
        hit = (lab[nb] == lab[:,None]).mean(1)
        scores[name] = pd.Series(hit).groupby(lab).mean()
        scores[name]["ALL"] = hit.mean()
        M = pd.DataFrame([pd.Series(lab[nb[lab==c]].ravel()).value_counts(normalize=True) for c in cats], index=cats)
        M = M.reindex(columns=cats).fillna(0); M.to_csv(out/f"overlap_{name}.csv")
        plt.figure(figsize=(9,8)); plt.imshow(M, cmap="magma"); plt.colorbar()
        plt.xticks(range(len(cats)), cats, rotation=90); plt.yticks(range(len(cats)), cats)
        plt.title(f"Where do the 10 nearest neighbours fall? ({name})"); plt.tight_layout()
        plt.savefig(out/f"overlap_{name}.png", dpi=150); plt.close()
    pd.DataFrame(scores).round(3).to_csv(out/"precision_at_10.csv")
    pd.crosstab(df.category, df.colour, normalize="index").round(3).to_csv(out/"colour_by_category.csv")
    print("random baseline", round(float((df.category.value_counts(normalize=True)**2).sum()),3))
    print(pd.DataFrame(scores).round(3).to_string())
    print(pd.crosstab(df.category, df.colour, normalize="index").round(2).to_string())
