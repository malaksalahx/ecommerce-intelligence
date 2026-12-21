"""Model-agnostic permutation Shapley values (same estimator family as shap.PermutationExplainer).

phi_j(x) = average over random feature orderings of  v(S u {j}) - v(S),  where
v(S) = mean over a background sample of f(x_S, background_rest).
Antithetic (reversed) orderings are used. Efficiency holds exactly:  base + sum(phi) = f(x).
"""
import numpy as np, pandas as pd

def perm_shap(predict, X, background, n_pairs=6, seed=42, max_rows=60000):
    cols = list(X.columns); M = len(cols); B = len(background)
    dtypes = X.dtypes.to_dict()
    bg = background.to_numpy(dtype=object)
    Xv = X.to_numpy(dtype=object)
    base = float(np.mean(predict(background)))            # v(empty set)
    fx = np.asarray(predict(X), dtype=float)              # v(full set) = f(x)
    rng = np.random.default_rng(seed)
    phi = np.zeros((len(X), M)); n_orders = 2 * n_pairs
    # orderings are shared across the instances of a call (cheaper, still unbiased per instance)
    perms = [rng.permutation(M) for _ in range(n_pairs)]
    orders = [p for p in perms] + [p[::-1] for p in perms]
    # mask[o, k] = features already taken from x after k steps (k = 1..M-1)
    masks = np.zeros((n_orders, M - 1, M), dtype=bool)
    for o, p in enumerate(orders):
        for k in range(1, M):
            masks[o, k - 1, p[:k]] = True
    per_inst = n_orders * (M - 1) * B
    chunk = max(1, max_rows // per_inst)
    for s in range(0, len(X), chunk):
        xs = Xv[s:s + chunk]; n = len(xs)
        # (n, orders, steps, B, M)
        hyb = np.where(masks[None, :, :, None, :], xs[:, None, None, None, :], bg[None, None, None, :, :])
        flat = pd.DataFrame(hyb.reshape(-1, M), columns=cols).astype(dtypes)
        v = np.asarray(predict(flat), dtype=float).reshape(n, n_orders, M - 1, B).mean(axis=3)
        for i in range(n):
            vi = fx[s + i]
            for o, p in enumerate(orders):
                seq = np.concatenate([[base], v[i, o], [vi]])
                d = np.diff(seq)                      # contribution of the k-th feature added
                phi[s + i, p] += d
    phi /= n_orders
    return phi, base, fx
