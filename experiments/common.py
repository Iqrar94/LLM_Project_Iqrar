"""Shared harness: splits, the ONE FVE definition, readout, budgets."""
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import data  # noqa: E402

# reruns write here, so the saved results in final_results/ are never overwritten
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# manifold -> (k active dims, BSF groups, BSF block size, BSF L0, label key)
CFG = {"years": (8, 16, 2, 4, "year"), "days": (8, 8, 2, 4, "day_idx"),
       "colors": (9, 16, 3, 3, "hue"), "geography": (9, 16, 3, 3, "latitude"),
       "age": (8, 8, 2, 4, "age"), "formality": (8, 8, 2, 4, "formality"),
       "sent_length": (8, 8, 2, 4, "n_tokens"),
       "temperature": (8, 8, 2, 4, "fahrenheit")}
CURVED = ["years", "days", "colors", "geography"]


def fve(x, x_hat, centre):
    """Held-out FVE around `centre` (always the train-sub mean). x, x_hat, centre: tensors."""
    x, x_hat, centre = x.float(), x_hat.float(), centre.float().reshape(1, -1)
    return 1.0 - ((x - x_hat) ** 2).sum().item() / max(((x - centre) ** 2).sum().item(), 1e-12)


def readout_r2(ytr, yte, ztr, zte, alpha=1.0):
    pred = Ridge(alpha=alpha).fit(ztr, ytr).predict(zte)
    return 1.0 - float(((yte - pred) ** 2).sum() / max(((yte - yte.mean()) ** 2).sum(), 1e-12))


def load_splits(man, seed, val_frac=0.15):
    """Return dict(train, val, test: tensors; *_y: label arrays). train excludes val."""
    key = CFG[man][4]
    if man == "temperature":  # held-out template 4 is the test set
        c = torch.load(data.CACHE_DIR / "temperature_multi_template.pt", map_location="cpu")
        X, L = c["activations"].float(), c["labels"]
        t = np.array([l["template_id"] for l in L])
        pool, te = np.flatnonzero(t < 4), np.flatnonzero(t == 4)
    else:
        c = torch.load(data.CACHE_DIR / f"{man}.pt", map_location="cpu")
        X, L = c["activations"].float(), c["labels"]
        perm = np.random.default_rng(seed).permutation(len(X))
        n_te = int(round(0.2 * len(X)))
        te, pool = perm[:n_te], perm[n_te:]
    rng = np.random.default_rng(seed + 1000)
    pool = rng.permutation(pool)
    n_val = max(1, int(round(val_frac * len(pool))))
    va, tr = pool[:n_val], pool[n_val:]
    y = lambda idx: np.array([float(L[i][key]) for i in idx])
    return {"train": X[tr], "val": X[va], "test": X[te],
            "train_y": y(tr), "val_y": y(va), "test_y": y(te)}


def pca_dirs(train, mu, n):
    """Top-n principal directions [n_eff, d] of centred train rows (n_eff = min(n, rank))."""
    import torch
    V = torch.linalg.svd((train - mu).double(), full_matrices=False)[2].float()
    return V[:n]
