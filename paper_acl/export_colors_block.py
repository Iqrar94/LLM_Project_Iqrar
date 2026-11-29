"""Export the held-out points behind Figure 2(b,c): the Colors block and SAE features chosen in tuning_coords.json.

Retrains the seed-42 models with their validation-selected configs and reproduces the stored kNN readout as a check.
Run from the repository root:  python paper_acl/export_colors_block.py
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiments.common import CFG, load_splits
from experiments.stage3_geometry import train_bsf_cfg, train_sae_cfg, DEV

RES = HERE.parent / "experiments" / "final_results"
load = lambda f: json.loads((RES / f).read_text())
s1, s2, ref = load("stage1.json"), load("stage2_sae.json"), load("tuning_coords.json")["colors"]
_, G, b, _, _ = CFG["colors"]
S = load_splits("colors", 42); mu = S["train"].mean(0, keepdim=True)
m = train_bsf_cfg(S, "colors", mu, s1["colors|bsf|42"]["best"], 42)
sae = train_sae_cfg(S, "colors", mu, s2["colors|sae|42"]["best"], 42)
with torch.no_grad():
    atoms = m.atoms().to(DEV)
    bc = lambda x: (((x.to(DEV) - m.b_dec) @ atoms.reshape(G * b, -1).t()).reshape(len(x), G, b)
                    * m.gamma[None, :, None]).cpu().numpy()[:, ref["bsf_block"]]
    sa = lambda x: F.relu(sae.encoder((x - mu).to(DEV))).cpu().numpy()[:, ref["sae_feats"]]
    Btr, Bte, Ate = bc(S["train"]), bc(S["test"]), sa(S["test"])
Y = lambda h: np.stack([np.cos(2 * np.pi * h), np.sin(2 * np.pi * h)], 1)
pred = KNeighborsRegressor(n_neighbors=10).fit(Btr, Y(S["train_y"])).predict(Bte)
yt = Y(S["test_y"])
r2 = 1 - ((yt - pred) ** 2).sum() / ((yt - yt.mean(0)) ** 2).sum()
print(f"kNN R2 block coords: {r2:.3f} (stored {ref['bsf_coords_knn_ridge'][0]:.3f})")
(HERE / "figdata").mkdir(exist_ok=True)
(HERE.parent / "outputs" / "colors_block.json").write_text(json.dumps({
    "hue": S["test_y"].tolist(), "bsf": PCA(2).fit(Btr).transform(Bte).tolist(), "sae": Ate[:, :2].tolist(),
    "knn_r2": float(r2), "sae_feats": ref["sae_feats"][:2], "block": ref["bsf_block"]}))
