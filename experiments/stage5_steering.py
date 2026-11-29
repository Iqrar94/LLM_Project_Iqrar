"""Stage 5: is the learned structure USED by the model? Steering and patching on Days (real Llama-3.1-8B, layer 19).

Prompt = "<days prompt>, so tomorrow will be" ; the answer is the next weekday. The layer-19 residual at the DAY token
is edited with an update confined to a fixed m=8-atom support chosen on TRAIN (PCA top-8 / BSF 4 blocks / SAE 8 features
via the refit rule, random 8 directions inside the top-50 PC space, and the unrestricted 'full' update as the reference):
  steering: x' = x + P_S (mu_target - mu_source)         (class-mean difference projected on the support's span)
  patching: x_corrupt' = x_corrupt + P_S (x_clean - x_corrupt)
Metrics on held-out (test) prompts. Patching: logit-difference recovery. Steering: top-1 hit and target-answer prob.
Also 'bsf_rot': concept_manifolds.steering.steer_bsf_block_coordinate rotating the best day block by 2*pi*j/7.
"""
import argparse, json, sys, math
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from experiments.common import load_splits
from experiments.stage3_geometry import train_bsf_cfg, train_sae_cfg, DEV
from experiments.stage3_refit import greedy_refit
from concept_manifolds.steering.manifold_steering import steer_bsf_block_coordinate
from experiments.common import OUT

RES = Path(__file__).resolve().parent / "final_results"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SUFFIX = ", so tomorrow will be"
M = 8


def ortho(V):  # rows -> orthonormal rows spanning the same space
    Q, _ = torch.linalg.qr(V.T.double()); return Q.T.float()


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(data.MODEL_NAME)
    mdl = AutoModelForCausalLM.from_pretrained(data.MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto",
                                               max_memory={0: "9GiB", "cpu": "55GiB"})
    mdl.eval(); return mdl, tok


class Runner:
    def __init__(self, mdl, tok):
        self.m, self.t = mdl, tok; self.state = None
        self.day_ids = [tok.encode(" " + d, add_special_tokens=False) for d in DAYS]
        assert all(len(i) == 1 for i in self.day_ids), self.day_ids
        self.day_ids = [i[0] for i in self.day_ids]
        mdl.model.layers[data.LAYER].register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        if self.state is None: return out
        h = out[0] if isinstance(out, tuple) else out
        pos, delta = self.state
        h = h.clone(); h[:, pos] = h[:, pos] + delta.to(h.device, h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    @torch.no_grad()
    def day_logits(self, prompt, pos, deltas):
        """deltas [B,d] applied at day-token position; returns [B,7] logits over day tokens (float)."""
        enc = self.t([prompt] * len(deltas), return_tensors="pt").to(self.m.device)
        self.state = (pos, deltas); out = self.m(**enc).logits[:, -1].float().cpu(); self.state = None
        return out[:, self.day_ids]


def build_supports(S, mu, seed, s1, s2):
    from experiments.stage3_geometry import CFG
    k, G, b, l0, _ = CFG["days"]
    bsf = train_bsf_cfg(S, "days", mu, s1[f"days|bsf|{seed}"]["best"], seed)
    sae = train_sae_cfg(S, "days", mu, s2[f"days|sae|{seed}"]["best"], seed)
    Xtr = S["train"]; R = (Xtr - mu).to(DEV)
    with torch.no_grad():
        atoms = bsf.atoms().to(DEV)  # [G,b,d]
        Z = (((Xtr.to(DEV) - bsf.b_dec) @ atoms.reshape(G * b, -1).t()).reshape(len(Xtr), G, b)) * bsf.gamma[None, :, None]
        bl = greedy_refit(R, Z, M // b)
        Zs = F.relu(sae.encoder(R))[:, :, None]
        fe = greedy_refit(R, Zs, M)
        dec = sae.decoder.weight.detach()  # [d, width]
    sup = {}
    sup["bsf"] = ortho(atoms[bl].reshape(-1, atoms.shape[-1]).cpu())
    sup["sae"] = ortho(dec[:, fe].T.cpu())
    pcs = torch.linalg.svd((Xtr - mu).double(), full_matrices=False)[2].float()
    sup["pca"] = pcs[:M]
    g = torch.Generator().manual_seed(seed)
    npc = min(50, len(pcs)); sup["random"] = ortho(torch.randn(M, npc, generator=g) @ pcs[:npc])
    return bsf, sae, sup, bl, fe


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123]); a = ap.parse_args()
    s1 = json.loads((RES / "stage1.json").read_text()); s2 = json.loads((RES / "stage2_sae.json").read_text())
    c = torch.load(data.CACHE_DIR / "days.pt", map_location="cpu"); X = c["activations"].float(); prompts = c["prompts"]; labs = c["labels"]
    didx = np.array([l["day_idx"] for l in labs]); time = np.array([l["time"] for l in labs])
    mdl, tok = load_model(); run = Runner(mdl, tok)
    out = {}
    for seed in a.seeds:
        S = load_splits("days", seed); mu = S["train"].mean(0, keepdim=True)
        perm = np.random.default_rng(seed).permutation(len(X)); te = perm[:int(round(0.2 * len(X)))]
        pool = np.random.default_rng(seed + 1000).permutation(perm[len(te):]); nva = max(1, int(round(0.15 * len(pool)))); tr = pool[nva:]
        assert torch.allclose(S["test"], X[te]) and torch.allclose(S["train"], X[tr])
        bsf, sae, sup, bl, fe = build_supports(S, mu, seed, s1, s2)
        cm = torch.stack([X[tr][didx[tr] == d].mean(0) if (didx[tr] == d).any() else torch.full((X.shape[1],), float("nan")) for d in range(7)])
        proj = lambda name, v: (v @ sup[name].T) @ sup[name]
        # best BSF block for rotation = block with highest first-in-greedy-order
        best_blk = bl[0]
        # sign of rotation chosen on TRAIN: the sign for which the +1 shift moves the answer toward day+2 more often
        res = {"steer": {}, "patch": {}, "baseline": []}
        for i in te:
            pos = len(tok(prompts[i])["input_ids"]) - 1; full = prompts[i] + SUFFIX
            assert len(tok(full)["input_ids"]) - len(tok(prompts[i])["input_ids"]) == len(tok(SUFFIX, add_special_tokens=False)["input_ids"])
            d0 = int(didx[i]); lg0 = run.day_logits(full, pos, torch.zeros(1, X.shape[1]))[0]
            res["baseline"].append(int(lg0.argmax() == (d0 + 1) % 7))
            # ---------- steering ----------
            names = ["pca", "bsf", "sae", "random", "full", "bsf_rot+", "bsf_rot-"]; deltas = []; meta = []
            for j in range(1, 7):
                t = (d0 + j) % 7
                if torch.isnan(cm[t]).any() or torch.isnan(cm[d0]).any(): continue
                dm = cm[t] - cm[d0]
                for n in names:
                    if n in sup: dl = proj(n, dm)
                    elif n == "full": dl = dm
                    else:
                        ang = (1 if n.endswith("+") else -1) * 2 * math.pi * j / 7
                        x = X[i][None].to(DEV)
                        with torch.no_grad(): dl = (steer_bsf_block_coordinate(x, bsf, best_blk, ang) - x)[0].cpu()
                    deltas.append(dl); meta.append((n, j, t))
            L = run.day_logits(full, pos, torch.stack(deltas)); P = L.softmax(-1)
            for (n, j, t), p, l in zip(meta, P, L):
                r = res["steer"].setdefault(n, {"hit": [], "pt": [], "shift": []})
                r["hit"].append(int(p.argmax() == (t + 1) % 7)); r["pt"].append(float(p[(t + 1) % 7]))
                r["shift"].append(float((l[(t + 1) % 7] - l[(d0 + 1) % 7]) - (lg0[(t + 1) % 7] - lg0[(d0 + 1) % 7])))
            # ---------- patching: clean = row i, corrupt = same time phrase, other day ----------
            for jx in range(7):
                if jx == d0: continue
                cand = np.flatnonzero((time == time[i]) & (didx == jx))
                if len(cand) == 0: continue
                k_ = cand[0]; cprompt = prompts[k_] + SUFFIX
                clean_ans, corr_ans = (d0 + 1) % 7, (jx + 1) % 7
                dv = X[i] - X[k_]
                dels = torch.stack([torch.zeros_like(dv)] + [proj(n, dv) for n in ("pca", "bsf", "sae", "random")] + [dv])
                Lc = run.day_logits(cprompt, pos, dels); ld = Lc[:, clean_ans] - Lc[:, corr_ans]
                rec = (ld - ld[0]) / (run.day_logits(full, pos, torch.zeros(1, X.shape[1]))[0, clean_ans] - run.day_logits(full, pos, torch.zeros(1, X.shape[1]))[0, corr_ans] - ld[0])
                for n, v in zip(("pca", "bsf", "sae", "random", "full"), rec[1:]):
                    res["patch"].setdefault(n, []).append(float(v))
        out[str(seed)] = {"baseline_acc": float(np.mean(res["baseline"])), "bsf_blocks": [int(b) for b in bl], "sae_feats": [int(f) for f in fe],
                          "steer": {n: {k: float(np.mean(v)) for k, v in r.items()} for n, r in res["steer"].items()},
                          "patch": {n: float(np.mean(v)) for n, v in res["patch"].items()}, "n_test": len(te)}
        print(seed, json.dumps(out[str(seed)]), flush=True)
        (OUT / "stage5_steering.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
