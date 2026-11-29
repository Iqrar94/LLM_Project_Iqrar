"""Stage 5b: fairer causal test of BSF vs SAE vs PCA supports on Days and Colors (Llama-3.1-8B, layer 19).

Tasks (next-token): Days = "<days prompt>, so tomorrow will be" (class d -> answer = weekday d+1);
Colors = "The hex code #xxxxxx is for the color" (class = hue sector -> answer = colour word). Edit position = last
token of the base prompt, at layer 19. Supports have the same atom budget k per method (Days 8, Colors 9):
  refit  = reconstruction-selected on train (as in 8.17)
  causal = top units by single-unit causal effect on TRAIN prompts (same score & budget for every method)
Edits (source class s -> target class t, class-mean codes from train rows):
  shift   : code + (mean_t - mean_s)        replace : code <- mean_t       (both for PCA coords, BSF blocks, SAE features)
  angular : BSF only, block code <- |z| * mean_t/|mean_t|  (non-linear, keeps the sample's own block norm)
Patching: replace the support's codes with the clean prompt's codes inside the corrupt run.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from experiments.common import CFG, load_splits
from experiments.stage3_geometry import train_bsf_cfg, train_sae_cfg, DEV
from experiments.stage3_refit import greedy_refit
from experiments.stage5_steering import load_model
from experiments.common import OUT

RES = Path(__file__).resolve().parent / "final_results"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
AGE = ["Child", "Adult", "Senior"]
CENT = ["nineteenth", "twentieth"]
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink"]
NPC = 20


def sector(h):
    if h < 0.03 or h >= 0.96: return 0
    if h < 0.10: return 1
    if h < 0.20: return 2
    if h < 0.45: return 3
    if 0.55 <= h < 0.72: return 4
    if 0.72 <= h < 0.85: return 5
    if 0.85 <= h < 0.96: return 6
    return -1


class Runner:
    def __init__(self, mdl, tok):
        self.m, self.t, self.state = mdl, tok, None
        mdl.model.layers[data.LAYER].register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        if self.state is None: return out
        h = out[0] if isinstance(out, tuple) else out
        pos, delta = self.state; h = h.clone(); h[:, pos] = h[:, pos] + delta.to(h.device, h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    @torch.no_grad()
    def logits(self, prompt, pos, deltas, ids):
        if isinstance(prompt, tuple):
            inp = self.t(prompt[0])["input_ids"] + self.t(prompt[1], add_special_tokens=False)["input_ids"]
            enc = {"input_ids": torch.tensor([inp] * len(deltas)), "attention_mask": torch.ones(len(deltas), len(inp), dtype=torch.long)}
            enc = {k: v.to(self.m.device) for k, v in enc.items()}
        else:
            enc = self.t([prompt] * len(deltas), return_tensors="pt").to(self.m.device)
        self.state = (pos, deltas); o = self.m(**enc).logits[:, -1].float().cpu(); self.state = None
        return o[:, ids]


class Task:
    def __init__(self, name, tok):
        self.name = name; self.tup = False
        c = torch.load(data.CACHE_DIR / f"{name}.pt", map_location="cpu"); self.X = c["activations"].float(); self.prompts = c["prompts"]
        if name == "days":
            self.cls = np.array([l["day_idx"] for l in c["labels"]]); self.suffix = ", so tomorrow will be"; words = DAYS
            self.ans = [(d + 1) % 7 for d in range(7)]; self.k = 8; self.n_eval = 11 if False else 11
        elif name == "age":
            a = np.array([l["age"] for l in c["labels"]]); self.cls = np.where(a < 13, 0, np.where((a >= 20) & (a < 65), 1, np.where(a >= 65, 2, -1)))
            self.suffix = "Life stage (child, teen, adult or senior):"; words = AGE; self.ans = [0, 1, 2]; self.k = 8; self.n_eval = 40; self.tup = True
        elif name == "years":
            self.cls = np.array([int(l["year"] >= 1900) for l in c["labels"]]); self.suffix = ", which is in the"; words = CENT
            self.ans = [0, 1]; self.k = 8; self.n_eval = 40
        else:
            self.cls = np.array([sector(l["hue"]) for l in c["labels"]]); self.suffix = ""; words = COLORS
            self.ans = list(range(7)); self.k = 9; self.n_eval = 40
        ids = [tok.encode(" " + w, add_special_tokens=False) for w in words]; assert all(len(i) == 1 for i in ids)
        self.ids = [i[0] for i in ids]; self.nc = len(words)
        self.full = (lambda p: (p, self.suffix)) if self.tup else (lambda p: p + self.suffix)
        self.pos = lambda p: len(tok(p)["input_ids"]) - 1


def split_idx(N, seed):
    perm = np.random.default_rng(seed).permutation(N); te = perm[:int(round(0.2 * N))]
    pool = np.random.default_rng(seed + 1000).permutation(perm[len(te):]); nva = max(1, int(round(0.15 * len(pool)))); return pool[nva:], te


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tasks", nargs="+", default=["days", "colors"]); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--v2", action="store_true"); ap.add_argument("--out", type=Path, default=OUT / "stage5b_causal.json"); a = ap.parse_args()
    s1 = json.loads((RES / "stage1.json").read_text()); s2 = json.loads((RES / "stage2_sae.json").read_text())
    if a.v2:  # Stage 6 models (PCA-init option available to both methods)
        s1 = {k.replace("|bsf2|", "|bsf|"): v for k, v in json.loads((RES / "stage6_bsf2.json").read_text()).items()}
        s2 = {k.replace("|sae2|", "|sae|"): v for k, v in json.loads((RES / "stage6_sae2.json").read_text()).items()}
    mdl, tok = load_model(); run = Runner(mdl, tok); out = json.loads(a.out.read_text()) if a.out.exists() else {}
    for tname in a.tasks:
        T = Task(tname, tok); k = T.k; _, G, b, l0, _ = CFG[tname]
        for seed in a.seeds:
            key = f"{tname}|{seed}"
            if key in out: continue
            rng = np.random.default_rng(seed); S = load_splits(tname, seed); mu = S["train"].mean(0, keepdim=True)
            tr, te = split_idx(len(T.X), seed); assert torch.allclose(S["train"], T.X[tr]) and torch.allclose(S["test"], T.X[te])
            bsf = train_bsf_cfg(S, tname, mu, s1[f"{tname}|bsf|{seed}"]["best"], seed); sae = train_sae_cfg(S, tname, mu, s2[f"{tname}|sae|{seed}"]["best"], seed)
            with torch.no_grad():
                atoms = bsf.atoms().detach().cpu(); gam = bsf.gamma.detach().cpu(); bd = bsf.b_dec.detach().cpu(); dec = sae.decoder.weight.detach().cpu()
                bsf_c = lambda x: ((x - bd) @ atoms.reshape(G * b, -1).t()).reshape(len(x), G, b) * gam[None, :, None]
                sae_c = lambda x: F.relu(sae.encoder((x - mu).to(DEV))).cpu()
            pcs = torch.linalg.svd((S["train"] - mu).double(), full_matrices=False)[2].float()[:NPC]; pca_c = lambda x: (x - mu) @ pcs.T
            codes = {"bsf": bsf_c, "sae": sae_c, "pca": pca_c}
            Xtr, ctr = T.X[tr], T.cls[tr]; M = {}
            for n, f in codes.items():
                Ztr = f(Xtr); M[n] = [Ztr[ctr == c].mean(0) if (ctr == c).sum() >= 3 else None for c in range(T.nc)]
            M["raw"] = [Xtr[ctr == c].mean(0) if (ctr == c).sum() >= 3 else None for c in range(T.nc)]
            have = [c for c in range(T.nc) if M["raw"][c] is not None]
            # ---- supports ----
            R = (Xtr - mu).to(DEV); sup = {"refit": {}, "causal": {}}
            with torch.no_grad():
                Zb = bsf_c(Xtr).to(DEV); sup["refit"]["bsf"] = [int(u) for u in greedy_refit(R, Zb, k // b)]
                Zs = sae_c(Xtr).to(DEV)[:, :, None]; sup["refit"]["sae"] = [int(u) for u in greedy_refit(R, Zs, k)]
            sup["refit"]["pca"] = list(range(k))
            pool = {"bsf": G, "sae": dec.shape[1], "pca": NPC}; budget = {"bsf": k // b, "sae": k, "pca": k}
            gp = torch.Generator().manual_seed(seed); Rb = F.normalize(torch.randn(k, NPC, generator=gp), dim=1); Rb = (torch.linalg.qr(Rb.T)[0].T) @ pcs

            def delta(meth, units, edit, z, s, t, zraw=None):
                if meth == "bsf":
                    zs_, zt_ = M["bsf"][s], M["bsf"][t]; u = units
                    new = {"shift": z[u] + zt_[u] - zs_[u], "replace": zt_[u],
                           "angular": z[u].norm(dim=1, keepdim=True) * zt_[u] / zt_[u].norm(dim=1, keepdim=True).clamp_min(1e-8)}[edit]
                    return torch.einsum("gb,gbd->d", (new - z[u]) / gam[u][:, None], atoms[u])
                if meth == "sae":
                    zs_, zt_ = M["sae"][s], M["sae"][t]; u = units
                    new = {"shift": F.relu(z[u] + zt_[u] - zs_[u]), "replace": zt_[u]}[edit]
                    return (new - z[u]) @ dec[:, u].T
                zs_, zt_ = M["pca"][s], M["pca"][t]; u = units
                new = {"shift": z[u] + zt_[u] - zs_[u], "replace": zt_[u]}[edit]
                return (new - z[u]) @ pcs[u]

            # ---- causal selection on TRAIN prompts ----
            tr_ok = [i for i in tr if T.cls[i] in have]; sel = rng.choice(tr_ok, size=min(4 if a.smoke else 12, len(tr_ok)), replace=False)
            score = {n: np.zeros(pool[n]) for n in codes}; cnt = 0
            for i in sel:
                s = int(T.cls[i]); tg = rng.choice([c for c in have if c != s], size=min(2, len(have) - 1), replace=False); x = T.X[i][None]; zc = {n: f(x)[0] for n, f in codes.items()}
                base = T.full(T.prompts[i]); pos = T.pos(T.prompts[i])
                for t in tg:
                    dl = [torch.zeros(T.X.shape[1])]; lab = [None]
                    for n in codes:
                        for u in range(pool[n]):
                            dl.append(delta(n, [u], "shift", zc[n], s, int(t))); lab.append((n, u))
                    L = run.logits(base, pos, torch.stack(dl), T.ids); eff = (L[:, T.ans[int(t)]] - L[:, T.ans[s]]) - (L[0, T.ans[int(t)]] - L[0, T.ans[s]])
                    for (n, u), e in zip(lab[1:], eff[1:]): score[n][u] += float(e)
                    cnt += 1
            for n in codes: sup["causal"][n] = [int(u) for u in np.argsort(-score[n])[:budget[n]]]
            # ---- eval prompts: eligible test rows (unedited top-1 == own answer) ----
            cand = [i for i in te if T.cls[i] in have]; rng.shuffle(cand); elig = []; n_try = 0
            for i in cand:
                if len(elig) >= (3 if a.smoke else T.n_eval) or n_try >= 120: break
                n_try += 1; L = run.logits(T.full(T.prompts[i]), T.pos(T.prompts[i]), torch.zeros(1, T.X.shape[1]), T.ids)[0]
                if int(L.argmax()) == T.ans[int(T.cls[i])]: elig.append(i)
            elig_rate = len(elig) / max(n_try, 1)
            cfgs = [("full", "shift"), ("full", "replace"), ("random", "shift")]
            for st in ("refit", "causal"):
                for n in ("pca", "sae", "bsf"):
                    for e in ("shift", "replace"): cfgs.append((f"{n}_{st}", e))
                cfgs.append((f"bsf_{st}", "angular"))
            steer = {c: {"hit": [], "pt": []} for c in cfgs}
            for i in elig:
                s = int(T.cls[i]); x = T.X[i][None]; zc = {n: f(x)[0] for n, f in codes.items()}; dl = []; meta = []
                for t in have:
                    if t == s: continue
                    for (nm, e) in cfgs:
                        if nm == "full": d = (M["raw"][t] - M["raw"][s]) if e == "shift" else (M["raw"][t] - T.X[i])
                        elif nm == "random": d = ((M["raw"][t] - M["raw"][s]) @ Rb.T) @ Rb
                        else:
                            n, st = nm.split("_"); d = delta(n, sup[st][n], e, zc[n], s, t)
                        dl.append(d); meta.append((nm, e, t))
                L = run.logits(T.full(T.prompts[i]), T.pos(T.prompts[i]), torch.stack(dl), T.ids).softmax(-1)
                for (nm, e, t), p in zip(meta, L):
                    steer[(nm, e)]["hit"].append(int(p.argmax() == T.ans[t])); steer[(nm, e)]["pt"].append(float(p[T.ans[t]]))
            # ---- patching: replace the support's codes with the clean prompt's codes in the corrupt run ----
            patch = {}
            pcfg = [("random",), ("full",)] + [(f"{n}_{st}",) for st in ("refit", "causal") for n in ("pca", "sae", "bsf")]
            for i in elig:
                s = int(T.cls[i]); others = [j for j in elig if T.cls[j] != s]
                for j in (rng.choice(others, size=min(2, len(others)), replace=False) if others else []):
                    sc = int(T.cls[j]); xc, xk = T.X[i][None], T.X[j][None]; zc = {n: f(xc)[0] for n, f in codes.items()}; zk = {n: f(xk)[0] for n, f in codes.items()}
                    dl = [torch.zeros(T.X.shape[1])]; nm_list = [None]
                    for (nm,) in pcfg:
                        if nm == "full": d = T.X[i] - T.X[j]
                        elif nm == "random": d = ((T.X[i] - T.X[j]) @ Rb.T) @ Rb
                        else:
                            n, st = nm.split("_"); u = sup[st][n]
                            if n == "bsf": d = torch.einsum("gb,gbd->d", (zc[n][u] - zk[n][u]) / gam[u][:, None], atoms[u])
                            elif n == "sae": d = (zc[n][u] - zk[n][u]) @ dec[:, u].T
                            else: d = (zc[n][u] - zk[n][u]) @ pcs[u]
                        dl.append(d); nm_list.append(nm)
                    L = run.logits(T.full(T.prompts[j]), T.pos(T.prompts[j]), torch.stack(dl), T.ids); ld = L[:, T.ans[s]] - L[:, T.ans[sc]]
                    Lc = run.logits(T.full(T.prompts[i]), T.pos(T.prompts[i]), torch.zeros(1, T.X.shape[1]), T.ids)[0]; ldc = Lc[T.ans[s]] - Lc[T.ans[sc]]
                    for nm, v in zip(nm_list[1:], ld[1:]): patch.setdefault(nm, []).append(float((v - ld[0]) / (ldc - ld[0] + 1e-9)))
            out[key] = {"n_eval": len(elig), "elig_rate": elig_rate, "supports": sup,
                        "steer": {f"{nm}|{e}": {m: float(np.mean(v)) for m, v in r.items()} for (nm, e), r in steer.items()},
                        "patch": {n: float(np.mean(v)) for n, v in patch.items()}, "n_patch": int(len(patch.get("full", [])))}
            print(key, json.dumps(out[key]), flush=True); a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
