"""Stage 9: is concept geometry stable across contexts? (see EXPERIMENT_PROTOCOL.md, Stage 9)."""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from experiments.common import CFG, fve, readout_r2, pca_dirs
from experiments.bsf_variants import select_and_score
from experiments.stage3_refit import greedy_refit, refit_fve

SETS = {"temperature": ("temperature_multi_template", "fahrenheit", "template_id", 3),
        "days": ("days", "day_idx", "time_idx", 4)}


def load(name):
    f, ck, xk, m = SETS[name]
    c = torch.load(data.CACHE_DIR / f"{f}.pt", map_location="cpu", weights_only=False)
    L = c["labels"]
    return c["activations"].float(), np.array([float(l[ck]) for l in L]), np.array([int(l[xk]) for l in L]), m


def targets(name, y):
    if name == "days":
        a = 2 * math.pi * y / 7
        return [np.cos(a), np.sin(a)]
    return [y]


# ---------------- 9a: geometry ----------------
def geometry(X, y, ctx, m):
    Xd = X.double(); mu = Xd.mean(0)
    cs, vs = np.unique(ctx), np.unique(y)
    cm = {c: Xd[ctx == c].mean(0) for c in cs}
    vm = {v: Xd[y == v].mean(0) for v in vs}
    tot = float(((Xd - mu) ** 2).sum())
    ctx_ss = sum(float(((cm[c] - mu) ** 2).sum()) * (ctx == c).sum() for c in cs)
    con_ss = sum(float(((vm[v] - mu) ** 2).sum()) * (y == v).sum() for v in vs)
    cell = torch.stack([Xd[(ctx == c) & (y == v)].mean(0) for c, v in zip(ctx, y)])  # one row per sample
    add = torch.stack([cm[c] + vm[v] - mu for c, v in zip(ctx, y)])
    inter_ss = float(((cell - add) ** 2).sum())
    resid_ss = float(((Xd - cell) ** 2).sum())
    sub, pr = {}, {}
    for c in cs:
        R = Xd[ctx == c] - cm[c]
        s = torch.linalg.svdvals(R) ** 2
        pr[int(c)] = float(s.sum() ** 2 / (s ** 2).sum())
        sub[int(c)] = torch.linalg.svd(R, full_matrices=False)[2][:m]
    sim = {f"{a}-{b}": float((torch.linalg.svdvals(sub[a] @ sub[b].T) ** 2).mean())
           for a in sub for b in sub if a < b}
    mean_sim = {c: float(np.mean([v for k, v in sim.items() if str(c) in k.split("-")])) for c in sub}
    return {"share_context": ctx_ss / tot, "share_concept": con_ss / tot, "share_interaction": inter_ss / tot,
            "share_within_cell": resid_ss / tot, "concept_invariance": con_ss / (con_ss + inter_ss),
            "participation_ratio": pr, "pair_similarity": sim, "mean_similarity": mean_sim}


# ---------------- 9b: leave one context out ----------------
def codes(meth, model, x, mu, dev):
    """(active codes [N,U,b], fixed-support codes [N,U,b], active mask [N,U])."""
    with torch.no_grad():
        if meth == "sae":
            xc = (x - mu).to(dev)
            pre = F.relu(model.encoder(xc)); z = model.encode(xc)
            return z[:, :, None].cpu(), pre[:, :, None].cpu(), (z > 0).cpu()
        G, b = model.n_groups, model.group_size
        proj = ((x.to(dev) - model.b_dec) @ model.decoder_atoms().t()).reshape(len(x), G, b) * model.gamma[None, :, None]
        z = model.encode(x.to(dev))
        return z.cpu(), proj.cpu(), (z.norm(dim=-1) > 0).cpu()


def jaccard(act_te, act_tr, y_te, y_tr):
    out = []
    for i in range(len(act_te)):
        rows = act_tr[y_tr == y_te[i]]
        if len(rows) == 0: continue
        a = act_te[i][None]
        out.append(float(((a & rows).sum(1).float() / (a | rows).sum(1).clamp_min(1).float()).mean()))
    return float(np.mean(out))


def fold(name, X, y, ctx, held, meth, seed, dev, steps):
    k, G, b, _, _ = CFG[name]
    pool = np.flatnonzero(ctx != held); te = np.flatnonzero(ctx == held)
    rng = np.random.default_rng(1000 + held)
    pool = rng.permutation(pool); n_val = int(round(0.15 * len(pool)))
    va, tr = pool[:n_val], pool[n_val:]
    S = {"train": X[tr], "val": X[va], "test": X[te]}
    mu = S["train"].mean(0, keepdim=True)
    T = lambda idx: targets(name, y[idx])
    r2 = lambda ztr, zte: float(np.mean([readout_r2(a, c, ztr, zte) for a, c in zip(T(tr), T(te))]))
    if meth == "pca":
        V = pca_dirs(S["train"], mu, k)
        rec = lambda x: (x - mu) @ V.T @ V + mu
        e = lambda x: ((x - mu) @ V.T).numpy()
        f_te = fve(S["test"], rec(S["test"]), mu)
        return {"best": "-", "val": fve(S["val"], rec(S["val"]), mu), "test": f_te, "fixed": f_te,
                "readout": r2(e(S["train"]), e(S["test"])), "jaccard": None}
    best, val, model, rec = select_and_score(meth, S, mu, n_atoms=max(16, G * b), b=b, k=k, steps=steps,
                                             batch=32, seed=seed, device=dev)
    ztr, ftr, atr = codes(meth, model, S["train"], mu, dev)
    zte, fte, ate = codes(meth, model, S["test"], mu, dev)
    Rtr = (S["train"] - mu).to(dev)
    units = greedy_refit(Rtr, ftr.to(dev), k // ftr.shape[2])
    return {"best": best, "val": val[best], "test": fve(S["test"], rec(S["test"]), mu),
            "fixed": refit_fve(ftr.to(dev), fte.to(dev), Rtr, units, S["test"], mu),
            "readout": r2(ztr.reshape(len(tr), -1).numpy(), zte.reshape(len(te), -1).numpy()),
            "jaccard": jaccard(ate, atr, y[te], y[tr])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--methods", nargs="+", default=["pca", "sae", "global"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--device", default=data.DEVICE)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for name in a.sets:
        X, y, ctx, m = load(name)
        if f"{name}|geometry" not in res:
            res[f"{name}|geometry"] = geometry(X, y, ctx, m)
            g = res[f"{name}|geometry"]
            print(name, {k: round(v, 3) for k, v in g.items() if isinstance(v, float)}, flush=True)
            a.out.write_text(json.dumps(res, indent=1))
        for seed in a.seeds:
            for held in np.unique(ctx):
                for meth in a.methods:
                    key = f"{name}|{meth}|{held}|{seed}"
                    if key in res or (meth == "pca" and seed != a.seeds[0]): continue
                    t0 = time.time()
                    res[key] = fold(name, X, y, ctx, int(held), meth, seed, a.device, a.steps)
                    r = res[key]
                    print(f"{key:26s} val {r['val']:.3f} test {r['test']:.3f} fixed {r['fixed']:.3f} "
                          f"readout {r['readout']:.3f} jacc {r['jaccard']} ({time.time() - t0:.0f}s)", flush=True)
                    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
