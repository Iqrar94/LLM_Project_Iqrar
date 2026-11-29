"""Stage 2: TopK SAE with the same tuning budget (4 configs, val-selected) on Stage-1 splits.
SAE width = BSF dictionary size (G*b, min 16); top_k = k active dims. BSF numbers come from Stage 1
(same splits, same val protocol) so comparisons are paired."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from saes import BatchTopKSAE
from experiments.common import CFG, fve, readout_r2, load_splits

DEV = data.DEVICE


def run_sae(S, k, mu, width, lr, steps, seed, init="random"):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    c = lambda x: (x - mu).to(DEV)
    ctr = c(S["train"])
    m = BatchTopKSAE(data.D_MODEL, width, k, device=DEV)
    with torch.no_grad():
        m.decoder.bias.zero_(); w = F.normalize(torch.randn(width, data.D_MODEL, device=DEV), dim=1)
        if init == "pca":
            from experiments.common import pca_dirs
            V = F.normalize(pca_dirs(S["train"], mu, width).to(DEV), dim=1); w[:len(V)] = V
        m.encoder.weight.copy_(w); m.decoder.weight.copy_(w.T); m.encoder.bias.zero_()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(steps):
        b = ctr[torch.randint(len(ctr), (min(32, len(ctr)),))]
        loss = F.mse_loss(m(b)[0], b); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            m.decoder.weight.div_(m.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8))
    m.eval()
    with torch.no_grad():
        f = lambda x: fve(x, m.decode(m.encode(c(x))).cpu() + mu, mu)
        z = lambda x: m.encode(c(x)).cpu().numpy()
        return {"val": f(S["val"]), "test": f(S["test"]), "train": f(S["train"]),
                "r2": readout_r2(S["train_y"], S["test_y"], z(S["train"]), z(S["test"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifolds", nargs="+", default=list(CFG))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--v2", action="store_true")
    a = ap.parse_args(); res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for man in a.manifolds:
        k, G, b, _, _ = CFG[man]; width = max(16, G * b)
        for sd in a.seeds:
            tag = "sae2" if a.v2 else "sae"
            if f"{man}|{tag}|{sd}" in res: continue
            S = load_splits(man, sd); mu = S["train"].mean(0, keepdim=True); t0 = time.time(); cfgs = {}
            if a.v2:
                for init in ("random", "pca"):
                    for lr in (5e-4, 2e-3):
                        cfgs[f"init={init},lr={lr},steps=4000"] = run_sae(S, k, mu, width, lr, 4000, sd, init)
            else:
                for lr in (5e-4, 2e-3):
                    for steps in (1200, 4000):
                        cfgs[f"lr={lr},steps={steps}"] = run_sae(S, k, mu, width, lr, steps, sd)
            best = max(cfgs, key=lambda n: cfgs[n]["val"])
            res[f"{man}|{tag}|{sd}"] = {"best": best, **{x: cfgs[best][x] for x in ("val", "test", "train", "r2")},
                                      "width": width, "all": cfgs}
            print(f"{man:12s} {tag} seed={sd:3d} w={width} best[{best}] val {cfgs[best]['val']:.4f} "
                  f"TEST {cfgs[best]['test']:.4f} r2 {cfgs[best]['r2']:.3f} ({time.time()-t0:.0f}s)", flush=True)
            a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
