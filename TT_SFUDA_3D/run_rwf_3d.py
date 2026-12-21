"""Reliability-weighted fusion (RWF) of the two AMB branches, label-free. Adds files only.

Reuses run_amb_3d.py (Stage I cache, Stage II branches). New here:
  * reliability r_b(case) of every branch = mean over 8 photometric perturbations of the whole-tumour IoU between the
    clean prediction and the perturbed prediction (the ARS score of the 2D paper, Eq. 1-2, on the adapted branch).
    The 8 perturbations are applied in unit intensity range u=(x-bg)/(max-bg) on brain voxels only:
    Gaussian noise sigma 0.02 / 0.04, gamma 0.9 / 1.1, brightness -0.05 / +0.05, contrast x0.9 / x1.1 (around the brain mean).
  * three fusion rules, all parameter-free and fixed in advance:
      mean     : (p_nc + p_clahe) / 2                       (the AMB rule)
      weighted : w*p_nc + (1-w)*p_clahe, w = r_nc/(r_nc+r_clahe)
      select   : the branch with the larger r for that case (ties -> nc)
  * the trained branch weights are saved (--weights_dir) so they never have to be retrained.
Labels are used ONLY to report Dice and for the post-hoc audit (does reliability track accuracy per case?).

Example:
  python run_rwf_3d.py --cfg unet_flair --data_dir /kaggle/working/data/train/all --train_dir /kaggle/working/ckpts \
      --seeds 1 --out_json res/rwf_unet_flair.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

import run_amb_3d as A
from brats_data.appearance import PairEvalData
from utils import Parser

L, T = A.L, A.T
METHODS = ("nc", "clahe", "mean", "weighted", "select")
NOISE, GAMMA, BRIGHT, CONTRAST = (0.02, 0.04), (0.9, 1.1), (-0.05, 0.05), (0.9, 1.1)


def perturb_bank(x, gen):
    """Yield the 8 perturbed copies of x (any shape). Background (the constant minimum) is never touched."""
    bg, top = x.min(), x.max()
    scale = (top - bg).clamp_min(1e-8)
    mask = x > bg
    u = (x - bg) / scale
    m = u[mask].mean() if bool(mask.any()) else u.mean()

    def back(v):
        return torch.where(mask, v.clamp(0.0, 1.0), u) * scale + bg

    for s in NOISE:
        yield back(u + s * torch.randn(u.shape, generator=gen, device=u.device))
    for g in GAMMA:
        yield back(u.clamp(0.0, 1.0) ** g)
    for b in BRIGHT:
        yield back(u + b)
    for c in CONTRAST:
        yield back((u - m) * c + m)


@torch.no_grad()
def reliability(model, x, p_clean, gen):
    clean = p_clean.argmax(1) > 0
    gen.manual_seed(0)
    s = []
    for xp in perturb_bank(x, gen):
        pert = model(xp).argmax(1) > 0
        union = (clean | pert).sum().item()
        s.append((clean & pert).sum().item() / union if union > 0 else 0.0)
    return float(np.mean(s))


@torch.no_grad()
def eval_rwf(m_nc, m_cl, loader, names):
    H, W, D = 240, 240, 155
    m_nc.eval(); m_cl.eval()
    gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu")
    out, rel = {k: {} for k in METHODS}, {}
    for x_nc, x_cl, y, idx in loader:
        name = names[int(idx)]
        tgt = y[0, :H, :W, :D].numpy()
        x1, x2 = x_nc.unsqueeze(1).cuda(), x_cl.unsqueeze(1).cuda()
        p_nc, p_cl = F.softmax(m_nc(x1), dim=1), F.softmax(m_cl(x2), dim=1)
        r_nc, r_cl = reliability(m_nc, x1, p_nc, gen), reliability(m_cl, x2, p_cl, gen)
        w = 0.5 if r_nc + r_cl == 0 else r_nc / (r_nc + r_cl)
        cand = {"nc": p_nc, "clahe": p_cl, "mean": (p_nc + p_cl) / 2, "weighted": w * p_nc + (1 - w) * p_cl,
                "select": p_cl if r_cl > r_nc else p_nc}
        for k, p in cand.items():
            pred = p[0, :, :H, :W, :D].argmax(0).cpu().numpy()
            out[k][name] = [100 * float(v) for v in T.dice(pred, tgt)]
        rel[name] = [r_nc, r_cl]
    return out, rel


def audit(per_case, rel, names):
    """Post-hoc, labels only for reporting: does the label-free reliability track accuracy (WT Dice) per case?"""
    from scipy.stats import spearmanr
    d_nc = np.array([per_case["nc"][n][0] for n in names]); d_cl = np.array([per_case["clahe"][n][0] for n in names])
    r_nc = np.array([rel[n][0] for n in names]); r_cl = np.array([rel[n][1] for n in names])
    dd, dr = d_cl - d_nc, r_cl - r_nc
    ok = dd != 0
    sp = lambda a, b: float(spearmanr(a, b)[0]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
    return {"spearman_dr_vs_dd": sp(dr, dd), "sign_agreement": float((np.sign(dr[ok]) == np.sign(dd[ok])).mean()) if ok.any() else float("nan"),
            "spearman_r_vs_dice_nc": sp(r_nc, d_nc), "spearman_r_vs_dice_clahe": sp(r_cl, d_cl),
            "frac_select_clahe": float((r_cl > r_nc).mean()), "mean_r_nc": float(r_nc.mean()), "mean_r_clahe": float(r_cl.mean()),
            "oracle_wt": float(np.maximum(d_nc, d_cl).mean())}


def load_branch(path):
    m = T.models.unet.Unet_wo()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.cuda().eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, choices=list(L.TGT_NUM))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--valid_list", default="all.txt")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--stage1_seed", type=int, default=0)
    ap.add_argument("--stage2", type=int, default=None)
    ap.add_argument("--keep_rate", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--break_pt", type=int, default=25)
    ap.add_argument("--cache_dir", default="/kaggle/working/cache3d")
    ap.add_argument("--weights_dir", default="/kaggle/working/cache3d/branches")
    ap.add_argument("--out_json", required=True)
    cli = ap.parse_args()

    args = Parser(cli.cfg, log="test").add_args(argparse.Namespace(cfg=cli.cfg))
    args.data_dir, args.train_dir, args.ckpt, args.chunk = cli.data_dir, cli.train_dir, "source_model.tar", cli.chunk
    args.break_pt = cli.break_pt
    if cli.stage2 is not None:
        args.stage2 = cli.stage2
    if cli.lr is not None:
        args.opt_params.lr = cli.lr
    if cli.keep_rate is not None:
        _utm = T.update_teacher_model
        T.update_teacher_model = lambda s, t, keep_rate=None: _utm(s, t, keep_rate=cli.keep_rate)
    tgt_num = L.TGT_NUM[cli.cfg]
    criterion = getattr(T.criterions, args.criterion)

    lists = {os.path.splitext(n.strip())[0]: A.read_names(os.path.join(cli.data_dir, n.strip()))
             for n in cli.valid_list.split(",")}
    eval_names = list(dict.fromkeys(n for nm in lists.values() for n in nm))
    eval_loader = DataLoader(PairEvalData(eval_names, cli.data_dir, tgt_num), batch_size=1, shuffle=False,
                             num_workers=4, pin_memory=True)
    tag0 = "all" if "all" in lists else next(iter(lists))

    res = json.load(open(cli.out_json)) if os.path.exists(cli.out_json) else {}
    res.setdefault("seeds", {})

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(cli.out_json)), exist_ok=True)
        json.dump(res, open(cli.out_json, "w"))

    # ---- Stage I (shared, cached) -----------------------------------------------------------------------------
    os.makedirs(cli.cache_dir, exist_ok=True); os.makedirs(cli.weights_dir, exist_ok=True)
    stage1_path = os.path.join(cli.cache_dir, f"{cli.cfg}_stage1.pth")
    if os.path.exists(stage1_path):
        state = torch.load(stage1_path, map_location="cpu")
        print("Stage I: loaded", stage1_path, flush=True)
    else:
        print("Stage I ...", flush=True)
        t0 = time.time()
        source = A.load_source(args).eval()
        torch.manual_seed(cli.stage1_seed); np.random.seed(cli.stage1_seed)
        msrc = A.load_source(args).train()
        opt = optim.Adam(filter(lambda p: p.requires_grad, msrc.parameters()), lr=args.opt_params.lr, weight_decay=0.0001)
        loader = A.train_loader(args, "nc", tgt_num)
        for _ in range(args.stage1):
            if args.chunk > 0:
                L.sfuda_target_chunked(loader, source, msrc, criterion, opt, args.break_pt, tgt_num, args.chunk)
            else:
                T.sfuda_target(loader, source, msrc, criterion, opt, args.break_pt, tgt_num)
            torch.cuda.empty_cache()
        state = {k: v.detach().cpu() for k, v in msrc.state_dict().items()}
        torch.save(state, stage1_path)
        res["stage1_minutes"] = (time.time() - t0) / 60
        del msrc, opt, source
        torch.cuda.empty_cache()

    # ---- per seed: two branches (weights saved), reliability, fusion rules --------------------------------------
    for seed in [int(s) for s in cli.seeds.split(",")]:
        if str(seed) in res["seeds"]:
            print(f"seed {seed}: already done, skip", flush=True)
            continue
        t0 = time.time()
        teachers = {}
        for v in ("nc", "clahe"):
            wp = os.path.join(cli.weights_dir, f"{cli.cfg}_s{seed}_{v}_ep{args.stage2}.pth")
            if os.path.exists(wp):
                teachers[v] = load_branch(wp)
            else:
                teachers[v] = A.stage2_branch(state, v, seed, args, criterion, tgt_num)
                torch.save({k: x.detach().cpu() for k, x in teachers[v].state_dict().items()}, wp)
        r, rel = eval_rwf(teachers["nc"], teachers["clahe"], eval_loader, eval_names)
        res["seeds"][str(seed)] = {
            "summary": {k: A.summarize(v, lists) for k, v in r.items()},
            "audit": {tag: audit(r, rel, nm) for tag, nm in lists.items()},
            "reliability": {n: [round(x, 4) for x in v] for n, v in rel.items()},
            "per_case": {k: {n: [round(x, 3) for x in s] for n, s in v.items()} for k, v in r.items()},
            "minutes": (time.time() - t0) / 60}
        save()
        print(f"--- RWF seed {seed} (list: {tag0}, WT/TC/ET) ---", flush=True)
        for k in METHODS:
            v = res["seeds"][str(seed)]["summary"][k][tag0]
            print(f"  {k:<9} " + " / ".join(f"{x:6.2f}" for x in v), flush=True)
        print("  audit:", json.dumps({a: round(b, 3) for a, b in res["seeds"][str(seed)]["audit"][tag0].items()}), flush=True)
        del teachers
        torch.cuda.empty_cache()