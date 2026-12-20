"""AMB (Appearance-Diverse Multi-Branch) on top of TT-SFUDA 3D. Adds files only; tt_sfuda_3d.py is untouched.

Pipeline (same logic as the 2D paper, Sect. 3.2-3.3):
  Stage I  : ONE run on the normal view (cached in --cache_dir, shared by both branches).
  Stage II : two independent Student-Teacher branches, both initialised from the Stage-I weights,
             branch 'nc' on the normal view, branch 'clahe' on the CLAHE view
             (original T.sfuda_task, one EMA teacher per branch, keep_rate 0.9 = repo default).
  Fusion   : mean of the 5-class softmax of the two branches, then argmax.
Everything is scored on one pass over the union of --valid_list (per-case Dice, then averaged per list).
'direct' = source model without adaptation; 'nc' branch is equivalent to the TT-SFUDA baseline.

Example:
  python run_amb_3d.py --cfg unet_t2 --data_dir /kaggle/working/data/train/all --train_dir /kaggle/working/ckpts \
      --valid_list all.txt,val_s2001.txt --seeds 1,2,3 --out_json res/amb_unet_t2.json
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

import run_tt_sfuda_3d as L            # patches yaml, aliases brats_data as `data`, imports the original module
from brats_data.appearance import ViewData, PairEvalData
from utils import Parser

T = L.T


def read_names(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def train_loader(args, view, tgt_num):
    ds = ViewData(os.path.join(args.data_dir, args.train_list), root=args.data_dir, for_train=True,
                  transforms=args.train_transforms, tgt_num=tgt_num, view=view)
    num_iters = (len(ds) * 1) // args.batch_size
    return DataLoader(ds, batch_size=1, collate_fn=ds.collate,
                      sampler=T.CycleSampler(len(ds), num_iters * args.batch_size),
                      num_workers=args.workers, pin_memory=True, worker_init_fn=T.init_fn)


def load_source(args):
    m = T.models.unet.Unet_wo()
    m.load_state_dict(torch.load(os.path.join(args.getdir(), args.ckpt))['state_dict'])
    return m.cuda()


@torch.no_grad()
def eval_views(m_nc, m_cl, loader, names):
    """Per-case WT/TC/ET Dice (x100) of the nc model on the nc view, the clahe model on the clahe view, and their mean."""
    H, W, D = 240, 240, 155
    m_nc.eval(); m_cl.eval()
    out = {"nc": {}, "clahe": {}, "fused": {}}
    for x_nc, x_cl, y, idx in loader:
        name = names[int(idx)]
        tgt = y[0, :H, :W, :D].numpy()
        p_nc = F.softmax(m_nc(x_nc.unsqueeze(1).cuda()), dim=1)
        p_cl = F.softmax(m_cl(x_cl.unsqueeze(1).cuda()), dim=1)
        for k, p in (("nc", p_nc), ("clahe", p_cl), ("fused", (p_nc + p_cl) / 2)):
            pred = p[0, :, :H, :W, :D].argmax(0).cpu().numpy()
            out[k][name] = [100 * float(v) for v in T.dice(pred, tgt)]
    return out


def summarize(per_case, lists):
    """per_case: {name: [WT,TC,ET]} -> {list_tag: [WT,TC,ET] mean over the cases of that list}."""
    return {tag: np.mean([per_case[n] for n in nm], axis=0).tolist() for tag, nm in lists.items()}


def show(title, per_branch, lists, tag):
    print(f"--- {title}  (list: {tag}, WT/TC/ET) ---", flush=True)
    for k in ("nc", "clahe", "fused"):
        v = summarize(per_branch[k], {tag: lists[tag]})[tag]
        print(f"  {k:<6} " + " / ".join(f"{x:6.2f}" for x in v), flush=True)


def stage2_branch(state, view, seed, args, criterion, tgt_num):
    torch.manual_seed(seed); np.random.seed(seed)     # same case order for both branches
    teacher = T.models.unet.Unet_wo(); teacher.load_state_dict(state); teacher.cuda().eval()
    student = T.models.unet.Unet_wo(); student.load_state_dict(state); student.cuda().train()
    opt = optim.Adam(filter(lambda p: p.requires_grad, student.parameters()), lr=args.opt_params.lr, weight_decay=0.0001)
    loader = train_loader(args, view, tgt_num)
    for _ in range(args.stage2):
        T.sfuda_task(loader, teacher, student, criterion, opt, args.break_pt, tgt_num)
        torch.cuda.empty_cache()
    del student, opt
    return teacher.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, choices=list(L.TGT_NUM))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--valid_list", default="all.txt", help="comma separated list files inside data_dir")
    ap.add_argument("--seeds", default="1,2,3", help="Stage-II seeds (Stage I is shared)")
    ap.add_argument("--stage1_seed", type=int, default=0)
    ap.add_argument("--stage2", type=int, default=None, help="Stage-II epochs (repo default 2)")
    ap.add_argument("--keep_rate", type=float, default=None, help="EMA keep rate (repo default 0.9)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--chunk", type=int, default=1, help="Stage I micro-batch (1 fits a T4)")
    ap.add_argument("--break_pt", type=int, default=25, help="iterations per epoch - 1 (original: 25); lower only for smoke tests")
    ap.add_argument("--skip_direct", action="store_true", help="bo qua danh gia Direct (da co so tu lan chay truoc)")
    ap.add_argument("--cache_dir", default="/kaggle/working/cache3d")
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

    lists = {os.path.splitext(n.strip())[0]: read_names(os.path.join(cli.data_dir, n.strip()))
             for n in cli.valid_list.split(",")}
    eval_names = list(dict.fromkeys(n for nm in lists.values() for n in nm))
    eval_set = PairEvalData(eval_names, cli.data_dir, tgt_num)
    eval_loader = DataLoader(eval_set, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    tag0 = "all" if "all" in lists else next(iter(lists))

    res = json.load(open(cli.out_json)) if os.path.exists(cli.out_json) else {}
    res.setdefault("seeds", {})

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(cli.out_json)), exist_ok=True)
        json.dump(res, open(cli.out_json, "w"))

    # ---- source-only (Direct) on both views -------------------------------------------------------------------
    source = load_source(args).eval()
    if "direct" not in res and not cli.skip_direct:
        d = eval_views(source, source, eval_loader, eval_names)
        res["direct"] = {k: summarize(v, lists) for k, v in d.items()}
        save()
        show("Direct (source only)", d, lists, tag0)

    # ---- Stage I, once, normal view ---------------------------------------------------------------------------
    os.makedirs(cli.cache_dir, exist_ok=True)
    stage1_path = os.path.join(cli.cache_dir, f"{cli.cfg}_stage1.pth")
    if os.path.exists(stage1_path):
        state = torch.load(stage1_path, map_location="cpu")
        print("Stage I: loaded", stage1_path, flush=True)
    else:
        print("Stage I ...", flush=True)
        t0 = time.time()
        torch.manual_seed(cli.stage1_seed); np.random.seed(cli.stage1_seed)
        msrc = load_source(args).train()
        opt = optim.Adam(filter(lambda p: p.requires_grad, msrc.parameters()), lr=args.opt_params.lr, weight_decay=0.0001)
        loader = train_loader(args, "nc", tgt_num)
        for _ in range(args.stage1):
            if args.chunk > 0:
                L.sfuda_target_chunked(loader, source, msrc, criterion, opt, args.break_pt, tgt_num, args.chunk)
            else:
                T.sfuda_target(loader, source, msrc, criterion, opt, args.break_pt, tgt_num)
            torch.cuda.empty_cache()
        state = {k: v.detach().cpu() for k, v in msrc.state_dict().items()}
        torch.save(state, stage1_path)
        res["stage1_minutes"] = (time.time() - t0) / 60
        del msrc, opt
        torch.cuda.empty_cache()

    # ---- Stage II: two branches per seed, then fusion ---------------------------------------------------------
    for seed in [int(s) for s in cli.seeds.split(",")]:
        if str(seed) in res["seeds"]:
            print(f"seed {seed}: already done, skip", flush=True)
            continue
        t0 = time.time()
        teachers = {v: stage2_branch(state, v, seed, args, criterion, tgt_num) for v in ("nc", "clahe")}
        r = eval_views(teachers["nc"], teachers["clahe"], eval_loader, eval_names)
        res["seeds"][str(seed)] = {"summary": {k: summarize(v, lists) for k, v in r.items()},
                                   "per_case": {k: {n: [round(x, 3) for x in s] for n, s in v.items()}
                                                for k, v in r.items()},
                                   "minutes": (time.time() - t0) / 60}
        save()
        show(f"AMB seed {seed}", r, lists, tag0)
        del teachers
        torch.cuda.empty_cache()