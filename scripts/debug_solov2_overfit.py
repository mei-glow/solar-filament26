"""Overfit SOLOv2 on a single training image to test whether the mask branch can learn at all.

Usage (on a GPU node):
  /mnt/users/u24vylt/.venv-mmdet/bin/python -I scripts/debug_solov2_overfit.py \
      --config outputs/baseline_work/magfilo_v1/solov2/seed3020/adapted_config.py \
      --index 0 --iters 400 --lr 6.25e-4

Reading the output: if loss_mask falls well below ~2.0 and `pos_sig_max` rises above 0.5, the head CAN fit
these tiny masks (so the baseline failure is optimisation/schedule). If loss_mask stays ~2.8 and
pos_sig_max stays <0.5 even on ONE image, the head collapses on this object size (design/scale issue).
"""
import argparse, time
import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmdet.registry import DATASETS, MODELS
from mmdet.utils import register_all_modules

p = argparse.ArgumentParser()
p.add_argument('--config', required=True)
p.add_argument('--index', type=int, default=0, help='train dataset index (pick an image with 5-6 GT)')
p.add_argument('--iters', type=int, default=400)
p.add_argument('--lr', type=float, default=6.25e-4, help='actual lr of the real run (0.01*1/16)')
p.add_argument('--warmup', type=int, default=50)
p.add_argument('--log-every', type=int, default=20)
p.add_argument('--eval-every', type=int, default=100)
p.add_argument('--no-pretrained', action='store_true', help='skip ImageNet backbone init (offline)')
p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
a = p.parse_args()

register_all_modules()
cfg = Config.fromfile(a.config)
if a.no_pretrained:
    cfg.model.backbone.init_cfg = None
ds = DATASETS.build(cfg.train_dataloader.dataset)
model = MODELS.build(cfg.model)
model.init_weights()
model.to(a.device).train()

# no augmentation randomness: fixed sample (RandomFlip is applied once here and kept)
sample = ds[a.index]
batch = pseudo_collate([sample])
with torch.no_grad():
    data = model.data_preprocessor(batch, True)
inputs, dss = data['inputs'], data['data_samples']
n_gt = len(dss[0].gt_instances)
print(f'image idx={a.index} gt={n_gt} input={tuple(inputs.shape)} device={a.device}', flush=True)

# capture mask logits at positive cells via a hook on the mask loss
cap = {}
model.mask_head.loss_mask.register_forward_hook(
    lambda m, i, o: cap.update(pred=i[0].detach(), target=i[1].detach()))

opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=1e-4)

def evaluate():
    model.eval()
    tc = model.test_cfg
    old = dict(tc)
    out = {}
    for name, thr in (('default', old['score_thr']), ('relaxed', 0.0)):
        tc['score_thr'] = thr
        tc['filter_thr'] = 0.0 if thr == 0 else old['filter_thr']
        with torch.no_grad():
            res = model.predict(inputs, dss, rescale=False)[0].pred_instances
        out[name] = (len(res.scores), res.scores.max().item() if len(res.scores) else float('nan'))
    tc.update(old)
    model.train()
    return out

t0 = time.time()
for it in range(1, a.iters + 1):
    lr = a.lr * (min(1.0, (it / a.warmup) * (1 - 1e-3) + 1e-3) if a.warmup else 1.0)
    for g in opt.param_groups:
        g['lr'] = lr
    losses = model.loss(inputs, dss)
    loss = sum(v if torch.is_tensor(v) else sum(v) for k, v in losses.items() if 'loss' in k)
    opt.zero_grad()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 35)
    opt.step()
    if it % a.log_every == 0 or it == 1:
        pr = cap['pred'].sigmoid()
        tg = cap['target'] > 0
        fg = pr[tg]
        print(f'it {it:4d} lr {lr:.2e} loss {loss.item():.3f} loss_mask {float(losses["loss_mask"]):.3f} '
              f'loss_cls {float(losses["loss_cls"]):.3f} gn {gn:.1f} | n_pos {pr.shape[0]} '
              f'pos_sig_max {pr.max():.3f} fg_sig_mean {fg.mean() if fg.numel() else float("nan"):.3f} '
              f'bg_sig_mean {pr[~tg].mean():.4f} | {time.time()-t0:.0f}s', flush=True)
    if it % a.eval_every == 0:
        r = evaluate()
        print(f'   predict@it{it}: default thr -> n={r["default"][0]} max_score={r["default"][1]:.3f}; '
              f'score_thr=0 -> n={r["relaxed"][0]} max_score={r["relaxed"][1]:.3f}', flush=True)
