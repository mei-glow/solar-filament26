#!/bin/bash
# Final SSH evaluation: Mask R-CNN + MLP selection head (geo features, soft annotator labels).
# Per detector seed: train head on train candidates, freeze tau/min_area/NMS on val, score test once.
set -uo pipefail
P=/mnt/users/u24vylt/ml26; cd $P
export OMP_NUM_THREADS=2 PYTHONPATH=$P/src:$P
PY=/mnt/users/u24vylt/.venv-mmdet/bin/python
M=${M:-mask_rcnn}
for s in ${SEEDS:-3020 3021 3022 3023 3024}; do
  f=outputs/ssh/$M/seed$s/ssh_runs/final_mlp_soft/result.json
  [[ -s $f ]] && { echo "skip $s"; continue; }
  $PY scripts/ssh/train_ssh.py --method $M --seed $s --feats geo --model mlp --label soft --final --tag final_mlp_soft 2>&1 \
    | grep -E "== SSH .*TEST|DONE|Traceback|Error" | sed "s/^/[$s] /" &
done; wait
$PY - <<PY
import json, glob, numpy as np
rows = []
for f in sorted(glob.glob("outputs/ssh/$M/seed*/ssh_runs/final_mlp_soft/result.json")):
    r = json.load(open(f)); t = r["test"]; v = r["val_best"]
    rows.append((f.split("/")[3], v["gPQ"], t["global_pq"], t["sq"], t["rq"]))
    print(f"{rows[-1][0]}  val {v['gPQ']:.4f}  test gPQ {t['global_pq']:.4f}  SQ {t['sq']:.4f}  RQ {t['rq']:.4f}")
a = np.array([r[1:] for r in rows])
print(f"MEAN (n={len(rows)})  val {a[:,0].mean():.4f}  test gPQ {a[:,1].mean():.4f} ± {a[:,1].std(ddof=1) if len(a)>1 else 0:.4f}  SQ {a[:,2].mean():.4f}  RQ {a[:,3].mean():.4f}")
PY
