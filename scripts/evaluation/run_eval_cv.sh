#!/bin/bash
# usage: run_eval.sh <id> <oof dir>   (evaluates all127, test25, and each fold's held-out subjects)
set -e
SCR=${SCR:-/scratch/user/uqaste15}
PY=$SCR/projects/prostate/env/seedseg-train/bin/python   # envs/seedseg-train.lock.txt
id=$1; oof=$2
P=$SCR/projects/prostate/work/2026-10-16-seedseg-v2; E=$P/eval; R=$E/results; S=${SEEDSEG_REPO:-$HOME/code/seedseg}/scripts
mkdir -p $E/folds_$id
$PY -c "
import json,sys; d=json.load(open('$oof/oof_folds.json'))
for f in range(5): open('$E/folds_$id/fold%d.txt'%f,'w').write('\n'.join(s for s,k in d.items() if k==f)+'\n')"
ev() { $PY $S/evaluation/evaluate_detections.py --probs $E/probs_$id --root $P --subjects $1 --out $R/nnunet${id}_$2; }
echo -n "all127: "; ev $P/subjects.txt all127
echo -n "test25: "; ev $E/test25.txt test25
for f in 0 1 2 3 4; do echo -n "fold$f: "; ev $E/folds_$id/fold$f.txt fold$f; done
