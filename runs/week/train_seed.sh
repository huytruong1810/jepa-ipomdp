#!/bin/bash
# One training run of the representation controls (PROTOCOL.md C-ae, C-af), a step of controls_arm.sh:
#   bash runs/week/train_seed.sh runs/sweeps/<name>/seed<k> <python> [hydra overrides...]
#
# - What sweep.py does for a seed (main.py seed=<k> hydra.run.dir=<dir>, then the marker TRAINED with the seconds), without
#   its process beside the training. The seconds come from the wall clock: the monotonic one ran slow on this machine
#   (PROTOCOL.md, note of 2026-12-21).
# - A training that a closed slot or the driver fault ended is started again from the beginning, so what it left behind is
#   removed first. Only a directory of these arms without the marker is ever removed; the pattern below names them.
cd /home/andyj1810/projects/jepa_ipomdp || exit 1
dir=$1 py=$2
shift 2
[[ "$dir" =~ ^runs/sweeps/(rust_tiger_jepa_patched|rust_tiger_frozen|rust_itiger_l1_frozen|rust_itiger_l1_slow_svreg(_dev_w[0-9.]+)?)/seed([0-9]+)$ ]] \
  || { echo "$dir is no run of the representation controls"; exit 2; }
seed=${BASH_REMATCH[3]}
[ -e $dir/TRAINED ] && exit 0
rm -rf -- $dir
start=$(date +%s)
$py main.py seed=$seed hydra.run.dir=$dir "$@" || exit
echo "$(( $(date +%s) - start )) s" > $dir/TRAINED
