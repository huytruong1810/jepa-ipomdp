#!/bin/bash
# Sourced by the stages of PROTOCOL.md C-u (the reruns on the migrated code). rerun_guard refuses, with a line that
# says why, unless the stage starts in the registered state:
# - C-u is in PROTOCOL.md and PROTOCOL.md is committed (a registration that exists only in the working tree is not one);
# - the code is the frozen state of the registration: src/, conf/, rust/, main.py, sweep.py, analyze.py, pyproject.toml
#   and uv.lock equal commit f89acab, nothing untracked lies in src/, conf/ or rust/, and the built extension has the
#   registered SHA-256 (a rebuilt extension is another binary even from the same source);
# - kernel launches are asynchronous, as registered (the queue exports CUDA_LAUNCH_BLOCKING=0);
# - the smoke of the migrated code under that setting has passed (stage j0_gap_smoke).
# It then pins the stage's process tree to CPUs 0-1, the footprint agreed for this project's GPU processes on the
# shared machine (one core for the training process, at most two processes).
RERUN_COMMIT=f89acab
RERUN_EXTENSION=b0aab374f24cb0f0
rerun_guard() {
  local protocol=reports/2026-10-19_eval_protocol/PROTOCOL.md code="src conf rust main.py sweep.py analyze.py pyproject.toml uv.lock"
  grep -q '^- \*\*C-u (' $protocol || { echo "C-u is not registered in PROTOCOL.md: not started"; return 1; }
  git diff --quiet HEAD -- $protocol || { echo "PROTOCOL.md has uncommitted changes: commit the registration first"; return 1; }
  git diff --quiet $RERUN_COMMIT -- $code || { echo "the code differs from the frozen state $RERUN_COMMIT: not started"; return 1; }
  [ -z "$(git status --porcelain -- src conf rust)" ] || { echo "untracked or changed files in src, conf or rust: not started"; return 1; }
  [ "$(sha256sum src/ipomdp/_core.abi3.so | cut -c1-16)" = $RERUN_EXTENSION ] || { echo "the built extension is not the registered one: not started"; return 1; }
  [ "$CUDA_LAUNCH_BLOCKING" = 0 ] || { echo "kernel launches are not asynchronous: not started"; return 1; }
  [ -e runs/week/done/j0_gap_smoke ] || { echo "the smoke of the migrated code (j0_gap_smoke) has not passed: not started"; return 1; }
  taskset -cp 0-1 $$ > /dev/null || return 1
  echo "commit $(git log -1 --format=%H); code state $RERUN_COMMIT, extension $RERUN_EXTENSION, CPUs $(taskset -cp $$ | sed 's/.*: //')"
}
