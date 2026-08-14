#!/bin/sh
# Wait for the in-flight cartpole sweep, then run the repeat arms.
#
# PREREGISTRATION.md 5: cartpole gets 3 random pools and 3 TPE seeds so the arms
# have error bars.  Seeds 0 are already running; this adds 1 and 2 of each.
# Repeats could run concurrently -- the flock would serialise them trial by trial --
# but that interleaves the logs and stretches each arm's wall clock, so wait instead.
set -u
cd "$(dirname "$0")" || exit 1
PY=../cartpole/.venv/bin/python
LOG=results/cartpole/sweep.log

while pgrep -f "baselines.py drive" >/dev/null; do sleep 60; done

for s in 1 2; do
  for m in random bo; do
    "$PY" -u baselines.py drive --task cartpole --method "$m" --n 60 --seed "$s" 2>&1 | tee -a "$LOG"
  done
done

# Held-out evaluation of every arm's champion, plus the 3x feasibility re-measure.
# Must come after the sweeps: it takes the same lock.
"$PY" report.py champion --task cartpole 2>&1 | tee -a results/cartpole/champion.log
echo "[stage1] complete" | tee -a "$LOG"
