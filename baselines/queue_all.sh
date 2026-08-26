#!/bin/sh
# Run the remaining baseline work, ordered by scientific value rather than by cost.
#
# cartpole is the sanity-check task and its main arms are already done, so its
# repeat arms go LAST: they are a robustness nicety on the least interesting task
# and would otherwise delay orca and orca_inhand by ~10 h.
#
# Everything is serialised by the flock in baselines.py anyway; this script only
# fixes the ORDER.  Progress: tail -f results/<task>/sweep.log
set -u
cd "$(dirname "$0")" || exit 1
CP=../cartpole/.venv/bin/python
OR=../orca/.venv/bin/python
OI=../orca_inhand/.venv/bin/python

while pgrep -f "baselines.py drive" >/dev/null; do sleep 30; done

# The `drive` steps are idempotent already (they replay trials.jsonl and skip
# completed candidates).  These two are not, so guard them: this script must be
# safe to kill and re-run, which is how a multi-day sweep survives a reboot.
done_step() { [ -s "$1" ]; }

# 1. Held-out champion + 3x feasibility re-measure for the cartpole arms already run.
if done_step results/cartpole/champion.log; then
  echo "[queue] cartpole champion -- already done, skipping"
else
  echo "[queue] cartpole champion"
  "$CP" report.py champion --task cartpole 2>&1 | tee -a results/cartpole/champion.log
fi

# 2. Pre-flight: does master's orca_inhand baseline reproduce exp04 iteration 0
#    (0.311938 +/- 0.011874)?  Cheap insurance before a ~51 h sweep.
if done_step results/orca_inhand/baseline_check.log; then
  echo "[queue] orca_inhand baseline check -- already done, skipping"
else
  echo "[queue] orca_inhand baseline check"
  mkdir -p results/orca_inhand
  "$OI" -u baselines.py replay --task orca_inhand --baseline --tag basecheck 2>&1 \
    | tee results/orca_inhand/baseline_check.log
fi

# 3. orca -- the task where all six agent keeps were numeric, so the one most
#    likely to go against the thesis.  Highest information per GPU-hour.
for m in random bo; do
  echo "[queue] orca $m"
  "$OR" -u baselines.py drive --task orca --method "$m" --n 60 2>&1 | tee -a results/orca/sweep.log
done
done_step results/orca/champion.log \
  || "$OR" report.py champion --task orca 2>&1 | tee -a results/orca/champion.log

# 4. orca_inhand -- largest agent gain, all of it structural.
for m in random bo; do
  echo "[queue] orca_inhand $m"
  "$OI" -u baselines.py drive --task orca_inhand --method "$m" --n 60 2>&1 \
    | tee -a results/orca_inhand/sweep.log
done
done_step results/orca_inhand/champion.log \
  || "$OI" report.py champion --task orca_inhand 2>&1 | tee -a results/orca_inhand/champion.log

# 5. cartpole repeat arms last (PREREGISTRATION.md 5: 3 pools / 3 TPE seeds).
for s in 1 2; do
  for m in random bo; do
    echo "[queue] cartpole $m seed $s"
    "$CP" -u baselines.py drive --task cartpole --method "$m" --n 60 --seed "$s" 2>&1 \
      | tee -a results/cartpole/sweep.log
  done
done
rm -f results/cartpole/champion.log   # repeats added new arms; re-evaluate
"$CP" report.py champion --task cartpole 2>&1 | tee -a results/cartpole/champion.log

echo "[queue] ALL COMPLETE"
