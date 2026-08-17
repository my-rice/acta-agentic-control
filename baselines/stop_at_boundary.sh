#!/bin/sh
# Wait for the in-flight CANDIDATE (all 3 seeds) to finish, then stop cleanly.
# Killing mid-candidate wastes the seeds already done, since a partial candidate
# is re-run in full on resume.
set -u
cd "$(dirname "$0")" || exit 1
LOG="$1"; TRIAL="$2"
while ! grep -q "trial  *${TRIAL}/60" "$LOG"; do sleep 20; done
pkill -f "queue_all[.]sh"; sleep 1
pkill -f "baselines[.]py drive"; sleep 2
pkill -f "baselines/worker[.]py"; sleep 4
{ date; echo "stopped at candidate ${TRIAL}"; tail -1 "$LOG"; } >> results/autostop.log
