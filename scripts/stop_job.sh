#!/bin/bash
# Stop one training job cleanly: SIGTERM its whole process tree (driver, its private local Ray, workers),
# wait up to GRACE seconds, then SIGKILL survivors. Optionally wait until the given GPUs have no processes.
# Usage (inside the skyrl-lora container): stop_job.sh <root pid> [gpu list e.g. 0,1,2,3]
GRACE=${GRACE:-45}
tree() { echo $1; for c in $(ps -o pid= --ppid $1 2>/dev/null); do tree $c; done; }
P=$(tree $1 | tr "\n" " ")
echo "stop_job: TERM $P"
kill -TERM $P 2>/dev/null
for i in $(seq $GRACE); do alive=0; for p in $P; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
for p in $P; do kill -0 $p 2>/dev/null && { echo "stop_job: KILL $p"; kill -9 $p; }; done
if [ -n "${2:-}" ]; then
  for i in $(seq 60); do n=$(nvidia-smi -i $2 --query-compute-apps=pid --format=csv,noheader | wc -l); [ $n = 0 ] && { echo "stop_job: GPUs $2 free"; exit 0; }; sleep 2; done
  echo "stop_job: GPUs $2 still have $n processes"; exit 1
fi
