#!/bin/bash
# One-screen status of the 2026-12-04 overnight queue (host side).
R=/mnt/work/dev_patel/lora_research/runs; D=/home/dev_patel/lora_research/results/dsv2_grpo; DS=/home/dev_patel/lora_research/results/downstream
date -u '+%F %T UTC'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';'; echo
echo "-- Qwen train queue"
while read -r n; do [ -z "$n" ] && continue; st=queued; [ -d $R/$n ] && st=running; [ -e $R/$n/DONE ] && st=DONE; [ -e $R/$n/FAILED ] && st=FAILED
  last=$(ls -d $R/$n/exports/adapter_snapshots/step_* 2>/dev/null | tail -1 | xargs -r basename); echo "  $n: $st ${last}"; done < $R/qwen_queue.txt
echo "-- Qwen MMLU"
while read -r run tag gate scope; do [ -z "$run" ] && continue; st=pending; [ -d $DS/.lock_$tag ] && st=running; [ -f $DS/$tag.failed.log ] && st=FAILED
  [ -f $DS/$tag.json ] && st=$(python3 -c "import json;d=json.load(open('$DS/$tag.json'));r=d.get('results',d);m=r.get('mmlu',{});print('acc=%.2f'%(100*m.get('acc,none',float('nan'))))" 2>/dev/null || echo done)
  echo "  $tag: $st"; done < $R/qwen_mmlu_tasks.txt
echo "-- DeepSeek"
for d in $D/s1c_*; do [ -d $d ] || continue; n=$(basename $d)
  if [ -f $d/result.json ]; then python3 - "$d/result.json" "$n" <<'P'
import json,sys
d=json.load(open(sys.argv[1])); f=d.get('final',d)
g=f.get('gsm8k',{}).get('acc'); m=(f.get('mmlu_full') or f.get('mmlu_screen') or {}).get('acc')
print(f"  {sys.argv[2]}: GSM8K={g*100 if g is not None else float('nan'):.2f} MMLU={m*100 if m is not None else float('nan'):.2f}")
P
  else echo "  $n: running $(grep -o 'step *[0-9]*/[0-9]*' $d/train.log 2>/dev/null | tail -1)"; fi; done
tail -3 $R/scheduler.log; tail -2 $D/launcher.log
