#!/bin/bash
cd /root/dongjin/fastbench
rm -f smi.log run.log
( while true; do furiosa-smi ps >> smi.log 2>&1; echo --- >> smi.log; sleep 2; done ) &
SP=$!
FURIOSA_VISIBLE_CHIPS=1 FURY_USER=dongjin /root/dongjin/bin/fn5-run mmbench.py ${OUT:-pilot.jsonl} 50 "$@" > run.log 2>&1
echo rc=$? >> run.log
kill $SP
