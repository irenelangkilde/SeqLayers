#!/bin/bash
# Last lines of the holdsep runs' current logs, julia processes and memory on both workers.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
K="ssh -i $HOME/.ssh/cpu-worker.pem -o ConnectTimeout=20"
for x in 3.22.27.115:holdbox_seqgrow 3.15.218.122:holdbox_seqsepinfgrow; do
  ip=${x%%:*}; f=${x##*:}
  echo "== $ip $f"
  $K -n ubuntu@$ip "date; wc -l $P/experiments/runs/holdbox/$f.log; grep -v '^\[ Info' $P/experiments/runs/holdbox/$f.log | tail -4 | cut -c1-200; pgrep -c julia; uptime; free -g | sed -n 2p"
done
