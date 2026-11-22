#!/bin/bash
# Status of the holdsep runs: each worker's summary, the running log's last lines (errors), memory.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
K="ssh -i $HOME/.ssh/cpu-worker.pem -o ConnectTimeout=20"
for x in 3.22.27.115:awsHS1 3.15.218.122:awsHS2; do
  ip=${x%%:*}; t=${x##*:}
  echo "== $ip ($t)"
  $K -n ubuntu@$ip "cd $P/experiments/runs/holdbox; cat summary-$t.txt | cut -c1-220; f=\$(ls -t holdbox_seq*.log | head -1); echo \"[\$f]\"; grep -v '^\[ Info\|From worker' \$f | grep -i 'error\|recorded\|^ALL' | head -5; tail -1 mem-$t.log"
done
