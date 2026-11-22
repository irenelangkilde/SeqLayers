#!/bin/bash
# Exit 0 once both holdsep runs' current logs show recorded events (or an error); prints what each shows.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
K="ssh -i $HOME/.ssh/cpu-worker.pem -o ConnectTimeout=20"
ok=0
for x in 3.22.27.115:holdbox_seqgrow 3.15.218.122:holdbox_seqsepinfgrow; do
  ip=${x%%:*}; f=${x##*:}
  r=$($K -n ubuntu@$ip "grep -v '^\[ Info\|From worker' $P/experiments/runs/holdbox/$f.log | grep -m3 'recorded events\|ERROR\|rror'")
  [ -n "$r" ] && { echo "$ip $f: $r"; ok=$((ok+1)); }
done
[ $ok -eq 2 ]
