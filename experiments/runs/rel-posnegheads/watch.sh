#!/bin/bash
# Mac watcher: when the relations run is done, copy the run folder and its ceiling rows back, then stop the instance.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
K="-i $HOME/.ssh/cpu-worker.pem -o ConnectTimeout=20"
IP=$1
until ssh -n $K ubuntu@$IP "test -f $P/experiments/runs/rel-posnegheads/done"; do sleep 120; done
rsync -az -e "ssh $K" ubuntu@$IP:$P/experiments/runs/rel-posnegheads/ $P/experiments/runs/rel-posnegheads/
ssh -n $K ubuntu@$IP "grep -h 'rel-posnegheads' $P/experiments/ceiling_breakdown.csv" > $P/experiments/runs/rel-posnegheads/breakdown-rows.csv
ssh -n -f $K ubuntu@$IP "setsid nohup bash -c 'sleep 540; sudo shutdown -h now' > /dev/null 2>&1 < /dev/null &"
echo "copied back, shutdown scheduled $(date)"
cat $P/experiments/runs/rel-posnegheads/summary.txt
