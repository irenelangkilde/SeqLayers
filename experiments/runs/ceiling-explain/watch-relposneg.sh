#!/bin/bash
# Mac watcher: when the relations trace is done, copy its log back and stop the instance (EC2 stop).
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
K="-i $HOME/.ssh/cpu-worker.pem -o ConnectTimeout=20"
IP=$1
until ssh -n $K ubuntu@$IP "test -f $P/experiments/runs/ceiling-explain/done-relposneg"; do sleep 120; done
rsync -az -e "ssh $K" ubuntu@$IP:$P/experiments/runs/ceiling-explain/detail-relposneg.log $P/experiments/runs/ceiling-explain/
ssh -n -f $K ubuntu@$IP "setsid nohup bash -c 'sleep 540; sudo shutdown -h now' > /dev/null 2>&1 < /dev/null &"
echo "copied back, shutdown scheduled $(date)"; grep -c '^================' $P/experiments/runs/ceiling-explain/detail-relposneg.log
