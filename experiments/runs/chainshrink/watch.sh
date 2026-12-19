#!/bin/bash
# Mac watcher: when each AWS part is done, copy runs/chainshrink back and stop that instance (EC2 stop).
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
K="-i $HOME/.ssh/cpu-worker.pem -o ConnectTimeout=20"
watch1() {   # ip tag
  until ssh -n $K ubuntu@$1 "test -f $P/experiments/runs/chainshrink/done-$2"; do sleep 120; done
  rsync -az -e "ssh $K" ubuntu@$1:$P/experiments/runs/chainshrink/ $P/experiments/runs/chainshrink/
  ssh -n -f $K ubuntu@$1 "setsid nohup bash -c 'sleep 540; sudo shutdown -h now' > /dev/null 2>&1 < /dev/null &"
  echo "$2 ($1) copied back, shutdown scheduled $(date)"
}
watch1 18.118.205.240 awsA &
watch1 3.145.161.39 awsB &
wait
