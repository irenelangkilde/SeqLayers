#!/bin/bash
# Mac watcher: when each AWS machine's run is done, copy runs/accumby2 back and stop that instance (EC2 stop).
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
K="-i $HOME/.ssh/cpu-worker.pem -o ConnectTimeout=20"
watch1() {   # ip tag
  until ssh -n $K ubuntu@$1 "test -f $P/experiments/runs/accumby2/done-$2"; do sleep 120; done
  rsync -az -e "ssh $K" ubuntu@$1:$P/experiments/runs/accumby2/ $P/experiments/runs/accumby2/
  ssh -n -f $K ubuntu@$1 "setsid nohup bash -c 'sleep 540; sudo shutdown -h now' > /dev/null 2>&1 < /dev/null &"
  echo "$2 ($1) copied back, shutdown scheduled $(date)"
}
watch1 18.216.142.124 awsA &
watch1 3.17.154.189 awsB &
wait
cat $P/experiments/runs/accumby2/summary-awsA.txt $P/experiments/runs/accumby2/summary-awsB.txt
