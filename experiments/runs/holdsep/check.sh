#!/bin/bash
# Worker state before the holdsep runs: cores, memory, running julia, the kin + nn2 work dir, disk.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
K="ssh -i $HOME/.ssh/cpu-worker.pem -o ConnectTimeout=20"
for ip in "$@"; do
  echo "== $ip"
  $K -n ubuntu@$ip "nproc; free -g | sed -n 2p; pgrep -fa julia | head -3; ls $P/experiments/work/train500-CHILDES+ESLSpok+EWT+GUM+GUMReddit-gold-rootabs-htrank-kin-hkinleftright-nn2/ 2>&1; df -h / | tail -1"
done
