#!/bin/bash
# holdsep / holdcond runs (user 2026-11-21) on kin + nn2 + relstrikes=2, seq held order (vs seq 0.8820 / 0.8161):
# syncs the code and the learned separator table to a worker, load-checks, starts run-aws.sh (experiments/runs/holdbox)
# under nohup.  Args: ip, tag, configs (name=options, comma-separated).
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
K="ssh -i $HOME/.ssh/cpu-worker.pem -o ConnectTimeout=20"
IP=$1; TAG=$2; shift 2
W=experiments/work/train500-CHILDES+ESLSpok+EWT+GUM+GUMReddit-gold-rootabs-htrank-kin-hkinleftright-nn2
cd $P
rsync -az -e "$K" src/ ubuntu@$IP:$P/src/ || exit 1
rsync -az -e "$K" experiments/*.jl ubuntu@$IP:$P/experiments/ || exit 1
rsync -az -e "$K" experiments/runs/holdbox/run-aws.sh ubuntu@$IP:$P/experiments/runs/holdbox/ || exit 1
rsync -az -e "$K" $W/sep_table.jls ubuntu@$IP:$P/$W/ || exit 1
$K -n ubuntu@$IP "cd $P && export PATH=\$HOME/.juliaup/bin:\$PATH && julia --project=experiments -e 'using SeqLayers; println(\"loads\")' 2>&1 | tail -2" || exit 1
$K -n ubuntu@$IP "cd $P && nohup bash experiments/runs/holdbox/run-aws.sh $TAG $* > experiments/runs/holdbox/nohup-$TAG.out 2>&1 < /dev/null &"
echo "$IP: started $TAG ($*)"
