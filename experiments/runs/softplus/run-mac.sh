#!/bin/bash
# Softplus step score (user 2026-11-17): maxdev ranks a candidate's steps by the change in ln(1 + odds) instead of in log
# odds -- moves among low odds count little.  softplus: tau still on the log-odds move; softplusb: tau on the softplus
# change too; prob (user 2026-11-17): the change in probability, tau on the log odds (as softplus); logprob: the change
# in ln p, the mirror of softplus (compresses the high end).  On kin + nn2 +
# relstrikes=2 (0.8865 / 0.8386).  Mac, one at a time.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
cd $P
export PATH=$HOME/.juliaup/bin:$PATH
OUT=experiments/runs/softplus
rm -f $OUT/done-logprob
COMMON=(model=chain select=maxdev events=gold dev_sents=5 tags=false jointmin=10000 headconf=1.0 leftovers=greedy
  minctx=2 relevance=0.25 gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true domains=product domeps=0 headtrank=true dcstats=true
  neighbor2=true kinitems=true headkin=left,right relstrikes=2)
echo "=== start $(date)" > $OUT/summary-logprob.txt
for g in logprob; do
  n=step_$g
  julia --project=experiments experiments/ceiling.jl "${COMMON[@]}" workers=6 stepscore=$g note=$n > $OUT/$n.log 2>&1
  { echo "=== $g"; grep -E '^ALL|^score|recorded|ERROR' $OUT/$n.log; } >> $OUT/summary-logprob.txt
done
echo "=== all done $(date)" >> $OUT/summary-logprob.txt
touch $OUT/done-logprob
