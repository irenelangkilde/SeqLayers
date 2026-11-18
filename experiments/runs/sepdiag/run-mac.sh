#!/bin/bash
# Separator counting pass (user 2026-11-18): on every 10th leftover stage, the chain features each leftover was never seen
# with, their expected co-occurrence, candidate separators c (>= 50 records with both), and what the backoff kept.
# Control setup (kin + nn2 + relstrikes=2, 0.8865 / 0.8386); the model is unchanged.  Mac.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
cd $P
export PATH=$HOME/.juliaup/bin:$PATH
OUT=experiments/runs/sepdiag
rm -f $OUT/done-mac
COMMON=(model=chain select=maxdev events=gold dev_sents=5 tags=false jointmin=10000 headconf=1.0 leftovers=greedy
  minctx=2 relevance=0.25 gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true domains=product domeps=0 headtrank=true dcstats=true
  neighbor2=true kinitems=true headkin=left,right relstrikes=2)
echo "=== start $(date)" > $OUT/summary-mac.txt
for g in 10; do
  n=sepdiag_$g
  julia --project=experiments experiments/ceiling.jl "${COMMON[@]}" workers=6 sepdiag=$g note=$n > $OUT/$n.log 2>&1
  { echo "=== $g"; grep -E '^ALL|^score|recorded|ERROR|sepdiag' $OUT/$n.log; } >> $OUT/summary-mac.txt
done
echo "=== all done $(date)" >> $OUT/summary-mac.txt
touch $OUT/done-mac
