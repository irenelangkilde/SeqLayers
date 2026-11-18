#!/bin/bash
# Tuple search (user 2026-11-17): best-first over feature tuples for the start of each candidate's chain -- singles in a
# priority queue, each pop extended by one feature, scored by synergy (ii: |Δ_S + syn|, i: |2 Δ_S + syn|), at most 10
# pops; direct counts only.  On kin + nn2 + relstrikes=2 (0.8865 / 0.8386).  Mac, one at a time.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
cd $P
export PATH=$HOME/.juliaup/bin:$PATH
OUT=experiments/runs/tuplesearch
rm -f $OUT/done-mac
COMMON=(model=chain select=maxdev events=gold dev_sents=5 tags=false jointmin=10000 headconf=1.0 leftovers=greedy
  minctx=2 relevance=0.25 gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true domains=product domeps=0 headtrank=true dcstats=true
  neighbor2=true kinitems=true headkin=left,right relstrikes=2)
echo "=== start $(date)" > $OUT/summary-mac.txt
for g in ii i; do
  n=tuplesearch_$g
  julia --project=experiments experiments/ceiling.jl "${COMMON[@]}" workers=6 tuplesearch=$g note=$n > $OUT/$n.log 2>&1
  { echo "=== $g"; grep -E '^ALL|^score|recorded|ERROR|tuplesearch' $OUT/$n.log; } >> $OUT/summary-mac.txt
done
echo "=== all done $(date)" >> $OUT/summary-mac.txt
touch $OUT/done-mac
