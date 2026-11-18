#!/bin/bash
# Junction rule on the leftovers (user 2026-11-17): a leftover's corrections from 3 backoff branches combined by
# inclusion-exclusion over their overlaps (combine=ie: l(abc) ~ l(ab) + l(bc) - l(b)) or averaged (avg); tested on base B
# 2026-10-27 (ie 0.8441 vs 0.8531), now on kin + nn2 + relstrikes=2 (0.8865 / 0.8386).  Mac, one at a time.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
cd $P
export PATH=$HOME/.juliaup/bin:$PATH
OUT=experiments/runs/junction
rm -f $OUT/done-mac
COMMON=(model=chain select=maxdev events=gold dev_sents=5 tags=false jointmin=10000 headconf=1.0 leftovers=greedy
  minctx=2 relevance=0.25 gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true domains=product domeps=0 headtrank=true dcstats=true
  neighbor2=true kinitems=true headkin=left,right relstrikes=2)
echo "=== start $(date)" > $OUT/summary-mac.txt
for g in ie avg; do
  n=branches3_$g
  julia --project=experiments experiments/ceiling.jl "${COMMON[@]}" workers=6 branches=3 combine=$g note=$n > $OUT/$n.log 2>&1
  { echo "=== $g"; grep -E '^ALL|^score|recorded|ERROR' $OUT/$n.log; } >> $OUT/summary-mac.txt
done
echo "=== all done $(date)" >> $OUT/summary-mac.txt
touch $OUT/done-mac
