#!/bin/bash
# unseenindep (user 2026-11-18): a leftover never seen with a chain feature is measured without that feature and all its
# generalizations (independent of it) -- the sepdiag pass found the backoff keeps the unseen partner's generalization for
# 24% of such leftovers.  Alone and with stepsig=0.001, on kin + nn2 + relstrikes=2 (0.8865 / 0.8386; stepsig=0.001
# 0.8858 / 0.8427).  Mac, one at a time.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
cd $P
export PATH=$HOME/.juliaup/bin:$PATH
OUT=experiments/runs/unseenindep
rm -f $OUT/done-mac
COMMON=(model=chain select=maxdev events=gold dev_sents=5 tags=false jointmin=10000 headconf=1.0 leftovers=greedy
  minctx=2 relevance=0.25 gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true domains=product domeps=0 headtrank=true dcstats=true
  neighbor2=true kinitems=true headkin=left,right relstrikes=2)
echo "=== start $(date)" > $OUT/summary-mac.txt
for c in "ui=unseenindep=true" "uisig=unseenindep=true stepsig=0.001"; do
  n=unseenindep_${c%%=*}
  julia --project=experiments experiments/ceiling.jl "${COMMON[@]}" workers=6 ${c#*=} note=$n > $OUT/$n.log 2>&1
  { echo "=== ${c%%=*}"; grep -E '^ALL|^score|recorded|ERROR|unseenindep' $OUT/$n.log; } >> $OUT/summary-mac.txt
done
echo "=== all done $(date)" >> $OUT/summary-mac.txt
touch $OUT/done-mac
