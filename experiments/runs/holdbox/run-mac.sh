#!/bin/bash
# Holding box (user 2026-11-17/19): each candidate's score from a cover of its features by maximal tuples -- priority
# queue by deviation from the prior, the 5 best extensions per pop back in the queue, unextendable tuples held until
# every feature reaching tau is covered; combined by naive Bayes (nb) or with each tuple's overlap with the earlier
# ones divided out (seq); seq also with stepsig=0.001.  On kin + nn2 + relstrikes=2 (0.8865 / 0.8386).  Mac.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
cd $P
export PATH=$HOME/.juliaup/bin:$PATH
OUT=experiments/runs/holdbox
rm -f $OUT/done-mac
COMMON=(model=chain select=maxdev events=gold dev_sents=5 tags=false jointmin=10000 headconf=1.0 leftovers=greedy
  minctx=2 relevance=0.25 gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true domains=product domeps=0 headtrank=true dcstats=true
  neighbor2=true kinitems=true headkin=left,right relstrikes=2)
echo "=== start $(date)" > $OUT/summary-mac.txt
for c in "seq=holdbox=5 holdcomb=seq" "nb=holdbox=5 holdcomb=nb" "seqsig=holdbox=5 holdcomb=seq stepsig=0.001"; do
  n=holdbox_${c%%=*}
  julia --project=experiments experiments/ceiling.jl "${COMMON[@]}" workers=6 ${c#*=} note=$n > $OUT/$n.log 2>&1
  { echo "=== ${c%%=*}"; grep -E '^ALL|^score|recorded|ERROR|holdbox' $OUT/$n.log; } >> $OUT/summary-mac.txt
done
echo "=== all done $(date)" >> $OUT/summary-mac.txt
touch $OUT/done-mac
