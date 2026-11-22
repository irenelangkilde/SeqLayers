#!/bin/bash
# Holding box on First Worker (user 2026-11-19): the Mac couldn't hold it (the record cache reached 12-21 GB per worker),
# so here with maxcached capped at 30M entries, 6 workers, one configuration at a time; memory logged every 5 minutes.
# On kin + nn2 + relstrikes=2 (0.8865 / 0.8386).  Args: tag, then configs as name=options (comma-separated).
# Marks done-<tag>.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
cd $P
export PATH=$HOME/.juliaup/bin:$PATH
OUT=experiments/runs/holdbox
TAG=$1; shift
rm -f "$OUT/done-$TAG"
COMMON=(model=chain select=maxdev events=gold dev_sents=5 tags=false jointmin=10000 headconf=1.0 leftovers=greedy
  minctx=2 relevance=0.25 gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true domains=product domeps=0 headtrank=true dcstats=true
  neighbor2=true kinitems=true headkin=left,right relstrikes=2 maxcached=30000000)
( while [ ! -f "$OUT/done-$TAG" ]; do echo "$(date '+%T') $(free -g | sed -n 2p)" >> $OUT/mem-$TAG.log; sleep 300; done ) &
echo "=== start $(date)" > $OUT/summary-$TAG.txt
for c in "$@"; do
  n=holdbox_${c%%=*}
  julia --project=experiments experiments/ceiling.jl "${COMMON[@]}" workers=6 $(echo "${c#*=}" | tr ',' ' ') note=$n > $OUT/$n.log 2>&1
  { echo "=== ${c%%=*} ($(date '+%T'))"; grep -E '^ALL|^score|recorded|ERROR|holdbox|holdsep|holdcond' $OUT/$n.log; } >> $OUT/summary-$TAG.txt
done
echo "=== all done $(date)" >> $OUT/summary-$TAG.txt
touch $OUT/done-$TAG
