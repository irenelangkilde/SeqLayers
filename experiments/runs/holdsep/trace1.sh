#!/bin/bash
# One-document holdbox trace with decision stats (the first short sentence with a wrong head; quick check on the Mac).
# Args: tag, extra options.  Marks done-<tag>.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
cd $P
export PATH=$HOME/.juliaup/bin:$PATH
OUT=experiments/runs/holdsep
TAG=$1; shift
rm -f $OUT/done-$TAG
T=(model=chain select=maxdev events=gold dev_sents=5 workers=1 jointmin=10000 headconf=1.0 leftovers=greedy minctx=2
  relevance=0.25 gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true domains=product domeps=0 headtrank=true neighbor2=true
  kinitems=true headkin=left,right relstrikes=2 maxcached=30000000 holdbox=5 holdcomb=seq nopunct=true goldfix=false
  docs=1 maxlen=16 explaintop=2 dcstats=true)
julia --project=experiments experiments/ceiling_explain.jl "${T[@]}" "$@" nsent=1 maxerr=16 > $OUT/trace1-$TAG.log 2>&1
touch $OUT/done-$TAG
