#!/bin/bash
# Holding-box traces of the best holdbox run, seq + holdterm=step (0.8838 / 0.8258; user 2026-11-27): 'How about right
# here ?' (word=about; nsent=1 stops after its doc) and the first three short sentences with 1-2 wrong heads; each
# candidate shown gets its pops, held / discarded tuples and score terms.  Runs on the Mac, the two in parallel.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
cd $P
export PATH=$HOME/.juliaup/bin:$PATH
OUT=experiments/runs/holdbox
rm -f $OUT/done-tracestep
T=(model=chain select=maxdev events=gold dev_sents=5 workers=1 jointmin=10000 headconf=1.0 leftovers=greedy minctx=2
  relevance=0.25 gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true domains=product domeps=0 headtrank=true neighbor2=true
  kinitems=true headkin=left,right relstrikes=2 maxcached=30000000 holdbox=5 holdcomb=seq holdterm=step nopunct=true
  goldfix=false docs=40 maxlen=16 explaintop=2)
julia --project=experiments experiments/ceiling_explain.jl "${T[@]}" nsent=1 maxerr=16 "sent=How about right here" word=about > $OUT/trace-about-step.log 2>&1 &
julia --project=experiments experiments/ceiling_explain.jl "${T[@]}" nsent=3 maxerr=2 > $OUT/trace-three-step.log 2>&1 &
wait
touch $OUT/done-tracestep
