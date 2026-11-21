#!/bin/bash
# Holding-box traces with absorption (holdabsorb=true; user 2026-11-20): ceiling_explain with holdbox=5 holdcomb=seq (merging with every queue entry; coverage rule) -- 'How about right
# here ?' (word=about) and the first three short sentences with 1-2 wrong heads; each candidate shown gets its pops,
# held / discarded tuples and score terms.  Arg: tag.  Marks done-<tag>.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
cd $P
export PATH=$HOME/.juliaup/bin:$PATH
OUT=experiments/runs/holdbox
rm -f $OUT/done-$1
T=(model=chain select=maxdev events=gold dev_sents=5 workers=1 jointmin=10000 headconf=1.0 leftovers=greedy minctx=2
  relevance=0.25 gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true domains=product domeps=0 headtrank=true neighbor2=true
  kinitems=true headkin=left,right relstrikes=2 maxcached=30000000 holdbox=5 holdcomb=seq holdabsorb=true nopunct=true goldfix=false
  docs=40 maxlen=16 explaintop=2)
julia --project=experiments experiments/ceiling_explain.jl "${T[@]}" nsent=3 maxerr=16 "sent=How about right here" word=about > $OUT/trace-about-absorb2.log 2>&1
julia --project=experiments experiments/ceiling_explain.jl "${T[@]}" nsent=3 maxerr=2 > $OUT/trace-three-absorb2.log 2>&1
touch $OUT/done-$1
