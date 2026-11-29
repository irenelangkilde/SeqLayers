#!/bin/bash
# The four seq + holdterm=step traces (user 2026-11-28), one at a time: each ceiling_explain re-records the events in
# the shared events dir, so one starting while another loads crashes it (bus error in joint_tables!), and the Mac's
# memory doesn't hold two.  holdtagred=true then holdabsorb=true, each 'How about right here ?' then three sentences.
P=/Users/irenelangkildegeary2015/Projects/crystallization/juliaNLP/SeqLayers
cd $P
export PATH=$HOME/.juliaup/bin:$PATH
OUT=experiments/runs/holdbox
rm -f $OUT/done-traceseq4
T=(model=chain select=maxdev events=gold dev_sents=5 workers=1 jointmin=10000 headconf=1.0 leftovers=greedy minctx=2
  relevance=0.25 gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true domains=product domeps=0 headtrank=true neighbor2=true
  kinitems=true headkin=left,right relstrikes=2 maxcached=30000000 holdbox=5 holdcomb=seq holdterm=step nopunct=true
  goldfix=false docs=40 maxlen=16 explaintop=2)
for v in tagred:holdtagred=true absorb:holdabsorb=true; do
  n=${v%%:*}; o=${v#*:}
  julia --project=experiments experiments/ceiling_explain.jl "${T[@]}" $o nsent=1 maxerr=16 "sent=How about right here" word=about > $OUT/trace-about-step$n.log 2>&1
  julia --project=experiments experiments/ceiling_explain.jl "${T[@]}" $o nsent=3 maxerr=2 > $OUT/trace-three-step$n.log 2>&1
done
touch $OUT/done-traceseq4
