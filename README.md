# SeqLayers

SeqLayers is an experimental tokenizer, tagger and dependency parser written in Julia. It doesn't use neural networks
or trained weights. Every decision is estimated directly from counts of similar situations in a treebank, and each
decision can be traced back to the counts behind it.

It is a research prototype, not a drop-in parser. Its accuracy is well below current neural parsers (see
[Results](#results)), and the experiment scripts assume the author's directory layout. Its interest is in the
approach: a parser whose every decision is a transparent, count-based estimate.

## How it works

**Layers.** A document is processed as a stack of sequence layers: characters → tokens → sentences. Each layer is a
grid of rows (features, relations and pending decisions) by columns (positions). Decisions in the character layer
mark where tokens and sentences end. Committed decisions create the columns of the layer above, so tokenization,
tagging and parsing run interleaved rather than as a pipeline.

**Easy-first search.** All pending decisions from every layer share one agenda, and the most confident one is
committed first. Each commitment adds context for the decisions still pending: a token's tag, a word's head, or a
sentence boundary.

**Decisions.** A token's decisions are its tags (UPOS, XPOS and a few morphological ones), its head (attachment)
and its dependency relation. Properties of the head, such as its tag, direction and distance, are separate
decisions too. The attachment is chosen by combining its own estimate with the head-property estimates under the
constraint that they must agree.

**Count-based estimates.** Training reduces each treebank decision to records: the candidate values, which one was
chosen, and the features around it. To score a candidate, the main model (`ChainModel`, `src/chain.jl`) builds a
*chain* of conditioning features. Starting from the prior odds, it repeatedly adds the feature that changes the
candidate's odds the most. The odds are recomputed from the joint counts of the whole feature set each time, so a
redundant feature changes almost nothing and evidence isn't counted twice. Features left out of the chain
("leftovers") are added afterwards, each conditioned on a context that the data still supports.

**Traces.** `experiments/ceiling_explain.jl` prints, for chosen sentences, every candidate's chain step by step:
the features, their record counts and the change in log odds. Wrong decisions can be diagnosed directly from the
evidence that produced them.

## Results

All numbers are for English Universal Dependencies treebanks.

**Full pipeline from raw text** on a development slice: 2,899 words drawn from the dev sets of EWT, GUM,
GUMReddit, ESLSpok and CHILDES, with a training sample of 500 sentences per treebank.

| | token F1 | UAS | LAS |
| --- | ---: | ---: | ---: |
| best decode | 0.993 | 0.745 | 0.689 |
| perfect-context ceiling | (gold tokens) | 0.887 | 0.839 |

The ceiling scores each decision with every other decision at its gold value. The gap between the two rows comes
mostly from decisions made in a poor order or on wrong context during decoding.

**UD v2.2 English EWT test set**, in the CoNLL 2018 shared-task setting (raw text in, official scorer), with the
model trained on the full EWT training set:

| tokens | sentences | UPOS | UAS F1 | LAS F1 |
| ---: | ---: | ---: | ---: | ---: |
| 97.81 | 73.56 | 92.05 | 72.96 | 68.36 |

For comparison, the best 2018 system on this treebank reached 84.57 LAS F1.

Every run is logged: `experiments/results.csv` holds full decodes, and `experiments/ceiling.csv` holds ceiling runs.
Each run's options are recorded in its `model` column.

## Getting started

**Requirements:** Julia 1.11 or later (developed on 1.11–1.13). The library depends only on `DataStructures` and
`FunctionWrappers`.

```sh
git clone https://github.com/irenelangkilde/SeqLayers.git
cd SeqLayers
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=experiments -e 'using Pkg; Pkg.instantiate()'   # the experiment scripts' environment
julia --project=. test/runtests.jl                              # unit tests on a small built-in sample
```

**Data.** Download the treebanks you want from [universaldependencies.org](https://universaldependencies.org/).
Then write a corpus list: a text file with one training `.conllu` path per line (lines starting with `#` are
ignored). For example:

```
/data/ud/UD_English-EWT/en_ewt-ud-train.conllu
/data/ud/UD_English-GUM/en_gum-ud-train.conllu
```

Each treebank's dev file is found by replacing `-ud-train` with `-ud-dev` in its path, or with `-ud-test` if you
pass `devsplit=test`. Pass the list as `corpus=<file>`, or set the environment variable `SEQLAYERS_CORPUS` to its path
once.

**Evaluate a full decode** (tokenization, tagging and parsing from raw text). This is the configuration of the best
decode above, without the optional word classes:

```sh
julia --project=experiments experiments/dev_eval.jl corpus=my_corpus.txt \
  model=chain select=maxdev events=gold dev_sents=5 jointmin=10000 leftovers=greedy minctx=2 relevance=0.25 \
  gate=0.5 countmin=10000 rootabsent=true redundant=true poolsigma=0.1 poolmarginal=drop poolkeepgen=true \
  greedyby=odds leftsmooth=evidence ctxmode=accum projective=true softheads=true headtrank=true \
  stepscore=posneg posnegrestart=true posnegafter=true posnegonly=heads candmemo=true attachwait=true \
  rescoreevery=16 neighbor2=true kinitems=true headkin=left,right suffixes=3 relstrikes=1 workers=4
```

Results go to `experiments/results.csv`. Add `conllu_out=<prefix>` to also write the predictions as CoNLL-U.

**Score the perfect-context ceiling** with `experiments/ceiling.jl`. It takes the same options as `dev_eval.jl`;
results go to `experiments/ceiling.csv`.

**Trace decisions** with `experiments/ceiling_explain.jl`. It also takes the same options, plus
`sent=<text>` and `word=<form>` to choose what to explain.

Every option is documented at the top of `experiments/dev_eval.jl`, and the model internals in comments at the top
of each `src/` file. The first run with a given configuration records the training events under `experiments/work/`.
That takes about 10 minutes and about 4 GB for the default training sample, and the events are reused until the
source changes.

## Repository layout

| path | contents |
| --- | --- |
| `src/SeqLayers.jl` | module entry point and overview |
| `src/types.jl`, `src/engine.jl` | layers, columns, relations, the agenda loop |
| `src/specs.jl` | the default layers: features, context paths, decisions, constraints |
| `src/models.jl` | the model interface, smoothing, simple count models |
| `src/chain.jl` | `ChainModel`: chains of conditioning features, leftovers, joint-count tables |
| `src/lattice.jl` | `LatticeModel`: an earlier model based on a Möbius expansion over feature subsets |
| `src/domains.jl` | combining the attachment with the head-property decisions |
| `src/suffixarray.jl`, `src/wordclass.jl` | character index, suffix and word-class features |
| `src/driver.jl`, `src/conllu.jl` | training, evaluation, CoNLL-U input and output |
| `test/` | unit tests |
| `experiments/` | evaluation, ceiling and trace scripts, diagnostics, result logs |
| `experiments/runs/` | logs and launch scripts of individual experiments (machine-specific paths) |

## Status

This is active research. Most of the work so far is in `ChainModel` and the ceiling experiments, and the commit
history records each experiment with its result. The current focus is the gap between the decode and the
perfect-context ceiling, and how the head-property estimates are combined.

Word-class features (`wclasses=`) use word clusters built in a separate project that isn't included here (also
count-based: PPMI and SVD over word-context counts), so leave that option off.
