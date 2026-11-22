# sep_table.jl  --  learned separators (user 2026-11-21): for the attachment decision, how well each candidate separator
# slot S makes two feature slots A, B independent -- Q(A, B | S), the average error of the junction estimate
# l(a, b, s) ~ l(a, s) + l(b, s) - l(s) over value combinations seen in a sample of the recorded events, and Q0(A, B)
# without a separator (SeqLayers.sep_table).  Candidate separators: distance, direction, and the token's own and its
# immediate neighbours' features on both sides (link paths of at most one relation).  Saved as sep_table.jls next to the
# events, where holdsep=learned runs read it.
#
#   julia --project=experiments experiments/sep_table.jl [dev_eval.jl options] [seprecs=20000] [minw=20] [mincover=0.5]

include(joinpath(@__DIR__, "dev_eval.jl"))
const S = SeqLayers
DEFAULTS["seprecs"] = 20_000                                     # (records sampled for the table)
DEFAULTS["minw"] = 20
DEFAULTS["mincover"] = 0.5
for (k, v) in ("tags" => "true", "headconf" => 0.9, "headgold" => "", "domains" => "off", "domeps" => 1e-3, "prodbeta" => 1.0,
    "dcstats" => "false", "prodprops" => "", "prodw" => "", "sepdiag" => 0, "proddump" => "", "on" => "dev", "calibrate" => "false")
  DEFAULTS[k] = v                                               # (ceiling.jl options: accepted, unused here)
end
cfg = parse_cfg(["model=chain"; ARGS])
s = setup(cfg)
eventsdir, opts = s.recipe
specs = default_specs(wordclasses = s.wc, suffixes = s.sfx, noise = cfg["noise"], rootabsent = cfg["rootabsent"] == "true",
  projective = cfg["projective"] == "true", relations = cfg["relations"] == "true", headsdist = cfg["headsdist"] == "true",
  treerank = cfg["treerank"] == "true", headtrank = cfg["headtrank"] == "true", idxeq = cfg["idxeq"] == "true",
  kinitems = cfg["kinitems"] == "true", headkin = headkin_names(cfg), neighbor2 = cfg["neighbor2"] == "true",
  oclass = cfg["oclass"] == "true", bioes = cfg["bioes"] == "true", fwdsets = cfg["fwdsets"] == "true",
  shapeitems = cfg["shapeitems"] != "false", wc3 = s.w3)
m = ChainModel(eventsdir; opts...)
toks = specs[2]
ctx = toks.context
lp = S.LINKPATHS[toks]
pname(j) = (p = ctx[lp[j]]; join([String.(p.rels); String(p.feat)], "."))
sname(sl) = sl == 1 ? "distance" : sl == 2 ? "direction" : sl <= 2 + 2length(lp) ?
  (isodd(sl) ? "dep." : "cand.") * pname((sl - 1) ÷ 2) : "item$(sl - 2 - 2length(lp))"
seps = [1; 2; [s_ for j in eachindex(lp) if length(ctx[lp[j]].rels) <= 1 for s_ in (2j + 1, 2j + 2)]]
tk = S.typekey(:token, 1)
println("separator candidates ($(length(seps))): ", join(sname.(seps), ", "))
t = @elapsed T = S.sep_table(m, tk, seps; sample = cfg["seprecs"], minw = cfg["minw"], mincover = cfg["mincover"])
println("$(length(T)) slot pairs with supported value pairs, $(round(t; digits = 1)) s")
better = count(v -> !isempty(v[3]) && v[3][1][2] < v[1], values(T))
println("pairs where the best separator beats independence: $better of $(length(T))")
gains = sort([v[1] - v[3][1][2] for v in values(T) if !isempty(v[3])])
isempty(gains) || println("best separator's gain over independence (Q0 - Q): quartiles ",
  join([round(gains[max(1, round(Int, q * length(gains)))]; digits = 3) for q in (0.25, 0.5, 0.75)], " / "),
  "; below tau ($(cfg["tau"])) after: $(count(v -> !isempty(v[3]) && v[3][1][2] < cfg["tau"], values(T))) pairs")
# a few examples: the pairs with the largest gain from their best separator, by weight
ex = sort([(k, v) for (k, v) in T if !isempty(v[3]) && v[2] >= 200]; by = kv -> -(kv[2][1] - kv[2][3][1][2]))
for (k, v) in ex[1:min(end, 12)]
  println("  ", rpad(sname(k[1]) * " x " * sname(k[2]), 60), " Q0 ", round(v[1]; digits = 3), " -> ", sname(v[3][1][1]),
    " ", round(v[3][1][2]; digits = 3), " (weight ", round(Int, v[3][1][3]), ")")
end
path = joinpath(dirname(eventsdir), "sep_table.jls")
serialize(path, Dict(tk => T))
println("→ $path")
