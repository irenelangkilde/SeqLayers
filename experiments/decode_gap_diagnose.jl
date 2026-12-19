# decode_gap_diagnose.jl -- compare predicted/gold CoNLL-U attachments by aligned character spans
#
# Usage:
#   julia experiments/decode_gap_diagnose.jl prefix=experiments/runs/foo/run limit=20
#   julia experiments/decode_gap_diagnose.jl pred=run-pred.conllu gold=run-gold.conllu out=errors.tsv
#
# The script is deliberately standalone: it reads CoNLL-U, aligns tokens by their character
# spans in the reconstructed text stream, and reports attachment errors for exactly matched
# token spans.  This makes it useful even when sentence boundaries differ between prediction
# and gold.

struct Tok
  id::Int
  form::String
  upos::String
  xpos::String
  head::Int
  deprel::String
  span::UnitRange{Int}
  sent_id::String
  doc_id::String
end

struct ParsedFile
  path::String
  text::String
  toks::Vector{Tok}
  bad_align::Int
  invalid_heads::Int
end

rootspan() = 0:-1
spanstr(s::UnitRange{Int}) = isempty(s) ? "ROOT" : string(first(s), "-", last(s))

function parse_args(args)
  cfg = Dict("pred" => "", "gold" => "", "prefix" => "", "limit" => "20", "out" => "", "treebank" => "")
  pos = String[]
  for a in args
    if occursin('=', a)
      k, v = split(a, '='; limit = 2)
      haskey(cfg, k) || error("unknown option $k")
      cfg[k] = v
    else
      push!(pos, a)
    end
  end
  if !isempty(cfg["prefix"])
    cfg["pred"] = cfg["prefix"] * "-pred.conllu"
    cfg["gold"] = cfg["prefix"] * "-gold.conllu"
  elseif length(pos) == 2
    cfg["pred"], cfg["gold"] = pos
  end
  (isempty(cfg["pred"]) || isempty(cfg["gold"])) && usage()
  cfg
end

function usage()
  println(stderr, "usage: julia experiments/decode_gap_diagnose.jl prefix=RUN_PREFIX [limit=20] [out=errors.tsv]")
  println(stderr, "   or: julia experiments/decode_gap_diagnose.jl pred=PRED.conllu gold=GOLD.conllu [limit=20] [out=errors.tsv]")
  exit(2)
end

function finish_sentence!(toks, global_text::IOBuffer, sent_text, rows, sent_id, doc_id)
  isempty(rows) && return 0
  base = position(global_text)
  base > 0 && write(global_text, ' ')
  write(global_text, sent_text)
  p = 1
  bad = 0
  spans = UnitRange{Int}[]
  for cols in rows
    form = cols[2]
    while p <= lastindex(sent_text) && isspace(sent_text[p])
      p = nextind(sent_text, p)
    end
    q = p
    ok = true
    for ch in form
      if q > lastindex(sent_text) || sent_text[q] != ch
        ok = false
        break
      end
      q = nextind(sent_text, q)
    end
    if !ok
      m = findnext(form, sent_text, p)
      if m === nothing
        bad += 1
        push!(spans, (base + p):(base + p - 1))
        continue
      end
      p = first(m)
      q = nextind(sent_text, last(m))
    end
    push!(spans, (base + p):(base + prevind(sent_text, q)))
    p = q
  end
  for (cols, sp) in zip(rows, spans)
    push!(toks, Tok(parse(Int, cols[1]), cols[2], cols[4], cols[5], parse(Int, cols[7]), cols[8],
      sp, sent_id, doc_id))
  end
  bad
end

function read_conllu_file(path)
  toks = Tok[]
  buf = IOBuffer()
  sent_text, sent_id, doc_id = "", "", basename(path)
  rows = Vector{String}[]
  bad_align = 0
  open(path) do io
    for line in eachline(io)
      s = strip(line)
      if isempty(s)
        bad_align += finish_sentence!(toks, buf, sent_text, rows, sent_id, doc_id)
        sent_text, sent_id = "", ""
        empty!(rows)
      elseif startswith(s, "# text =")
        sent_text = strip(s[length("# text =")+1:end])
      elseif startswith(s, "# sent_id =")
        sent_id = strip(s[length("# sent_id =")+1:end])
      elseif startswith(s, "# newdoc id =")
        doc_id = strip(s[length("# newdoc id =")+1:end])
      elseif !startswith(s, '#')
        cols = split(line, '\t')
        length(cols) >= 8 || continue
        occursin(r"[-.]", cols[1]) && continue
        push!(rows, cols)
      end
    end
  end
  bad_align += finish_sentence!(toks, buf, sent_text, rows, sent_id, doc_id)
  invalid = count(t -> t.head < 0 || t.head > count(u -> u.sent_id == t.sent_id && u.doc_id == t.doc_id, toks), toks)
  ParsedFile(path, String(take!(buf)), toks, bad_align, invalid)
end

function headspan(toks, tok)
  tok.head == 0 && return rootspan()
  same = [t for t in toks if t.sent_id == tok.sent_id && t.doc_id == tok.doc_id]
  1 <= tok.head <= length(same) || return nothing
  same[tok.head].span
end

function signed_distance(tokspan, head, ordered)
  head === nothing && return nothing
  isempty(head) && return 0
  ti = get(ordered, tokspan, nothing)
  hi = get(ordered, head, nothing)
  if ti === nothing || hi === nothing
    # Fall back to character-side comparison for unmatched predicted head spans.
    tc = (first(tokspan) + last(tokspan)) / 2
    hc = (first(head) + last(head)) / 2
    return hc < tc ? -1 : hc > tc ? 1 : 0
  end
  sign(hi - ti) * abs(hi - ti)
end

function distclass(d)
  d === nothing && return "invalid"
  d == 0 && return "root"
  p = d < 0 ? "L" : "R"
  a = abs(d)
  p * (a == 1 ? "1" : a == 2 ? "2" : a <= 5 ? "3-5" : "6+")
end

function errkind(gd, pd, gold_head, pred_head)
  pred_head === nothing && return "invalid_head"
  isempty(gold_head) && !isempty(pred_head) && return "missed_root"
  !isempty(gold_head) && isempty(pred_head) && return "false_root"
  (gd === nothing || pd === nothing) && return "invalid_head"
  sign(gd) != sign(pd) && return "wrong_side"
  abs(pd) < abs(gd) && return "too_near"
  abs(pd) > abs(gd) && return "too_far"
  "other"
end

function addcount!(d, key, n = 1)
  d[key] = get(d, key, 0) + n
end

function pct(n, d)
  d == 0 ? "0.000" : string(round(n / d; digits = 3))
end

function print_counts(title, counts; total = nothing, top = 20)
  println("\n$title")
  isempty(counts) && (println("  (none)"); return)
  rows = sort(collect(counts); by = kv -> (-kv[2], string(kv[1])))
  denom = something(total, sum(last, rows))
  println(rpad("value", 22), lpad("n", 8), lpad("share", 10))
  for (k, n) in rows[1:min(end, top)]
    println(rpad(string(k), 22), lpad(n, 8), lpad(pct(n, denom), 10))
  end
end

function headlabel(span, byspan)
  span === nothing && return "INVALID"
  isempty(span) && return "ROOT"
  t = get(byspan, span, nothing)
  t === nothing ? "span:" * spanstr(span) : "$(t.form)@$(spanstr(span))"
end

function main(args)
  cfg = parse_args(args)
  pred = read_conllu_file(cfg["pred"])
  gold = read_conllu_file(cfg["gold"])
  limit = parse(Int, cfg["limit"])

  gby = Dict(t.span => t for t in gold.toks)
  pby = Dict(t.span => t for t in pred.toks)
  ordered = Dict(t.span => i for (i, t) in enumerate(sort(gold.toks; by = t -> first(t.span))))
  matched = sort(collect(intersect(keys(gby), keys(pby))); by = first)

  kind_counts = Dict{String,Int}()
  dist_counts = Dict{String,Int}()
  deprel_counts = Dict{String,Int}()
  upos_counts = Dict{String,Int}()
  tree_counts = Dict{String,Int}()
  rows = NamedTuple[]
  uas = las = 0
  for sp in matched
    g, p = gby[sp], pby[sp]
    gh, ph = headspan(gold.toks, g), headspan(pred.toks, p)
    gh == ph && (uas += 1; g.deprel == p.deprel && (las += 1); continue)
    gd, pd = signed_distance(sp, gh, ordered), signed_distance(sp, ph, ordered)
    kind = errkind(gd, pd, gh, ph)
    dc = distclass(gd)
    tb = isempty(cfg["treebank"]) ? basename(cfg["gold"]) : cfg["treebank"]
    addcount!(kind_counts, kind)
    addcount!(dist_counts, dc)
    addcount!(deprel_counts, g.deprel)
    addcount!(upos_counts, g.upos)
    addcount!(tree_counts, tb)
    push!(rows, (ord = length(rows) + 1, kind = kind, gold_dist = dc, deprel = g.deprel, upos = g.upos,
      xpos = g.xpos, treebank = tb, sent_id = g.sent_id, doc_id = g.doc_id, token = g.form,
      span = spanstr(sp), gold_head = headlabel(gh, gby), pred_head = headlabel(ph, pby),
      pred_deprel = p.deprel))
  end

  println("pred: ", pred.path)
  println("gold: ", gold.path)
  println("gold tokens: ", length(gold.toks), "  pred tokens: ", length(pred.toks), "  matched spans: ", length(matched))
  println("token span recall: ", pct(length(matched), length(gold.toks)), "  precision: ", pct(length(matched), length(pred.toks)))
  println("matched-token UAS: ", pct(uas, length(matched)), "  LAS: ", pct(las, length(matched)))
  (gold.bad_align > 0 || pred.bad_align > 0) && println("alignment warnings: gold=", gold.bad_align, " pred=", pred.bad_align)
  (gold.invalid_heads > 0 || pred.invalid_heads > 0) && println("invalid head warnings: gold=", gold.invalid_heads, " pred=", pred.invalid_heads)
  print_counts("Wrong Attachments By Kind", kind_counts; total = length(rows))
  print_counts("Wrong Attachments By Gold Distance", dist_counts; total = length(rows))
  print_counts("Wrong Attachments By Gold Deprel", deprel_counts; total = length(rows), top = 25)
  print_counts("Wrong Attachments By Gold UPOS", upos_counts; total = length(rows))
  print_counts("Wrong Attachments By Treebank", tree_counts; total = length(rows))

  println("\nEarliest Wrong Attachments")
  if isempty(rows)
    println("  (none)")
  else
    println(join(("ord", "kind", "dist", "deprel", "upos", "token", "gold_head", "pred_head", "sent_id"), '\t'))
    for r in rows[1:min(end, limit)]
      println(join((r.ord, r.kind, r.gold_dist, r.deprel, r.upos, r.token, r.gold_head, r.pred_head, r.sent_id), '\t'))
    end
  end

  if !isempty(cfg["out"])
    header = ("ord", "kind", "gold_dist", "deprel", "upos", "xpos", "treebank", "sent_id", "doc_id", "token",
      "span", "gold_head", "pred_head", "pred_deprel")
    open(cfg["out"], "w") do io
      println(io, join(header, '\t'))
      for r in rows
        println(io, join((r.ord, r.kind, r.gold_dist, r.deprel, r.upos, r.xpos, r.treebank, r.sent_id,
          r.doc_id, r.token, r.span, r.gold_head, r.pred_head, r.pred_deprel), '\t'))
      end
    end
    println("\nwrote ", cfg["out"])
  end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
