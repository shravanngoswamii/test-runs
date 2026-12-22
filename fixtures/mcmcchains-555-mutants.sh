#!/bin/bash
# Each variant must make the concatenation tests fail, except "none".
f=src/chains.jl; cp $f /tmp/orig.jl; bad=0
for m in none base vcat-map cat3-map no-message message-first-only positional nan-fill all-parameters; do
  cp /tmp/orig.jl $f
  case $m in
    none) ;;
    base) git show "$BASE:$f" > $f ;;
    vcat-map) sed -i 's/return Chains(value, missing, name_map, c1.info)/return Chains(value, missing, c1.name_map, c1.info)/' $f ;;
    cat3-map) sed -i 's/return Chains(value, missing, name_map, new_info)/return Chains(value, missing, c1.name_map, new_info)/' $f ;;
    no-message) sed -i 's/isempty(filled) ||/true ||/' $f ;;
    message-first-only) sed -i 's/filled = setdiff(nms, .*/filled = setdiff(nms, names(c1))/' $f ;;
    positional) sed -i 's/column = Dict(zip(nms, eachindex(nms)))/column = Dict(zip(names(c), eachindex(names(c))))/' $f ;;
    nan-fill) sed -i 's/(missing, dims)$/(undef, dims); fill!(data, NaN)/' $f ;;
    all-parameters) sed -i 's/map(section -> intersect(section, added), c.name_map)/(parameters = added,)/' $f ;;
  esac
  if [ $m != none ] && cmp -s $f /tmp/orig.jl; then echo "$m: NOT APPLIED"; bad=1; continue; fi
  if julia --project=test -e 'using MCMCChains, Test; include("test/concatenation_tests.jl")' > /tmp/$m.log 2>&1; then r=pass; else r=fail; fi
  echo "== $m: $r"; grep -E "Test Failed|Error During|Test threw" /tmp/$m.log | head -5
  if [ $m = none ]; then [ $r = pass ] || { bad=1; tail -40 /tmp/$m.log; }; else [ $r = fail ] || bad=1; fi
done
exit $bad
