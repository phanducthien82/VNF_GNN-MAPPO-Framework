#!/bin/bash
# Touch runs_v5/DONE_<group> once all ten seeds of an R10 training group have written last.pt.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs_v5
while true; do
  all=1
  for g in "RT_c4.5:runs_v5/fog_c4.5/GNN" "RT_c3:runs_v5/fog_c3/GNN" "RT_c6:runs_v5/fog_c6/GNN" \
           "H_geant:runs_v5/real_geant2012/GNN-H" "C_geant:runs_v5/real_geant2012/GNN-C"; do
    name=${g%%:*}; pre=${g#*:}
    [ -f runs_v5/DONE_$name ] && continue
    n=$(ls ${pre}_s{0,1,2,3,4,5,6,7,8,9}/last.pt 2>/dev/null | wc -l)
    if [ "$n" -eq 10 ]; then touch runs_v5/DONE_$name; echo "$(date +%T) DONE_$name"; else all=0; fi
  done
  [ $all -eq 1 ] && break
  sleep 60
done
