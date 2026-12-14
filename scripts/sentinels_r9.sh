#!/bin/bash
# Touch runs_v4/DONE_<group> once all ten seeds of a training group have written last.pt.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs_v4
while true; do
  all=1
  for g in "P_fog:runs_v4/fog/GNN-P" "P_real_geant2012:runs_v4/real_geant2012/GNN-P" \
           "P_real_nobel_germany:runs_v4/real_nobel_germany/GNN-P" "I_fog:runs_v4/fog/GNN-I" \
           "DQN:runs_v3/fog/DQN" "W2:runs_v3/fog/PPO-w2" "W7:runs_v3/fog/PPO-w7" "W20:runs_v3/fog/PPO-w20" \
           "PF_fog:runs_v4/fog/GNN-PF" "PF_real_nobel_germany:runs_v4/real_nobel_germany/GNN-PF" \
           "PF_real_geant2012:runs_v4/real_geant2012/GNN-PF"; do
    name=${g%%:*}; pre=${g#*:}
    [ -f runs_v4/DONE_$name ] && continue
    n=$(ls ${pre}_s{0,1,2,3,4,5,6,7,8,9}/last.pt 2>/dev/null | wc -l)
    if [ "$n" -eq 10 ]; then touch runs_v4/DONE_$name; echo "$(date +%T) DONE_$name"; else all=0; fi
  done
  [ $all -eq 1 ] && break
  sleep 60
done
