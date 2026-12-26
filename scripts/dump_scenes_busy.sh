#!/bin/zsh
# busier hospital: BUSY multiplies the number of props, conversation groups, ward rounds, trolley nurses and walkers
cd ~/RoboCare
BUSY=${BUSY:-2.2}; export BUSY
ALL=(results/in_s53_ep7_pb.npz results/in_s51_ep6_pb.npz results/in_s51_ep16_pb.npz results/in_s52_ep17_pb.npz)
EX=${(j:,:)ALL}; B=/Applications/Blender.app/Contents/MacOS/Blender; NV=~/nvidia_assets_private/hospital_nv.blend
i=0
for f in $ALL; do i=$((i+1))
  EXCL="$EX" DUMPAGENTS=results/agents_busy_ep$i.json $B -b $NV --python blender/render_v3.py -- $f results/xb$i > results/dump_ab$i.log 2>&1
  .venv_warp/bin/python scripts/crowd_newton.py results/agents_busy_ep$i.json results/crowd_busy_ep$i.npz > results/crowd_busy_ep$i.log 2>&1
  EXCL="$EX" CROWD=results/crowd_busy_ep$i.npz DUMPSCENE=ue_export/scene_ep$i.json $B -b $NV --python blender/render_v3.py -- $f results/xb$i > results/dump_sb$i.log 2>&1
  grep -a "people:" results/dump_sb$i.log
done
echo BUSYDONE > results/dump_busy.done
