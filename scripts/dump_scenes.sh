#!/bin/zsh
cd ~/RoboCare
ALL=(results/in_s53_ep7_pb.npz results/in_s51_ep6_pb.npz results/in_s51_ep16_pb.npz results/in_s52_ep17_pb.npz)
EX=${(j:,:)ALL}; B=/Applications/Blender.app/Contents/MacOS/Blender; NV=~/nvidia_assets_private/hospital_nv.blend
i=0
for f in $ALL; do i=$((i+1))
  [ -f results/agents_ep$i.json ] || EXCL="$EX" DUMPAGENTS=results/agents_ep$i.json $B -b $NV --python blender/render_v3.py -- $f results/x$i > results/dump_a$i.log 2>&1
  [ -f results/crowd_ep$i.npz ] || .venv_warp/bin/python scripts/crowd_newton.py results/agents_ep$i.json results/crowd_ep$i.npz > results/crowd_ep$i.log 2>&1
  EXCL="$EX" CROWD=results/crowd_ep$i.npz DUMPSCENE=ue_export/scene_ep$i.json $B -b $NV --python blender/render_v3.py -- $f results/x$i > results/dump_s$i.log 2>&1
done
echo ALLDONE > results/dump_scenes.done
