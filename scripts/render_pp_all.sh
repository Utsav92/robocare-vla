#!/bin/zsh
cd ~/RoboCare
ALL=(results/in_s53_ep7_pb.npz results/in_s51_ep6_pb.npz results/in_s53_ep3_pb.npz results/in_s52_ep17_pb.npz)
EX=${(j:,:)ALL}
i=0
for f in $ALL; do i=$((i+1)); EXCL="$EX" SPP=12 /Applications/Blender.app/Contents/MacOS/Blender -b ~/nvidia_assets_private/hospital_nv.blend --python blender/render_populated.py -- $f results/pr_ep$i > results/pr_ep$i.log 2>&1; done
EXCL="$EX" OVERVIEW=1 SPP=24 /Applications/Blender.app/Contents/MacOS/Blender -b ~/nvidia_assets_private/hospital_nv.blend --python blender/render_populated.py -- ${ALL[1]} results/pr_overview > results/pr_overview.log 2>&1
