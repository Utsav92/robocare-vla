#!/bin/zsh
cd ~/RoboCare
while pgrep -f render_v5_all.sh > /dev/null; do sleep 60; done
rm -rf results/demo_cmp; F=~/.local/bin/ffmpeg
.venv/bin/python scripts/compose_demo.py results/demo_cmp \
 "results/pr5_ep1:results/in_s53_ep7_pb.npz:results/in_bc_s53.json:7:x" "results/pr5_ep2:results/in_s51_ep6_pb.npz:results/in_bc_s51.json:6:x" \
 "results/pr5_ep3:results/in_s51_ep16_pb.npz:results/in_bc_s51.json:16:x" "results/pr5_ep4:results/in_s52_ep17_pb.npz:results/in_bc_s52.json:17:x" > results/demo_cmp.log 2>&1
for k in t e r; do $F -y -loglevel error -framerate 15 -pattern_type glob -i "results/demo_cmp/_tmp/${k}*.png" -c:v libx264 -pix_fmt yuv420p -crf 17 results/demo_cmp/$k.mp4; done
printf "file '%s'\n" $HOME/RoboCare/results/demo_cmp/t.mp4 $HOME/RoboCare/results/demo_cmp/e.mp4 $HOME/RoboCare/results/demo_cmp/r.mp4 > results/demo_cmp/list.txt
$F -y -loglevel error -f concat -safe 0 -i results/demo_cmp/list.txt -c copy ~/Desktop/RoboCare_renders/RoboCare_VLA_research_demo.mp4
