#!/bin/zsh
cd ~/RoboCare
while [ ! -f /tmp/ue_run_all.done ]; do sleep 20; done
U=$HOME/RoboCareUE/render; rm -rf results/demo_ue; F=~/.local/bin/ffmpeg
.venv/bin/python scripts/compose_demo.py results/demo_ue \
 "$U/ep1:results/in_s53_ep7_pb.npz:results/in_bc_s53.json:7:x" "$U/ep2:results/in_s51_ep6_pb.npz:results/in_bc_s51.json:6:x" \
 "$U/ep3:results/in_s51_ep16_pb.npz:results/in_bc_s51.json:16:x" "$U/ep4:results/in_s52_ep17_pb.npz:results/in_bc_s52.json:17:x" > results/demo_ue.log 2>&1
for k in t e r; do $F -y -loglevel error -framerate 15 -pattern_type glob -i "results/demo_ue/_tmp/${k}*.png" -c:v libx264 -pix_fmt yuv420p -crf 17 results/demo_ue/$k.mp4; done
printf "file '%s'\n" $HOME/RoboCare/results/demo_ue/t.mp4 $HOME/RoboCare/results/demo_ue/e.mp4 $HOME/RoboCare/results/demo_ue/r.mp4 > results/demo_ue/list.txt
$F -y -loglevel error -f concat -safe 0 -i results/demo_ue/list.txt -c copy ~/Desktop/RoboCare_renders/RoboCare_VLA_research_demo_unreal.mp4
echo ASSEMBLED > results/demo_ue/done
