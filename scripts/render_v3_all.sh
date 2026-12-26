#!/bin/zsh
cd ~/RoboCare
ALL=(results/in_s53_ep7_pb.npz results/in_s51_ep6_pb.npz results/in_s53_ep3_pb.npz results/in_s52_ep17_pb.npz)
EX=${(j:,:)ALL}
i=0
for f in $ALL; do i=$((i+1)); EXCL="$EX" SPP=12 /Applications/Blender.app/Contents/MacOS/Blender -b ~/nvidia_assets_private/hospital_nv.blend --python blender/render_v3.py -- $f results/pr3_ep$i > results/pr3_ep$i.log 2>&1; done
EXCL="$EX" OVERVIEW=1 SPP=24 /Applications/Blender.app/Contents/MacOS/Blender -b ~/nvidia_assets_private/hospital_nv.blend --python blender/render_v3.py -- ${ALL[1]} results/pr3_overview > results/pr3_overview.log 2>&1
F=~/.local/bin/ffmpeg; mkdir -p results/pp3_clips
for i in 1 2 3 4; do [ -f results/pr3_ep$i/f00100.png ] && $F -y -loglevel error -framerate 15 -i results/pr3_ep$i/f%05d.png -c:v libx264 -pix_fmt yuv420p -crf 18 results/pp3_clips/ep$i.mp4; done
[ -f results/pr3_overview/overview.png ] && $F -y -loglevel error -loop 1 -t 4 -framerate 15 -i results/pr3_overview/overview.png -vf "scale=1024:-2,pad=1024:576:0:(oh-ih)/2" -c:v libx264 -pix_fmt yuv420p results/pp3_clips/ep0.mp4
rm -f results/pp3_list.txt; for c in results/pp3_clips/ep0.mp4 results/pp3_clips/ep1.mp4 results/pp3_clips/ep2.mp4 results/pp3_clips/ep3.mp4 results/pp3_clips/ep4.mp4; do [ -f $c ] && echo "file '$HOME/RoboCare/$c'" >> results/pp3_list.txt; done
$F -y -loglevel error -f concat -safe 0 -i results/pp3_list.txt -c copy ~/Desktop/RoboCare_renders/pick_place_hospital_v2_people_colour.mp4
