#!/bin/zsh
cd ~/RoboCare
while pgrep -f render_pp_all.sh > /dev/null; do sleep 60; done
F=~/.local/bin/ffmpeg; mkdir -p ~/Desktop/RoboCare_renders results/pp_clips
for i in 1 2 3 4; do [ -f results/pr_ep$i/f00100.png ] && $F -y -loglevel error -framerate 15 -i results/pr_ep$i/f%05d.png -c:v libx264 -pix_fmt yuv420p -crf 18 results/pp_clips/ep$i.mp4; done
[ -f results/pr_overview/overview.png ] && $F -y -loglevel error -loop 1 -t 4 -framerate 15 -i results/pr_overview/overview.png -vf "scale=1024:-2,pad=1024:576:0:(oh-ih)/2" -c:v libx264 -pix_fmt yuv420p results/pp_clips/ep0.mp4
rm -f results/pp_list.txt; for c in results/pp_clips/ep0.mp4 results/pp_clips/ep1.mp4 results/pp_clips/ep2.mp4 results/pp_clips/ep3.mp4 results/pp_clips/ep4.mp4; do [ -f $c ] && echo "file '$HOME/RoboCare/$c'" >> results/pp_list.txt; done
$F -y -loglevel error -f concat -safe 0 -i results/pp_list.txt -c copy ~/Desktop/RoboCare_renders/pick_place_populated_hospital.mp4
