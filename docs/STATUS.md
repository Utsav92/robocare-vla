# RoboCare VLA: honest status

Everything below was run on a Mac (Apple Silicon, MuJoCo 4.2 CPU, PyTorch MPS available). Nothing needs CUDA or Isaac.
Numbers marked **measured** come from `results/*.json` produced by the scripts in `scripts/`.
**Simulation only.** All people, patients and hospital data are synthetic.

## What exists and works

| Module | State |
|---|---|
| 3 Hospital digital twin (MuJoCo side) | Two floors, 24 rooms (reception, pharmacy, supply, laboratory, rehab, nursing, housekeeping, OR supply, storage, patient rooms 201-209), corridors, doorways, a working mocap elevator, shelves/cabinets, beds, bedside and handover tables, 4 package types, wheeled trolleys (4 free-spinning casters each, spawned but not yet driven). Procedural, in `robocare/hospital.py`; semantic layout is the single source of truth. |
| 1 Robot | Unitree G1 with Dex3 hands (MuJoCo Menagerie), head RGB-D camera (rendered), simulated 360-ray LiDAR (`mj_multiRay`). IMU/contact sensors exist in the model but are not used by any controller yet. |
| 10 Safety (rule layer) | Instruction screening (medication selection, dosage, injection, patient lifting, diagnosis, invasive procedures are refused), staff authorisation for restricted rooms and precaution rooms, human-aware speed caps (stop <0.5 m, 0.2 m/s <1 m, 0.5 m/s <2 m), e-stop hook, JSONL activity log. 14 unit tests (`tests/`). |
| 9 Task planning (rule-based) | Instruction -> structured task with a confidence score; low confidence -> staff assistance; step-wise execution with verification, drop detection, regrasp attempt, safe stop. **Not** a learned VLA. |
| G Navigation | LiDAR occupancy mapping, A* with temporary person discs, dynamic-window local planner, LiDAR-based person detection (hits on cells the static map saw empty), human-aware speed limits, authorised-zone enforcement (restricted rooms become obstacles), multi-floor routing through the elevator. **No visual SLAM**: pose is simulator ground truth. |
| B Delivery workflow | End-to-end: authorise -> go to shelf -> identify package with the head camera -> grasp -> (elevator) -> verify room -> place on the handover table -> notify staff. |
| 11 Bridge (recording) | `robocare/bridge.py` writes a UE-ready trajectory (cm, left-handed, bone transforms, joints, objects). **No Unreal project and no live streaming yet.** |
| 13 Dashboard | `dashboard/index.html`: 2-D replay of a recorded run + measured evaluation. Single robot, replay only, not live. |
| 14 Evaluation | `scripts/eval_delivery.py` (randomised episodes), `scripts/summarize_eval.py` (Wilson 95% CIs). |

## Simplifications that matter (read these before trusting a number)

- **Locomotion is not learned and the legs do not step.** The pelvis is held by a soft weld to a mocap anchor that the navigation stack drives as a unicycle (as in RoboDex). Balance, walking and whole-body control are therefore not exercised. Base jerk is the jerk of the kinematic base, not of leg joints.
- **Grasping is a kinematic attach** (equality weld to the torso) after an arm pose; package contact with fingers is not simulated here. Regrasp from the floor is also a kinematic attach (a real G1 would need a squat skill).
- **Placing teleports the package** onto the table surface after releasing it, then lets it settle; success is checked from the settled pose.
- **Package identity comes from a synthetic colour code** (head-camera colour segmentation + depth back-projection). It is not a trained detector.
- **Pedestrians are cooperative**: they walk a lane and stop if the robot is within 0.95 m ahead of them. The robot therefore never faces an adversarial person.
- **The map is built from operator-chosen survey poses** (the robot is placed, not driven), with ground-truth pose.
- Pass 1 of the evaluation exposed several bugs (undetected drop, deadlock with a stationary pedestrian, arrival tolerance). They were fixed and the evaluation was re-run; therefore the **held-out run on fresh seeds is the number to quote**, the re-run on the same seeds is a tuned number.

## Not built (honest list)

- Lightwheel EgoSuite-Open100K ingestion for hospital tasks, human-to-robot retargeting for these tasks, LeRobot dataset of hospital demonstrations (RoboDex has a retargeting + 40-episode Lightwheel pipeline for bag tasks that was not wired in).
- Imitation learning (BC / ACT / Diffusion) and PPO for these hospital skills; any learned VLA; hierarchical learned policy.
- Tasks A, C, D, E, F are now built as scripted harness-stack tasks (see the 2026-12-26 section at the end); they are NOT learned and not in the learned stack. Linen is an articulated panel, not cloth.
- Zipper, cloth, articulated doors/drawers in this scene.
- Speech I/O, human detection from camera, emergency-stop UI, contact-force limits (needs a contact-rich controller).
- Unreal Engine hospital, Lumen/Chaos/Control Rig, Sequencer/Movie Render Queue, 4K renders.
- Multi-robot, battery model, live dashboard.
- Generalisation across unseen layouts (single fixed layout; only people, start poses, items and rooms are randomised).
- Policy-inference latency (no learned policy yet); A* planning latency is reported.

## Measured results (simulation)

Held-out run, fresh seeds 200 (`results/eval_delivery_heldout.json`, summary `results/eval_summary_heldout.json`), 60 episodes of which 48 were valid delivery instructions:

- Valid deliveries correct (right item, right room): **48/48** (Wilson 95% CI 93-100%); 34/34 with pedestrians, 14/14 without.
- All 60 episodes handled as expected (success, or the correct refusal / staff request): **60/60**; the 12 forbidden / unauthorised / ambiguous instructions were all handled correctly.
- Injected package drop (11 episodes): all 11 detected, recovered by scan + regrasp and delivered.
- Collisions: **6 contacts in 4 of 48 valid episodes** (the left hand touching corridor walls while carrying; one wrist on furniture). Not zero.
- Closest approach to a person 0.80 m (median 1.08 m). Mean completion time 139 simulated seconds (p90 160 s), A* latency 51 ms, package localisation error 7.7 cm.
- Occupancy map IoU vs true geometry 0.69 (floor 0) / 0.80 (floor 1).

How to read this: **100% reflects how much is simplified** (kinematic base, kinematic grasp, cooperative pedestrians, one fixed layout, a rule-based parser fed with templated sentences, colour-coded packages).
It shows the navigation / safety / workflow plumbing is sound, not that a humanoid can do this in a hospital.

History (same code base): pass 1 on seeds 100 before fixes, 15/31 valid deliveries (`results/eval_*_pass1_before_fixes.json`);
after fixing the bugs it exposed, 28/29 on those same seeds (`..._pass2_same_seeds_after_fixes.json`, tuned, do not quote);
then the held-out run above.

## Update: Task H (trolley) and Blender assets

- **Task H, push a trolley** (`scripts/eval_trolley.py`): the robot goes round the trolley, takes the handle (kinematic grip, trolley held 0.9 m ahead of the pelvis), pushes it along an A* path planned with a larger footprint, parks it, checks parking error. First 20-episode run (seed 300): 14/20 parked within 0.35 m / 25 deg; failures were door-frame contacts, a pedestrian touching the trolley, stopping short. Fixed those (trolley-front clearance, final straight push, larger footprint); the re-run on fresh seeds 400 is in `results/eval_trolley_heldout.json`.
- **Bug found while doing this:** the weld pose for the carried package had the wrong sign (package sat behind the torso, my distance check was too loose to notice). Fixed; delivery was re-run on fresh seeds 300 (`results/eval_delivery_regression_seed300.json`). The earlier delivery numbers above were measured with the old sign.
- **Blender assets** exported for Unreal: see `assets/README.md`. Not yet imported into Unreal.

## Regression after the weld-sign fix, and NVIDIA assets

- Delivery on fresh seeds 300 (40 episodes, `results/eval_delivery_regression_seed300.json`): 34/35 valid deliveries (95% CI 85-99%), 39/40 handled as expected, 9/9 drop recoveries, 0 collisions. The one failure is the same north-room approach timeout (room 208, handover at (-12.2, 2.6)) seen earlier; it is a known flaky spot, not fixed.
- **NVIDIA asset library (Isaac Sim hospital scene, SimReady props) was NOT used.** The NVIDIA Isaac Sim Asset License (docs.isaacsim.omniverse.nvidia.com/6.3.0/common/license-isaac-sim-asset.html) allows use only "in systems with NVIDIA GPUs", forbids modifying or creating derivative works (so no Blender conversion), and forbids hosting or distributing any portion (so no public repo / shared Unreal project). That conflicts with this project (Apple Silicon, Blender/Unreal conversion, public-repo workflow). Props in `assets/` are original procedural work with no third-party licence.

## Bug-fix pass (2026-12-20)

Fixed:
1. **Drop inside the elevator** was never recovered: the `Dropped` exception was raised mid-ride and left the robot in the car. `ride_elevator` now finishes the ride, then raises, so recovery runs on the destination floor.
2. **Trolley navigation timeouts** (robot start inside the inflated safety margin, or boxed in at a door jamb): `costmap(relax=0.2)` when the start cell is blocked; in `goto`, when no person is within 2 m, the stall handler follows the global path slowly instead of reversing. The trolley approach now goes round via the corridor centre line.
3. `corridor_dock` moved to y=-0.2, off the pedestrian lane.
4. Added `tests/test_regressions.py` (weld direction for package and trolley, elevator drop, awkward trolley start). 18 tests pass.

Measured on fresh seeds after the fixes (simplifications unchanged: kinematic grasp, teleport place, cooperative pedestrians):
- Trolley (Task H), seed 1000, 30 episodes (the number to quote; earlier seeds 500/800 were used while debugging): 30/30 parked, mean position error 9.1 cm, 0 collision episodes.
  Intermediate: seed 500 29/30, seed 800 29/30 (both before the final stall fix).
- Delivery, seed 900, 60 episodes (clean, not used for tuning): 46/47 valid (CI 89-100%), 59/60 handled as expected, 12/13 drop recoveries, 1 collision episode (2 contacts). The failure is a drop recovery that gave up and requested staff (safe behaviour, but not recovered).
- Delivery seed 700 (run before the final stall fix, mid-debugging): 41/46; failures were north-room navigation timeouts. Seed 900 is after the fix.

Still open: occasional unrecovered drop (1/13), room 208 / far-shelf nav timeouts seen before the final stall fix (not re-seen in seed 900, but 60 episodes is small).

## Learned skills (2026-12-22) — measured, deterministic policy
- **Walker** (`checkpoints/walk/walker_v1.pt`, PPO, ~179M steps total, free-floating G1, random pushes, up to 3 kg payload, 15 s episodes, level-1 command range): 40 eval episodes, **1 fall (2%)**, mean length 745/750, |vx error| 0.083 m/s. Earlier 3 h checkpoint: 14/40 falls (35%). Not yet tested on the hospital floor or on stairs/ramps.
- **Bimanual lift** (`checkpoints/lift/lift_v1.pt`, PPO, 19M steps, pelvis fixed, friction/contact only, no weld): 50 eval episodes, **29 held the box at the carry pose for 50 steps (58%)**, 0 box-lost, mean peak lift 28.9 cm. Single fixed table and box (0.6 kg), small pose randomisation. `ckpt_best.pt` there is selected on fall rate and is not meaningful (8%).
- First lift attempt learned nothing: the exponential reach reward was ~0 because hands start ~0.45 m from the grasp points. Fixed with a dense distance term.
- Not built: place skill, walker+lift integration (legs balanced while arms move), navigation in the NVIDIA hospital with the walker, full learned delivery, IL/VLA.

## Learned manipulation + delivery pipeline (2026-12-22/23) — all numbers measured, deterministic policies, NO weld / harness
Chain: A* on the NVIDIA-hospital occupancy map (classical) gives (vx, wz) commands to a LEARNED walker; LEARNED lift, carry-arms, carry-gait legs, place, retract skills. Plain PPO, from scratch / fine-tuned, Apple-silicon CPU.
- **Walker v3** (`checkpoints/walk3/walker_v3.pt`): 0/30 falls plain, 2/30 with the arms in manipulation poses (random pushes, 15 s).
- **Lift v3** (free-floating base, walker v3 legs): 47/50 (94%) held the box at chest height for 50 steps with both hands (friction only); box never lost.
- **Carry-gait legs** (`checkpoints/walk5`): with the frozen learned carry-arm policy holding a real box, 29/30 (97%) 12 s episodes upright with the box. Mean distance walked is small (~1 m / 12 s) -- this policy is conservative; walker v3 alone holds the box in only 6/30.
- Found: a static arm pose cannot hold the box while walking (slips out in ~5 s even standing). The arm policy must stay in the loop.
- **Place** (post-carry start states, `checkpoints/place6`): 13/40 released the box on the target (7 cm mean error); 17/40 lost the box. Place trained only on fresh lift states released 0 after carrying.
- **Full delivery**: NOT yet successful (0/8 in the latest debug run). Failure causes seen: overshoot/lateral error at the destination, box loss during place, a few carry timeouts and drops.
- Bugs fixed on the way: static MuJoCo geoms cannot be moved after compile (tables are mocap bodies now); walker leg policy leaking between episodes; stations without a straight approach lane; reward local optima in place (hands never withdraw).
- Not yet done: BC/VLA (code written: `robocare/vla`, `scripts/collect_demos.py`, `train_vla.py`, `run_delivery_vla.py`, untested), Blender render of the learned run (`blender/render_learned.py`, untested), Lightwheel ingestion (gated), drawers/linen/inventory/patient items, dashboard.
- **Full learned delivery, 20 episodes, seed 21** (`results/learned_delivery_n20_a.json`): **2/20 fully succeeded** (lift -> 10-15 m A* route -> place -> retract, all learned skills, no weld). Failure counts: retract_failed 5, fell_during_place 5, carry_timeout 3, place_failed 2, box_dropped_during_carry 2, fell_during_carry 1. Not reliable.
- **Expert demonstrations** (`data_demos.npz`, 120 expert episodes, seed 77, 45,117 samples; a skill's samples kept only if that skill succeeded in the episode; full expert successes 17/120 = 14%).
- **Behaviour cloning, state-only MLP (privileged box/goal state)**, 40 epochs: held-out action MSE 0.0007; **6/20 full deliveries** (same stations as the 2/20 expert run; small sample).
- **VLA from scratch (64x64 head camera + instruction bag-of-words + arm proprioception, no privileged state)**, 30 epochs: held-out action MSE 0.0020, phase accuracy 99.9%; **0/20 full deliveries** (box dropped in lift 12, lift timeout 6, fell 2). Open-loop accuracy does not transfer to closed loop. Language = 5 paraphrases of ONE task, so it carries no task information. Walking commands come from the A* planner in both.
- **VLA + DAgger** (4 rounds x 40 mixed rollouts, 174,752 samples; `checkpoints/vla/dag_r3.pt`): **2/20 full deliveries** on the same stations (0/20 before DAgger). Failures: place_failed 6, box_dropped_during_carry 5, carry_timeout 4, retract_failed 2, fell 1. Pure-VLA (beta 0) rollouts during DAgger round 3: 3/40.
- **Render** (`blender/render_learned.py`): Cycles, NVIDIA hospital (private), SimReady box (CC-BY-4.0), NVIDIA medical characters (private), G1 meshes driven by the logged MuJoCo state of the VLA's successful delivery ep10 (`~/Desktop/RoboCare_renders/vla_delivery_ep10.mp4`, 220 frames at 15 fps, 960x540, every 7th sim step). Not 4K, not Unreal. Bugs fixed: USD import puts prototypes in a hidden collection (box was invisible); ceiling lights too dim at this location (added follow key/fill lights). The video contains NVIDIA-licensed assets: keep it private, do not publish.
- **Spec items not done**: Unreal Engine 5 export/Movie Render Queue, Lightwheel EgoSuite ingestion (gated), drawers/linen/inventory/patient items, live dashboard on the learned stack, end-to-end learned navigation (A* still plans).

## Multi-floor / multi-room learned stack (2026-12-23) — measured
World: `robocare/learn/multifloor.py` = the ORIGINAL two-floor procedural hospital (`robocare/hospital.py`, same layout as the first demo: corridors, 21 rooms, elevator shaft) driven with the LEARNED G1 (frozen learned walker v3; carry skills as before).  A* on a per-floor occupancy grid + pure pursuit give only the (vx, wz) command.  Elevator car = kinematic slide-joint platform (accel 0.25 m/s^2, 0.4 m/s) with its velocity set every substep.  Not NVIDIA-derived (shareable).
- **Elevator lesson**: a MOCAP car (positions only) makes contacts see zero velocity -> the walker fell on every descent.  A slide-joint body with qpos AND qvel set each substep (and collisions with the static building excluded) fixed it.  Car accel 0.5 -> 0.25 m/s^2 took up-rides from 7/10 to 10/10.
- **Learned-walker tours (no box)**: 8 stops/tour (3 ground-floor rooms, lift up, 3-4 first-floor rooms, lift down), random rooms and start pose: **18/20 complete tours (90%)**, 0 collisions in most; failures = 2 falls at the car doorway.  A 10-stop fixed tour: 10/10, 551 s simulated.  Earlier version (accel 0.5, short step budget): 14/20 then 17/20.
- **Learned multi-floor box DELIVERY (lift + carry + lift ride + carry + place + retract): 0 successes** in ~95 attempts across variants.  Failure mix (last 40 near-elevator attempts): corridor0 timeouts 14, box dropped/fell in corridor 8, place_failed 4 (errors 12-30 cm), elevator 5, others.  7/16 of the final runs reached the place step.  Carry-gait hazard on flat ground is ~1 failure per 55 s; a 60-120 s carry succeeds only ~2-4 in 10 (measured: carry3 arms + walk5 legs 120 s = 2/10).
- Carry-arm long-horizon PPO (`G1CarryLong`, 48 s episodes) did NOT clearly help (120 s: 4/10 best ckpt, 0/10 final).  A first attempt was invalid: I used the carry-gait legs as the lift legs, so most episodes failed at reset (fixed: lift with v3, then swap legs).
- Bugs found: `MF.advance` not storing `last_a` (policies saw zeros), env code using absolute pelvis height (now relative to floor `fz`), turning inside the car drifted the robot into the shaft edge (+-1.42 m): CCW in-place turn entering at y=-0.5 centres it.
- Video: `~/Desktop/RoboCare_renders/multifloor_tour_learned_walker.mp4` (2066 frames, 15 fps, 4x speed, EEVEE cutaway like the first demo, learned-walker tour incl. both lift rides).  No box delivery video: no delivery succeeded.
- Not done: a successful learned cross-floor delivery, trolley carrying, VLA on the multi-floor task, UE5 export.

## Session 2026-12-26: extra tasks, collision-free runs, busy hospital, Unreal polish — measured

**Five previously "not built" tasks now exist, on the harness stack (scripted, NOT learned).**
Seed 21, 30 episodes each, randomised start, people, items, counts, tokens and consent (`scripts/eval_extras.py`, results in `results/extras2/`):

| Task | Result | Notes |
|---|---|---|
| D drawer (open, take kit, close) | 30/30 | drawer is a slide joint driven by the robot's own hand motion |
| F inventory counting | 30/30 completed, 26/30 exact counts (86/90 per-type) | colour-code perception from the head camera |
| E linen fold + deliver | 30/30 | articulated 3-panel sheet with hinges, **not cloth** |
| A medical bag zipper | 26/30 | 4 safe-stops (2 navigation timeouts, 2 stuck); zipper lid is a driven slide joint |
| C patient items | 25/25 handled + 5/5 correct refusals | phone needs `consent=="PATIENT-OK"`; room_203 needs a staff token |

- **Collisions: 0 in all 150 episodes** (robot vs furniture, people, walls). Fixed by (1) a second LiDAR plane at 0.45 m so beds, bedside tables and chairs are in the occupancy map (hits only added, the robot's own legs excluded), (2) carrying with the widest body clearance that still has a path, falling back to narrower in doorways (`_stand_safe`), (3) a short back-off after each grasp, (4) standing on the open west side of the bedside table.
- **Sim-only simplifications:** grasps are kinematic welds, drawer/zipper are driven joints, the pelvis is a mocap-driven unicycle (legs do not step). The learned stack has none of these five tasks.
- Planner (`planner.py`) parses all five; unsupported-without-extras returns "unsupported".

**Delivery success rate was NOT meaningfully improved (negative result).**
- State-only BC (`checkpoints/vla/bc.pt`): 34/250 = 13.6% pooled (seeds 701-705), stations 8-20 m. By distance: 2-8 m about 44% (8/18), 8-12 m 15%, 12-20 m 10%.
- Phase ablation (40 eps): all-BC 6/40, BC with expert carry 0/40, all-expert 0/40. Carry is the weak link.
- Expert iteration (BC on its own successes, 4 rounds, plus a strict variant) gave 0-2%. Retraining BC on the original demos with a new seed also gives 0%: closed-loop lift is very sensitive to the training seed and the shipped `bc.pt` is a lucky seed. **Do not overwrite `bc.pt`.**
- `place8` is a broken in-progress experiment (94% falls); use carry3/carry4 + place7 + walk5.

**Busy hospital:** `blender/render_v3.py` takes `BUSY` (2.2 used): about 53 static and 65-70 walking people per episode; `scripts/dump_scenes_busy.sh`. Original scene dumps are kept as `ue_export/scene_epN.orig.json`.

**Unreal:** blue stairs were the teal checker tint in `M_Floor` (now neutral grey); dollhouse cut-away walls (`M_WallCut`, clipped above 1.4 m); translucent glass; per-episode clearance report `ue_export/clearance_epN.json` (props within 0.73 m of the path and static people within 0.93 m are dropped). Dark wedge/shard artefacts at some wall edges are likely NVIDIA-mesh back faces; the "Black" slot is mapped to the floor material in the latest render, effect to be checked.
Renders and the demo videos contain NVIDIA assets: private, kept in `~/Desktop/RoboCare_renders/`, never published.
