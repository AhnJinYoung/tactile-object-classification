# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel; one experiment can also run data-parallel over several GPUs (`gpus=[...]`,
one worker per GPU, gradients averaged).

![Architecture at training time: target encoder, touch encoder, point transformer and actor](docs/figures/architecture.png)

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3
Built by `python scripts/report.py` into `docs/report/build/`; a build prints its file count and refuses more than 480
files, because the published artifact holds at most 512 (the Objects tab's images are packed into one sprite per view;
the page holds no data URIs, which would keep the shared page from opening outside the organization).

## Current state

_Updated after every change or finished experiment. Last update: 2026-12-15._

### Previous work done

- **What:** the night of 2026-12-14/15 and its visual report (Reports tab, v24a).
  - Scenes for the 67 GSO objects: shelf packing (`objects.packing: shelf`, 3 cm gaps, quarter-turn yaw +-15 deg, at
    least two objects) in a reachable zone of 0.40 x 1.05 m at (-0.55, 0.025) m found by `tacfind.diagnostics.reach_map`.
  - Hand force cap `hand_force_cap: 0.8`: every hand actuator at most 0.8 x the repo's table of real torque limits.
  - The chain v24a -> v24b -> v24c -> v25 -> v26 started; the user stopped it during v24a at 494 M of 1 B steps.
  - Softness checks (diagnostics only, nothing trained): rigidity decodability, a one-finger press, the contact
    stiffness calibration and the new rigidity scale.
  - Failure cases of v24a: all 39 training videos watched and sorted by type; three diagnosis videos on the page
    (timeline, one chapter per type, v24a against v6), built with CPU ffmpeg from the recorded clips (no simulation).
- **Why:** the user asked for v24 from scratch on the GSO objects with organised scenes and a sim-to-real force limit,
  then to see the night's results and the failure cases in video.
- **Results** (measured):
  - Scenes (20,000 per set): GSO training scenes hold 4.55 objects on average instead of 2.28, none with a single
    object; laptop, keyboard and coffee maker placed in 98-100 % of scenes (old 26-31 %).
  - v24a stopped at 493.9 M steps (iteration 941 of 1908, 4 H100 x 4096 worlds, 7 h). Mean of the last 10 logs:
    success 1.8 %, time in contact 2.7 % (v6 at the same steps: 55.6 % / 16.8 %). Contact share 0.05-0.2 % from about
    9 M to 330 M steps, 12-16 % from 330 M, 2-4 % from about 430 M while success began to rise.
  - The reward of v24a equals v6's (new point, new object, carried lift; over-force weight 0, sense 0 in both): nothing
    punishes contact. The settings that differ: GSO objects, shelf packing, zone, `hand_force_cap` 0.8, `njmax` 2048,
    explorer lattice, material randomisation.
  - When v24a touched before 330 M, 54-57 % of hand-object contacts were deeper than 5 mm and 81-84 % of pad readings
    above 30 N (v6 over the same steps: under 0.3 % and 27-41 %).
  - Failure types in the 39 clips (world 0 only, a small sample): before 320 M, 15 stay high, 10 leave the table
    (1 random start); after 320 M, 5 touch without closing (headset, square dish, woven basket), 4 come close without a
    touch, 3 leave the table, 1 near miss (the headset rises on the fingers, no grasp). No clip shows a closed grasp.
  - Softness: rigidity class (5 classes, unseen objects) decoded from touch at 0.40 balanced accuracy with the scripted
    explorer, joint angles and torque 0.27 (chance 0.20); with the v12 policy 0.25-0.26. Fingertip readings above 16 N:
    31 % with the 0.7 x URDF torque cap (new objects), 27 % without a cap (old objects).
  - Tests: `tests/test_report.py` and `tests/test_story.py` 60 passed; `node --test tests/js/*.test.js` 64 passed.
- **Not done:** no new simulation or GPU work (the user's rule for this report); the finger-press numbers come from
  the diagnostic run's log in the session, not from a saved file.

### Ongoing

- **What:** nothing runs. Three decisions wait for the user (also listed on the page):
  1. resume v24a from its last weights, or first change how hard touches are handled;
  2. which torque table is the real maximum (repo table or vendor URDF), and whether to cap the fingertip force at
     16 N;
  3. softness with touch as the main cue and a press-and-hold collection behaviour.
- **Why:** v24a learned far more slowly than v6 and the chain's gate (success 0.20) was out of reach.
- **Predictions (not results):** a scripted touch on the new scenes will show where the deep contacts come from
  (packed neighbours or thin and soft parts); with that fixed, v24a should touch early as v6 did.

- **What:** three runs prepared and tested, **not started**: they wait for the user's choice and approval.
  - **v21 `find_physics`**: v18 trained under realistic object physics (`configs/physics/realistic.yaml`, also
    `+physics=realistic` on any run): exact inertia; the four masses corrected (`env.objects.mass_fix`; estimates
    from scan volume x material density, to be replaced by weighed values); friction x0.5-1.2 (was 0.8-1.2); mass
    x0.7-2.0 (was 0.85-1.15); centre of mass moved along the object's longest axis by a uniform -25 % to +25 % of its
    length at every reset (new range form of `com_axis_shift`), plus the usual +-4 mm.
  - **v22 `find_dwell`**: v20 with two memory fixes (`policy.memory.clean_map`, `policy.memory.dwell`; nominal
    physics). Clean map: the grid records contacts and confidences only while nothing is carried; when a carry ends,
    its highest confidence and the "rejected" mark go to the cell where its pinch began. Dwell bonus instead of the
    new-cell bonus: 0.01 per step while a pad touches an object in a cell that is not rejected and has been touched
    for less than 1.5 s, never while carrying, never once the target was held; at most 1.0 per episode (5 s of such
    contact), against +10 for success and -5 for a wrong pick. A cell stands in for "an object" because the robot
    only knows its own contacts and the grid. New metric for every find run: `rollout/target_contact_before_lift_s`
    (seconds of pad contact on the target before its first lift).
  - **v23 `find_dwell_physics`**: both changes.
  Start weights for all three as v18 / v20: v12's actor and touch encoder with v14's perception, new input columns
  zero, so step 0 acts as v12. Budget unchanged: 1145 iterations x 4096 worlds x 2 GPUs = 300 M env steps each. The
  frozen perception (touch encoder v12, matcher v14) was trained under the legacy physics; the stress test showed
  its confidence unchanged under exact physics. The default config is unchanged, so every earlier run reproduces
  (tested). Tests (server CPU): all new unit tests pass (defaults identical, range shift, mass fix, clean map on
  hand-made carries, dwell window and bound, contact-before-lift metric), and the existing env, physics-gap,
  collect, object, memory-trace and find-training suites; the 5 failures of `tests/test_report.py` were there before
  this change. A CPU smoke of each run from the real v14 checkpoint (8 worlds, 4 iterations) logged the task metrics,
  `reward/mem_dwell` and the new metric, and wrote the three-view video; in v22's video the inset keeps its contact
  cells where an object was picked up while the hand carries it away (no trail). Smoke outputs deleted.
- **Why:** v21 asks whether training under the conditions that hurt v15 / v18 makes the policy robust to them, at
  what cost in the nominal evaluation. v22 asks whether paying the hand to stay on an object until the matcher has
  had its 1.5 s turns v20's "touched, never lifted" episodes into successes. v23 asks whether the two add up.
- **Predictions (not results):** v22 success 3-5 points above v20 (0.68 / 0.60 -> about 0.71-0.73 / 0.63-0.65),
  with fewer class B episodes and precision unchanged; v21 near v18 in the nominal evaluation (0.68 / 0.61, within
  about 2 points) but losing less under friction x0.5, mass x2 and a 30 % centre-of-mass shift; v23 about v22's
  success with v21's robustness. Each run about 5 h on 2 H100, as v18 / v20.

### Future works

| Step | What | Waits for |
|---|---|---|
| Run v21 / v22 / v23 | `+experiment=find_physics` / `find_dwell` / `find_dwell_physics`, 2 GPUs each; evaluate as v15 and re-run the stress test on the results | the user's choice and approval, free GPUs |
| Weighed masses | Weigh the marbles, toy airplane parts and Duplo bricks (and spot-check others) to replace the estimated `ycb.MASS_FIX` | access to the objects |
| Contact stiffness | Add pad and object stiffness to the stress test (not tested so far) | a decision |
| Recurrent actor | A GRU actor over z_touch / confidence so evidence accumulates across short touches without a hand-built map; a fallback if v22's dwell does not lift B | a decision |
| Closed-loop scene gate on v18 | `scripts/evaluate.py --run <v18> --pick-gate <dir> --gate-stat margin --gate-scene --gate-taus 0`: offline it lifts v18's precision to 0.97 / 0.93 | a decision |
| Longer confidence window | Label and input over more than 1.5 s, so confidence can approach 1 in a hold (also addresses class B and C) | a decision |
| Target-absent training | Mix `env.target_absent` scenes into training (reward a no-pick there) | a decision |
| Object-centred slots | Memory as per-object slots (position of a felt object, best confidence, lifted / rejected) instead of cells; larger change, after v22 | a decision |
| Catalogue variant | v18 with candidates = the whole object library instead of the scene's objects | a decision |
| Physics speed-up | Sweep-and-prune broadphase, larger timestep | a decision |
| GSO speed at 2048-8192 worlds | Rerun the bench sweep (`tacfind.train.bench`, YCB and GSO on the same idle GPU) | an idle GPU |
| Deep-contact check | Scripted touches on the new GSO scenes (CPU MuJoCo) to find where contacts deeper than 5 mm and pad readings above 30 N come from | a decision |
| Resume or restart v24a | From its last weights (494 M), or after the contact fix | decision 1 |
| v26 horizon | 30 s episodes if v26 times out often in the larger zone | v26's first results |
| Like-for-like zone | v24-v26 on the old 0.45 x 0.60 m zone with shelf packing, to separate the zone's effect | a decision |
| Squeeze test of the softness map | Press a pad into soft and rigid objects and compare the indentation with the material values | a decision |
| Verify GSO masses | Weigh or look up the masses estimated from material x volume (15 objects) | access to the objects |
| GSO dataset review | Decide on the 67 objects that need attention (51 too long for the hand, loose-piece scans, packs, mislabelled scans, look-alike pairs); the page now groups them under four headings | the user's review |
| Softness per point (v27 / v28) | Prepared on `exp/softness-points`: `+experiment=perception_soft_gso`, then `find_soft_gso` (softness on, rigidity channel on the target cloud, joint torque in the touch, 0.7 x URDF torque cap). Rigidity decoded from 1.5 s touch windows of the explorer: tactile 0.40, proprioception 0.27, chance 0.20 (5 classes, unseen objects) | v24c, the user's go |

## Runs

Every training run is called by its version. Facts are typed in `docs/report/runs.yaml`; the numbers come from the
run files fetched by `python scripts/milestone.py <version>`, which also regenerates this table and the report
page's Reports tab.

<!-- runs:begin (generated from docs/report/runs.yaml) -->
| Version | Name | Date | Reward | Physics | Env steps | Status | Outcome |
|---|---|---|---|---|---|---|---|
| v24a | blind touch + lift on the GSO dataset (v24, stage 1) | 2026-12-14 | new_point, new_object, lift | contacts stiff; arm force limit 40.0 N; staggered starts yes | 493.9 M | stopped | Stopped by the user at 494 M of 1 B env steps (941 of 1908 iterations, 2026-12-14 19:21 to 2026-12-15 02:16 UTC, 4 H100 x 4096 worlds). It avoided contact until about 330 M steps (contact share 0.05-0.2 %), then touched objects (12-16 % of steps, first touch within 5 s in about half of the episodes), and from about 430 M touched less (contact 2-4 %) while success began to rise: 1.8 % over the last 10 iterations (v6 at the same steps: 56 %). Below its gate (success 0.20, contact 0.08); v24b to v26 did not run. |
| v20 | find, memory + scene set | 2026-12-07 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.68 (v18 0.68), pick precision 0.92 (0.93), correct rejection 0.81 (0.83), F1 0.72 (0.74). Zero-shot: success 0.60 (0.61), pick precision 0.83 (0.83), correct rejection 0.76 (0.75), F1 0.66 (0.66). No difference from v18 beyond the noise (success -0.003 [-0.023, +0.018] / -0.007 [-0.028, +0.014]); as in v19 the memory turns never-reached episodes (581 -> 496 / 473 -> 370) into touched-not-lifted ones (297 -> 341 / 347 -> 469). |
| v19 | find, spatial memory | 2026-12-06 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.65 (v15 0.67), pick precision 0.87 (0.88), correct rejection 0.68 (0.72), F1 0.66 (0.69). Zero-shot: success 0.55 (0.54), pick precision 0.75 (0.77), correct rejection 0.66 (0.67), F1 0.59 (0.58). The memory brings the hand to the target more often (never reached 506 -> 465 / 424 -> 338) but those episodes end touched and not lifted; ablating the memory at evaluation costs at most 0.02-0.03 success. 56 % of its contact cells are painted during carries. |
| v18 | find, scene set | 2026-12-06 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.68 (v15 0.67), pick precision 0.93 (0.88), correct rejection 0.83 (0.72), F1 0.74 (0.69). Zero-shot: success 0.61 (0.54), pick precision 0.83 (0.77), correct rejection 0.75 (0.67), F1 0.66 (0.58). Below the offline scene gate (0.96 / 0.91): 23 % / 34 % of kept picks are not the scene argmax. |
| v17 | find, no matcher | 2026-12-05 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100), still rising slowly. Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.53 (v15 0.67), pick precision 0.64 (0.88), correct rejection 0.37 (0.72), F1 0.49 (0.69). Zero-shot: success 0.48 (0.54), pick precision 0.59 (0.77), correct rejection 0.38 (0.67), F1 0.46 (0.58). It lifts a touched target 0.88 of the time and a touched distractor 0.42 (v15 0.92 / 0.45), but keeps 79 % of its distractor carries (v15 18 %). |
| v16 | find, blind control | 2026-12-04 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Success 0.31, wrong pick 0.65, timeout 0.04; pick precision 0.33 = chance. Zero-shot: success 0.33, pick precision 0.34. Unchanged from step 0: the blind actor cannot pick the target. |
| v15 | find, with perception | 2026-12-04 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Success (target held) 0.69, wrong pick 0.08, timeout 0.22; pick precision 0.90 (chance 0.33); target touched in 0.81 of episodes; time to success 8.0 s. Zero-shot objects: success 0.57, wrong pick 0.17, pick precision 0.78. Flat from about 100 M steps. |
| v14 | perception, latent touch | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 150.2 M | done | Finished 150 M env steps (2 H100). Top-1 among the scene's objects 0.90 on training objects, 0.80 zero-shot (chance about 0.33); among the library 0.55 of 40 / 0.41 of 16. Confidence AUROC target vs distractor 0.93 training, 0.86 zero-shot. |
| v13 | perception, contact points | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 150.2 M | done | Finished 150 M env steps (2 H100). Top-1 among the scene's objects 0.86 on training objects, 0.78 zero-shot (chance about 0.33); among the library 0.49 of 40 / 0.39 of 16. Confidence AUROC target vs distractor 0.92 training, 0.85 zero-shot. |
| v12 | blind pinch, continued | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished 1 B env steps (4 H100, 4096 worlds each). Success 95 % from about 500 M steps on (same from normal starts), first touch within 5 s 95 %, holds surviving the shake 75 % at 500 M and 80 % from 600 M on, pad readings above 50 N 0.5 %. Showcase at 500 M: 98.5 % / 99 % in standard scenes (train / zero-shot), 76 % / 75 % with one object alone. |
| v10 | blind pinch, pregrasp curriculum | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 500.2 M | done | Finished at 500 M env steps. Success (pad clamp held 2 s at 10 cm under shake) 77 % of episodes at the end, 75 % from normal starts and 87 % from pregrasp starts, still rising; 95 % of lifted steps are thumb-against-finger clamps; 70 % of holds survive the shake; first touch within 5 s in 87 % of episodes; 1.1 % of pad readings above 50 N; all 40 objects held at least once (dice, wrench, marker, pitcher base lowest). |
| v9 | blind claw, thumb ladder | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 53.5 M | stopped | Stopped at 101 M env steps. The claw start and the thumb ladder did not change the wedge grasp - the hand left the claw at once and wedged objects between straight fingers; thumb contact 0.03 % of steps, clamp share 0, success 0. A scripted check then showed the top-down claw almost never clamps, while the tilted pinch does. |
| v8 | blind clamp, shaken hold | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 51.4 M | stopped | Stopped at 101 M env steps. The thumb-against-finger clamp was never discovered (clamp share of lifted steps 0.00003, success 0); the wedge grasp between straight fingers persisted. Gains kept for v9 are first touch within 5 s in 84 % of episodes, and pad readings above 50 N down to 1.2 %. |
| v7 | structured blind, touch + lift | 2026-12-01 | new_point, new_object, lift | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished at 1.0 B env steps. Lift success 78 % of episodes at the end (v6 84 %); gentler contact (6 % of pad readings above 50 N, v6 8 %); the belief error only fell from 0.31 to 0.22, the gate stayed near 59 % grasp / 28 % search / 14 % lift; the thumb pad pinch is never used. |
| v6 | blind, touch + lift | 2026-12-01 | new_point, new_object, lift | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished at 1.0 B env steps. Blind lift success about 84 % of episodes over the last 20 iterations and still rising, 40 of 40 objects lifted; about 21 % of pad readings above 30 N; the thumb pad pinch is never used. |
| v5 | privileged teacher, touch + lift | 2026-11-30 | new_point, new_object, lift | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished at 1.0 B env steps (extended from 500 M by pause and resume at 118 M). Lift success 99.6 % of episodes at the end, 40 of 40 objects lifted; 15 % of pad readings above 30 N. |
| v4 | lift only | 2026-11-30 | lift | contacts stiff; arm force limit 40 N; staggered starts yes | 180.9 M | stopped | Stopped with zero reward. An earlier short launch without the arm limit was aborted. |
| v3 | sparse grab + lift | 2026-11-30 | grab, lift | contacts stiff; arm force limit none; staggered starts yes | 18.4 M | stopped | Stopped with zero grabs. |
| v2 | blind collector, collision fixed | 2026-11-30 | sense, grab, lift | contacts soft; arm force limit none; staggered starts no | 189.3 M | stopped | Stopped by the user; the hand sank into objects (soft contacts). |
| v1 | blind collector | 2026-11-30 | sense, grab, lift | contacts soft; arm force limit none; staggered starts no | 113.8 M | invalid | Paused by the user when the collision fault was found. |
| v28 | find with softness on the GSO dataset | 2026-12-15 |  |  | n/a | planned |  |
| v27 | perception with softness on the GSO dataset | 2026-12-15 |  |  | n/a | planned |  |
| v26 | find on the GSO dataset | 2026-12-15 |  |  | n/a | planned |  |
| v25 | perception on the GSO dataset | 2026-12-15 |  |  | n/a | planned |  |
| v24c | blind pinch, continued on the GSO dataset (v24, stage 3) | 2026-12-15 |  |  | n/a | planned |  |
| v24b | blind pinch, pregrasp curriculum on the GSO dataset (v24, stage 2) | 2026-12-15 |  |  | n/a | planned |  |
| v23 | find, dwell + realistic physics | 2026-12-08 |  |  | n/a | planned |  |
| v22 | find, dwell + clean map | 2026-12-08 |  |  | n/a | planned |  |
| v21 | find, realistic physics | 2026-12-08 |  |  | n/a | planned |  |
| v11 | blind grab primitive | 2026-12-02 |  |  | n/a | planned |  |
<!-- runs:end -->

## First experiment: blind data collector (`exp/blind-collector`)

Status: **not started**, waiting for the user's OK after the pre-launch preview. Planned run: `blind_collector`,
4 H100 data-parallel, 4096 worlds each, 191 iterations = 100 M global env steps (overrides on the preset below).

- **Purpose.** A blind policy trained with PPO only to collect touch data for stages 1 (contrastive) and 2
  (confidence), in place of the scripted explorer. It is not used after that.
- **Observation (actor), 192 values:** arm joint angles and velocities (6 + 6), hand joint angles and velocities
  (22 + 22), current joint targets (28), tcp pose (9), flange wrench (6), fingertip pad wrenches (30), pad contact
  flags (5), contact points (15) and normals (15) in the pad frames, previous action (28); plus z_touch (128), the 1-D
  CNN touch encoder over the last H = 30 observations. No object positions, sizes or target. The critic also sees the
  privileged object state (80 = 8 slots x [position relative to the tcp, 6-D rotation, target flag]).
- **Action, 28 values in [-1, 1]:** joint-target increments, 6 arm joints (0.03 rad per step) and 22 hand joints
  (1/24 rad per step), at 20 Hz.
- **Reward per step** (any object, no target; `env.collect`, sense < lift < grab):
  - sense = `w_sense` (0.05) if any fingertip pad touches an object (pad-object contacts only: no table, no self
    contact);
  - grab = `w_grab` (1.0) if an object is held: the thumb pad and at least one other pad on the same object, without
    a break, for `grab_time` = 0.2 s, with its lowest point `held_clearance` = 1 cm above the table (a pinch of a
    resting object earns only sense);
  - lift = `w_lift` (0.5) x min(h / `lift_height`, 1), h = height of the held object's lowest point above the table,
    `lift_height` = 0.10 m;
  - plus the existing action-rate term `reward.action_rate` (0 by default). No other shaping.
- **Start pose:** per episode and world, tcp uniform over the object zone, height uniform between home and 3 cm
  above the tallest object, home orientation (`env.start.random`).
- **Episode end:** success when a held object stays at h >= 0.10 m for `hold_time` = 0.5 s, then the world resets;
  otherwise the 15 s time-out. Both ends are bootstrapped with the value (a truncation for PPO), so succeeding never
  costs the policy its per-step rewards.
- **Objects:** 40 training and 16 zero-shot YCB objects (zero-shot objects: objects never seen in training; only their shape (point cloud) is given), chosen by hand in the report's Objects tab (heavy and long
  ones included, e.g. bleach bottle 1.13 kg, hammer 34 cm). Soft, deformable and articulated objects (sponge, chain,
  padlock, scissors) are single rigid bodies. Scenes draw 3-8 objects; an object whose bounding circle meets an
  earlier one is left out, so scenes with large objects hold fewer.
- **Run:** `python scripts/launch.py collector` (`configs/sweep/collector.yaml`: `+experiment=collector` with seeds
  0, 1, 2, one GPU each) or one run `python scripts/train.py +experiment=collector`. Budget: 40 iterations x 4096
  worlds x 32 steps = 5.2 M env steps per run.
- **Measured:** per-step mean of each reward term (`reward/sense`, `reward/grab`, `reward/lift`,
  `reward/action_rate`), contact rate (`rollout/contact_frac`), grab rate (`rollout/grab_frac`), lift success rate
  (`rollout/success_rate`), per-object lift success (`lift_obj/<name>`, figure `lift_per_object.png`), PPO losses,
  throughput and memory; a three-view rollout video every 5 iterations and `curves.png`.
- **Predictions (not results):** contact rate rises first; grabs appear before lifts; light, mid-sized objects are
  lifted first and the heavy or flat ones (bleach bottle, plate, skillet lid) rarely within 5 M steps.
