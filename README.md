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

_Updated after every change or finished experiment. Last update: 2026-12-07._

### Previous work done

- **What:** v19 `find_memory` and v20 `find_memory_scene` finished (300 M env steps each, 2 H100; v19 2026-12-06
  21:19 - 2026-12-07 02:10 UTC, v20 2026-12-07 02:11-07:21 UTC) and were evaluated exactly as v15: training and
  zero-shot objects, seed 0, 128 worlds x 32 mean-action and x 8 sampled-action episodes, target on the table and
  absent, CPU MuJoCo backend, same clip lists; failure records with the grid trace of the same rollouts
  (`tacfind/diagnostics/memory_trace.py`), failure taxonomy and clips. v19 also: memory probes (1,024 mean-action
  episodes per split; v15, v19, and v19 with what the actor reads of the memory zeroed / frozen at reset / frozen
  except the time left / frozen except hand xy and time left) and first-layer column norms. Analyses:
  `python -m tacfind.diagnostics.memory_use <store> <out> [version]` (tables (a)-(e) "Why the memory did not raise
  success" in the Evaluation blocks of v19 and v20; without probes it writes (c)-(e)) and `scene_use` paired against
  the base run (v19 vs v15, v20 vs v18). v20's evaluation clips were chosen offline from its failure records with
  the evaluation's own rule (`find_clips.choose`; checked to reproduce all 11 of v19's clips) and filmed with
  `--refilm`, because its evaluation was started without `--clips`. Weights:
  huggingface.co/napalna/tactile-v19-find-memory, huggingface.co/napalna/tactile-v20-find-memory-scene.
- **Why:** v15's failures looked like search failures (12 % / 10 % of episodes never reach the target, most wrong
  picks before the target was touched) that a memory of where the hand has been and what it felt should fix (v19);
  v20 asks whether that memory and v18's scene statistics (better pick decisions) add up.
- **Results** (measured; mean action, 4,096 + 4,096 episodes per split; training / zero-shot objects; 95 % Wilson
  intervals in the report's tables):

  | | v20 memory + scene | v18 scene set | v19 memory | v15 matcher | v17 direct |
  |---|---|---|---|---|---|
  | success | 0.68 / 0.60 | 0.68 / 0.61 | 0.65 / 0.55 | 0.67 / 0.54 | 0.53 / 0.48 |
  | wrong pick | 0.06 / 0.13 | 0.05 / 0.13 | 0.09 / 0.18 | 0.09 / 0.16 | 0.30 / 0.34 |
  | timeout | 0.26 / 0.27 | 0.27 / 0.26 | 0.25 / 0.26 | 0.24 / 0.29 | 0.17 / 0.18 |
  | pick precision | 0.92 / 0.83 | 0.93 / 0.83 | 0.87 / 0.75 | 0.88 / 0.77 | 0.64 / 0.59 |
  | correct rejection | 0.81 / 0.76 | 0.83 / 0.75 | 0.68 / 0.66 | 0.72 / 0.67 | 0.37 / 0.38 |
  | F1 | 0.72 / 0.66 | 0.74 / 0.66 | 0.66 / 0.59 | 0.69 / 0.58 | 0.49 / 0.46 |
  | accuracy | 0.74 / 0.68 | 0.75 / 0.68 | 0.67 / 0.61 | 0.70 / 0.61 | 0.45 / 0.43 |
  | target never touched | 0.17 / 0.19 | 0.19 / 0.23 | 0.19 / 0.24 | 0.20 / 0.24 | 0.36 / 0.36 |

  Sampled actions (1,024 + 1,024): success v20 0.68 / 0.64, v18 0.72 / 0.64, v19 0.67 / 0.55, v15 0.69 / 0.58;
  precision 0.90 / 0.83, 0.93 / 0.84, 0.86 / 0.74, 0.88 / 0.76. Training-time metrics (mean of the last 10 logs):
  v20 success 0.70, wrong pick 0.05, timeout 0.24, precision 0.93, zero-shot 0.59 / 0.81; v18 0.69, 0.05, 0.25,
  0.93, 0.60 / 0.80; v19 0.68, 0.10, 0.22, 0.88, 0.58 / 0.77. Differences beyond the noise (95 % Newcombe intervals,
  mean action): v20 - v18 success -0.003 [-0.023, +0.018] / -0.007 [-0.028, +0.014], precision -0.009
  [-0.023, +0.004] / +0.003 [-0.017, +0.022]; only correct rejection on training objects differs, -0.022
  [-0.039, -0.006]. v19 - v15 success -0.018 [-0.038, +0.003] / +0.009 [-0.013, +0.030]; correct rejection -0.043
  [-0.063, -0.023] on training objects; on zero-shot objects wrong pick +0.021 [+0.004, +0.037], timeout -0.031
  [-0.051, -0.012]. Failure classes (of 4,096): never reached A v15 506 / 424 -> v19 465 / 338, v18 581 / 473 ->
  v20 496 / 370; touched, never lifted B 232 / 286 -> 297 / 378 and 297 / 347 -> 341 / 469; lifted, let go C
  233 / 472 -> 254 / 338 and 209 / 232 -> 228 / 250; wrong pick D 362 / 670 -> 385 / 754 and 222 / 529 -> 252 / 514;
  false pick F 1,119 / 1,326 -> 1,288 / 1,380 and 692 / 1,014 -> 779 / 977. B episodes see the target for 0.25 /
  0.50 s (v19), 0.20 / 0.50 s (v20) at a confidence of 0.08-0.11 (successes 2.6 s).

  Diagnosis of v19 (the same holds for v20; tables (a)-(e) on the report page):
  (a) The actor reads the memory, weakly: its first-layer memory columns grew from 0 to 0.82 (visited), 0.92
  (contact), 1.00 (conf_max), 1.12 (set-down), 0.21 (age), 0.96 / 0.92 (best-cell offset), 0.16 (time left), next to
  z_diff 0.48 and the confidence 0.56. Ablations (1,024 episodes per split, success / never reached): v19 0.65 / 0.53,
  0.10 / 0.08; memory zeroed 0.64 / 0.53, 0.16 / 0.14; frozen at reset 0.63 / 0.51, 0.17 / 0.14; frozen except the
  time left 0.64 / 0.51, 0.15 / 0.15; frozen except hand xy and time left 0.64 / 0.52, 0.17 / 0.14; v15 0.66 / 0.52,
  0.14 / 0.12. Removing the memory costs reach, hardly success (within the ±0.03 noise of 1,024 episodes).
  (b) Search against v15 (same probe scenes): visited cells 0.30 / 0.31 (v15 0.30 / 0.31), objects touched 1.98 /
  2.01 (1.98 / 2.05), touched before a pick 1.75 / 1.78 (1.82 / 1.84), re-entered a set-down cell 0.28 / 0.25 of the
  episodes with one (0.34 / 0.38), came back to a left best cell 0.33 / 0.28 (0.37 / 0.47), lifts at the best cell
  0.61 / 0.57 (0.60 / 0.56). Never-reached episodes on the same scenes 107 / 78 (v15 144 / 119), closest approach
  3.4 / 3.2 cm (5.7 / 4.6 cm), hand-target distance after 5 s 0.30-0.34 m (v15 0.36-0.41 m).
  (c) Carry paint: 56 % of contact cells and 65 % / 64 % of conf_max cells were written during carries, 47 % / 48 %
  of contact cells lie off every object's start footprint; when the target was touched, the best cell lies on it in
  31 % / 33 % of episodes, on another object 19 %, on no object 50 % / 48 % (v20: 52 %, 64 % / 62 %, 34 %).
  (d) Bonus: 0.40 per episode of the 0.6 cap (v20 0.42); 78 % earned in 0-5 s, 20 % in 5-10 s, 2 % later; cap
  reached by 39 % / 38 % of episodes at a median 7.5 / 7.4 s, by 99 % of class A episodes.
  (e) Never reached (465 / 338 episodes): target inside the grid 0.99 / 0.98, inside the object zone 0.95 / 0.93;
  closest tcp approach 3.6 / 3.4 cm, within 5 cm in 69 % / 71 %, the hand searched low over a target cell in 88 % /
  87 %, touched another object in 95 %, still in contact in the last 5 s in 61 %; median hand-target distance 0.30,
  0.33, 0.31, 0.34, 0.33 m at 0, 5, 10, 15, 19 s (successes 0.27 -> 0.01 m).
  v20's paired decisions against v18: 27 % / 34 % of kept picks are not the scene argmax (v18 23 % / 34 %), keep /
  release follows p_target with AUROC 0.96 / 0.93 (v18 0.97 / 0.93); it lifts a touched distractor in 0.30 / 0.39.
  Videos (frames of the latest training videos and of 5+ clips per version): the contact panel of the inset shows
  long L- and U-shaped strips of contact cells along carries, and v20's conf_max panel a strip of bright cells while
  a distractor is carried at confidence 0.58; class A clips (`train_A`: d toy airplane next to a chain) show the hand
  returning to the same two objects next to the target for 15 s; class B (`train_B`: plate) touches the target at 5 s
  at confidence 0.10, then goes back to the bowl and marbles; C (`train_C`: skillet lid) lifts the target at cos
  +0.62 but confidence 0.11 and releases it, never returning; D (`heldout_D`: baseball for orange) is a near-tie of
  the touch similarity (0.38 vs 0.39). v20: `heldout_B` (cracker box) touches the target at 4.9 s with p_target
  0.99 but a confidence of 0.05 and does not lift it; `heldout_D` (baseball for peach) lifts at a confidence of 0.74
  and p_target 0.81, which fall to 0.30 / 0.30 (margin -0.20) by the pick, kept anyway; `train_absent_pick_1` keeps a
  tomato soup can at a confidence of 0.02 and margin -0.30; `train_present_none_1` lifts the target at 0.09 and
  releases it, then touches the hammer and marbles until the limit.

  Interpretation (not measured): the memory does what it was built for only half-way. It brings the hand near and
  onto the target more often, but a target touched for a fraction of a second at a confidence near 0.1 is not
  recognised, so the episodes move from A to B and success does not change. The map the actor reads is mostly carry
  paint, so 'go back to the best cell' points at a carry path half the time; and the bonus is earned in the first
  seconds and capped, so it rewards an early sweep rather than the slow, deliberate re-touch these failures need.
  The scene statistics (v18) and the memory act on different stages (decision vs reach) and did not interact.

### Ongoing

- Nothing of ours runs on the server.

### Future works

| Step | What | Waits for |
|---|---|---|
| Recommended: v21 dwell + clean map | v20 with the grid's carry paint removed (contact and conf_max only while not carrying; a carried object's confidence written to the cell where its lift began) and the new-cell bonus replaced by a contact-dwell bonus on felt objects (up to the 1.5 s confidence window per object, none once the target is held), so the actor is paid to finish recognising what it touches. Prediction (not a result): B falls toward v15's 232 / 286, success rises 3-5 points over v18 / v20 (to about 0.71 / 0.64), precision unchanged | a decision |
| Recurrent actor | A GRU actor over z_touch / confidence so evidence accumulates across short touches without a hand-built map; a fallback if v21's dwell does not lift B | a decision |
| Closed-loop scene gate on v18 | `scripts/evaluate.py --run <v18> --pick-gate <dir> --gate-stat margin --gate-scene --gate-taus 0`: offline it lifts v18's precision to 0.97 / 0.93 | a decision |
| Longer confidence window | Label and input over more than 1.5 s, so confidence can approach 1 in a hold (also addresses class B and C) | a decision |
| Target-absent training | Mix `env.target_absent` scenes into training (reward a no-pick there) | a decision |
| Object-centred slots | Memory as per-object slots (position of a felt object, best confidence, lifted / rejected) instead of cells; larger change, after v21 | a decision |
| Catalogue variant | v18 with candidates = the whole object library instead of the scene's objects | a decision |
| Physics speed-up | Sweep-and-prune broadphase, larger timestep | a decision |

## Runs

Every training run is called by its version. Facts are typed in `docs/report/runs.yaml`; the numbers come from the
run files fetched by `python scripts/milestone.py <version>`, which also regenerates this table and the report
page's Reports tab.

<!-- runs:begin (generated from docs/report/runs.yaml) -->
| Version | Name | Date | Reward | Physics | Env steps | Status | Outcome |
|---|---|---|---|---|---|---|---|
| v20 | find, memory + scene set | 2026-12-07 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.68 (v18 0.68), pick precision 0.92 (0.93), correct rejection 0.81 (0.83), F1 0.72 (0.74). Zero-shot: success 0.60 (0.61), pick precision 0.83 (0.83), correct rejection 0.76 (0.75), F1 0.66 (0.66). No difference from v18 beyond the noise (success -0.003 [-0.023, +0.018] / -0.007 [-0.028, +0.014]); as in v19 the memory turns never-reached episodes (581 -> 496 / 473 -> 370) into touched-not-lifted ones (297 -> 341 / 347 -> 469). |
| v19 | find, spatial memory | 2026-12-06 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.65 (v15 0.67), pick precision 0.87 (0.88), correct rejection 0.68 (0.72), F1 0.66 (0.69). Zero-shot: success 0.55 (0.54), pick precision 0.75 (0.77), correct rejection 0.66 (0.67), F1 0.59 (0.58). The memory brings the hand to the target more often (never reached 506 -> 465 / 424 -> 338) but those episodes end touched and not lifted; ablating the memory at evaluation costs at most 0.02-0.03 success. 56 % of its contact cells are painted during carries. |
| v18 | find, scene set | 2026-12-06 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.68 (v15 0.67), pick precision 0.93 (0.88), correct rejection 0.83 (0.72), F1 0.74 (0.69). Zero-shot: success 0.61 (0.54), pick precision 0.83 (0.77), correct rejection 0.75 (0.67), F1 0.66 (0.58). Below the offline scene gate (0.96 / 0.91): 23 % / 34 % of kept picks are not the scene argmax. |
| v17 | find, no matcher | 2026-12-05 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100), still rising slowly. Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.53 (v15 0.67), pick precision 0.64 (0.88), correct rejection 0.37 (0.72), F1 0.49 (0.69). Zero-shot: success 0.48 (0.54), pick precision 0.59 (0.77), correct rejection 0.38 (0.67), F1 0.46 (0.58). It lifts a touched target 0.88 of the time and a touched distractor 0.42 (v15 0.92 / 0.45), but keeps 79 % of its distractor carries (v15 18 %). |
| v16 | find, blind control | 2026-12-04 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Success 0.31, wrong pick 0.65, timeout 0.04; pick precision 0.33 = chance. Zero-shot: success 0.33, pick precision 0.34. Unchanged from step 0: the blind actor cannot pick the target. |
| v15 | find, with perception | 2026-12-04 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Success (target held) 0.69, wrong pick 0.08, timeout 0.22; pick precision 0.90 (chance 0.33); target touched in 0.81 of episodes; time to success 8.0 s. Zero-shot objects: success 0.57, wrong pick 0.17, pick precision 0.78. Flat from about 100 M steps. |
| v14 | perception, latent touch | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 150.2 M | done | Finished 150 M env steps (2 H100). Top-1 among the scene's objects 0.90 on training objects, 0.80 zero-shot (chance about 0.33); among the library 0.55 of 40 / 0.41 of 16. Confidence AUROC target vs distractor 0.93 training, 0.86 zero-shot. |
| v13 | perception, contact points | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 150.2 M | done | Finished 150 M env steps (2 H100). Top-1 among the scene's objects 0.86 on training objects, 0.78 zero-shot (chance about 0.33); among the library 0.49 of 40 / 0.39 of 16. Confidence AUROC target vs distractor 0.92 training, 0.85 zero-shot. |
| v12 | blind pinch, continued | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished 1 B env steps (4 H100, 4096 worlds each). Success 95 % from about 500 M steps on (same from normal starts), first touch within 5 s 95 %, holds surviving the shake 75 % at 500 M and 80 % from 600 M on, pad readings above 50 N 0.5 %. Showcase at 500 M: 98.5 % / 99 % in standard scenes (train / zero-shot), 76 % / 75 % with one object alone. |
| v11 | blind grab primitive | 2026-12-02 |  |  | n/a | planned |  |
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
