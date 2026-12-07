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

- **What:** v17 `find_direct` finished (300 M env steps, 2 H100, 2026-12-06 16:20-21:17 UTC) and was evaluated exactly
  as v15 and v18: `scripts/evaluate.py --find-eval <dir> --failures <dir>` on training and zero-shot objects, seed 0,
  128 worlds x 32 mean-action and x 8 sampled-action episodes, target on the table and absent, CPU MuJoCo backend,
  same clip lists; failure taxonomy and failure clips as for v15. Paired analysis against v15: `python -m
  tacfind.diagnostics.scene_use` (it now also reports, for any actor, lift selection and keep / release against the
  matcher's logged confidence; Evaluation section of v17 on the report page). Weights:
  huggingface.co/napalna/tactile-v17-find-direct.
- **Why:** to answer whether the matcher is needed, or whether the actor can learn the touch-vs-target comparison
  itself when it gets the target's shape code z_target (128-d) instead of the matcher's z_diff and confidence.
- **Results** (measured; mean action, 4,096 + 4,096 episodes per split; training / zero-shot objects):

  | | v17 direct | v15 matcher | v16 blind | v18 scene set |
  |---|---|---|---|---|
  | success | 0.53 / 0.48 | 0.67 / 0.54 | 0.33 / 0.30 | 0.68 / 0.61 |
  | pick precision | 0.64 / 0.59 | 0.88 / 0.77 | 0.34 / 0.32 | 0.93 / 0.83 |
  | correct rejection | 0.37 / 0.38 | 0.72 / 0.67 | 0.04 / 0.04 | 0.83 / 0.75 |
  | F1 | 0.49 / 0.46 | 0.69 / 0.58 | 0.28 / 0.27 | 0.73 / 0.66 |
  | accuracy | 0.45 / 0.44 | 0.70 / 0.61 | 0.18 / 0.17 | 0.75 / 0.68 |

  Sampled actions: v17 success 0.53 / 0.50, precision 0.62 / 0.60, rejection 0.35 / 0.36 (v15 0.69 / 0.58,
  0.88 / 0.76, 0.68 / 0.62). Failure classes (of 4,096, v15 -> v17): wrong picks D 362 -> 1,242 / 670 -> 1,383 (85 % /
  84 % before the target was touched, kept at a confidence of 0.01 / 0.04); false picks F 1,119 -> 2,551 / 1,326 ->
  2,519; false rejections C 233 -> 102 / 472 -> 128; never reached A 506 -> 413 / 424 -> 321; touched, not lifted B
  232 -> 168 / 286 -> 271. What the direct actor does: it lifts a touched target in 0.88 / 0.83 of cases and a touched
  distractor in 0.42 / 0.43 (v15 0.92 / 0.88 vs 0.45 / 0.53); its first lift is the target in 0.61 / 0.58 of episodes
  (v15 0.58 / 0.51, chance 0.33 / 0.32). It then lets go of only 21 % / 19 % of its distractor carries (v15 82 % /
  79 %) and 12 % / 13 % of its target carries (v15 16 % / 26 %). Its keep / release does not follow the matcher's
  confidence 1 s into the carry (AUROC 0.50 / 0.54 on distractors; v15 0.92 / 0.94; with the carry's maximum
  0.66 / 0.71, which grows with carry length). Search: 1.51 / 1.55 objects touched (v15 1.99 / 2.03), target touched
  in 0.64 / 0.64 of episodes (0.80 / 0.76), 1.0 carries per episode (1.4 / 1.5); median time to success 6.0 / 6.5 s
  (6.9 / 7.0), to a wrong pick 5.3 / 5.4 s (6.8 / 6.5). Look-alike scenes (felt shape < 4 mm): precision 0.44 (v15
  0.62) / 0.33 (0.45). Target absent: false pick 0.62 / 0.61 (v15 0.27 / 0.32); the picked object is the absent
  target's most similar one in 44 % / 38 % (chance 30 % / 29 %). Training: pick precision 0.39 at 25 M, 0.56 at 100 M,
  0.61 at 200 M, 0.64 at 300 M (v15 0.86 at 100 M, flat after); 0.60 on zero-shot objects at the end. Videos: the hand
  goes to one object, lifts it and holds it to the pick even at a confidence near 0 (frames of `train_absent_pick_1`,
  `heldout_absent_pick_1`, the latest training video); in `train_present_none_1` it touches the target and a can
  within 6 s, then hovers without contact until the 20 s limit.

  Interpretation (not measured): the matcher is needed for v15's level within this budget. The direct actor did build
  a comparison of its own from z_touch and the shape code, but only at the touch: it chooses what to lift nearly as
  well as v15. What it did not learn is to re-check a lifted object and put a wrong one down, which is where v15 gains
  most of its precision; a memoryless MLP that sees a constant code and a touch window gets no growing evidence during
  a carry, and the value of putting a wrong object down reaches it only through the later +10 / -5 outcome, a sparse
  signal for PPO. Limits: one seed; same 300 M budget; a constant 128-d code and a memoryless MLP, so a different
  architecture (a recurrent actor, or a learned comparison head trained by RL alone) could do better. The curve still
  rises slowly; a longer run is predicted (prediction, from saturating and log-linear fits of the last 270 M steps) to
  reach a pick precision of about 0.64-0.72 at 600 M, still well below v15's 0.88-0.90, so it is not worth the GPUs
  for this question.

### Ongoing

- **What:** v19 `find_memory` runs since 2026-12-06 21:19 UTC on GPUs 2 and 3 of the H100 server (authorised for
  the night by the user; like v15: 2 GPUs x 4096 worlds, 1145 iterations = 300 M env steps; run
  `20261206-211910_v19_find_memory`). v19 = v15 plus a spatial memory (`policy=memory`,
  `tacfind/envs/spatial_memory.py`): an 8 x 8 grid fixed to the table with, per cell, searched / felt an object /
  the matcher's highest confidence / a lifted object set down there / time since the visit, plus the hand's xy, the
  best confidence and the offset to its cell, the searched fraction and the time left (327 inputs, zero-initialised
  columns), built only from the robot's own pad positions, pad contacts and the matcher's output; a new-cell bonus of
  0.03, at most 0.6 per episode, none once the target was held. v20 `find_memory_scene` (v19 + v18's scene-set
  inputs) is prepared; a launcher on the server starts it if two of GPUs 0-3 become idle. v17 finished and
  was evaluated (Previous work done).
- **Why:** v15's failures are mostly search and memory failures: 12 % / 10 % of episodes never reach the target, and
  in 312 of 362 wrong picks the target was never touched (the 1.5 s window forgets what was checked); v18's scene
  inputs raised pick precision but not coverage.
- **Measured so far:** the first 5 iterations follow v15's (success 0.29, wrong pick 0.59 at iteration 4; v15 0.29,
  0.61); rollout throughput 18.5 k env steps/s (v15 18.6 k); searched fraction of the grid at episode end 0.16.
- **Predicted outcomes (predictions):** timeouts and never-reached-target episodes fall below v15's (0.22 / 12 %),
  the searched fraction rises, and lifts at the best-confidence cell become frequent; success rises a few points
  above v15 (0.69 at training time), pick precision stays near v15's 0.90 (the memory does not change what one touch
  can tell).

### Future works

| Step | What | Waits for |
|---|---|---|
| v19 report | Milestone, evaluation and report as for v17 / v18 | v19's end |
| Closed-loop scene gate on v18 | `scripts/evaluate.py --run <v18> --pick-gate <dir> --gate-stat margin --gate-scene --gate-taus 0`: offline it lifts v18's precision to 0.97 / 0.93 | a decision |
| Scene-relative release | Reward or shape the keep / release decision on the margin rather than the absolute confidence (v18 follows the confidence) | a decision |
| Carry-time check without a matcher | If the matcher-free route matters: a recurrent actor (or one that also reads z_touch history) so v17's comparison can be re-checked during a carry; v17 chooses what to lift almost as well as v15 but keeps 79 % of its distractor carries | a decision |
| Longer v17 | Predicted (prediction) pick precision about 0.64-0.72 at 600 M, still below v15; low priority | a decision |
| Catalogue variant | v18 with candidates = the whole object library instead of the scene's objects | a decision |
| Target-absent training | Mix `env.target_absent` scenes into training (reward a no-pick there) | a decision |
| Longer confidence window | Label and input over more than 1.5 s, so confidence can approach 1 in a hold | a decision |
| Physics speed-up | Sweep-and-prune broadphase, larger timestep | a decision |

## Runs

Every training run is called by its version. Facts are typed in `docs/report/runs.yaml`; the numbers come from the
run files fetched by `python scripts/milestone.py <version>`, which also regenerates this table and the report
page's Reports tab.

<!-- runs:begin (generated from docs/report/runs.yaml) -->
| Version | Name | Date | Reward | Physics | Env steps | Status | Outcome |
|---|---|---|---|---|---|---|---|
| v19 | find, spatial memory | 2026-12-06 |  |  | n/a | running |  |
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
