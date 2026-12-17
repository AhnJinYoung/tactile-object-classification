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

_Updated after every change or finished experiment. Last update: 2026-12-17._

### Previous work done

- **What:** the network-scale comparison on YCB prepared: two chains that differ only in network size, each trained
  from random weights, and the queue runner's new first item. CPU only (server CPU; no GPU, no training).
- **Why:** v14's perception reached top-1 0.53 of the 40 training objects (0.39 of the 16 zero-shot ones) with
  1.1 M parameters in all; the user also saw actor failures, so every module scales (touch encoder, actor, critic,
  target encoder, matcher). The user is changing the YCB train / zero-shot split, so both chains start from scratch;
  v12 / v14 / v15 are then no longer comparable, and the base chain is the control.
- **Results** (measured):
  - Presets: large `blind_pinch_lift_ycb_scratch_large` (v29) -> `perception_latent_ycb_large` (v30) ->
    `find_perception_ycb_large` (v31); base `blind_pinch_lift_ycb_scratch` (v32) -> `perception_latent_ycb` (v33)
    -> `find_perception_ycb` (v34). Large = `scale: large` (width 256, depth 3, 16 groups, relation 32, policy MLPs
    512-512-256). The collector is v12's resolved launch config with v24d's recipe (random weights, noise std 0.37,
    pregrasp 70 % -> 5 % over 60 % of 1 B steps); also differs from v12 by the 16 N pad penalty and the 0.8 hand
    torque caps (the user's sim-to-real rule). Perception = v14, find = v15, each with the collector's hand limits.
  - Parameters (large / base): touch encoder 1,165,312 / 222,080; target encoder 1,621,344 / 295,840;
    matcher.embed 593,152 / 149,120; matcher.confidence 357,905 / 90,249; collector actor 631,068 / 184,476, critic
    665,089 / 201,473; find actor 762,652 / 217,500, critic 796,673 / 234,497. Totals: collector 5.25 M / 1.14 M,
    perception 5.03 M / 1.14 M, find 5.30 M / 1.21 M.
  - Hand-over (random large and base weights, loaded as the trainer does): collector -> perception keeps the touch
    encoder and policy exactly; perception -> find keeps all perception modules, and the find policy's actions and
    values equal the blind collector's. v12's checkpoint loads into the base perception config.
  - GPU memory (CPU measurement of the activations kept for the backward pass, per update minibatch): perception
    1.23 GB base -> 2.73 GB large (4096 samples); collector PPO 1.65 GB -> 3.90 GB (16384 samples). The runs'
    measured PyTorch peaks were 2.96 GB (v14) and 3.48 GB (v12), so the large chain should stay below about 10 GB of
    PyTorch memory per GPU (estimate); the physics memory does not depend on the network size.
  - Tests (server CPU): the new chain tests, every preset composes, objects and object sets, and the report's shape
    spec for the collector / perception / find presets: 34 passed, 1 failed - `blind_pinch_lift_gso_scratch_noobs`
    (v24e): the spec's actor input width does not know `policy.actor_obs: false` (from before this change). Runner dry runs (4, 2, 3 and 1 GPUs; v29 failing; v33
    failing; `--skip-ycb`; `--only-ycb`; refusal without `--split-ok`) behave as intended.
  - Depends on the split: `tacfind/envs/ycb.py` `OBJECTS` only (library, split, object sets, probe and evaluation
    read its split column at run time; `objects.n_sets` grows to cover all training objects). Rebuild after the
    change: `scripts/fetch_assets.py` on the server if objects are added, the report's Objects tab
    (`scripts/report.py --objects`). Still from v24a (the GSO queue relies on it): GSO random starts no longer begin
    inside tall objects (lattice to 0.5 m, `start.skip_tall`).

### Ongoing

- **What:** nothing runs. Queue prepared, **not started**, waiting for the user's new YCB split, the go and free GPUs
  (server runner `chain_v24.py`, outside the repo; it refuses the YCB item without `--split-ok`):
  1. [v29 + v32] collectors side by side on 2 + 2 GPUs (with 2-3 GPUs one after the other, large first);
  2. [v30 + v33] perception, then v25's probe evaluation for each;
  3. [v31 + v34] find, then v15's evaluation for each;
  4. unchanged: [v24e + v24d] -> v25 -> v26 -> evaluation (also if a YCB chain fails).
  A chain continues only if its own collector / perception passed v24d's / v25's gates; an advisory large-vs-base
  line follows every step.
- **Why:** does network capacity limit recognition and the actor?
- **Predictions (not results):** the large collector learns more slowly at first and reaches a similar success by
  1 B steps (within 0.05 of v32); the large perception raises training top-1 of the library by 0.05-0.15 and
  zero-shot top-1 by less (0-0.05); the find runs differ by less than their perception. About 15-20 h per collector
  on 2 GPUs (v12: 7.4 h on 4), 3-4 h per perception run, about 10 h per find run.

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
| Queue 1: v29 + v32 | Collectors, large and base, from random weights on YCB with the new split | the user's new split and go, free GPUs |
| Queue 2-3: v30 + v33, v31 + v34 | Perception and find of each chain, evaluated as v15 | each chain's own gates |
| Queue 4: v24e + v24d -> v25 -> v26 | The GSO queue, unchanged | the YCB item (or `--skip-ycb`) |
| Contrastive touch encoder | The touch encoder also trained by the contrastive loss (it is frozen in perception today) | a decision |
| Larger v25 | v25 stays at the base size | the user's decision after v30 / v33 |
| v24e spec | Report spec of the actor input with `policy.actor_obs: false` (its shape test fails) | a fix |
| Tilted IK at height | The tilted-wrist lattice misses by up to 0.31 m in 2-8 % of cells above 0.36 m (1 % at 0.33 m before); no reset touched an object | a decision |
| v26 horizon | 30 s episodes if v26 times out often in the larger zone | v26's first results |
| Like-for-like zone | v24-v26 on the old 0.45 x 0.60 m zone with shelf packing, to separate the zone's effect | a decision |
| Squeeze test of the softness map | Press a pad into soft and rigid objects and compare the indentation with the material values | a decision |
| Verify GSO masses | Weigh or look up the masses estimated from material x volume (15 objects) | access to the objects |
| GSO dataset review | Decide on the 67 objects that need attention (51 too long for the hand, loose-piece scans, packs, mislabelled scans, look-alike pairs); the page now groups them under four headings | the user's review |
| Softness per point (v27 / v28) | Prepared on `exp/softness-points`: `+experiment=perception_soft_gso`, then `find_soft_gso` (softness on, rigidity channel on the target cloud, joint torque in the touch, 0.7 x URDF torque cap). Rigidity decoded from 1.5 s touch windows of the explorer: tactile 0.40, proprioception 0.27, chance 0.20 (5 classes, unseen objects) | v24d, the user's go |

## Runs

Every training run is called by its version. Facts are typed in `docs/report/runs.yaml`; the numbers come from the
run files fetched by `python scripts/milestone.py <version>`, which also regenerates this table and the report
page's Reports tab.

<!-- runs:begin (generated from docs/report/runs.yaml) -->
| Version | Name | Date | Reward | Physics | Env steps | Status | Outcome |
|---|---|---|---|---|---|---|---|
| v24c | blind pinch, continued on the GSO dataset (v24, stage 3) | 2026-12-15 |  |  | n/a | withdrawn | Never started. |
| v24b | blind pinch, pregrasp curriculum on the GSO dataset (v24, stage 2) | 2026-12-15 |  |  | n/a | withdrawn | Never started. |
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
| v34 | find on YCB (base control) | 2026-12-16 |  |  | n/a | planned |  |
| v33 | perception on YCB (base control) | 2026-12-16 |  |  | n/a | planned |  |
| v32 | blind pinch from scratch on YCB (base control) | 2026-12-16 |  |  | n/a | planned |  |
| v31 | find on YCB, large networks | 2026-12-16 |  |  | n/a | planned |  |
| v30 | perception on YCB, large networks | 2026-12-16 |  |  | n/a | planned |  |
| v29 | blind pinch from scratch on YCB, large networks | 2026-12-16 |  |  | n/a | planned |  |
| v28 | find with softness on the GSO dataset | 2026-12-15 |  |  | n/a | planned |  |
| v27 | perception with softness on the GSO dataset | 2026-12-15 |  |  | n/a | planned |  |
| v26 | find on the GSO dataset | 2026-12-15 |  |  | n/a | planned |  |
| v25 | perception on the GSO dataset | 2026-12-15 |  |  | n/a | planned |  |
| v24e | blind pinch from scratch on the GSO dataset, actor without o_t | 2026-12-15 |  |  | n/a | planned |  |
| v24d | blind pinch from scratch on the GSO dataset (corrected v24) | 2026-12-15 |  |  | n/a | planned |  |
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
