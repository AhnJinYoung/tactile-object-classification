# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel; one experiment can also run data-parallel over several GPUs (`gpus=[...]`,
one worker per GPU, gradients averaged).

![Architecture at training time: target encoder, touch encoder, point transformer and actor](docs/figures/architecture.png)

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3

## Current state

_Updated after every change or finished experiment. Last update: 2026-12-01._

### Previous work done

- **What:** v7 built: a structured BLIND policy (`policy=structured`, `tacfind/networks/structured.py`) with five
  inductive biases, each a switch under the policy config (ablation = one override, e.g. `policy.gate=false`):
  `memory` (touch memory in space: 128 fingertip-object contact events per episode, merged within 1 cm, plus a
  swept / contact grid of 5 cm table cells, `tacfind/envs/memory.py`, PointNet-style set encoder + small CNN),
  `hand_frame` (events in the tcp frame, tcp cell marked), `task_space` (arm action = tcp twist through the damped
  least-squares inverse Jacobian, `tacfind/control/`), `synergy` (hand = 4 named synergies close / thumb_oppose /
  spread / curl + 0.2 x per-joint residual), `gate` (search / grasp / lift heads mixed by a learned gate that reads a
  grasp confidence trained on "an object is carried within the next 10 steps"), `belief` (nearest object's box
  mean / variance and "within reach", supervised by privileged labels), `distill` (imitation of the frozen v5
  teacher near and on objects, annealed to zero at half the run). The actor stays blind: privileged state only
  supervises, drives the teacher and feeds the critic. The task is still "any object": there is no target yet,
  because the matcher's target confidence does not exist until perception is trained. Reward, physics and episode
  rules are those of v5 / v6, so v7 versus v6 isolates the network. The unlaunched reward sweep is now v8.
- **Why:** The user wants the blind policy to search by fingertip touch (proprioception auxiliary), grasp like a
  claw machine once the location is confirmed, then lift once the grasp is confident; v6 (plain MLP, 1.5 s memory)
  reached about 84 % lift success but wedges objects and never uses the thumb.
- **Results** (measured): CPU tests pass (new `tests/test_structured.py`: memory merge / replace / reset and the
  tcp-frame view; Jacobian equal to `mj_jacSite` and a commanded tcp twist reproduced within 0.3 mm / 1 mrad;
  synergy "close" flexes only; gate sums to one and every head gets gradients, the belief none from the actions;
  belief and reach labels equal the privileged state; grasp labels on a constructed rollout; the teacher equals the
  policy it loads; log-probability at acting equals the update's with every switch on; each switch off runs).

### Ongoing

- **What:** v7 is running on 4 H100 (GPUs 0-3, 4096 worlds each, 1908 iterations = 1.0 B env steps), run
  `20261201-105026_v7_structured_touch_lift`, commit 203816e. Dry run before it (measured, 12 iterations, 6.3 M
  steps): 8-13 s per iteration (v6: 9-10 s), rollout 56-70 k env steps/s, 9.2 GB per GPU (v6 3.5 GB); no bad or
  overflowed worlds, no NaN; lift exactly 0 for the first two iterations and with the hand still after reset (GPU
  check, 4096 worlds); belief NLL -0.07 -> -0.68; imitation loss 0.35 -> 0.17 with 2 -> 46 % of samples imitable;
  gate weights 0.25 / 0.38 / 0.37 (search / grasp / lift), not collapsed.
- **Why:** Does structure (memory, hand-terms actions, phases, belief, teacher) make the blind policy search, grasp
  and lift like the privileged one?
- **Predicted outcomes (predictions):** faster rise than v6 while the teacher weight is high; the gate separating
  into search / grasp / lift phases; thumb use through the synergies; lift success above v6 at equal steps.

### Future works

| Step | What | Waits for |
|---|---|---|
| v7 milestones | `python scripts/milestone.py v7 --ssh /mnt/c/Windows/System32/OpenSSH/ssh.exe --scp /mnt/c/Windows/System32/OpenSSH/scp.exe` | the run |
| v7 ablations | One switch off per run (`policy.<switch>=false`) | v7's result |
| Physical grasps | Pad forces far above the 30 N sensor range: `w_overforce` / `pad_force_max` | a decision |
| Target | Target-conditioned search once perception (stages 1-2) gives a target confidence | perception |
| Physics speed-up | Sweep-and-prune broadphase, larger timestep | a decision |

## Runs

Every training run is called by its version. Facts are typed in `docs/report/runs.yaml`; the numbers come from the
run files fetched by `python scripts/milestone.py <version>`, which also regenerates this table and the report
page's Reports tab.

<!-- runs:begin (generated from docs/report/runs.yaml) -->
| Version | Name | Date | Reward | Physics | Env steps | Status | Outcome |
|---|---|---|---|---|---|---|---|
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
- **Objects:** 40 training and 16 held-out YCB objects, chosen by hand in the report's Objects tab (heavy and long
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
