# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel; one experiment can also run data-parallel over several GPUs (`gpus=[...]`,
one worker per GPU, gradients averaged).

![Architecture at training time: target encoder, touch encoder, point transformer and actor](docs/figures/architecture.png)

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3

## Current state

_Updated after every change or finished experiment. Last update: 2026-11-30._

### Previous work done

- **What:** Fixed a physics fault of the 8-slot object model: MuJoCo builds a mesh's convex-hull data only for
  meshes a colliding geom uses at compile time, so the hulls of 32 of the 40 training objects (all but the slots'
  start objects) had none and collided with a single contact point and a wrong depth, against the table and the
  hand. The slot model now adds one non-colliding holder geom per library hull (just under the floor). Contacts
  carry their signed distance; a unit test checks hull data for every library mesh and slot-versus-plain contacts.
  A second, render-only fault followed: the renderers painted each world's geom fields but not the body's inertial
  frame, in which MuJoCo places the (mass-carrying) visual scan, so swapped-in objects were drawn 17-187 mm off
  and rotated; `paint()` now copies `body_ipos` / `body_iquat` (vertex-level test for all 40 objects).
- **Why:** The user saw objects inside the table in the training videos of the 500 M run.
- **Results** (measured, CPU MuJoCo): resting depth Rubik's cube 5.1 -> 0.2 mm, plate 5.4 -> 0.2 mm; pressed with
  25 N: Rubik's cube 21.2 -> 2.6 mm, tennis ball 26.7 -> 4.6 mm. A scripted pinch now gives the same pad readings
  (force, contact count, contact point) as a model holding the object directly; the faulty build read e.g. 8
  instead of 30 hand-object contacts on the Rubik's cube. Fixed model, 40 objects, scripted explorer: 95 % of
  resting steps under 0.35 mm for every object; under a pressing hand 6 % of steps deeper than 5 mm, up to 17 mm
  (marbles, spatula, toy airplane, sponge, plate: soft contact compliance, not the fault). **The paused 113 M-step
  run (`runs/20261130-070550_blind_collector`) trained on the faulty contacts for 32 of 40 objects and is invalid
  for conclusions.** One H100, fixed model: 4096 / 8192 / 16384 worlds give 8,679 / 9,429 / 9,256 env steps/s,
  26.5 / 32.8 / 45.0 GB, no overflow; compute, not memory, is the limit.

### Ongoing

- **What:** Fresh collector run `blind_collector` from commit ba8009c (the contact fix): 4 H100 data-parallel,
  4096 worlds each, 954 iterations = 500 M env steps, started 2026-11-30.
- **Why:** The previous run learned on faulty contacts; 4096 worlds per GPU keeps twice the PPO updates of 8192 for
  about 8 % less speed.
- **Predicted outcomes (predictions):** about 4 h at ~35 k env steps/s; contact rate rises first, then grabs; lifts
  appear later than in the faulty run's curves.

### Future works

| Step | What | Waits for |
|---|---|---|
| Collector run | `blind_collector`: 4 GPUs data-parallel, 100 M steps | the user's OK after the preview |
| Physics speed-up | Sweep-and-prune broadphase, larger timestep | a decision |
| Stages 1-2 on collector data | Contrastive and confidence stages with the trained collector as the actor | the collector |
| Stages 3-4 | PPO with the sparse target reward | stages 1-2 |
| Experiment axes | Matcher input, training scheme, encoder type, H, label type, network scale, attention width | baseline |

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
