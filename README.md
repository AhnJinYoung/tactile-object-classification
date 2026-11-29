# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel.

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3

## Current state

_Updated after every change or finished experiment. Last update: 2026-11-29._

### Previous work done

- **What:** Code for the first experiment, the blind data collector (branch `exp/blind-collector`, see "First
  experiment" below): the collect task with its sense / grab / lift reward (`tacfind/envs/collect.py`), a blind
  policy (`policy=blind`), the preset `+experiment=collector`, the hand-picked object set in `tacfind/envs/ycb.py`
  (40 train, 16 held out; the Objects tab's repository assignment now equals it), a scene sampler that leaves out
  objects whose bounding circle meets another one, three-view training videos (overview, side, hand close-up) with a
  caption band, a per-object lift-success figure, and a settings preview (`python -m tacfind.viz.preview`).
- **Why:** The user decided to replace the scripted explorer as the collector of stage 1-2 touch data by a blind PPO
  policy rewarded for touching, grabbing and lifting any object, and to check the settings visually before the start.
- **Results:** Unit tests pass on the laptop CPU (collect task, env, objects, report, networks, launch, losses, train,
  viz; 17 page script tests); the two slow MuJoCo Warp tests were not rerun there (the full run ran out of laptop
  memory). Server tests and the settings preview: see "Ongoing".

### Ongoing

- **What:** Settings preview of the collector on the server CPU (all GPUs are in use by teammates): random reset
  scenes of the 40 training objects under random actions and under the scripted explorer, with the reward terms and
  pad contacts drawn under three camera views. The training itself has not started.
- **Why:** The user asked to see the simulation before the genuine start; no GPU is free.
- **Predicted outcomes (predictions):** objects lie apart on the table, 1-8 per scene (mean about 3.5 by the
  geometry of the sampler); sense fires only on pad-object contact; under random actions grab and lift almost never
  fire; under the explorer's planned pulls some grabs and lifts appear.

### Future works

| Step | What | Waits for |
|---|---|---|
| Collector run | `python scripts/launch.py collector`: 3 seeds x ~5.2 M steps, 4096 worlds each | a free GPU and approval |
| Stages 1-2 on collector data | Contrastive and confidence stages with the trained collector as the actor | the collector |
| GPU smoke test | Every stage for a few iterations; throughput, memory per world, cost of the 40-object library | a free GPU |
| Stages 3-4 | PPO with the sparse target reward | stages 1-2 |
| Experiment axes | Matcher input, training scheme, encoder type, H, label type, network scale, attention width | baseline |

## First experiment: blind data collector (`exp/blind-collector`)

Status: **not started**, waiting for a free GPU (code and configs ready; settings preview on the server CPU).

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
    a break, for `grab_time` = 0.2 s;
  - lift = `w_lift` (0.5) x min(h / `lift_height`, 1), h = height of the held object's lowest point above the table,
    `lift_height` = 0.10 m;
  - plus the existing action-rate term `reward.action_rate` (0 by default). No other shaping.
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
