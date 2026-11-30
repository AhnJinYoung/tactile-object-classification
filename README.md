# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel.

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3

## Current state

_Updated after every change or finished experiment. Last update: 2026-11-30._

### Previous work done

- **What:** Collector settings changed by the user's decisions (branch `exp/blind-collector`): (1) "held" now also
  needs the object's lowest point `collect.held_clearance` = 1 cm above the table, so a pinch of a resting object
  earns only the sense term; (2) random hand start per episode and world (`env.start.random`, on in
  `+experiment=collector`): tcp uniform over the object zone, height uniform between home and 3 cm (bounding spheres)
  above the tallest object of the scene, home orientation, from an IK lattice solved once and interpolated on the
  device (`tacfind/envs/ik.py`, shared with the scripted explorer); (3) skillet lid and window-cleaner bottle stay in
  the training set; (4) objects falling off the table stay as they are.
- **Why:** The settings preview showed grab firing for pinches of objects lying on the table, and every episode
  started from the same pose.
- **Results:** Unit tests pass on the laptop CPU in groups (env 12 incl. a new random-start test, collect 5 incl. a
  new resting-pinch test, objects, viz, train, networks, launch, losses, report; page script tests). Laptop probe
  (8 worlds, 40 resets): tcp start height 0.154-0.246 m (home 0.245 m), no robot-object contact at the start. One bank
  scene of 32 had a standing object 0.25 m tall, above the hand's lowest point at home (0.165 m); such scenes now start
  above home, capped at the lattice top (0.33 m). Collision geometry check (CoACD hulls vs the visual scan): the
  skillet lid's hulls form a solid ~2 cm disk under the rim plus the knob, so its collision centre is closed (like the
  real glass lid) while the scan shows it open; the window-cleaner bottle's trigger head is one hull of the same rigid
  body, separated from the body hulls by a ~2.2 cm gap where the scan lacks the transparent neck (fingers can pass
  through the gap; the head moves with the bottle).

### Ongoing

- **What:** Setting up the free H100 server for the collector runs (repo, venv, assets, tests, a short
  preflight on one GPU); the user starts the training. Then a tactile-sensing visualisation (sensor layout, raw
  contacts per pad vs. what the policy receives).
- **Why:** The user made the H100 server available and asked for the experiments to be ready to start.
- **Predicted outcomes (predictions):** the collector fits one H100 at 4096 worlds; about 10-30 k env steps/s
  (estimate, to be measured by the preflight).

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
