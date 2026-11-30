# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel.

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3

## Current state

_Updated after every change or finished experiment. Last update: 2026-11-30._

### Previous work done

- **What:** Tactile diagnostic (`python -m tacfind.viz.tactile_viz`, `tacfind/viz/tactile_probe.py`,
  `configs/diagnostics/tactile_viz.yaml`): a sensor-layout figure (the 5 fingertip pads in colour with their sizes,
  every other hand part grey: no sensing), and per scenario a video with three camera views above a tactile panel.
  The panel shows per pad the raw simulator contacts that pass the pad filter, in the pad plane (diagnostic only),
  next to the one reading the policy receives (contact point, shear share, normal), |F| bars and force traces with
  phase marks. Scenarios: scripted lifts of tennis ball, mug, Rubik's cube and banana (each object's best lift
  variant) and a bump of the back of the open hand into a soup can. The pad filter became `Tactile.select`, and
  `LiftTrial` got a per-step hook (`setup` / `follow`); both are behaviour-preserving refactors.
- **Why:** The user asked to see the taxel map of the hand and what touch looks like in simulated scenes.
- **Results** (server CPU, software rendering; `runs/dev/tactile_viz/`, not in git; 20 hold steps = 1 s per lift):
  there is no taxel map: the simulation gives 0-8 raw contact points per pad. During the hold the thumb carries
  13-26 N, the other pads 1-8 N. All four lifts succeed. Contact point and normal are steady: std <= 0.5 mm and
  median normal change <= 0.3 deg per step, except the banana (index 2.0 mm, ring 1.1 mm and up to 13 deg). For the
  mug only thumb and ring read anything: index and middle touch it with non-sensing parts (26 hand-object contacts,
  12 kept by the pad filter). The bump has 4 hand-object contacts, none kept, so every pad reads 0 N. Much of the pad
  force lies in the pad's mean plane, because contacts sit on the curved pad flanks. Unit test: the bump senses
  nothing.

### Ongoing

- **What:** The GPU smoke test (`scripts/smoketest.py`) and the collector launch
  (`scripts/launch.py collector --exclusive ...`) are prepared and wait for the user's go and an idle GPU.
- **Why:** Training and GPU use start only on the user's word; the GPUs are shared.
- **Predicted outcomes (predictions):** the collector fits one H100 at 4096-16384 worlds; about 10-50 k env steps/s
  per GPU; host cores matter little above 16 (all physics and learning are on the GPU).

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
