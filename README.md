# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel; one experiment can also run data-parallel over several GPUs (`gpus=[...]`,
one worker per GPU, gradients averaged).

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3

## Current state

_Updated after every change or finished experiment. Last update: 2026-11-30._

### Previous work done

- **What:** (1) Data-parallel multi-GPU training (`gpus=[0,1,2,3]`, `tacfind/train/dist.py`): one capped worker per
  GPU with its own env (seed + rank), gradients averaged every minibatch, PPO early stop on the global KL, metrics
  summed / averaged over workers, rank 0 logs, renders and saves; the launcher refuses GPUs in use and stops all
  workers when one fails. (2) Slot model: each world's physics holds only K = 8 object bodies (nv 268 -> 76); a
  worker draws 5 seeded object sets covering all 40 training objects and world i holds set i mod 5 through MuJoCo
  Warp's per-world model fields (meshes, geom frames, inertia; `tacfind/envs/object_sets.py`). njmax 640.
  (3) `tacfind/viz/prelaunch.py`: grid of worlds, three-view videos and the run settings before a launch.
- **Why:** The user asked for multi-GPU training and for the "only active objects" speed-up before the collector run.
- **Results** (measured): unit tests pass (laptop: touched files; server: full suite). 4-GPU dry run, 4096 worlds
  per GPU, 3 iterations: 524,288 global env steps per iteration as expected, 10.1-11.4 s per iteration = about
  48,000 global env steps/s (about 12,000 per GPU, against 3,821 per GPU for the full model at 4096 worlds: about
  3x), no overflow (nefc max ~260 of 640), 3.5 GB peak torch memory per worker, three-view video and curves
  written, all workers exited 0. A crashing worker stops the others (seen in two failed starts before the fixes).

### Ongoing

- **What:** Collector run `blind_collector` on GPUs 0-3 (4096 worlds per GPU, 191 iterations = 100 M global env
  steps) waits for the user's OK after the pre-launch preview (`runs/dev/blind_collector/prelaunch/`, not in git).
- **Why:** The user wants to check the env visually before the real run.
- **Predicted outcomes (predictions):** about 35 min of training plus about 15 min of videos; contact rate rises
  first, grabs before lifts.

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
