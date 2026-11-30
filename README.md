# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel; one experiment can also run data-parallel over several GPUs (`gpus=[...]`,
one worker per GPU, gradients averaged).

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3

## Current state

_Updated after every change or finished experiment. Last update: 2026-11-30._

### Previous work done

- **What:** GPU smoke test of the collector training loop (rollout + PPO update) on the H100 server
  (`scripts/smoketest.py`): world-count sweep with a synchronized time split, 8 / 16 / 32 host cores, a GPU kernel
  profile, video cost, and a scaling proxy of 1-4 independent processes on 1-4 GPUs. The chosen world count is now
  the smallest within 10 % of the best throughput without overflow (`best_within`); `--n-envs` overrides it.
- **Why:** The user wanted the optimal world count and number of GPUs, and the wall time of 1e8 env steps.
- **Results** (measured, one H100 80 GB per process; raw json in `runs/dev/bench_h100/`, not in git):
  | n_envs | env steps/s (whole iteration) | s / iteration | PPO update s | GPU GB | overflow |
  |---|---|---|---|---|---|
  | 1024 | 2864 | 11.4 | 1.1 | 21.8 | 0 |
  | 2048 | 3615 | 18.1 | 2.1 | 23.3 | 0 |
  | 4096 | 3821 | 34.3 | 4.2 | 26.6 | 0 |
  | 8192 | 4267-4308 | 61 | 8.3 | 32.9 | 0 |
  | 16384 | 4492 | 117 | 17 | 45.4 | 1 (NEFC: a world exceeded njmax 500) |
  | 32768 | 4526 | 232 | 33 | 70.1 | 0 |

  Time split at every size: physics 85-88 %, PPO update 9-14 %, observation + reward + tactile 1-3 %, policy
  inference ~1 %, other < 0.3 %. The GPU is busy (SM utilisation 91-100 %), the host uses one core (8, 16 or 32
  allowed cores give the same speed). Scaling at 8192 worlds: 1 / 2 / 3 / 4 GPUs give 4308 / 8568 / 12893 /
  17210 steps/s (every process keeps >= 99 % of its solo speed). Videos cost 44 s each. Estimated 1e8 steps:
  6.9 h on one GPU; 3.7 / 2.6 / 2.1 h on 2 / 3 / 4 GPUs. The multi-GPU times are upper bounds from independent
  processes: data-parallel training is not implemented. The physics model holds all 40 training objects as free
  bodies in every world (nv 268, 203 colliding meshes), though at most 8 are on the table.

### Ongoing

- **What:** The collector launch is prepared and waits for the user's go: 8192 worlds per GPU proposed (the
  config default is still 4096), `viz_every` 50 proposed for long runs.
- **Why:** Training starts only on the user's word; the GPUs are shared.
- **Predicted outcomes (predictions):** 5.2 M steps (the preset) in about 25 min per seed on one H100; 1e8 steps in
  about 7 h per GPU.

### Future works

| Step | What | Waits for |
|---|---|---|
| Collector run | `scripts/launch.py collector --gpus 0,1,2,3 --exclusive`: 3 seeds, one H100 each | the user's go |
| Physics speed-up | Only the active objects in the model, sweep-and-prune broadphase, larger timestep (est. 2-3x) | a decision |
| Multi-GPU PPO | Data-parallel trainer (per-GPU worlds, averaged gradients) | a decision |
| Stages 1-2 on collector data | Contrastive and confidence stages with the trained collector as the actor | the collector |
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
