# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel.

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3

## Current state

_Updated after every change or finished experiment. Last update: 2026-11-30._

### Previous work done

- **What:** Second GPU server (8x H100 80 GB) set up for the collector and tooling for shared servers:
  `scripts/capped.py` runs every job under hard CPU / memory caps (systemd user scope with `CPUQuota`, `MemoryMax`,
  no swap, all our jobs inside one slice with total caps; fallback `taskset` + `nice` without a memory cap) and caps
  the thread pools; `scripts/launch.py` wraps each run with it (`--cpus`, `--mem-gb`, `--total-cpus`,
  `--total-mem-gb`) and `--exclusive` takes only GPUs that nobody uses; process titles `<name>` +
  `$TACFIND_PROC_SUFFIX` (`tacfind/proc.py`, setproctitle); a one-command GPU smoke test (`scripts/smoketest.py`,
  `tacfind/train/bench.py`, `configs/diagnostics/gpu_smoketest.yaml`): world-count sweep of the real training loop
  with a synchronized time split, 8 / 16 / 32-core points, a two-process two-GPU proxy, video cost and the wall time
  of 1e8 env steps. Before that (same branch): grab only off the table, random hand start over the zone.
- **Why:** The user made the H100 server available, asked for the experiments to be ready to start, and set
  resource rules for the shared machine (caps, identifiable process names, only idle GPUs).
- **Results:** Server: Python 3.12, torch 2.15.0+cu132 (default build) sees the H100s, a Warp kernel runs on the GPU,
  114 unit tests pass (incl. page tests). Caps verified in the cgroup files: a measurement scope reads
  `cpu.max` = its cores and `memory.max` = 64 GB, the slice 128 cores / 512 GB. `ps` shows `gpu_smoketest_ahn`
  (args; `comm` is cut to 15 characters); the nvidia-smi display is not verified yet (no GPU run). The smoke test
  ran only as a CPU dry run (tiny env): the H100 GPUs it may use were taken by a teammate before any measurement, so
  there are no GPU numbers yet.

### Ongoing

- **What:** The GPU smoke test is ready and waits for the user's go and an idle GPU; then the collector launch
  (`scripts/launch.py collector --exclusive ...`), prepared, not started. A tactile-sensing visualisation (sensor
  layout, raw contacts per pad vs. what the policy receives) is drafted, not run.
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
