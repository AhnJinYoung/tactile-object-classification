# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel; one experiment can also run data-parallel over several GPUs (`gpus=[...]`,
one worker per GPU, gradients averaged).

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3

## Current state

_Updated after every change or finished experiment. Last update: 2026-11-30._

### Previous work done

- **What:** Robustness for long data-parallel runs. Pause / resume: `ckpt/latest.pt` (model, optimizer, iteration,
  global steps, run time) every 10 iterations, `resume=<run dir>` continues in place (iterations may be raised);
  Ctrl-C pauses cleanly. Broken-physics worlds (non-finite state, or a MuJoCo Warp buffer overflow that drops
  contacts or constraints) restart and their steps leave the PPO update (`sim/bad_worlds`); a failed worker prints
  its traceback and exits at once; a stall watchdog and collective timeouts end a stuck run with stack dumps.
  Also: live-run progress page (`tacfind/report/progress.py`, `scripts/milestone.py`: fetch, report, Hugging
  Face backup) and a many-robot field view (`tacfind/envs/field.py`, needs visual work, off for the run).
- **Why:** The first two 500 M launches hung at iterations 25 and 64: one worker left the training loop with an
  exception that was never printed and then blocked in the process-group shutdown while the other three waited in
  a collective, holding all four GPUs.
- **Results** (measured): the run resumed from its iteration-59 checkpoint in the same run directory; steps and
  metrics continue; unit tests (2-worker, resume, collect) pass.

### Ongoing

- **What:** Collector run `blind_collector` (4 H100 data-parallel, 4096 worlds each, 954 iterations = 500 M steps),
  resumed after the hang fix. Milestone reports every 50 M steps.
- **Why:** Touch data collection policy for stages 1-2.
- **Predicted outcomes (predictions):** about 4 h for 500 M steps at ~37-40 k steps/s; contact rate keeps rising,
  grabs and lifts appear slowly; extension towards 10 B steps by resume if the curves keep improving.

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
