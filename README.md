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

- **What:** v5 built: a privileged teacher that touches and lifts any object (`+experiment=teacher_touch_lift`,
  version v5). New `policy=privileged`: the actor sees the blind inputs plus 138 privileged values
  (`tacfind/envs/privileged.py`): 8 slots sorted nearest first, each [available flag, box centre in the tcp frame,
  6-D rotation in the tcp frame, box half-extents, thumb on it, other pads on it], and the vector from the palm and
  each pad to the nearest point of the nearest object's box (tcp frame). Reward: novel touch (0.03 per newly felt
  surface point, 0.2 per newly touched object; table and repeated spots pay nothing) + lift 5.0 x
  sqrt(min(h / 0.10 m, 1)) per step for a *carried* object (touched by the hand and nothing else for 2 steps,
  lowest point > 3 mm), no grab term, no bonus; success (reset, bootstrapped) = carried at >= 10 cm for 0.5 s.
  Grab definitions are swappable (`collect.grab_mode`: pinch | carried | opposed, `tacfind/envs/grab.py`), all
  logged as `rollout/held_<mode>_frac`. `policy=blind` gives the same task blind. Options `lift_mode`,
  `lift_shape`, `w_reach` default to the old behaviour. The unlaunched sweep `collector_reward_v2` is now labelled v6.
- **Why:** The user chose a privileged "touch and lift any object" teacher after v3/v4 earned nothing blind.
- **Results** (measured): CPU tests pass (new: privileged input size and nearest-object vectors against a brute-force
  box distance, carried definition on synthetic contact lists, sqrt lift without grab delay, nothing carried at
  rest on a real env).

### Ongoing

- **What:** v5 is running on 4 H100 (GPUs 0-3, 4096 worlds each, 954 iterations = 500 M env steps), run
  `20261130-131105_v5_teacher_touch_lift`, commit bde7b51. Dry run before it (measured, 10 iterations,
  5.2 M steps): ~60 k env steps/s, no bad or overflowed worlds, nothing carried or lifted with the hand still after
  reset (GPU check, 1024 worlds), privileged input finite; new-touch reward per step rose from 1.2e-4 to 1.2e-3,
  objects touched per episode 0.003 -> 0.44, lift reward small but non-zero (rare carried moments).
- **Why:** First privileged run: does the policy touch objects and lift them when it knows where they are?
- **Predicted outcomes (predictions):** new-touch reward and objects touched keep rising; first sustained carried
  lifts within ~50 M steps; small lifts long before full 10 cm successes.

### Future works

| Step | What | Waits for |
|---|---|---|
| v5 milestones | `python scripts/milestone.py v5 --ssh /mnt/c/Windows/System32/OpenSSH/ssh.exe --scp /mnt/c/Windows/System32/OpenSSH/scp.exe` | the run |
| Student | Distil the v5 teacher into the blind policy (tactile only) | a working teacher |
| Physics speed-up | Sweep-and-prune broadphase, larger timestep | a decision |
| Stages 1-2 on collector data | Contrastive and confidence stages with the trained collector as the actor | a working collector |
| Experiment axes | Matcher input, training scheme, encoder type, H, label type, network scale, attention width | baseline |

## Runs

Every training run is called by its version. Facts are typed in `docs/report/runs.yaml`; the numbers come from the
run files fetched by `python scripts/milestone.py <version>`, which also regenerates this table and the report
page's Reports tab.

<!-- runs:begin (generated from docs/report/runs.yaml) -->
| Version | Name | Date | Reward | Physics | Env steps | Status | Outcome |
|---|---|---|---|---|---|---|---|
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
