# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel; one experiment can also run data-parallel over several GPUs (`gpus=[...]`,
one worker per GPU, gradients averaged).

![Architecture at training time: target encoder, touch encoder, point transformer and actor](docs/figures/architecture.png)

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3
Built by `python scripts/report.py` into `docs/report/build/`; a build prints its file count and refuses more than 496
files, because the published artifact holds at most 512 (the Objects tab's images are packed into one sprite per view,
each showcase gallery's clips into one video per group; the page holds no data URIs, which would keep the shared
page from opening outside the organization).

## Current state

_Updated after every change or finished experiment. Last update: 2026-12-28._

### Previous work done

- **What:** v36b (matcher, 2.5 M network, looser hand rules, from random weights) finished 1000 M env steps on 25 December
  (25.5 h on the RTX PRO 5000). v35 (8 M, firm grip) finished the same day.
- **Why:** the hard hand rules of v10-v35 exclude good grasps of unusual shapes; v36 replaces them by soft guidance.
- **Results** (measured; near-object starts, sampled actions, both scored by the new grip rule):

  | | v36b | v29 |
  |---|---|---|
  | Success | 90 % | 90 % |
  | Grip quality g / firm grip (share of the carrying time) | 0.55 / 50 % | 0.44 / 31 % |
  | Object turns or shifts in the hand within 1 s | 28 % | 45 % |
  | Largest pad force, median (v36b's limit 18 N, v29's 16 N) | 21 N | 18 N |
  | Steps with an odd hand pose | 44 % | 28 % |
  | Search scenes, successful episodes | 54 of 64 | 58 of 64 |
  | 30 objects x 10, near starts / search starts (no action noise) | 247 / 168 of 300 | 268 / 198 of 300 |

  - v36b holds more firmly but lifts fewer objects: pitcher 0 against 10 of 10 and wrench 1 against 9 (near starts).
  - v35 collapsed: its policy updates became unstable at about 949 M and success fell to 0 from about 960 M. Its final
    checkpoint is unusable; the best saved copy is from about 640 M.
  - **Fault found on 26 December:** contacts between the fingers have been off since the first environment. The one-jaw rule
    hid it from v10 on; v36 freed the fingers. Measured on 192 search episodes per cell (CPU, no action noise):

    | | v29 | v36b | v36a at 176 M |
    |---|---|---|---|
    | Steps with fingers more than 5 mm inside each other | 2 % | 53 % | 39 % |
    | Success, finger contacts off / on (same weights) | 96 % / 95 % | 89 % / 78 % | 63 % / 64 % |

### Ongoing

- **What:** v37 (`blind_human_hand_ycb`), the next matcher, trains on the RTX PRO 5000 since 27 December 02:11: 8 M
  network, random weights, one stage, 600 M env steps. Two short tries were stopped at 33 M and 15 M steps: in search
  episodes the empty hand rose from the table (mean distance to the nearest object 0.61 m at 32 M and 0.38 m at 13 M),
  because the lift learned from near-object starts pays far more than searching did. Now leaving the space over the
  table costs more and ends the episode, and new places and the first touch pay more. v36c (v36b with solid fingers)
  made room for it: paused at 27.8 M of 1000 M env steps, checkpoint kept.
- **Changed during the run:**
  - 62 M: more grasp practice (episodes starting next to an object 70 % -> 5 % over 360 M steps, before 50 % -> 5 % over
    150 M), because near-object success had stood still at about 33 % since 42 M.
  - 81 M: leaving the space over the table is a failure with a fixed cost (`collect.w_left`). From about 70 M the empty
    hand had started to leave again, in up to 83 % of the episodes (at 84 M); at 100 M it is 6 %.
  - 155 M: a pad that presses only on the table pays a tenth of the overforce cost (`overforce_table`), new cells pay 0.5
    instead of 0.1 and the first touch 10 instead of 5. Per search episode, pressing on the table had cost 3 to 4 and
    searching paid about 2. New cells per search episode: 7 of 180 before, 25 at 210 M.
  - 215 M: an empty hand pays for being closed (`w_closed`), and the near-object starts fall over 510 M steps, not 360 M.
    v37 searched with a thumb-finger gap of 3.9 cm (v36b: 8.3 cm), and near-object success had stood at 46 % since 100 M.
  - 238 M: new cells pay only until the first touch of an object (`new_cell_search`), and that touch pays 20 instead of
    10. At 236 M the hand arrived open (7.8 cm) but swept on at 0.25 m/s after a touch, and only 4 % still touched 2 s
    later: the cells, raised at 155 M, paid more than the object did.
  - 403 M: **the policy collapsed at 425 M** (value loss 77,000 in one update, usually 110). The KL stop ended that update
    but kept the bad step, and every later update did the same; the run went on to 600 M with success 0. The likely source
    is an object flung far away, whose position reached the critic unbounded (not proven). Now the step is undone
    (`train/undo.py`) and that input is bounded. The run continues from its 403 M checkpoint since 27 December 23:09, with
    `ppo.target_kl` 0.04 instead of 0.02: v37 had made 1.2 passes over each batch, v36b 2.0.
- **Status at 302 M and 403 M** (measured; rollouts are the mean of the last 10 logs, tests have no action noise):

  | | v37, 302 M / 403 M | v36b at the same steps |
  |---|---|---|
  | Rollouts: success from search starts | 2.9 % / 7.0 % | 10.2 % / 25.9 % |
  | Rollouts: success near an object | 49.9 % / 54.2 % | 69.5 % / 68.5 % |
  | Rollouts: search, first touch within 5 s | 47.3 % / 55.4 % | 45.1 % / 61.0 % |
  | 30 objects x 10, near starts / search starts | 181 / 9 and 180 / 20 of 300 | no test at these steps |
  | Hand speed about 0.5 s after the first touch (403 M) | 25 cm/s | 12 cm/s |
  | Still touching 2 s after the first touch (403 M) | 15 % | 35 % |

  v37 finds objects as fast as v36b but does not slow down when it feels one (`diagnostics/touch_response.py`).
- **Why:** three goals: no more episodes that never touch the target, no idle finger motion with a hand that looks
  human, and more than 95 % success with a tight hold. Checked on v10, v12, v29 and v36b in the same scenes (192
  episodes with one object, no action noise): 22 to 62 episodes never touch the target, although the hand passes within
  6 cm of it in most of them; v36b needs 2.1 s from the first touch to the lift, v12 0.65 s.
- **What is new:**

  | | v36c | v37 |
  |---|---|---|
  | Finger commands | 22 joints, one by one | 10 numbers of a hand model learned from human grasps (DexYCB) + a small correction per joint |
  | Table height | fixed | random, up to 0.5 m lower or higher, never told to the policy; near table edge 30 cm from the robot axis instead of 10 cm, or the arm hits it at high tables |
  | Search | reward per step | also a reward for touching new places, a bonus for finishing early, a cost for leaving the space over the table |
  | Finger motion | penalty on fast changes | also a penalty on idle motion, stronger as the skill grows |
  | Shaking of the held object | fixed strength | stronger as the skill grows |

- **Second setting, in the queue of the A100 cluster since 27 December 03:00 (v38, 2 A100s):** a Unitree G1 on a chair
  with the BrainCo Revo 2 Touch hand (pressure version: 9 points per finger and 46 on the palm, no shear) at a table
  0.50 to 0.65 m high; 3 to 5 objects in a 0.20 x 0.50 m zone. Same task, rewards and network size as v37. The policy
  gets only what the real robot can measure (no wrist force sensor, 91 pressures), and what differs on the real robot is
  random: table height, lean and position of the robot, delays, joint offsets, motor stiffness and strength, friction,
  gain and dead points of the pressure sensor. Measured in the scene (branch `exp/g1-revo2`): 96 to 100 % of the zone is
  reachable with a fixed waist; arm motors at most 40 % of their limit with 0.5 kg. Known limits: the arm pushes with
  about 40 N in most directions but up to 160 N in some (to be limited before the real robot), and few starts next to an
  object exist for the chain, the wrench, the plate, the dice and the pitcher.
- **Prediction for v37 (not a result):** it ends around 06:30 on 28 December and stays behind v36b in the search.
- **Next on the RTX PRO 5000: v39 (`blind_touch_stop_ycb`)**, approved on 28 December; it starts by itself when v37 ends.
  Again 8 M network, random weights, one stage, 600 M env steps, the same frozen human-hand model. It is v37 with four
  changes, because v37 finds objects but does not stop at them:

  | | v37 | v39 |
  |---|---|---|
  | Pay for new places on the table | 0.5 each, at any speed | 0.3 each up to 0.15 m/s, falling to nothing at 0.30 m/s |
  | Table contacts | not marked: 21 contacts with only the table and 2 with an object per search | each pad contact comes with a mark "probably the table" and its height above the lowest point felt (`envs/table_touch.py`) |
  | Search starts | anywhere over the zone | 60 % -> 10 % of them low beside an object, 1 to 2 cm away at first, up to 15 cm later (`envs/beside.py`); counted apart |
  | Policy update | KL limit 0.02 (0.04 since 403 M) | 0.03 |

  Measured before the start: on v37's own contacts the mark is right for 99.6 % of the table contacts and wrong for 6 %
  of the object contacts, mostly low flat ones. The hand starts 1.3 cm (first) and 7 cm (last) from the object in the
  median; in 1,728 such starts the hand touched nothing and an arm link touched an object once. A trial of 8 iterations on the GPU ran
  without errors or broken worlds; drawing the starts costs 3 ms per step at 2048 worlds.
- **Prediction for v39 (not a result):** the hand slows to about 12 cm/s within 0.5 s of the first touch, as v36b does,
  and the search success passes v37's at the same step from about 200 M steps on.

### Future works

In this order, at most 2 A100s at a time. All use the small networks; whether they move to the 8 M network is open:

| Step | What | Waits for |
|---|---|---|
| 0. v38, G1 matcher | The matcher of v37 for the Unitree G1 with the Revo 2 Touch hand, on the A100 cluster | a free place on the cluster |
| 1. v24d -> v25 -> v26 | Blind pinch from scratch on GSO (actor with the observation, noise capped), perception, find | v39 |
| 2. v27, v28 | Softness per point (`exp/softness-points`): `+experiment=perception_soft_gso`, then `find_soft_gso` | v26 |
| 3. v21-v23 | `+experiment=find_physics` / `find_dwell` / `find_dwell_physics`; evaluate as v15 and re-run the stress test | v28 |

Other items, not queued:

| Step | What | Waits for |
|---|---|---|
| Weighed masses | Weigh the marbles, toy airplane parts and Duplo bricks (and spot-check others) to replace the estimated `ycb.MASS_FIX` | access to the objects |
| Contact stiffness | Add pad and object stiffness to the stress test (not tested so far) | a decision |
| Recurrent actor | A GRU actor over z_touch / confidence so evidence accumulates across short touches without a hand-built map; a fallback if v22's dwell does not lift B | a decision |
| Closed-loop scene gate on v18 | `scripts/evaluate.py --run <v18> --pick-gate <dir> --gate-stat margin --gate-scene --gate-taus 0`: offline it lifts v18's precision to 0.97 / 0.93 | a decision |
| Longer confidence window | Label and input over more than 1.5 s, so confidence can approach 1 in a hold (also addresses class B and C) | a decision |
| Target-absent training | Mix `env.target_absent` scenes into training (reward a no-pick there) | a decision |
| Object-centred slots | Memory as per-object slots (position of a felt object, best confidence, lifted / rejected) instead of cells; larger change, after v22 | a decision |
| Catalogue variant | v18 with candidates = the whole object library instead of the scene's objects | a decision |
| Physics speed-up | Sweep-and-prune broadphase, larger timestep | a decision |
| GSO speed at 2048-8192 worlds | Rerun the bench sweep (`tacfind.train.bench`, YCB and GSO on the same idle GPU) | an idle GPU |
| Contrastive touch encoder | The touch encoder also trained by the contrastive loss (it is frozen in perception today) | a decision |
| Larger v25 | v25 stays at the base size | the user's decision after v30 / v33 |
| v24e spec | Report spec of the actor input with `policy.actor_obs: false` (its shape test fails) | a fix |
| Tilted IK at height | The tilted-wrist lattice misses by up to 0.31 m in 2-8 % of cells above 0.36 m (1 % at 0.33 m before); no reset touched an object | a decision |
| v26 horizon | 30 s episodes if v26 times out often in the larger zone | v26's first results |
| Like-for-like zone | v24-v26 on the old 0.45 x 0.60 m zone with shelf packing, to separate the zone's effect | a decision |
| Squeeze test of the softness map | Press a pad into soft and rigid objects and compare the indentation with the material values | a decision |
| Verify GSO masses | Weigh or look up the masses estimated from material x volume (15 objects) | access to the objects |
| GSO dataset review | Decide on the 67 objects that need attention (51 too long for the hand, loose-piece scans, packs, mislabelled scans, look-alike pairs); the page now groups them under four headings | the user's review |

## Runs

Every training run is called by its version. Facts are typed in `docs/report/runs.yaml`; the numbers come from the
run files fetched by `python scripts/milestone.py <version>`, which also regenerates this table and the report
page's Reports tab.

<!-- runs:begin (generated from docs/report/runs.yaml) -->
| Version | Name | Date | Reward | Physics | Env steps | Status | Outcome |
|---|---|---|---|---|---|---|---|
| v39 | matcher - slows down at a touch ★ | 2026-12-28 |  |  | n/a | planned | Starts on the RTX PRO 5000 when v37 ends (600 M env steps). |
| v38 | matcher - Unitree G1, Revo 2 Touch hand ★ | 2026-12-27 |  |  | n/a | planned | Waiting in the queue of the A100 cluster since 27 December 03:00 (2 A100s, 600 M env steps). |
| v37 | matcher - human-like hand, random table height ★ | 2026-12-27 | new_point, new_object, lift, reach, new_cell, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 413.9 M | running | Running on the RTX PRO 5000 since 27 December 02:11. The policy collapsed at 425 M env steps after one extreme batch; the run continues from its 403 M checkpoint since 27 December 23:09, 600 M planned, end expected around 06:30 on 28 December (estimate). At 403 M it lifts the object in 180 of 300 attempts when it starts near it, but in only 20 of 300 from search starts: the hand finds objects as fast as v36b's but does not slow down when it touches one, and loses it. Settings changed on the way at 62, 81, 155, 215 and 238 M steps (see the README). Two short tries before it were stopped at 33 M and 15 M steps: the empty hand rose from the table while searching. |
| v36c | matcher - free grip, solid fingers, from scratch ★ | 2026-12-26 |  |  | n/a | stopped | Paused by the user at 27.8 M of 1000 M env steps on 26 December (50 minutes) to make room for v37; its checkpoint is kept and can be continued. |
| v36b | matcher - free grip, from scratch ★ | 2026-12-24 | new_point, new_object, lift, reach, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished 1000 M env steps on 25 December (25.5 h on one RTX PRO 5000). Holds more firmly than v29 (firm grip 50 % of the carrying time against 31 %, same rule), but lifts fewer of the 30 objects: 247 against 268 of 300 attempts from near starts, 168 against 198 of 300 from search starts, mostly because of the pitcher, the wrench and the bleach bottle. More odd hand poses (44 % against 28 %) and more pad force (median 21 N against 18 N). |
| v36a | matcher - free grip, continued from v29 ★ | 2026-12-26 | new_point, new_object, lift, reach, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 37.2 M | stopped | Paused at 193 M env steps on 26 December: its fingers passed through each other (more than 5 mm deep in 39 % of the steps at 176 M), and the user prefers matchers trained in a single stage. Replaced by v36c; the checkpoint is kept. |
| v35 | matcher - 8M - firm grip ★ | 2026-12-23 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished 1000 M env steps on 25 December, but the policy collapsed near the end: its updates became unstable at about 949 M and success fell to 0 from about 960 M to the end, so the final checkpoint is unusable; the best saved copy is from about 640 M. At 944 M it lifted objects in 63 % of the search starts and 85 % of the near-object starts in training. Same grip test (v35 at 629 M, v29 finished): grip quality 0.54 against 0.43, success 80 % against 92 %, median largest pad force 23 N against 18 N. |
| v34 | actor - new YCB split | 2026-12-16 |  |  | n/a | withdrawn | Never started. The actor step of the small-network chain on v32, which the user stopped on 2026-12-24. |
| v33 | representation - new YCB split | 2026-12-16 |  |  | n/a | withdrawn | Never started. The representation step of the small-network chain on v32, which the user stopped on 2026-12-24. |
| v32 | matcher - new YCB split, from scratch, small twin of v29 | 2026-12-24 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 10.7 M | stopped | Stopped by the user after 12.8 M of 1000 M env steps (2026-12-24, 17 minutes, on one RTX PRO 5000): a small matcher is not needed for now. It was meant as the small-network twin of v29: same job, objects, reward and steps, but 0.6 M trained parameters instead of 2.5 M. The checkpoint is kept. |
| v31 | actor - 1.6M - new YCB split ★ | 2026-12-22 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (1145 iterations, 2 A100, 8 h 10 min). Mean of the last 30 iterations on training objects: success 0.71, wrong pick 0.06, nothing picked 0.23, pick precision 0.93 (v15 0.69 / 0.08 / 0.22 / 0.90). Zero-shot probes during training stayed flat at about 0.3 success since 20 M steps (v15 about 0.55). Evaluation (4,096 episodes per case, mean action): training objects success 0.71, wrong pick 0.06, nothing picked 0.23 (v15 0.67 / 0.09 / 0.24); zero-shot objects 0.30 / 0.10 / 0.60 (v15 0.54 / 0.16 / 0.29). On the 9 objects that were zero-shot in both: 0.35 against 0.57, as good or nearly as good on four of them, close to zero on gelatin box, spoon and c_toy_airplane. Probe of the frozen v30 features: the trained confidence tells target from non-target with AUROC 0.95 on training and 0.79 on zero-shot objects (v14 0.95 / 0.88), a new linear classifier on the same features reaches 0.93 on the zero-shot objects (v14 0.94): the information is there, the confidence decision does not transfer. Object lists and collectors differ from v15, so network size and data cannot be separated before v33 / v34. |
| v30 | representation - 2.6M - new YCB split | 2026-12-22 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 150.2 M | done | Finished 150 M env steps (573 iterations, 2 A100, 2026-12-22 05:13 to 09:35 KST, 4 h 22 min). Training objects (30): confidence AUROC target vs distractor 0.94, top-1 among the scene's objects 0.93 (chance 0.39), top-1 in the library 0.64. Zero-shot objects (15, last probe): AUROC 0.79, top-1 in the scene 0.72 (chance 0.38), top-1 in the library 0.26. Passed its gate (AUROC 0.70, top-1 in the scene 1.3 x chance) on both sets. v14 (first split, v12 collector): 0.93 / 0.87 AUROC. The first start crashed (PyTorch on the cluster could not compile a kernel without Python headers); restarted with TORCH_DISABLE_NATIVE_JIT=1. |
| v29 | matcher - 2.5M - new YCB split, from scratch ★ | 2026-12-21 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished 1 B env steps (3816 iterations, 2 A100, 2026-12-21 01:30 to 2026-12-22 04:40 KST, 27 h 10 min). Success 0.91 (mean of the last 30 iterations; 0.52 at 300 M, 0.76 at 450 M, 0.86 at 700 M), clamp fraction 0.96: passed its gates (0.40, 0.60). Success from search starts 0.91 caught up with pregrasp starts 0.96. Holds less firm than v12: 0.63 survive the shake (v12 0.81), drop rate 0.36 (v12 0.19). Action noise std 0.37 -> 0.33 (the cap held); finger torque practically never at the cap. The dice is almost never lifted (also in v12). Correction (2026-12-23, 1,208 holds replayed on the CPU, 433 broken): the hold and drop numbers mostly count contact flicker. In 417 of the 433 broken holds the object was still carried and only the clamp rule failed, 291 times for one step; the object really left the hand in about 1 % of holds. The grip is still poor: in 35 % of the clamped carried steps the object turns more than 15 deg or shifts more than 2 cm in the hand within 1 s, with the largest pad force already at a median of 20 N. |
| v28 | actor - GSO, softness | 2026-12-15 |  |  | n/a | planned |  |
| v27 | representation - GSO, softness | 2026-12-15 |  |  | n/a | planned |  |
| v26 | actor - GSO | 2026-12-15 |  |  | n/a | planned |  |
| v25 | representation - GSO | 2026-12-15 |  |  | n/a | planned |  |
| v24e | matcher - GSO, from scratch, actor reads touch code only | 2026-12-18 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 939.3 M | stopped | Ended 2026-12-20 after 3802 of 3816 iterations (997 M env steps, 2 A100, 52.5 h). Success peaked at about 0.13-0.14 around iterations 400-700 (100-185 M steps), then fell to near 0 by iteration 2400 (630 M) as the action noise std grew from 0.37 to 11.5; clamp fraction 0.67 in the final iteration (0.61 over the last 100 logged). Below its gate (success 0.40). The job was killed 14 iterations before the end when the cluster home directory hit its disk quota; the metrics log stops at iteration 3582 (939 M) and only the final (collapsed) checkpoint was kept. |
| v24d | matcher - GSO, from scratch | 2026-12-15 |  |  | n/a | planned |  |
| v24c | matcher - GSO, pinch continued | 2026-12-15 |  |  | n/a | withdrawn | Never started. |
| v24b | matcher - GSO, pinch | 2026-12-15 |  |  | n/a | withdrawn | Never started. |
| v24a | matcher - GSO, touch + lift | 2026-12-14 | new_point, new_object, lift | contacts stiff; arm force limit 40.0 N; staggered starts yes | 493.9 M | stopped | Stopped by the user at 494 M of 1 B env steps (941 of 1908 iterations, 2026-12-14 19:21 to 2026-12-15 02:16 UTC, 4 H100 x 4096 worlds). It avoided contact until about 330 M steps (contact share 0.05-0.2 %), then touched objects (12-16 % of steps, first touch within 5 s in about half of the episodes), and from about 430 M touched less (contact 2-4 %) while success began to rise: 1.8 % over the last 10 iterations (v6 at the same steps: 56 %). Below its gate (success 0.20, contact 0.08); v24b to v26 did not run. |
| v23 | actor - dwell + realistic physics | 2026-12-08 |  |  | n/a | planned |  |
| v22 | actor - dwell + clean map | 2026-12-08 |  |  | n/a | planned |  |
| v21 | actor - realistic physics | 2026-12-08 |  |  | n/a | planned |  |
| v20 | actor - spatial memory + all scene objects | 2026-12-07 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.68 (v18 0.68), pick precision 0.92 (0.93), correct rejection 0.81 (0.83), F1 0.72 (0.74). Zero-shot: success 0.60 (0.61), pick precision 0.83 (0.83), correct rejection 0.76 (0.75), F1 0.66 (0.66). No difference from v18 beyond the noise (success -0.003 [-0.023, +0.018] / -0.007 [-0.028, +0.014]); as in v19 the memory turns never-reached episodes (581 -> 496 / 473 -> 370) into touched-not-lifted ones (297 -> 341 / 347 -> 469). |
| v19 | actor - spatial memory | 2026-12-06 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.65 (v15 0.67), pick precision 0.87 (0.88), correct rejection 0.68 (0.72), F1 0.66 (0.69). Zero-shot: success 0.55 (0.54), pick precision 0.75 (0.77), correct rejection 0.66 (0.67), F1 0.59 (0.58). The memory brings the hand to the target more often (never reached 506 -> 465 / 424 -> 338) but those episodes end touched and not lifted; ablating the memory at evaluation costs at most 0.02-0.03 success. 56 % of its contact cells are painted during carries. |
| v18 | actor - compares all scene objects ★ | 2026-12-06 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.68 (v15 0.67), pick precision 0.93 (0.88), correct rejection 0.83 (0.72), F1 0.74 (0.69). Zero-shot: success 0.61 (0.54), pick precision 0.83 (0.77), correct rejection 0.75 (0.67), F1 0.66 (0.58). Below the offline scene gate (0.96 / 0.91): 23 % / 34 % of kept picks are not the scene argmax. |
| v17 | actor - target shape only, no comparison | 2026-12-05 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100), still rising slowly. Evaluation as v15 (4,096 + 4,096 episodes per split, mean action): success 0.53 (v15 0.67), pick precision 0.64 (0.88), correct rejection 0.37 (0.72), F1 0.49 (0.69). Zero-shot: success 0.48 (0.54), pick precision 0.59 (0.77), correct rejection 0.38 (0.67), F1 0.46 (0.58). It lifts a touched target 0.88 of the time and a touched distractor 0.42 (v15 0.92 / 0.45), but keeps 79 % of its distractor carries (v15 18 %). |
| v16 | actor - blind control | 2026-12-04 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Success 0.31, wrong pick 0.65, timeout 0.04; pick precision 0.33 = chance. Zero-shot: success 0.33, pick precision 0.34. Unchanged from step 0: the blind actor cannot pick the target. |
| v15 | actor - with representation ★ | 2026-12-04 | new_point, new_object, lift, overforce, target_success, wrong_pick, carry_distractor | contacts stiff; arm force limit 40.0 N; staggered starts yes | 300.2 M | done | Finished 300 M env steps (2 H100). Success (target held) 0.69, wrong pick 0.08, timeout 0.22; pick precision 0.90 (chance 0.33); target touched in 0.81 of episodes; time to success 8.0 s. Zero-shot objects: success 0.57, wrong pick 0.17, pick precision 0.78. Flat from about 100 M steps. |
| v14 | representation - latent touch ★ | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 150.2 M | done | Finished 150 M env steps (2 H100). Top-1 among the scene's objects 0.90 on training objects, 0.80 zero-shot (chance about 0.33); among the library 0.55 of 40 / 0.41 of 16. Confidence AUROC target vs distractor 0.93 training, 0.86 zero-shot. |
| v13 | representation - contact points | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 150.2 M | done | Finished 150 M env steps (2 H100). Top-1 among the scene's objects 0.86 on training objects, 0.78 zero-shot (chance about 0.33); among the library 0.49 of 40 / 0.39 of 16. Confidence AUROC target vs distractor 0.92 training, 0.85 zero-shot. |
| v12 | matcher - pinch, continued from v10 ★ | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished 1 B env steps (4 H100, 4096 worlds each). Success 95 % from about 500 M steps on (same from normal starts), first touch within 5 s 95 %, holds surviving the shake 75 % at 500 M and 80 % from 600 M on, pad readings above 50 N 0.5 %. Showcase at 500 M: 98.5 % / 99 % in standard scenes (train / zero-shot), 76 % / 75 % with one object alone. |
| v11 | matcher - grab primitive | 2026-12-02 |  |  | n/a | planned |  |
| v10 | matcher - pinch, starts near objects | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 500.2 M | done | Finished at 500 M env steps. Success (pad clamp held 2 s at 10 cm under shake) 77 % of episodes at the end, 75 % from normal starts and 87 % from pregrasp starts, still rising; 95 % of lifted steps are thumb-against-finger clamps; 70 % of holds survive the shake; first touch within 5 s in 87 % of episodes; 1.1 % of pad readings above 50 N; all 40 objects held at least once (dice, wrench, marker, pitcher base lowest). |
| v9 | matcher - claw start | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 53.5 M | stopped | Stopped at 101 M env steps. The claw start and the thumb ladder did not change the wedge grasp - the hand left the claw at once and wedged objects between straight fingers; thumb contact 0.03 % of steps, clamp share 0, success 0. A scripted check then showed the top-down claw almost never clamps, while the tilted pinch does. |
| v8 | matcher - clamp grasp | 2026-12-02 | new_point, new_object, lift, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 51.4 M | stopped | Stopped at 101 M env steps. The thumb-against-finger clamp was never discovered (clamp share of lifted steps 0.00003, success 0); the wedge grasp between straight fingers persisted. Gains kept for v9 are first touch within 5 s in 84 % of episodes, and pad readings above 50 N down to 1.2 %. |
| v7 | matcher - structured network | 2026-12-01 | new_point, new_object, lift | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished at 1.0 B env steps. Lift success 78 % of episodes at the end (v6 84 %); gentler contact (6 % of pad readings above 50 N, v6 8 %); the belief error only fell from 0.31 to 0.22, the gate stayed near 59 % grasp / 28 % search / 14 % lift; the thumb pad pinch is never used. |
| v6 | matcher - blind, touch + lift | 2026-12-01 | new_point, new_object, lift | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished at 1.0 B env steps. Blind lift success about 84 % of episodes over the last 20 iterations and still rising, 40 of 40 objects lifted; about 21 % of pad readings above 30 N; the thumb pad pinch is never used. |
| v5 | matcher - privileged teacher | 2026-11-30 | new_point, new_object, lift | contacts stiff; arm force limit 40.0 N; staggered starts yes | 1000.3 M | done | Finished at 1.0 B env steps (extended from 500 M by pause and resume at 118 M). Lift success 99.6 % of episodes at the end, 40 of 40 objects lifted; 15 % of pad readings above 30 N. |
| v4 | matcher - lift reward only | 2026-11-30 | lift | contacts stiff; arm force limit 40 N; staggered starts yes | 180.9 M | stopped | Stopped with zero reward. An earlier short launch without the arm limit was aborted. |
| v3 | matcher - grab + lift reward | 2026-11-30 | grab, lift | contacts stiff; arm force limit none; staggered starts yes | 18.4 M | stopped | Stopped with zero grabs. |
| v2 | matcher - collisions fixed | 2026-11-30 | sense, grab, lift | contacts soft; arm force limit none; staggered starts no | 189.3 M | stopped | Stopped by the user; the hand sank into objects (soft contacts). |
| v1 | matcher - first run, faulty collisions | 2026-11-30 | sense, grab, lift | contacts soft; arm force limit none; staggered starts no | 113.8 M | invalid | Paused by the user when the collision fault was found. |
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
- **Objects:** 40 training and 16 zero-shot YCB objects (zero-shot objects: objects never seen in training; only their shape (point cloud) is given), chosen by hand in the report's Objects tab (heavy and long
  ones included, e.g. bleach bottle 1.13 kg, hammer 34 cm). Soft, deformable and articulated objects (sponge, chain,
  padlock, scissors) are single rigid bodies. Scenes draw 3-8 objects; an object whose bounding circle meets an
  earlier one is left out, so scenes with large objects hold fewer.
  This is split v1, the default (`env.objects.split`); the YCB runs v29-v34 use split v2: 30 training / 15
  zero-shot objects, chosen by the user on 2026-12-18 (`ycb.OBJECTS_V2`).
- **Run:** `python scripts/launch.py collector` (`configs/sweep/collector.yaml`: `+experiment=collector` with seeds
  0, 1, 2, one GPU each) or one run `python scripts/train.py +experiment=collector`. Budget: 40 iterations x 4096
  worlds x 32 steps = 5.2 M env steps per run.
- **Measured:** per-step mean of each reward term (`reward/sense`, `reward/grab`, `reward/lift`,
  `reward/action_rate`), contact rate (`rollout/contact_frac`), grab rate (`rollout/grab_frac`), lift success rate
  (`rollout/success_rate`), per-object lift success (`lift_obj/<name>`, figure `lift_per_object.png`), PPO losses,
  throughput and memory; a three-view rollout video every 5 iterations and `curves.png`.
- **Predictions (not results):** contact rate rises first; grabs appear before lifts; light, mid-sized objects are
  lifted first and the heavy or flat ones (bleach bottle, plate, skillet lid) rarely within 5 M steps.
