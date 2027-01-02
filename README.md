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

_Updated after every change or finished experiment. Last update: 2027-01-02._

### Previous work done

- **What:** **v45** (`blind_bins_ycb`, UR10e, Sharpa hand, RTX PRO 5000), v42 with one change: each action number is chosen from 11 ordered
  bins (`networks/binned.py`, `policy.bins`) instead of a Gaussian. 403 M env steps from random weights, 2 January 01:06 to 20:33; paused
  as planned at 403 M of 1000 M, can be continued.
- **Why:** the policy can keep several movements open at once and learns per situation how much to try (arXiv 1901.10500, 1808.00177);
  the runs since v36b flatten early.
- **Results** (measured; training = mean over the 26 M steps before, tests with the most probable action):

  | Success rate at 400 M steps | v45 | v42 | v29 |
  |---|---|---|---|
  | Training, search start | 50 % | 26 % | 59 % |
  | Training, near start | 82 % | 62 % | 86 % |
  | Test, search start | 36 % (107 of 300) | 21 % (64 of 300) | |
  | Test, search start, sampled actions | 39 % (118 of 300) | 18 % (53 of 300) | |
  | Test, near start | 84 % (253 of 300) | 70 % at 604 M (210 of 300) | |
  | Test, several objects, search start | 64 % (41 of 64) | 36 % (23 of 64) | |

  - Prediction met: over 37 % from search starts in training at 400 M steps. It was still improving when it paused.
  - Of 300 test searches 65 never touch the object, 40 touch but never grip it, 59 grip but never lift it, 29 do not hold it long enough.
  - Open: whether the gain comes from the bins or from the larger exploration (std 0.46 against v42's cap of 0.368).
  - v42 was tested on the H100 server's CPU, which scores a few points lower than the workstation.

### Ongoing

- **What:** **v46** (`blind_g1_bins_ycb`, branch `exp/g1-revo2`, seated G1, Revo 2 Touch hand, one A100 on the cluster, since 2 January
  15:59): v43 with v45's 11 bins, from random weights, planned for 1000 M env steps.
- **Why:** the same change that helped on the UR10e, on the second robot.
- **Prediction (not a result):** above v43's 35 % from search starts in training at 400 M env steps.
- **Measured so far at 100 M env steps** (v43 at the same step in brackets): tests search start 16 % (49 of 300; v43 16 %), near start 48 %
  (144 of 300; v43 48 %), several objects, search start 33 % (21 of 64; v43 33 %). Level with v43 so far; v45 pulled ahead of v42 after
  about 120 M steps.
- **Stopped, stays so:** **v43** (`blind_g1_feel_then_grip_ycb`, branch `exp/g1-revo2`, seated G1, Revo 2 Touch hand). Ended at
  640 M of 1000 M env steps on 1 January 05:56 by a full disk on the cluster; saved at 598 M. In training at 600 M 39 % from search
  starts and 62 % from near starts (v38 46 % from search starts; predicted over 45 %). Tests at 300 M: 24 % from search starts (71 of 300)
  and 50 % from near starts (151 of 300; v38 44 %).
- **Near-start tests corrected:** they had used about 2 start positions per object, now one per attempt. Of 300: v42 210 (was 189), v39 201
  (216), v40 208 (212), v43 at 300 M 151 (156), v38 at 300 M 133 (136). v38 at 600 M (155) is still from the old test.

### Future works

Proposed, each waits for the user's decision:

| What | Why |
|---|---|
| v45 continued from 403 M to 1000 M env steps | it was still improving when it paused |
| v47: v45 with three reward changes: search pay returns 1 s after an object is lost, no pay for staying near an object, more pay for a tighter grip (10 to 30) | of 300 test searches, 99 touch the object but never lift it |
| G1: objects at least 10 cm from the edge, a limit on lift height and arm push | v38 pushes objects off and lifts too high; needed before the real robot; v43 already makes falling off costly |
| First contact-feeling task: one hand searches a wire held at both ends for the bare copper | the user's scenario, Ideas tab; needs finer fingertip sensing in simulation |

Queued, in this order, at most 2 A100s at a time. All use the small networks; whether they move to the 8 M network is open:

| Step | What | Waits for |
|---|---|---|
| 1. v24d -> v25 -> v26 | Blind pinch from scratch on GSO (actor with the observation, noise capped), perception, find | a decision |
| 2. v27, v28 | Softness per point (`exp/softness-points`): `+experiment=perception_soft_gso`, then `find_soft_gso` | v26 |
| 3. v21-v23 | `+experiment=find_physics` / `find_dwell` / `find_dwell_physics`; evaluate as v15 and re-run the stress test | v28 |

Other items, not queued:

| Step | What | Waits for |
|---|---|---|
| General contact feeling | One learned vector for many task heads; first test: does the hand know that a nut is tight? Eight ideas with key features and references in the page's Ideas tab (`docs/report/ideas.html`); proposed first: predict how the world answers a small push | the user's choice of the ideas and the first test |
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
| v46 | matcher - Unitree G1, actions in bins ★ | 2027-01-02 | new_point, new_object, lift, reach, new_cell, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 113.8 M | running |  |
| v45 | matcher - v42 with actions in bins ★ | 2027-01-02 | new_point, new_object, lift, reach, new_cell, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 403.2 M | stopped | Clearly better than v42, so choosing actions from bins is kept. Test success rate at 403 M env steps from search starts 36 % (107 of 300; v42: 21 %), from near starts 84 % (253 of 300), with several objects from search starts 64 % (41 of 64; v42: 36 %). In training 50 % and 82 % (v42: 26 % and 62 %; v29: 59 % and 86 %). Paused as planned; it was still improving. |
| v44 | matcher - v42 with smoother exploration ★ | 2026-12-31 | new_point, new_object, lift, reach, new_cell, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 403.2 M | stopped | Much worse than v42. Test success rate at 403 M env steps from search starts 3 % (10 of 300; v42: 21 %), from near starts 59 % (177 of 300). In training 4 % and 51 % (v42: 26 % and 62 %). The learning broke down: with this noise the updates became too large even at the lowest learning rate, and from about 150 M on most were cut off after one of four passes. So it does not show whether smoother exploration helps. Stopped as planned at 403 M on 1 January 05:10. |
| v43 | matcher - Unitree G1, feels first, then grips ★ | 2026-12-30 | new_point, new_object, lift, reach, new_cell, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 604.2 M | stopped | Stopped by a full disk on the cluster on 1 January 05:56, at 640 M of 1000 M env steps; saved at 598 M, left there by the user's decision; v46 takes its place. In training 39 % from search starts and 62 % from near starts at 600 M, rising only 1 point in the last 100 M (v38 at 600 M: 46 % from search starts). |
| v42 | matcher - feels first, then grips ★ | 2026-12-30 | new_point, new_object, lift, reach, new_cell, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 612.4 M | stopped | Test success rate at 604 M env steps from search starts 31 % (93 of 300; v39 at its end 31 %), from near starts 70 % (210 of 300; v39: 67 %), with several objects from search starts 31 % (20 of 64; v39: 59 %). In training flat at 31 % from search starts since 550 M env steps (v39: 41 % at 600 M, v29: 82 %), so it was stopped at 612 M of 1000 M env steps on 31 December 15:02. The penalty for falling off the table did not work: 20 % of the training episodes end so. v44 tries smoother exploration. |
| v41 | matcher - Unitree G1, goes for what it touches ★ | 2026-12-29 |  |  | n/a | cancelled | Not trained. v43 takes its place: the newer design, from random weights. |
| v40 | matcher - goes for what it touches ★ | 2026-12-29 | new_point, new_object, lift, reach, new_cell, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 150.2 M | done | Test success rate from search starts 40 % (119 of 300; v39: 31 %), from near starts 69 % (v39: 67 %). In training 47 % from search starts after 150 M env steps (v39 at its end: 41 %). A fingertip is still on the object 2 s after the first touch in 54 % of the searches (v39: 33 %). It gains on v39 but stays far below v29 (91 % in training). Finished on 29 December 21:14. |
| v39 | matcher - slows down at a touch ★ | 2026-12-28 | new_point, new_object, lift, reach, new_cell, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 600.0 M | done | Test success rate from search starts 31 % (94 of 300), from near starts 67 % (201 of 300), with several objects from search starts 59 % (38 of 64). In training 41 % from search starts, still rising slowly, and 68 % from near starts. Finished 600 M env steps on 29 December 03:28 (25.8 h on the RTX PRO 5000). Main losses: it touches an object without gripping it, or grips it without lifting it. The plate and the wrench are never lifted. |
| v38 | matcher - Unitree G1, Revo 2 Touch hand ★ | 2026-12-27 | new_point, new_object, lift, reach, new_cell, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 600.0 M | done | Test success rate from search starts 30 % (90 of 300), from near starts 52 % (155 of 300, older test with fewer start positions), with several objects from search starts 47 % (30 of 64). In training 46 % from search starts, rising only half as fast as before. Finished 600 M env steps on 28 December 21:32 (2 A100). Main losses: it touches an object without gripping it, grips it without lifting it, and pushes it off the table (57 of 300 search attempts). |
| v37 | matcher - human-like hand, random table height ★ | 2026-12-27 | new_point, new_object, lift, reach, new_cell, overforce | contacts stiff; arm force limit 40.0 N; staggered starts yes | 468.2 M | stopped | Test success rate at 453 M from search starts 10 % (31 of 300), from near starts 56 % (167 of 300). Stopped at 468 M of 600 M env steps on 28 December 01:40 by the automatic guard, because the policy began to collapse a second time; v39 took over the RTX PRO 5000. The first collapse was at 425 M, after which the run continued from its 403 M checkpoint. Cause of the second: with the fixed learning rate a single training step changed the policy so much that every update had to be taken back. At 453 M, its best checkpoint, it lifts the object in 167 of 300 attempts when it starts near it, but in only 31 of 300 from search starts: the hand finds objects as fast as v36b's but does not slow down when it touches one, and loses it. Settings changed on the way at 62, 81, 155, 215 and 238 M steps (see the README). Two short tries before it were stopped at 33 M and 15 M steps: the empty hand rose from the table while searching. |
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
