# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel.

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3

## Current state

_Updated after every change or finished experiment. Last update: 2026-11-29._

### Previous work done

- **What:** The Objects tab now shows all 78 YCB objects of the pinned mesh repository (the YCB download list has 103
  entries; the other 25 have no Google 16k scan there). Per card: status (training split, or not used with the reason
  computed from the selection rule in `tacfind/envs/ycb.py`), the scripted lift result and, for lifted objects, three
  hold images (side and palm close-ups, a wide view of the arm). Filters (in use / not used / grabbable / sometimes /
  not lifted) and a count line. The lift check (`tacfind/envs/lift_variants.py`,
  `configs/diagnostics/lift_variants.yaml`) runs 3 trials of 6 scripted variants per object: the committed pinch,
  yawed to the narrowest horizontal extent, 1.5 cm lower, 1.5 cm higher, wide pre-shape, power wrap.
  `python scripts/fetch_assets.py --all` fetches the whole catalogue (about 170 MB). Training set unchanged.
- **Why:** The user wants at least 50 training objects and to see every candidate held by the hand.
- **Results:** Lifted and held in at least 2 of 3 trials by some variant: 59 of 78 objects (8 sometimes, 11 never).
  20 of these 59 are flagged: a rigid finger link goes more than 3 mm into the object's collision hulls during the
  hold (nine cups, mug, plum, strawberry, gelatin box, a Duplo brick, soccer ball, foam brick, marbles, wood blocks;
  3.1-7.1 mm, the large marble 11.1 mm, the boxed wood-block set 22.6 mm). All 21 training objects are held; 7 of
  them are flagged. 13 more objects pass the selection rule (34 in total), all held. Under a relaxed rule (rigid,
  middle extent within the 12.4 cm hand span, shortest at least 2 cm, up to 0.5 kg and 25 cm long) 43 objects pass
  and all 43 are held, 28 without a flag. YCB alone does not reach 50 under physically sensible limits. The finger
  contacts use MuJoCo's default sliding friction of 1.0 (the Sharpa MJCF sets none), so heavy objects lift (bleach
  bottle 1.13 kg, power variant); real pads may hold less. Page 3.3 MB with 312 inlined thumbnails (320 x 240, WebP
  quality 60); the 201 hold images are side files.

### Ongoing

- **What:** The user chooses the training object set from the Objects tab (YCB alone gives at most about 43 under
  physical limits; other datasets would be needed for 50). Waiting for a free GPU on the shared server. The isolated
  workspace there is ready: code, Python environment and assets in one private directory, 82 unit tests passing on
  its CPU.
- **Why:** No smoke test or training can start before a GPU is free and the run is approved.
- **Predicted outcomes:** A preflight check, then a smoke test of every stage, which is expected to surface GPU-only
  problems (memory per world, throughput, headless rendering).

### Future works

| Step | What | Waits for |
|---|---|---|
| GPU smoke test | Every stage for a few iterations; measure throughput, memory per world and the cost of the library size | GPU access and approval |
| Baseline E001, stages 1-2 | Contrastive and confidence stages: tactile-point-cloud matcher, 1-D CNN encoder, H = 30, contact-ratio label | smoke test |
| Stages 3-4 | PPO with the sparse reward; which modules train in each stage is decided after stages 1-2 work | stages 1-2 |
| Experiment axes | Matcher input (points / latent / latent header), training scheme, encoder type, H, label type, network scale, attention width | baseline |
| Ideas to test later | Reward shaping if the sparse reward does not converge; task-space arm control; pretraining the matcher on synthetic touch patches; rotation-invariant point features; a tactile deformation map instead of contact points | baseline results |
