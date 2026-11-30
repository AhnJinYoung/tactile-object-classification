# tactile-object-classification

A blind robot (UR10e arm + Sharpa Wave tactile hand) works out by touch alone which object on a table is the target,
then lifts it. Simulation is MuJoCo; physics, observations and learning run batched on one GPU per experiment, so
many experiments can run in parallel.

![Architecture at training time: target encoder, touch encoder, point transformer and actor](docs/figures/architecture.png)

Report page (results and interactive architecture): https://claude.ai/artifact/EpoKr3C6nwHUPQXc3pWKA3

## Current state

_Updated after every change or finished experiment. Last update: 2026-11-29._

### Previous work done

- **What:** The Objects tab records the user's choice of objects. Every card has a three-state control that cycles on
  click: Training (checked box) -> Evaluation (dash) -> Not used (empty box), always with its text label. The cards
  are grouped in three sections with live counts and move to their new section on click; a "changed" tag marks a card
  whose choice differs from the repository assignment, whose status, not-used reason and lift result stay on the card.
  A bar above the filters shows the counts, resets to the repository assignment and copies the choice as three YAML
  lists (train, eval, unused), with a selected text box when the clipboard is refused. The "In use" filter follows the
  choice. On a published page with the `db` and `user` capabilities the choice is saved per viewer
  (`data/users/<id>/objects_selection`); without them it lasts until reload. New `docs/report/src/selection.js`;
  `tacfind/envs/ycb.py` and the configs are unchanged.
- **Why:** The user picks the training and evaluation objects on the page and hands the list back.
- **Results:** 24 report tests and 17 page script tests pass (CPU). The page rebuilt from the cache (no simulation),
  3316 KiB, side files unchanged. In a stubbed DOM (no headless browser on this machine) three clicks on apple moved it
  Training (16 -> 15) -> Evaluation (5 -> 6) -> Not used (57 -> 58) -> Training, with the counts and the filter labels
  following; a stubbed `db` restored a saved choice and stored a new one. Not yet checked in a real browser.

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
