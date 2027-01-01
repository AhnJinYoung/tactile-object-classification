"""Trainer: one loop for every training scheme. Per iteration: collect a rollout with the stage's actor (scripted
explorer or actor-critic), then optimise the weighted sum of the stage's enabled losses over minibatches.

Everything lives on the env device; per iteration only the logged scalars, and the one rendered world, reach the CPU.
With several workers (`gpus`, `dist.py`) each runs this loop on its own GPU and env; gradients are averaged at every
minibatch step, the PPO early stop uses the global mean KL, advantages are normalised per worker and minibatch, and
an iteration counts n_envs x rollout_steps x workers global env steps. Only rank 0 logs, renders and saves.
"""

import math
import time
from collections import defaultdict
from pathlib import Path

import torch
from omegaconf import DictConfig

from tacfind.control.latent_hand import use_run_code
from tacfind.envs.bin_env import BinEnv
from tacfind.envs.explorer import scripted
from tacfind.envs.spatial_memory import SpatialMemory
from tacfind.envs.tempo import Skill
from tacfind.networks.model import Percept, TacFind
from tacfind.networks.scene_set import scene_top1
from tacfind.networks.widen import widen_obs
from tacfind.train import dist
from tacfind.train.adapt_lr import adapt_lr
from tacfind.train.checkpoint import load_resume, run_dir, save_state
from tacfind.train.find import FindCaption, add_conf_sums, add_rel_sums, candidates
from tacfind.train.logger import RunLogger, gpu_mem_gb, rates, to_floats
from tacfind.train.losses import chamfer_loss, confidence_loss, contrastive_loss, ppo_loss, uniformity_loss
from tacfind.train.metrics import object_share, perception_metrics, scene_mask
from tacfind.train.noise import ColoredNoise
from tacfind.train.optimizer import make_optimizer
from tacfind.train import structured_loss as aux_loss
from tacfind.train.rollout import END_FIELDS, Rollout, future_flag, gae
from tacfind.train.stages import Stage, matcher_inputs, overlaps, parse_stages
from tacfind.train.undo import Undo
from tacfind.train.viz import BARS, DATA_OBJECT, PER_OBJECT, Clip, memory_inset, plot_curves, plot_per_object

PERCEPTION = ("contrastive", "confidence", "chamfer")


def resolve_device(device: str) -> str:
    """`auto` -> cuda when available, else cpu."""
    return ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device


def load_checkpoint(path: str | Path, device) -> dict:
    """A checkpoint file, or a run directory (-> its ckpt/last.pt)."""
    path = Path(path)
    return torch.load(path / "ckpt" / "last.pt" if path.is_dir() else path, map_location=device)


def random_rotation(n: int, device) -> torch.Tensor:
    """(n, 3, 3) uniformly random rotation matrices (QR of a Gaussian matrix, signs fixed, det +1)."""
    q, r = torch.linalg.qr(torch.randn(n, 3, 3, device=device))
    q = q * torch.diagonal(r, dim1=-2, dim2=-1).sign()[:, None]
    return q * torch.stack([torch.det(q), torch.ones(n, device=device), torch.ones(n, device=device)], -1)[:, None]


class Trainer:
    """Environment, explorer, model, rollout storage and the stage loop of one run.

    Args:
        cfg: resolved root config. logger: the run directory (None on workers other than rank 0). split: library
            split of the worlds ("train" | "heldout"). training: a training run (scripts/train.py), whose worlds follow
            `env.objects.focus`; otherwise (evaluation, diagnostics) start states are drawn uniformly.
    """

    def __init__(self, cfg: DictConfig, logger: RunLogger | None, split: str = "train",
                 training: bool = False):
        self.cfg, self.log = cfg, logger
        device = torch.device(resolve_device(cfg.device))
        self.rank, self.world = dist.init(device, cfg.stall_timeout)
        seed = cfg.seed + self.rank  # each worker its own env and sampling streams
        torch.manual_seed(seed)
        if cfg.resume:  # the hand code the run started with
            use_run_code(cfg, run_dir(cfg.resume))
        self.env = env = BinEnv(cfg.env, cfg.n_envs, cfg.history, str(device), seed, split, focus=training)
        self.dev, self.N, self.T, self.H = env.device, cfg.n_envs, cfg.rollout_steps, cfg.history
        self.explorer = scripted(env, seed)
        self.model = TacFind(cfg, env.spec).to(self.dev)
        self.resumed = load_resume(cfg.resume, self.dev) if cfg.resume else None  # pause / resume, checkpoint.py
        if self.resumed:
            self.model.load_state_dict(self.resumed["model"])
        elif cfg.init_from:  # weights (all, or the `init_only` modules); the optimiser starts fresh in run_stage
            self._init_weights(load_checkpoint(cfg.init_from, self.dev)["model"], cfg.get("init_only"))
        sk = (cfg.env.get("collect") or {}).get("skill")  # success-driven schedule of smoothness and shake (envs/tempo.py)
        self.skill = Skill(sk, (self.resumed or {}).get("skill")) if training and env.task and sk and sk.enabled else None
        if logger and env.latent:
            env.latent.save(logger.dir)
        self.cap_log_std()  # a fresh, loaded or resumed policy starts at or below the cap
        if self.world > 1:
            dist.broadcast_module(self.model)
        # contrastive library = this split's objects only: zero-shot shapes are never seen in training
        self.clouds = env.clouds[env.lib_ids]
        self.lib_pos = torch.full((len(env.clouds),), -1, dtype=torch.long, device=self.dev)
        self.lib_pos[env.lib_ids] = torch.arange(len(env.lib_ids), device=self.dev)
        pg = getattr(cfg.env.start, "pregrasp", None)
        if pg is not None and pg.enabled:  # reverse curriculum: pregrasp start states (envs/pregrasp.py)
            from tacfind.envs.pregrasp import PregraspBank
            stats = PregraspBank(env, pg).build(tick=dist.beat)
            print(f"pregrasp bank (worker {self.rank}): " + str({k: v for k, v in stats.items() if "per_object" not in k}),
                  flush=True)
            if logger:
                logger.write_summary(pregrasp_bank=stats)
        self.buf = Rollout(self.N, self.T, self.H, len(env.clouds), self.dev)
        self.contact_steps = torch.zeros(self.N, dtype=torch.long, device=self.dev)  # steps with a touch, this episode
        # target finding (collect task with the target gate): the matcher always runs, a blind actor only for logging
        self.find = env.task is not None and env.task.gate is not None
        self.find_caption = FindCaption(env, {int(j): o.name for j, o in zip(env.lib_ids, env.split_objects)}) \
            if self.find else None
        self.structured = hasattr(self.model.policy, "env_action")  # policy=structured: aux losses, mapped actions
        self.teacher = None
        if self.structured and cfg.policy.distill:
            from tacfind.train.teacher import Teacher
            self.teacher = Teacher(cfg.policy.aux.imitate.ckpt, env.spec, self.dev)
        self.progress = 0.0  # finished fraction of the current stage (imitation weight schedule)
        self.memory = self.new_memory(env)  # policy=memory: the spatial grid of every world (envs/spatial_memory.py)
        self.noise = self.new_noise(self.N)
        self.obs = env.reset()
        self._store_obs(self.T + self.H - 1, self.obs, None)  # the "next" slot: `advance` moves it to step 0
        self.ep_ret, self.ep_len = torch.zeros(self.N, device=self.dev), torch.zeros(self.N, device=self.dev)
        self.env_steps, self.clip, self.deterministic, self.recompute = 0, None, False, (True, True)
        self.env_steps = self.resumed["env_steps"] if self.resumed else 0
        self.augment = cfg.loss.augment_rotate  # off in evaluation
        self.live, self.probe = None, None
        if cfg.live_port is not None:  # spectate world viz_world in the browser (see tacfind/viz/live.py)
            from tacfind.viz.live import LiveViewer
            self.live = LiveViewer(env, ("training",), cfg.live_port, title=f"tacfind {cfg.name}").start()
            self.live._perturb = lambda world: None  # browser pushes never reach the training worlds
            self.live.bridge.cmd.world = cfg.viz_world
            print(f"live view: http://localhost:{self.live.port}/ (spectating only; tunnel the port)", flush=True)
        if cfg.get("heldout_probe") and cfg.heldout_probe.every:  # zero-shot-object worlds scored now and then
            from tacfind.train.probe import HeldoutProbe
            self.probe = HeldoutProbe(self, cfg.heldout_probe)
        gpu = torch.cuda.get_device_name(self.dev) if self.dev.type == "cuda" else None
        if logger:
            logger.write_summary(device=str(self.dev), gpu_name=gpu, n_envs=self.N, workers=self.world,
                                 n_envs_total=self.N * self.world, params=self.model.param_counts())

    def new_memory(self, env: BinEnv) -> SpatialMemory | None:
        """The spatial memory of `env`'s worlds for a memory policy (None for the other policies)."""
        return SpatialMemory(env, self.cfg.policy.memory) if self.model.spatial else None

    @property
    def binned(self) -> bool:
        """The policy's actions are bins (`policy.bins`), not Gaussian."""
        return bool(getattr(self.model.policy, "bins", None))

    def new_noise(self, n: int) -> ColoredNoise | None:
        """Time-correlated action noise of `n` worlds (`action_noise_beta` > 0; None: drawn anew every step)."""
        beta = self.cfg.get("action_noise_beta", 0.0)  # old run configs lack the key
        assert not (beta and self.binned), "action_noise_beta > 0 is not supported with policy.bins"
        return ColoredNoise(n, self.env.spec.act_dim, beta, self.dev) if beta > 0 else None

    def _init_weights(self, state: dict, only: list[str] | None) -> None:
        """Load `init_from` weights: all of them (strict), or only the sub-modules named in `only` (dotted names; e.g.
        a frozen pretrained actor, while the other modules start fresh). `policy.from_blind`: the checkpoint's blind
        policy is widened into this sighted one first (`ActorCritic.widen_blind`). `init_widen`: it was trained without
        the last observation groups (`widen_obs`)."""
        if self.cfg.get("init_widen"):
            state = widen_obs(state, self.env.spec.obs_dim, not self.model.policy.skip)
        if self.cfg.policy.get("from_blind"):  # a blind policy's weights: zero columns for z_diff and the confidence
            state = self.model.policy.widen_blind(state)
        if only:
            state = {k: v for k, v in state.items() if any(k.startswith(f"{m}.") for m in only)}
            missing = self.model.load_state_dict(state, strict=False).missing_keys
            assert not [k for k in missing if any(k.startswith(f"{m}.") for m in only)], "init_only: missing weights"
        else:
            self.model.load_state_dict(state)
        for k in ("reset_log_std", "floor_log_std"):
            assert not self.binned or self.cfg.policy.get(k) is None, f"policy.{k}: a binned policy has no log std"
        if self.cfg.policy.get("reset_log_std") is not None:  # a fresh, smaller action noise for the new task
            with torch.no_grad():
                self.model.policy.log_std.fill_(self.cfg.policy.reset_log_std)
        if self.cfg.policy.get("floor_log_std") is not None:  # raise only the joints whose noise had become small
            with torch.no_grad():
                self.model.policy.log_std.clamp_(min=self.cfg.policy.floor_log_std)

    def cap_log_std(self) -> None:
        """Clamp the policy's log std in place to `policy.max_log_std` (None: no cap; a binned policy has no log std).
        Called after loading and after every optimiser step; every worker steps with the same averaged gradient
        and clamps, so all copies agree."""
        cap = self.cfg.policy.get("max_log_std")
        if cap is not None and hasattr(self.model.policy, "log_std"):
            # v24e: the entropy bonus grew the noise std from 0.37 to 11.5
            with torch.no_grad():
                self.model.policy.log_std.clamp_(max=cap)

    # ------------------------------------------------------------------------------------------------ stages --
    def run(self) -> None:
        """Run every selected stage of the training scheme."""
        cfg, r = self.cfg, self.resumed
        stages = parse_stages(cfg.train, self.model, cfg.optim, cfg.run_stages, cfg.max_iters)
        names = [s.name for s in stages]
        for k, stage in enumerate(stages):
            if r and k < names.index(r["stage"]):
                continue  # finished before the pause
            start = r["iter"] + 1 if r and stage.name == r["stage"] else 0
            self.run_stage(stage, start, r["optim"] if r and stage.name == r["stage"] else None)

    def run_stage(self, stage: Stage, start: int = 0, optim_state: dict | None = None) -> None:
        """Collect / update for iterations start..stage.iters-1; checkpoints, video and curves along the way. Ctrl-C
        or SIGTERM saves ckpt/latest.pt (the last finished iteration) before stopping."""
        cfg, model = self.cfg, self.model
        params = model.set_trainable(stage.train)
        opt = make_optimizer(model, params, stage.lr, cfg.ppo.get("critic_lr"), optim_state,
                             bool(cfg.ppo.get("lr_adapt")))
        assert "ppo" not in stage.loss or not cfg.ppo.get("critic_warmup") or model.policy.critic_apart, \
            "ppo.critic_warmup needs ppo.critic_lr"
        try:
            self._iterations(stage, start, opt, params)
        except KeyboardInterrupt:
            if self.log:
                self.save_latest(stage, self.done_iter, opt)
                print(f"stopped: ckpt/latest.pt holds iteration {self.done_iter}, step {self.env_steps}", flush=True)
            raise

    def _iterations(self, stage: Stage, start: int, opt: torch.optim.Optimizer, params: list) -> None:
        cfg = self.cfg
        self.recompute = (overlaps(stage.train, ["touch_encoder"]), overlaps(stage.train, matcher_inputs(self.model)))
        clip_start = max(0, stage.iters - math.ceil(cfg.viz_steps / self.T))  # the last clip ends with the stage
        self.done_iter = start - 1
        for it in range(start, stage.iters):
            dist.beat()
            if self.log and self.clip is None and (it % cfg.viz_every == 0 or it == clip_start):
                self.clip = Clip(self.env, cfg.viz_world, self.log.dir / "videos" / f"{stage.name}_{it:05d}.mp4",
                                 cfg.viz_steps)
            t0 = time.time()
            self.progress = it / stage.iters
            if self.env.pregrasp is not None:  # p_start -> p_end linearly until `anneal` of the stage
                pg = self.cfg.env.start.pregrasp
                self.env.pregrasp.p = pg.p_start + (pg.p_end - pg.p_start) * min(1.0, self.progress / pg.anneal)
            if self.env.beside:  # share and gap of the starts beside an object (envs/beside.py)
                self.env.beside.schedule(self.progress)
            if self.env.soft_hand:  # the fingers' freedom opens linearly until `anneal` of the stage (coupling.py)
                free = self.cfg.env.hand.free
                self.env.free_share = free.start + (1 - free.start) * min(1.0, self.progress / free.anneal)
            if self.env.focus:  # draw weights from the lifts so far (envs/focus.py); every worker: reduced sums
                self.env.focus.update(self.world)
            if self.skill:
                self.env.task.skill = self.skill.value
            roll = self.collect(stage, it)
            t1 = time.time()
            upd = self.update(stage, opt, params, warmup=it < (cfg.ppo.get("critic_warmup") or 0))
            if self.dev.type == "cuda":  # the simulator allocates outside PyTorch: without this v43 ran out of memory
                torch.cuda.empty_cache()
            if self.skill:  # every worker: reduced sums
                upd |= self._update_skill(roll)
            if self.probe and (self.perceives(stage) or self.find) and (it % self.probe.every == 0
                                                                       or it == stage.iters - 1):
                upd |= self.probe.run(self, stage, it)  # every worker: the metrics are reduced in _log
            self.env_steps += self.N * self.T * self.world  # global env steps
            self.done_iter = it
            if it % cfg.log_every == 0 or it == stage.iters - 1:  # every worker: the metrics are reduced
                self._log(stage, it, roll, upd, t1 - t0, time.time() - t0)
            if self.log and (it + 1) % cfg.ckpt_every == 0:
                self.save("last", stage, it)
                self.save(f"{stage.name}_{it + 1:06d}", stage, it)  # numbered weights at the coarse interval
            every = cfg.get("ckpt_steps")
            if self.log and every and self.env_steps // every > (self.env_steps - self.N * self.T * self.world) // every:
                self.save(f"{stage.name}_{self.env_steps // every * every / 1e6:.0f}M", stage, it)
                copies = sorted((self.log.dir / "ckpt").glob(f"{stage.name}_*M.pt"), key=lambda p: p.stat().st_mtime)
                for old in copies[:-cfg.ckpt_steps_keep] if cfg.get("ckpt_steps_keep") else []:
                    old.unlink()
            if self.log and ((it + 1) % cfg.ckpt_latest_every == 0 or it == stage.iters - 1):
                self.save_latest(stage, it, opt)
            if self.log and it % cfg.viz_every == 0 and it < stage.iters - 1:  # the last iteration plots below
                self._plot()
            if dist.should_stop(self.world) and it < stage.iters - 1:  # pause: every worker after this iteration
                if self.log:
                    self.save_latest(stage, it, opt)
                    self._plot()
                raise dist.Stopped(f"paused after iteration {it}, step {self.env_steps}: resume=<this run dir>")
        self._finish_clip()
        if self.log:
            self.save(stage.name, stage, stage.iters - 1)
            self.save("last", stage, stage.iters - 1)
            self._plot()

    def _update_skill(self, roll: dict) -> dict:
        """The iteration's search-start success of all workers moves the skill (one host sync). Returns the log."""
        counts = [roll.get("c/succ_search", roll["success"]), roll.get("c/ep_search", roll["episodes"])]
        used = self.skill.value
        self.skill.update(*dist.all_sum(torch.stack(counts).float(), self.world).tolist())
        return {"skill/value": used, "skill/success_mean": self.skill.mean}

    @staticmethod
    def perceives(stage: Stage) -> bool:
        """The stage trains perception (contrastive, confidence or chamfer loss)."""
        return any(k in stage.loss for k in PERCEPTION)

    def _plot(self) -> None:
        """figures/curves.png, and the per-object bar charts that have data (lift success, touched-window shares)."""
        plot_curves(self.log.records, self.log.dir / "figures" / "curves.png")
        for prefix, (name, _) in BARS.items():
            plot_per_object(self.log.records, self.log.dir / "figures" / name, prefix)

    def close(self) -> None:
        """Stop the live viewer and the cpu backend's threads; leave the worker group."""
        if self.live:
            self.live.close()
        if hasattr(self.env.sim, "pool"):
            self.env.sim.pool.shutdown()
        dist.close()

    def save_latest(self, stage: Stage, it: int, opt: torch.optim.Optimizer) -> None:
        """ckpt/latest.pt: everything a resume needs (checkpoint.py), written atomically."""
        save_state(self.log.dir / "ckpt" / "latest.pt", model=self.model.state_dict(), optim=opt.state_dict(),
                   stage=stage.name, iter=it, env_steps=self.env_steps, time=self.log.elapsed(),
                   **self._skill_state())

    def save(self, tag: str, stage: Stage, it: int) -> None:
        """ckpt/<tag>.pt: model weights and where training stood."""
        torch.save({"model": self.model.state_dict(), "stage": stage.name, "iter": it, "env_steps": self.env_steps,
                    **self._skill_state()},
                   self.log.dir / "ckpt" / f"{tag}.pt")

    def _skill_state(self) -> dict:
        return {"skill": self.skill.state()} if self.skill else {}

    def _log(self, stage: Stage, it: int, roll: dict, upd: dict, t_roll: float, t_iter: float) -> None:
        """Metrics of the iteration over all workers (rollout sums added, means and losses averaged); rank 0 writes."""
        counts = ("episodes", "ret", "ret2", "success", "wrong", "len", "bad")  # summed over workers; others averaged
        summed = lambda k: k in counts or k.startswith(("ep/", "c/"))  # noqa: E731
        roll = dist.reduce_dict({k: v for k, v in roll.items() if summed(k)}, self.world, False) | dist.reduce_dict(
            {k: v for k, v in roll.items() if not summed(k)}, self.world, True)
        scalars = rates(roll) | dist.reduce_dict(upd, self.world, True) | {"sim/bad_worlds": roll["bad"]}
        h = self.env.sim.health()  # buffer overflows make the physics invalid: watch them in every run
        scalars |= dist.reduce_dict({"sim/overflow_worlds": h["overflow"]}, self.world, False) | dist.reduce_dict(
            {"sim/nefc_max": h["nefc_max"]}, self.world, True)
        if self.env.task:  # per-object lift success since the last log (NaN when the object ended no episode)
            episodes, success = (dist.all_sum(c, self.world) for c in self.env.task.take_counts())
            rate = success.float() / episodes.float()
            scalars |= {f"{PER_OBJECT}{self.env.split_objects[j].family}": rate[i]
                        for j, i in enumerate(self.env.lib_ids.tolist())}
        if self.env.focus:
            scalars |= dist.reduce_dict(self.env.focus.metrics(per_object=it % 10 == 0), self.world, True)
        rec = to_floats(scalars, self.dev) | {"perf/env_steps_per_s": self.N * self.T * self.world / t_roll,
                                              "perf/iter_s": t_iter, "perf/gpu_mem_gb": gpu_mem_gb()}
        if not self.log:
            return
        rec = self.log.log(self.env_steps, it, stage.name, rec)
        show = ("loss/contrastive", "acc/contrastive_top1", "loss/confidence", "conf/mae", "loss/policy",
                "rollout/return", "rollout/success_rate", "rollout/grab_frac", "reward/sense", "reward/grab",
                "reward/reach", "reward/lift") + ("rollout/wrong_pick_rate", "rollout/timeout_rate",
                "rollout/pick_precision", "conf/lift_target", "conf/lift_distractor", "heldout/success_rate",
                "heldout/wrong_pick_rate") * self.find + ("ppo/action_std", "perf/env_steps_per_s", "perf/gpu_mem_gb")
        print(f"[{stage.name} {it}] step {self.env_steps} " + " ".join(
            f"{'ho_' * k.startswith('heldout/')}{'conf_' * k.startswith('conf/')}{k.split('/')[1]}={rec[k]:.4g}"
            for k in show if rec.get(k) is not None), flush=True)

    # ---------------------------------------------------------------------------------------------- rollout --
    def _store_obs(self, k: int, obs: dict, info: dict | None) -> None:
        """Observation at position k with the labels of the state it shows (none at an episode's first step)."""
        if info is None:  # after env.reset every world is at its first step: shape-only placeholders, masked below
            info = {"tip_obj": obs["pts_valid"].long(), "conf_gt": obs["first"].float(),
                    "priv": torch.zeros(self.N, self.env.spec.priv_dim, device=self.dev)}
        keep, env = ~obs["first"], self.env
        if self.memory is not None:  # every observation once, in order (a first one clears the world's memory)
            self.memory.observe(obs)
        self.contact_steps = self.contact_steps * keep + obs["pts_valid"].any(1)
        self.buf.add_obs(k, o=obs["o"], pts=obs["pts"], valid=obs["pts_valid"], first=obs["first"],
                         target=obs["target"], obj=torch.where(keep[:, None], info["tip_obj"], -1).long(),
                         conf_gt=(info["conf_gt"] * keep).float(), priv=(info["priv"] * keep[:, None]).float(),
                         scene=torch.where(env.slot_valid, env.lib_of(env.active), -1),
                         contact_s=self.contact_steps * (env.cfg.timestep * env.cfg.substeps), **self._end_fields(obs))

    @staticmethod
    def _end_fields(obs: dict) -> dict:
        """Observation fields read at a window's last step only (never masked); memory stored in half precision."""
        out = {"apriv": obs.get("priv_actor"), "mem": obs.get("mem"), "mem_valid": obs.get("mem_valid"),
               "grid": obs.get("grid"), "jinv": obs.get("jinv")}
        half = {"mem", "grid"}
        return {k: v.half() if k in half else v for k, v in out.items() if v is not None and k in END_FIELDS}

    def _act(self, t: int, idx: torch.Tensor, code) -> dict:
        """Perceive + act for worlds `idx` at step t (t = T: the observation after the last step)."""
        w = self.buf.window(torch.full_like(idx, t), idx)
        cand = candidates(w, self.lib_pos, code) if self.model.scene_set else None
        p = self.model.perceive(w["obs_hist"], w["hist_mask"], w["touch_pts"], w["touch_mask"],
                                None if code is None else code[self.lib_pos[w["target"]]], cand)
        spatial = None
        if self.memory is not None:  # this observation's confidence enters the grid before the actor reads it
            self.memory.feel(idx, p.conf)
            spatial = self.memory.view(idx)
        dist, value, aux = self.model.act(w["obs_hist"], p, w["priv"], apriv=w["apriv"], extra=self._extra(w, spatial))
        if self.deterministic:
            action = dist.mode  # a Gaussian's mean; bins: never an action between two peaks
        else:  # either noise is N(0, 1) at every single step, so the log-probability below holds for both
            action = dist.sample() if self.noise is None else dist.mean + dist.stddev * self.noise[idx]
        out = dict(action=action, logp=dist.log_prob(action).sum(-1), value=value, z_touch=p.z_touch,
                   z_diff=p.z_diff, conf_logit=p.conf_logit)
        if spatial is not None:  # the update reads the stored block: exactly the actor's input
            out["spatial"] = spatial
        if self.model.direct:  # the update rebuilds the actor's input from the stored shape code
            out["z_target"] = p.z_target
        if cand is not None:  # the update reads the stored statistics; the rest is for the metrics and clips
            out |= {"rel": p.rel, "cand_logit": p.cand_logit, "top1": scene_top1(p.conf_logit, p.cand_logit, cand)}
        if self.structured:  # u -> joint-target increments for the env; the gate for the phase diagnostics
            out["env_action"] = self.model.policy.env_action(action, w["jinv"])
            out |= {"gate": aux["gate"]} if aux.get("gate") is not None else {}
        return out

    def _extra(self, w: dict, spatial: torch.Tensor | None = None) -> dict | None:
        """Touch-memory inputs of the structured policy from a window, the memory policy's block `spatial` (None for
        the other policies)."""
        if spatial is not None:
            return {"spatial": spatial}
        return {k: w[k] for k in ("mem", "mem_valid", "grid")} if self.structured else None

    def _act_all(self, t: int, code) -> dict:
        """`_act` for all worlds in chunks of `perceive_chunk` (bounds the matcher's memory)."""
        if self.noise is not None:  # the bootstrap call at t = T skips one sample per rollout: harmless
            self.noise.advance()
        outs = [self._act(t, idx, code) for idx in torch.arange(self.N, device=self.dev).split(self.cfg.perceive_chunk)]
        return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}

    @torch.no_grad()
    def collect(self, stage: Stage, it: int) -> dict:
        """T env steps with the stage's actor into `self.buf`. Returns episode / contact sums (device tensors)."""
        env, H, policy = self.env, self.H, stage.actor == "policy"
        self.model.eval()
        self.buf.advance()
        code = self.model.encode_target(self.clouds) if (policy and (not self.model.blind or self.find)) or \
            self.clip else None
        s = {k: torch.zeros((), device=self.dev) for k in ("episodes", "ret", "ret2", "success", "wrong", "len",
                                                           "contact", "touch_target", "bad")}
        out = {}
        for t in range(self.T):
            out = self._act_all(t, code) if policy else {}
            action = out.get("env_action", out.get("action")) if policy else self.explorer.act(self.obs)
            if self.clip:
                self._frame(t, stage, it, code, out)
            s["contact"] += self.obs["pts_valid"].any(1).float().mean()
            self.obs, reward, done, info = env.step(action)
            if self.memory is not None:  # the finished episodes' grids, before their worlds' next observation
                self.memory.add_sums(s, info, done)
            self._store_obs(t + H, self.obs, info)
            if self.memory is not None:  # its bonus of this observation: new cells, or contact dwell (`memory.dwell`)
                terms = self.memory.reward(info["f/hold_target"], done)
                info |= terms
                reward = reward + sum(terms.values())
                if env.last:
                    env.last |= terms | {"reward": reward}
            bad = info.get("bad", torch.zeros_like(done))  # broken physics: the world restarted, the step is dropped
            carried = {"carried": info["m/lifted_frac"] > 0} if self.structured else {}  # grasp-confidence labels
            self.buf.add_step(t, reward=reward, done=done, trunc=info["trunc"], bad=bad, **out, **carried)
            s["bad"] += bad.sum()
            if self.live:  # one sync per step; driver, reset and pause commands are ignored (data stays undisturbed)
                self.live.sync()
            self.ep_ret += reward
            self.ep_len += 1
            s["episodes"] += done.sum()
            s["ret"] += (self.ep_ret * done).sum()
            s["ret2"] += (self.ep_ret.square() * done).sum()  # spread of the episode returns
            s["len"] += (self.ep_len * done).sum()
            s["success"] += info["success"].sum()
            s["wrong"] += (info["wrong_pick"] & ~info["success"]).sum()
            s["touch_target"] += info["touch_target"].float().mean()
            for k in [k for k in info if k.startswith("r/")] + ["grab"] * ("grab" in info):  # collect task terms
                s[k] = s.get(k, 0.0) + info[k].float().mean()
            for k in [k for k in info if k.startswith("m/")]:  # physical validity, per step
                s[k] = s.get(k, 0.0) + info[k].float().mean()
            for k in [k for k in info if k.startswith(("ep/", "c/"))]:  # per finished episode / event counts
                s[k] = s.get(k, 0.0) + info[k].float().sum()
            if self.find and policy:  # the confidence the actor saw at the task's events
                add_conf_sums(s, info, out["conf_logit"])
                if "rel" in out:  # scene-set actor: its scene statistics while holding something
                    add_rel_sums(s, info, out, self.buf.pos["scene"][t + H - 1], self.lib_pos)
            self.ep_ret, self.ep_len = self.ep_ret * ~done, self.ep_len * ~done
        if "ppo" in stage.loss:  # the bootstrap value of GAE
            self.last_value = self._act_all(self.T, code)["value"]
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)  # honest rollout timing
        return s | {"steps": torch.tensor(float(self.T), device=self.dev)}

    def _frame(self, t: int, stage: Stage, it: int, code, out: dict) -> None:
        """Render world `viz_world` with ground-truth and predicted confidence; save the clip when complete."""
        i = self.cfg.viz_world
        mine = {k: v[i:i + 1] for k, v in out.items()} if out else self._act(t, torch.tensor([i], device=self.dev),
                                                                             code)
        conf_logit = mine["conf_logit"][0]
        if self.find_caption is not None:  # target finding: target, touched object, confidence, outcome
            conf = float(torch.sigmoid(conf_logit))
            rel = tuple(mine["rel"][0, :2].tolist()) if "rel" in mine else None
            inset = memory_inset(self.memory.state(slice(i, i + 1)), 0) if self.memory is not None else None
            if self.clip.add(*self.find_caption(i, self.obs, conf, f"{stage.name} it {it}", rel), inset):
                self._finish_clip()
            return
        last, fresh = self.env.last, bool(self.obs["first"][i])
        touched = int(last["touched"][i]) if last and not fresh else -1
        lines = [f"{stage.name} it {it}  t {int(self.env.t[i])}  touched {touched}  pads "
                 + "".join("TIMRP"[k] if self.obs["pts_valid"][i, k] else "." for k in range(5))]
        bars = {f"gate {k}": float(out["gate"][i, j]) for j, k in enumerate(("search", "grasp", "lift"))} if (
            out and "gate" in out) else {}  # structured policy: the phase gate
        if self.env.tables:
            lines[0] += f"  table {100 * float(self.env.height[i]):+.0f} cm"
        if self.env.task is None:
            lines[0] += f"  target {int(self.obs['target'][i])}"
            bars = {"conf_gt": float(self.buf.pos["conf_gt"][t + self.H - 1, i]),
                    "conf_pred": float(torch.sigmoid(conf_logit))}
        elif not (last and not fresh):
            lines.append("(episode start)")  # a fixed line count: every frame of a video has the same size
            lines.append("q -  clamp -  hold 0.00 s  shake 0.0 N")  # the collect task's third line
        else:  # reward terms of the step that led to this frame
            lines.append("  ".join(f"{k[2:]} {float(last[k][i]):.3f}" for k in last if k.startswith("r/"))
                         + f"  reward {float(last['reward'][i]):.3f}  grab {bool(last['grab'][i])}")
            lines.append(f"q {float(last['q'][i]):.2f}  clamp {bool(last['clamp'][i])}  hold "  # how it is held
                         f"{float(last['hold_s'][i]):.2f} s  shake {float(last['shake_n'][i]):.1f} N")  # (clamp.py)
        if self.perceives(stage):  # stages 1-2: what the matcher makes of this world's touch window
            b_hat, top1, touched_w = self._inspect(t, i, code)
            b = float(self.buf.pos["conf_gt"][t + self.H - 1, i])
            bars = bars | {"b label": b, "b_hat": b_hat}
            lines.append(f"confidence b_hat {b_hat:.2f}  label b {b:.2f}  touched {touched_w}  top-1 {top1}")
        if self.clip.add(bars, lines):
            self._finish_clip()

    @torch.no_grad()
    def _inspect(self, t: int, i: int, code) -> tuple[float, str, str]:
        """World i's window at step t through the matcher: confidence, top-1 library object, touched object (names)."""
        w = self.buf.window(torch.tensor([t], device=self.dev), torch.tensor([i], device=self.dev))
        z = self.model.touch_encoder(w["obs_hist"], w["hist_mask"])
        m = self.model.matcher(z, w["touch_pts"], w["touch_mask"], code[self.lib_pos[w["target"]]])
        top1 = int((torch.nn.functional.normalize(m["e_touch"], dim=-1)
                    @ torch.nn.functional.normalize(code.z, dim=-1).T).argmax(1))
        touched, names = int(w["touched"][0]), [o.name for o in self.env.split_objects]
        return (float(torch.sigmoid(m["conf_logit"][0])), names[top1],
                names[int(self.lib_pos[touched])] if touched >= 0 else "-")

    def _finish_clip(self) -> None:
        if self.clip and (path := self.clip.save()):
            self.log.video(path, self.env_steps)
        self.clip = None

    # ----------------------------------------------------------------------------------------------- update --
    def update(self, stage: Stage, opt: torch.optim.Optimizer, params: list, warmup: bool = False) -> dict:
        """Epochs of minibatch steps on the rollout; PPO stops early when the epoch's mean KL exceeds target_kl, and
        at once when one minibatch's KL exceeds `ppo.max_kl`: the step that led there is undone (`undo.py`; v35 and
        v37 collapsed by such steps).
        `ppo.lr_adapt`: the update's KL sets the next learning rate (`adapt_lr.py`).
        warmup: (`ppo.critic_warmup`) only the critic learns; everything else, its Adam state and its rate stay."""
        cfg, N, policy = self.cfg, self.N, "ppo" in stage.loss  # a frozen policy may act without being trained
        warmup = warmup and policy
        adv = ret = None
        if policy:
            st = self.buf.step
            reward = st["reward"] + cfg.ppo.gamma * st["value"] * st["trunc"]  # time-out: bootstrap with V(s_t)
            adv, ret = gae(reward, st["value"], st["done"], self.last_value, cfg.ppo.gamma, cfg.ppo.lam)
        self.model.train()
        extra = {}
        if policy and self.structured:  # labels of the grasp confidence (known future only); phase switches
            st, a = self.buf.step, cfg.policy.aux
            self.grasp_label, self.grasp_known = future_flag(st["carried"], st["done"], a.grasp_horizon)
            extra = {"gate/switch_rate": aux_loss.switch_rate(st["gate"], st["done"])} if "gate" in st else {}
        has_contact = self.buf.has_contact().flatten()  # (T * N,) windows with at least one valid touch point
        pool = has_contact.nonzero()[:, 0] if stage.contact_only else torch.arange(self.T * N, device=self.dev)
        pool = pool if len(pool) else torch.arange(self.T * N, device=self.dev)  # no contact at all: keep uniform
        pool = pool[~self.buf.step["bad"].flatten()[pool]] if "bad" in self.buf.step else pool  # broken-physics steps
        # every worker makes the same number of gradient all-reduces: the minibatch count follows the full rollout, or
        # the largest contact pool over the workers (smaller pools make smaller minibatches)
        size = dist.all_max(len(pool), self.world) if stage.contact_only else self.T * N
        n_mb = math.ceil(size / stage.batch_size)
        terms_all, max_kl, halt = defaultdict(list), cfg.ppo.get("max_kl") if policy else None, False
        undo = Undo(params, opt) if max_kl is not None and not warmup else None
        lr = opt.param_groups[0]["lr"]

        def jumped(terms: dict) -> bool:  # the global mean: every worker stops together (NaN stops too)
            kl = terms.get("ppo/kl", torch.zeros((), device=self.dev)).detach()
            return not dist.reduce_dict({"kl": kl}, self.world, True)["kl"] <= max_kl

        for epoch in range(stage.epochs):
            mbs = pool[torch.randperm(len(pool), device=self.dev)].tensor_split(n_mb)
            for mb in mbs:
                t, n = mb // N, mb % N
                total, terms = self.losses(stage, t, n, adv[t, n] if policy else None,
                                           ret[t, n] if policy else None) if len(mb) else (None, {})
                if undo:
                    halt = jumped(terms)
                    if halt:
                        break
                    undo.keep()
                opt.zero_grad(set_to_none=True)
                if total is None or total.requires_grad:  # None: an empty minibatch still joins the all-reduce
                    if total is not None:
                        total.backward()
                    if self.world > 1:
                        dist.mean_grads(params, self.world)
                    if warmup:  # Adam skips parameters without a gradient (after the all-reduce, which fills them in)
                        for p in opt.param_groups[0]["params"]:
                            p.grad = None
                    norms = [torch.nn.utils.clip_grad_norm_(g["params"], cfg.optim.max_grad_norm)
                             for g in opt.param_groups]
                    if not torch.isfinite(sum(norms)):  # the same averaged gradient everywhere: all workers skip
                        opt.zero_grad(set_to_none=True)
                        terms["ppo/skipped_steps"] = torch.ones((), device=self.dev)
                    opt.step()
                    self.cap_log_std()
                for k, v in terms.items():
                    terms_all[k].append(v.detach())
            if halt:
                break
            if policy and not warmup:
                kl = torch.stack(terms_all["ppo/kl"][-len(mbs):]).mean()
                kl = dist.reduce_dict({"kl": kl}, self.world, True)["kl"]
                if kl > cfg.ppo.target_kl:
                    break  # one host sync per epoch; the global mean: every worker stops together
        if undo and not halt:  # the last step has had no check yet
            t, n = mbs[0] // N, mbs[0] % N
            with torch.no_grad():
                halt = jumped(self.losses(stage, t, n, adv[t, n], ret[t, n])[1] if len(t) else {})
        if halt:
            undo.restore()
        if policy and not warmup and cfg.ppo.get("lr_adapt"):  # from global means: every worker sets the same rate
            cut = halt or epoch + 1 < stage.epochs
            opt.param_groups[0]["lr"] = adapt_lr(lr, cfg.ppo.lr_adapt, stage.lr, cut, math.nan if cut else float(kl),
                                                 cfg.ppo.target_kl)
        terms_all["rollout/contact_window_frac"] = [has_contact.float().mean()]
        out = {k: torch.stack(v).float().nanmean() for k, v in terms_all.items()}
        return out | extra | ({"ppo/epochs": epoch + 1, "ppo/lr": lr} if policy else {}) | (
            {"ppo/halted": float(halt)} if max_kl is not None else {})

    def _aux_losses(self, w: dict, t: torch.Tensor, n: torch.Tensor, aux: dict) -> tuple[torch.Tensor, dict]:
        """Belief, grasp-confidence and imitation losses of the structured policy (`structured_loss.py`)."""
        a, policy = self.cfg.policy.aux, self.model.policy
        total, terms = torch.zeros((), device=self.dev), aux_loss.gate_terms(aux["gate"])
        if aux["belief"] is not None:
            loss, more = aux_loss.belief_loss(aux["belief"], w["apriv"], a.reach_dist)
            total, terms = total + a.belief * loss, terms | more | {"loss/belief": loss}
        if aux["grasp_logit"] is not None:
            loss, more = aux_loss.grasp_loss(aux["grasp_logit"], self.grasp_label[t, n], self.grasp_known[t, n])
            total, terms = total + a.grasp * loss, terms | more | {"loss/grasp": loss}
        if self.teacher is not None:
            im = a.imitate
            weight = im.weight * max(0.0, 1.0 - self.progress / im.anneal)
            active = (aux_loss.hand_distance(w["apriv"]) < im.dist) | aux_loss.touching(w["apriv"],
                                                                                       self.cfg.env.n_slots)
            teacher = self.teacher.action(w["obs_hist"], w["hist_mask"], w["priv"], w["apriv"])
            loss = aux_loss.imitation_loss(policy.env_action(aux["mean"], w["jinv"]), teacher, active)
            total = total + weight * loss
            terms |= {"loss/imitate": loss, "imitate/active_frac": active.float().mean(),
                      "imitate/weight": torch.tensor(weight, device=self.dev)}
        return total, terms

    def _perception_terms(self, p: Percept, w: dict, code) -> dict:
        """Logged retrieval / confidence metrics and data coverage of a minibatch of windows (`metrics.py`)."""
        n_lib, tok = len(self.clouds), self.model.matcher.embed.tokenizer
        label = torch.where(w["touched"] >= 0, self.lib_pos[w["touched"].clamp(min=0)], -1)
        n_pts = w["touch_mask"].sum(1)
        out = perception_metrics(p.e_touch.detach(), code.z.detach(), label, scene_mask(w["scene"], self.lib_pos, n_lib),
                                 p.conf_logit.detach(), w["touched"] == w["target"], w["contact_s"], n_pts)
        if hasattr(tok, "max_tokens"):  # point tokenizer: tokens = valid points, capped
            out["data/touch_tokens"] = (n_pts.clamp(max=tok.max_tokens) * (label >= 0)).sum() / (label >= 0).sum()
        share = object_share(label, n_lib)
        return out | {f"{DATA_OBJECT}{o.family}": share[i] for i, o in enumerate(self.env.split_objects)}

    def _augment(self, clouds: torch.Tensor) -> torch.Tensor:
        """Library clouds (n, P, 6), each under a random rotation when `loss.augment_rotate`."""
        if not self.augment:
            return clouds
        rot_t = random_rotation(len(clouds), self.dev).transpose(1, 2)
        return torch.cat([clouds[..., :3] @ rot_t, clouds[..., 3:] @ rot_t], -1)

    def losses(self, stage: Stage, t: torch.Tensor, n: torch.Tensor, adv: torch.Tensor | None,
               ret: torch.Tensor | None) -> tuple[torch.Tensor, dict]:
        """Weighted sum of the stage's enabled loss terms on samples (step t, world n).

        Matcher outputs and z_touch stored at rollout time are reused when nothing they depend on trains.
        Returns:
            total loss (scalar), logged terms (scalars).
        """
        cfg, model, L = self.cfg, self.model, stage.loss
        w = self.buf.window(t, n)
        st = {k: v[t, n] for k, v in self.buf.step.items()} if stage.actor == "policy" else {}
        perception, (new_z, new_match) = any(k in L for k in PERCEPTION), self.recompute
        new_match = perception or (new_match and "ppo" in L)
        grad_match = perception or "uniform" in L or not stage.detach_matcher  # else PPO-only: no matcher graph
        with torch.set_grad_enabled(torch.is_grad_enabled() and grad_match):
            code = model.encode_target(self._augment(self.clouds)) if new_match or "uniform" in L else None
        if new_match:
            assert not model.scene_set, "policy=scene_set reads stored scene statistics: perception must stay frozen"
            z = model.touch_encoder(w["obs_hist"], w["hist_mask"])
            with torch.set_grad_enabled(torch.is_grad_enabled() and grad_match):
                rows = code[self.lib_pos[w["target"]]]
                p = Percept(z, **model.matcher(z if grad_match else z.detach(), w["touch_pts"], w["touch_mask"],
                                               rows), z_target=rows.z)
        elif st:
            z = model.touch_encoder(w["obs_hist"], w["hist_mask"]) if new_z else st["z_touch"]
            p = Percept(z, st["z_diff"], st["conf_logit"], None, z_target=st.get("z_target"), rel=st.get("rel"))
        terms, total = {}, torch.zeros((), device=self.dev)
        if "contrastive" in L:
            label = torch.where(w["touched"] >= 0, self.lib_pos[w["touched"].clamp(min=0)], -1)
            terms["loss/contrastive"], terms["acc/contrastive_top1"] = contrastive_loss(
                p.e_touch, code.z, label, cfg.loss.temperature)
        if "uniform" in L:
            terms["loss/uniform"] = uniformity_loss(code.z, cfg.loss.uniform_t)
        if "confidence" in L:
            terms["loss/confidence"] = confidence_loss(p.conf_logit, w["conf_gt"])
        if "chamfer" in L:  # only the latent_head matcher estimates contact points; otherwise the term is zero
            terms["loss/chamfer"] = total if p.est_points is None else chamfer_loss(
                p.est_points, w["touch_pts"][..., :3], w["touch_mask"], model.matcher.embed.tokenizer.pos_scale)
        for k in L:
            if k != "ppo":
                total = total + L[k] * terms[f"loss/{k}"]
        if "ppo" in L:
            dist, value, aux = model.act(w["obs_hist"], p, w["priv"], stage.detach_matcher, w["apriv"],
                                         self._extra(w, st.get("spatial")))
            pol, val, kl = ppo_loss(dist.log_prob(st["action"]).sum(-1), st["logp"],
                                    (adv - adv.mean()) / (adv.std() + 1e-8), value, ret, cfg.ppo.clip)
            ent = dist.entropy().sum(-1).mean()
            terms |= {"loss/policy": pol, "loss/value": val, "ppo/entropy": ent, "ppo/kl": kl,
                      "ppo/action_std": dist.stddev.mean()}
            total = total + L["ppo"] * (pol + cfg.ppo.value_coef * val - cfg.ppo.entropy_coef * ent)
            if self.structured:
                aux_total, aux_terms = self._aux_losses(w, t, n, aux)
                total, terms = total + aux_total, terms | aux_terms
        if perception:
            terms |= self._perception_terms(p, w, code)
        if perception or st:
            conf = p.conf.detach()
            terms |= {"conf/mae": (conf - w["conf_gt"]).abs().mean(), "conf/pred_mean": conf.mean(),
                      "conf/gt_mean": w["conf_gt"].mean()}
        return total, terms
