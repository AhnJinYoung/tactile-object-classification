"""Touch as a hand with pressure points reports it (Revo 2 Touch), in the observation in place of the true contacts.

Sits between `taxels.py` (the 91 simulated pressures) and `BinEnv._obs`. Everything is computed from those pressures and the
measured joint angles, as on the real robot; the true contacts (`tactile.py`) stay for rewards, labels and the critic.
"""

import torch

from tacfind.envs.realism import split
from tacfind.envs.taxels import Taxels

N_FINGERS = 5
UNIT = 0.1  # N: pressures enter as log1p(p / UNIT) / 2, so that 0.1 N and 10 N are both visible (0.35 and 2.3)


class PressureTouch:
    """Args: env: the `BinEnv` after its constants are set. seed: of the sensor's own random draws.

    Attributes:
        taxels: the simulated sensor. sizes: width of every observation group that `read` returns.
    """

    def __init__(self, env, seed: int):
        self.env, dev = env, env.device
        points = env.robot.points(env.root)
        self.taxels = Taxels(env.mjm, points, env.cfg.taxels, env.n, torch.Generator(dev).manual_seed(seed + 32452843), dev)
        t, link = self.taxels, self.taxels.link
        n_links = int(link.max()) + 1  # five fingers, then the palm
        assert t.body[:N_FINGERS].tolist() == env.pad_body.tolist(), "points must be listed finger by finger"
        self.member = torch.nn.functional.one_hot(link, n_links).float()  # (P, L)
        self.size = self.member.sum(0)
        self.middle = (self.member.T @ t.pos / self.size[:, None])[:N_FINGERS]  # (5, 3) of each pad's points, link frame
        geom = env.tactile.pad_geom.cpu().numpy()
        self.pad_pos = torch.as_tensor(env.mjm.geom_pos[geom], dtype=torch.float32, device=dev)  # (5, 3) link frame
        self.sizes = {"touch": len(link), "touch_sum": n_links, "tip_contact": N_FINGERS, "touch_point": 3 * N_FINGERS}
        self.now = None  # what `points` returns
        self.p = torch.zeros(env.n, len(link), device=dev)  # (N, P) N, the last reading

    def read(self, own: dict) -> dict:
        """This step's reading as observation groups (functions, like the others in `_obs`): "touch" every point,
        "touch_sum" per finger and palm, "tip_contact" per finger, "touch_point" centre of pressure per finger from the
        middle of its pad, in the pad's frame, cm. Call once per control step.

        Args:
            own: `BinEnv._proprio`: the measured pad centres "pads" (N, 5, 3), m, and rotations "pad_rot" (N, 5, 3, 3).
        """
        env, t = self.env, self.taxels
        p = self.p = t.read(env.sim, env.sim.contacts())  # (N, P) N
        total = p @ self.member  # (N, L)
        force = total[:, :N_FINGERS]
        felt, share = force > 0, p[:, :, None] * self.member[:, :N_FINGERS] / force.clamp(min=1e-6)[:, None]  # (N, P, 5)
        centre = torch.einsum("npf,pd->nfd", share, t.pos)  # (N, 5, 3) link frame, m
        normal = torch.nn.functional.normalize(torch.einsum("npf,pd->nfd", share, t.normal), dim=-1)
        at = own["pads"] + torch.einsum("nfij,nfj->nfi", own["pad_rot"], centre - self.pad_pos)
        facing = torch.einsum("nfij,nfj->nfi", own["pad_rot"], normal)
        at = env.to_base(at) if env.tables else at
        self.now = torch.cat([at * felt[..., None], env.turn_to_base(facing) * felt[..., None], force[..., None]], -1), felt
        small = lambda x: torch.log1p(x / UNIT) / 2  # noqa: E731
        return {"touch": lambda: small(p), "touch_sum": lambda: small(total), "tip_contact": lambda: felt.float(),
                "touch_point": lambda: ((centre - self.middle) * felt[..., None]).flatten(1) / 0.01}

    def points(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Of the last `read`: (N, 5, 7) centre of pressure, m, the pad's outward normal there, both in the robot's base
        frame, and force, N; (N, 5) bool: the finger feels something (else zeros)."""
        return self.now

    def counts(self, done: torch.Tensor, success: torch.Tensor) -> dict:
        """Search-start episodes that ended (N,) and succeeded (N,), apart by the sensor's delay and rate."""
        return split("touch_delay", self.taxels.delay > 0, done, success) | split(
            "touch_hold", self.taxels.hold > 1, done, success)
