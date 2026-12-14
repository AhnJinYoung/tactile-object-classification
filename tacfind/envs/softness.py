"""Object softness in the simulation (`env.objects.softness`, GSO set only, off by default): per-part contact
stiffness from the K5 table (`tacfind/assets/rigidity.py`), drawn per episode, and the target's per-point rigidity
that matches it.

MuJoCo has no deformable rigid bodies; a soft part is a compliant contact. In the direct solref format
(-stiffness, -damping) with a constant impedance d (solimp d = d0 = dwidth), the penetration at rest is
r = a_u (1 - d) / stiffness (MuJoCo docs, Modeling > Solver parameters), where a_u = F x invweight and invweight =
body_invweight0 of the two bodies (MuJoCo Warp `_efc_contact_update`). So a contact force-indentation slope K needs
stiffness = K (1 - d) invweight: the object's own inverse weight (1 / mass for a free body) plus the fingertip's
(`IW_PAD`, the Sharpa distal phalanges at the home pose). A fingertip press is shared by about `N_TIP` contacts in
parallel, in series with the object's `N_TABLE` table contacts (which use the object's solref too, with the table's
zero inverse weight); `load_share` folds both into one factor, calibrated by `tacfind/diagnostics/squeeze.py`.
Parts as stiff as the rigid contact preset (or K5 = inf) keep exactly the rigid preset (standard solref
(timeconst, 1), solimp 0.9 0.95 0.001), so rigid objects are as before.
Mass randomisation keeps body_invweight0 at the nominal mass (`randomize.py`), as this map does.
"""

import torch

IMP = 0.99                 # constant impedance of a soft contact: stiffness stays below the rigid preset's (stability)
IW_PAD = 3.35              # 1/kg: body_invweight0 (translation) of the index-pinky distal phalanges (thumb 2.48)
RIGID_IMP = (0.9, 0.95, 0.001, 0.5, 2.0)  # MuJoCo's default solimp: the rigid preset
N_TIP, N_TABLE = 3, 4      # contacts of a Sharpa pad pressing a flat face / of a flat object on the table (squeeze.py)


def load_share(iw_obj: torch.Tensor, iw_pad: float = IW_PAD) -> torch.Tensor:
    """Felt stiffness / per-contact stiffness: N_TIP contacts in series with N_TABLE table contacts, each of
    stiffness K x (iw_obj + iw_pad) / iw_obj (the table adds no inverse weight)."""
    return 1.0 / (1.0 / N_TIP + iw_obj / (N_TABLE * (iw_obj + iw_pad)))


def rigid_stiffness(invweight: torch.Tensor, timeconst: float) -> torch.Tensor:
    """Force-indentation slope (N/m) of the rigid preset (solref (timeconst, 1), d = 0.95 at depth) at `invweight`."""
    return 1.0 / (timeconst ** 2 * (1 - RIGID_IMP[1]) * invweight)


def contact_params(k5: torch.Tensor, iw_obj: torch.Tensor, timeconst: float, iw_pad: float = IW_PAD,
                   zeta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """solref, solimp of soft parts and the mask of parts that stay rigid.

    Args:
        k5: (...) target fingertip contact stiffness, N/mm (inf = rigid).
        iw_obj: (...) the object's body_invweight0 (translation), 1/kg (1 / mass for a free body).
        timeconst: the rigid preset's solref time constant, s (`contact_stiff.rigid`).
        iw_pad: the fingertip body's inverse weight, 1/kg.
        zeta: damping ratio of the soft contact.

    Returns:
        solref (..., 2) (direct format, or the rigid preset), solimp (..., 5), rigid (...) bool.
    """
    iw = iw_obj + iw_pad
    k = k5 * 1e3 / load_share(iw_obj, iw_pad)  # N/m per contact
    rigid = ~(k < rigid_stiffness(iw, timeconst))  # also inf
    stiff = (k * (1 - IMP) * iw).clamp(max=1e12)  # 1/s^2
    soft_ref = torch.stack([-stiff, -2 * zeta * stiff.sqrt()], -1)
    ref = torch.where(rigid[..., None], torch.tensor([timeconst, 1.0], dtype=k5.dtype, device=k5.device), soft_ref)
    imp_soft = torch.tensor([IMP, IMP, 0.001, 0.5, 2.0], dtype=k5.dtype, device=k5.device)
    imp = torch.where(rigid[..., None], torch.tensor(RIGID_IMP, dtype=k5.dtype, device=k5.device), imp_soft)
    return ref, imp.expand(*k5.shape, 5), rigid


class Softness:
    """Per-episode softness of every object part (`objects.softness`), written to the pieces' solref / solimp.

    Draw per world, object and part (at reset): K5 log-uniform in the part's [lo, hi] (rigid parts stay rigid); with
    probability `swap` an object instead gets one rigidity r ~ U(0, 1) for all its parts, K5 = k5_of(r), so the same
    shape is felt with different softness (otherwise shape alone would give softness away). The label of a part is
    what the simulation renders: r = 1 where the contact is the rigid preset, else rigidity(K5). `twin`
    (evaluation): slot body 1 holds the same object as body 0 (set by the env), with an r at least 0.3 away, and the
    target is one of the two.

    Args:
        env: the environment (split objects, world objects, slot bodies, fields, sim, generator).
        cfg: `env.objects` (softness_swap, twin; the K5 table of `tacfind/assets/rigidity.py`).
    """

    def __init__(self, env, cfg):
        from tacfind.assets.rigidity import load
        self.env, dev, m = env, env.device, env.mjm
        table, scale = load()
        self.soft, self.rigid_k5 = scale["soft"], scale["rigid"]
        self.swap, self.twin = float(getattr(cfg, "softness_swap", 0.3)), bool(getattr(cfg, "twin", False))
        self.tc = float(env.cfg.contact_stiff.rigid)
        bodies = [o.body for o in env.split_objects]
        assert all(b is not None and b.part_names for b in bodies), "objects.softness needs the gso67 object set"
        n_part = max(len(b.part_names) for b in bodies)
        k5 = torch.full((len(bodies), n_part, 3), float("inf"))
        for s, (o, b) in enumerate(zip(env.split_objects, bodies)):
            k5[s, :len(b.part_names)] = torch.as_tensor([table[o.family][p] for p in b.part_names])
        g0 = int(m.body_geomadr[int(env.obj_body[0])])
        self.n_geom = int(m.body_geomnum[int(env.obj_body[0])])  # visual + pieces per slot body
        gp = torch.zeros(len(bodies), self.n_geom, dtype=torch.long)  # part of each slot geom (visual: part 0)
        for s, b in enumerate(bodies):
            pp = torch.as_tensor(b.piece_part)
            gp[s, 1:] = pp[torch.arange(self.n_geom - 1).clamp(max=len(pp) - 1)]
        self.part_k5, self.geom_part = k5.to(dev), gp.to(dev)
        self.point_part = torch.stack([torch.as_tensor(b.point_part) for b in bodies]).to(dev)  # (S, P)
        self.geoms = torch.stack([torch.arange(int(m.body_geomadr[int(j)]), int(m.body_geomadr[int(j)]) +
                                               self.n_geom) for j in env.obj_body.cpu()]).to(dev)  # (K, G)
        assert int(self.geoms[0, 0]) == g0
        iw = torch.as_tensor(env.fields["body_invweight0"], dtype=torch.float32, device=dev)
        self.iw = iw[:, env.obj_body, 0]  # (N, K) nominal inverse weight of each slot body
        n = env.n
        self.solref = torch.as_tensor(m.geom_solref, dtype=torch.float32, device=dev).repeat(n, 1, 1)
        self.solimp = torch.as_tensor(m.geom_solimp, dtype=torch.float32, device=dev).repeat(n, 1, 1)
        self.k5 = self.part_k5[env.world_objs][..., 0].clone()  # (N, K, n_part) drawn K5, N/mm
        self.rig = torch.ones_like(self.k5)  # (N, K, n_part) label rigidity

    def reset(self, mask: torch.Tensor) -> None:
        """New draws for the worlds in `mask` (N,), written to the simulation; in `twin` mode the target is slot 0 or
        1 (call after the env chose its target)."""
        env, dev = self.env, self.env.device
        u = lambda *s: torch.rand(*s, generator=env.gen, device=dev)  # noqa: E731
        ranges = self.part_k5[env.world_objs]  # (N, K, n_part, 3)
        lo, hi = ranges[..., 1].log(), ranges[..., 2].log()
        k5 = torch.where(ranges[..., 0].isinf(), float("inf"), (lo + (hi - lo) * u(*lo.shape)).exp())
        n, k = env.world_objs.shape
        r_swap, swap = u(n, k), u(n, k) < self.swap
        k5 = torch.where(swap[..., None], self._k5_of(r_swap)[..., None], k5)
        if self.twin:  # body 1: the same object, all parts at least 0.3 of the scale away from body 0's first part
            r1 = (self._r(k5[:, 0, 0]) + 0.3 + 0.4 * u(n)) % 1.0  # inf -> r 1
            k5[:, 1] = self._k5_of(r1)[:, None]
        _, _, rigid = contact_params(k5, self.iw[..., None].expand_as(k5), self.tc)
        rig = torch.where(rigid, 1.0, self._r(k5))
        self.k5 = torch.where(mask[:, None, None], k5, self.k5)
        self.rig = torch.where(mask[:, None, None], rig, self.rig)
        kg = self.k5.gather(2, self.geom_part[env.world_objs])  # (N, K, G) K5 of each slot geom
        ref, imp, _ = contact_params(kg, self.iw[..., None].expand_as(kg), self.tc)
        self.solref[:, self.geoms] = ref
        self.solimp[:, self.geoms] = imp
        env.sim.set_model(mask, "geom_solref", self.solref)
        env.sim.set_model(mask, "geom_solimp", self.solimp)
        if self.twin:
            env.target = torch.where(mask, (u(n) < 0.5).long(), env.target)

    def _r(self, k5: torch.Tensor) -> torch.Tensor:
        return ((k5.log10() - torch.tensor(self.soft).log10()) / torch.tensor(self.rigid_k5 / self.soft).log10()
                ).clamp(0.0, 1.0)

    def _k5_of(self, r: torch.Tensor) -> torch.Tensor:
        return self.soft * (self.rigid_k5 / self.soft) ** r

    def target_rig(self) -> torch.Tensor:
        """(N, P) label rigidity of every target cloud point (its part's)."""
        env = self.env
        rows, body = torch.arange(env.n, device=env.device), env.active_target()
        part = self.point_part[env.world_objs[rows, body]]  # (N, P)
        return self.rig[rows, body].gather(1, part)

    def tip_rig(self, r: dict) -> torch.Tensor:
        """(N, 5) label rigidity of the part each pad touches (nearest target-cloud point of the touched object to
        the pad's contact point), -1 where a pad touches no object."""
        env = self.env
        rows = torch.arange(env.n, device=env.device)[:, None]
        body = env.active.gather(1, r["slot"].clamp(min=0))  # (N, 5) slot body under each pad
        pos, mat = env.sim.xpos[rows, env.obj_body[body]], env.sim.xmat[rows, env.obj_body[body]]
        p_obj = torch.einsum("npij,npi->npj", mat, r["point_base"] - pos)  # (N, 5, 3) object frame
        split = env.world_objs.gather(1, body)  # (N, 5)
        cloud = env.clouds[env.lib_ids[split], :, :3]  # (N, 5, P, 3)
        near = (cloud - p_obj[..., None, :]).norm(dim=-1).argmin(-1)  # (N, 5)
        part = self.point_part[split].gather(2, near[..., None])[..., 0]
        rig = self.rig[rows, body].gather(2, part[..., None])[..., 0]
        return torch.where(r["slot"] >= 0, rig, -1.0)

    def nominal_rig(self) -> torch.Tensor:
        """(S, P) rigidity of every split object's target cloud points at their parts' nominal K5 (rigid: 1)."""
        r = self._r(self.part_k5[..., 0])  # inf -> 1
        return r.gather(1, self.point_part)
