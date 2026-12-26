"""Desktop window of the checkpoint player (`scripts/view.py --run`): MuJoCo's own passive viewer showing one world.

Same interface to the loop in `scripts/view.py` as the browser's `LiveViewer` (`sync` -> `Commands`, `drive`,
`running`). Each `sync` copies the shown world's state into a CPU `MjData` of the textured render model and hands it to
the viewer, which draws in its own thread. No server, no port.
"""

import queue
import time
from collections.abc import Callable

import glfw
import mujoco
import mujoco.viewer

from tacfind.viz.live import Commands

KEYS = "right / left arrow: next / previous world   backspace: reset the shown world   space: pause   (Tab: options)"


class WindowViewer:
    """Shows world `w` of a `BinEnv` in a native window (a context manager).

    Args:
        env: the environment. driver: name reported in `Commands`.
        status: returns the rows (name, text) shown in the window's top left corner above the world's own rows.
    """

    def __init__(self, env, driver: str, status: Callable[[], list[tuple[str, str]]]):
        self.env, self.status, self.cmd, self.keys = env, status, Commands(driver=driver), queue.SimpleQueue()
        self.model = env.textured_model()
        env.paint(self.model, 0)
        self.data = mujoco.MjData(self.model)
        self._shown, self._shown_text = None, None  # (world, readings) and overlay last sent

    def __enter__(self) -> "WindowViewer":
        if not glfw.init():  # the viewer thread would fail silently and leave this one waiting
            raise SystemExit("[view] no window: is there a desktop session (DISPLAY)?")
        self._copy()
        self.handle = mujoco.viewer.launch_passive(self.model, self.data, key_callback=self.keys.put,
                                                   show_left_ui=False, show_right_ui=False)
        view = self.env.cfg.render.camera
        with self.handle.lock():
            self.handle.cam.lookat[:] = view.lookat
            self.handle.cam.distance, self.handle.cam.azimuth = view.distance, view.azimuth
            self.handle.cam.elevation = view.elevation
        return self

    def __exit__(self, *_) -> None:
        self.handle.close()
        time.sleep(0.5)  # the viewer thread closes the window before the interpreter goes

    def running(self) -> bool:
        return self.handle.is_running()

    def drive(self, actions: dict) -> None:
        """The policy drives every world: nothing to override."""

    def sync(self) -> Commands:
        """Handle the keys pressed since the last call and show the current state. Call at display rate."""
        world, cmd = self.cmd.world, self.cmd
        cmd.resets = []
        while not self.keys.empty():
            key = self.keys.get()
            if key in (glfw.KEY_RIGHT, glfw.KEY_LEFT):
                cmd.world = (cmd.world + (1 if key == glfw.KEY_RIGHT else -1)) % self.env.n
            elif key == glfw.KEY_BACKSPACE:
                cmd.resets.append(cmd.world)
            elif key == glfw.KEY_SPACE:
                cmd.paused = not cmd.paused
        now = (cmd.world, id(self.env.reading))  # `env.reading` is replaced on every step and reset
        if now != self._shown:
            moved = self.model.body("base").pos[2]
            with self.handle.lock():
                if cmd.world != world:  # every world has its own objects in the slot bodies
                    self.env.paint(self.model, cmd.world)
                self._copy()
            same = cmd.world == world and self.model.body("base").pos[2] == moved  # else the model changed too
            self.handle.sync(state_only=same)
            self._shown = now
        if (text := self._text()) != self._shown_text:  # once a second: `set_texts` waits for a rendered frame
            self.handle.set_texts(text)
            self._shown_text = text
        return cmd

    def _copy(self) -> None:
        env, w, d = self.env, self.cmd.world, self.data
        d.qpos[:], d.qvel[:] = env.sim.qpos[w].cpu().numpy(), env.sim.qvel[w].cpu().numpy()
        d.ctrl[:] = env.q_target[w].cpu().numpy()
        d.time = float(env.t[w]) * env.cfg.timestep * env.cfg.substeps
        env.place_robot(self.model, w)
        mujoco.mj_forward(self.model, d)

    def _text(self) -> tuple:
        """The overlay (font, position, names, texts)."""
        env, w = self.env, self.cmd.world
        names = {int(i): o.family for i, o in zip(env.lib_ids.tolist(), env.split_objects)}
        objects = [names[i] for i in env.lib_of(env.active)[w][env.slot_valid[w]].tolist()]
        rows = [*self.status(), ("world", f"{w + 1} of {env.n}" + "   PAUSED" * self.cmd.paused),
                ("episode time", f"{int(self.data.time)} s"),
                *((" " if k else "on the table", ", ".join(objects[k:k + 3])) for k in range(0, len(objects), 3))]
        return (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "\n".join(a for a, _ in rows), "\n".join(b for _, b in rows))
