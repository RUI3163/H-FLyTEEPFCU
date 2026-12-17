"""Fake simulator for runtime tests: a kinematic drone in (sped-up) wall time. Navigation code never sees n/e/yaw
(ground truth); only the test's embed function and assertions do."""
from __future__ import annotations

import asyncio

import numpy as np


class FakeSim:
    def __init__(self, clock, odo=None, start=(0.0, 0.0), true_scale=1.02, tau=0.3, obstacle_n=None):
        self.clock, self.odo = clock, odo
        self.n, self.e, self.yaw = start[0], start[1], 0.0
        self.vn = self.ve = 0.0
        self.true_scale, self.tau, self.obstacle_n = true_scale, tau, obstacle_n
        self._cmd, self._until = (0.0, 0.0, 0.0), -1.0
        self.yaw_travel = 0.0
        self.n_cmds = 0
        self._task = None

    def start(self):
        self._task = asyncio.create_task(self._dyn())

    async def stop(self):
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)

    async def velocity_nowait(self, vn, ve, vd, duration, yaw_rate=0.0):
        self._cmd, self._until = (vn, ve, yaw_rate), self.clock.now() + duration
        self.n_cmds += 1
        return asyncio.create_task(asyncio.sleep(0))         # like the real client: a task the caller never awaits

    def get_frame(self, want_depth=True):
        depth = np.full((480, 640), 50.0, np.float32)
        if self.obstacle_n is not None:
            d = self.obstacle_n - self.n
            if 0.0 < d < 50.0:
                depth[200:280, 280:360] = d
        return np.zeros((480, 640, 3), np.uint8), depth

    async def _dyn(self):
        step, last = 0.02, self.clock.now()
        while True:
            await self.clock.sleep(step)
            t = self.clock.now(); dt = t - last; last = t
            vn, ve, wz = self._cmd if t <= self._until else (0.0, 0.0, 0.0)
            a = min(1.0, dt / self.tau)
            self.vn += (vn * self.true_scale - self.vn) * a
            self.ve += (ve * self.true_scale - self.ve) * a
            self.n += self.vn * dt; self.e += self.ve * dt
            self.yaw += wz * dt; self.yaw_travel += abs(wz) * dt
            if self.odo is not None:
                self.odo.on_gyro(wz, t)
