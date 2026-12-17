"""SimAdapter protocol + ProjectAirSimAdapter. Holds altitude via velocity_z (fixed world-NED z).
All blocking sim calls run in worker threads via asyncio.to_thread."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional, Protocol

from .config import Config
from .sim_interface import SimInterface
from .types import Frame

log = logging.getLogger("vlnav.sim_adapter")


class SimAdapter(Protocol):
    async def frame(self) -> Optional[Frame]: ...
    async def send_velocity(self, vn: float, ve: float, vd: float, yaw_rate: float) -> None: ...
    async def send_velocity_blocking(self, vn: float, ve: float, vd: float, yaw_rate: float) -> None: ...
    async def poll_sensors(self) -> None: ...
    def last_alt(self) -> float: ...
    def last_gyro_z(self) -> float: ...


def _pick(msg: dict, *keys, default: float = 0.0) -> float:
    for k in keys:
        if k in msg and msg[k] is not None:
            return float(msg[k])
    return default


class ProjectAirSimAdapter:
    def __init__(self, cfg: Config, sim: SimInterface, baro_id: str = "Barometer") -> None:
        self.cfg, self.sim, self.baro_id = cfg, sim, baro_id
        self._fid = 0
        self._last_alt = 0.0
        self._last_wz = 0.0
        self._baro_logged = False
        self._baro_warned = False
        self._baro_fields = ("altitude", "estimated_altitude", "pressure_altitude")

    def start_subscriptions(self) -> None:
        self.sim.subscribe_gyro(self._on_gyro)

    def _on_gyro(self, wz: float, _t: float) -> None:
        self._last_wz = float(wz)

    async def poll_sensors(self) -> None:
        try:
            raw = await asyncio.to_thread(self.sim.get_barometer, self.baro_id)
        except Exception:
            log.exception("get_barometer failed")
            return
        if not self._baro_logged:
            log.info("barometer raw message: %s", raw)
            self._baro_logged = True
        src = raw.get("data", raw) if isinstance(raw, dict) else {}
        if not self._baro_warned and isinstance(src, dict) and not any(k in src for k in self._baro_fields):
            log.warning("barometer message has none of %s; got keys %s",
                        self._baro_fields, list(src.keys()))
            self._baro_warned = True
        self._last_alt = _pick(src, *self._baro_fields)

    def last_alt(self) -> float:
        return self._last_alt

    def last_gyro_z(self) -> float:
        return self._last_wz

    async def send_velocity(self, vn: float, ve: float, vd: float, yaw_rate: float) -> None:
        """Non-blocking. `vd` is ignored — altitude held by cfg.control.target_z_ned_m.
        Use only when nothing else is racing on the sim socket (e.g. m4_smoke.py)."""
        await asyncio.to_thread(self.sim.velocity_z, vn, ve, self.cfg.control.target_z_ned_m,
                                self.cfg.control.cmd_duration_s, yaw_rate)

    async def send_velocity_blocking(self, vn: float, ve: float, vd: float, yaw_rate: float) -> None:
        """Blocking, serialized under sim._io_lock. Required in run_motion — see runtime.SimIO."""
        await asyncio.to_thread(self.sim.velocity_z, vn, ve, self.cfg.control.target_z_ned_m,
                                self.cfg.control.cmd_duration_s, yaw_rate)

    async def frame(self) -> Optional[Frame]:
        try:
            rgb, depth = await asyncio.to_thread(self.sim.get_frame, True)
        except Exception:
            log.exception("get_frame failed")
            return None
        self._fid += 1
        return Frame(self._fid, time.monotonic(), rgb, depth)