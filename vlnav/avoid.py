"""Obstacle avoidance shared by BOTH methods (week 12, v3). Pure logic: no simulator, no ground truth, no map.

Method: goal-aligned angular search on the forward depth image (after Chen & Lu, "Computationally Efficient Obstacle Avoidance
Trajectory Planner for UAVs Based on Heuristic Angular Search Method", with the stuck-steering rule of Nguyen et al., "Depth-based
Sampling and Steering Constraints for Memoryless Local Planners"). The executor (hierarchical or E-Nav-style) says where it wants to
go; the avoider only changes that when the commanded direction is actually blocked:

  1. The central band of the depth image is reduced to one nearest-obstacle distance per image bin (the nearest pixel, so a thin
     pole that covers one bin still counts). Pixels nearer than min_valid_m are the drone's own propellers / arms and are ignored.
     Each bin becomes a point (X sideways, Z forward) in the camera frame.
  2. A candidate heading phi is a straight corridor of half-width radius_m and length L (L grows with speed). It is blocked if any
     point lies ahead (along > 0) within the corridor. Candidates are the commanded direction first, then +-step, +-2 step, ...
  3. (selection) among the free headings the one with the lowest cost is taken: its angle change (in steps) plus the missing side room
     to the nearest object (so a wide open road a little further round beats a tight gap right next to the pole); headings that are
     also free at the larger comfort_radius_m are preferred outright.
     Commanded direction free -> the command passes UNCHANGED (this is what removes the early turn: a tree that is beside the route
     is outside the corridor and does nothing). Blocked -> the free candidate closest to the commanded direction (with hysteresis,
     so it does not flip between two equal choices). The corridor is measured from the drone's own position every frame, so the
     drone returns to its heading only once the object is a radius_m to the side: no extra sideways "margin" hack is needed.
  4. No free candidate -> slow towards the most open one; stop below stop_m. If nothing is free for stuck_s the drone yaws on the spot
     towards the more open side until a free corridor appears near its axis (Nguyen et al.). After blocked_hold_s in total the
     avoider is released for cooldown_s (slow, never stopped) so the executor / recovery can act; the report says so.

  5. MEMORY: the depth points of the last mem_ttl_s seconds are kept in world coordinates (dead-reckoned pose) and re-expressed in the drone
     frame every control tick. An object that has slid out of the 90 degree view while the drone is still beside it (a trunk at the roadside,
     the pole after a sidestep) still blocks the corridor, so the drone does not turn back into it; a frame that is 0.5 s old is also corrected
     for the motion since (the depth image updates at only a few Hz on the CPU).

Known limits (stated in the report): objects outside the camera's horizontal field of view are unknown (treated as free); depth noise
and a thin object narrower than one bin at long range are not guaranteed to show up, so the clearance is logged every ~2 s."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class AvoidCfg:
    enabled: bool = True
    hfov_deg: float = 90.0               # horizontal field of view of the depth camera (Config.camera.hfov_deg)
    depth_radial: bool = True            # True: depth is the distance along each pixel ray; False: planar z-depth
    band_h_frac: float = 0.30            # central band of the image, as a fraction of the height
    n_bins: int = 90                     # horizontal resolution of the profile (about 1 degree per bin)
    ground_frac: float = 0.85            # a pixel whose depth is at least this fraction of the flat-ground distance for its ray is ground, not an obstacle
    ground_tilt_deg: float = 6.0         # the camera is fixed to the body, which pitches nose-down in forward flight: assume this much extra dip
    min_valid_m: float = 2.5             # nearer pixels are the drone's OWN propellers / arms / gear (they fill the image edges)
    radius_m: float = 2.0                # corridor half-width: airframe half-size plus margin
    comfort_radius_m: float = 3.5        # when choosing a deviation, headings free at THIS radius are preferred (not a tight gap beside the object)
    margin_cap_m: float = 6.0            # side room beyond this counts as fully open
    margin_weight: float = 1.0           # cost per metre of missing side room (the cost of a heading is its angle change in steps + this)
    look_min_m: float = 9.0              # corridor length is max(look_min_m, speed * look_s)
    look_s: float = 3.0
    stop_m: float = 5.0                  # with no free corridor the speed is 0 at this free distance
    step_deg: float = 10.0               # candidate heading step
    max_dev_deg: float = 40.0            # candidates stay inside the field of view
    mem_ttl_s: float = 0.0               # OFF by default: >0 keeps obstacle points seen in the last few seconds (world frame) after they leave the view.
                                         # With 8 s it made the drone stop in foliage at 5 m (week-12 flight), so it is opt-in (--avoid-memory-s)
    mem_range_m: float = 30.0            # only points nearer than this are remembered
    cone_deg: float = 45.0               # a command pointing further than this from the camera axis is not touched
    hyst_deg: float = 10.0               # keep the previous deviation while it is free and within this of the best one
    stuck_s: float = 1.0                 # nothing free for this long -> turn on the spot
    steer_rps: float = 0.45              # yaw rate while turning on the spot (rad/s, executor sign convention)
    steer_clear_deg: float = 20.0        # the turn ends when a free corridor exists within this of the axis
    blocked_hold_s: float = 12.0         # total time stopped / turning before the avoider is released
    cooldown_s: float = 3.0              # after a release the avoider only slows (never stops)
    cooldown_scale: float = 0.4


def _sectors(th: np.ndarray, z: np.ndarray) -> Dict[str, float]:
    """Nearest valid distance in the left / centre / right part of the view (for logging)."""
    out = {}
    for k, m in (("left", th < -math.radians(8)), ("centre", np.abs(th) <= math.radians(8)), ("right", th > math.radians(8))):
        v = z[m]
        v = v[np.isfinite(v)]
        out[k] = float("inf") if v.size == 0 else float(v.min())
    return out


def clearances(depth: np.ndarray, cfg: AvoidCfg, cam_height_m: Optional[float] = None) -> Dict:
    """Profile of the nearest obstacle per image bin, as camera-frame points (_X sideways, _Z forward; inf = free), plus the nearest
    distance in the left / centre / right sector. NaN (sky / no hit) counts as free space.
    With cam_height_m (the height above the ground) the flat ground is removed per pixel: at 5 m the ground enters the bottom of the band
    about 22 m ahead (31 m at 7 m, 44 m at 10 m) and, once remembered, would turn into a wall across the road."""
    h, w = depth.shape[:2]
    rh = max(1, int(h * cfg.band_h_frac / 2))
    rows = np.arange(h // 2 - rh, h // 2 + rh, 2)
    roi = depth[rows]
    f = (w / 2.0) / math.tan(math.radians(cfg.hfov_deg) / 2.0)
    valid = np.isfinite(roi) & (roi >= cfg.min_valid_m)
    if cam_height_m is not None and cam_height_m > 0.05:
        yv = ((rows + 0.5 - h / 2.0) / f)[:, None]
        xv = ((np.arange(w) + 0.5 - w / 2.0) / f)[None, :]
        norm = np.sqrt(1.0 + xv * xv + yv * yv)
        alpha = np.arctan2(yv, np.sqrt(1.0 + xv * xv)) + math.radians(cfg.ground_tilt_deg)     # dip below the horizon of each ray
        with np.errstate(divide="ignore", invalid="ignore"):
            radial_g = np.where(alpha > 0.01, cam_height_m / np.sin(alpha), np.inf)
        expected = radial_g if cfg.depth_radial else radial_g / norm
        valid &= ~((alpha > 0.01) & (roi >= cfg.ground_frac * expected))
    r = np.where(valid, roi, np.inf)
    nb = max(1, min(cfg.n_bins, w))
    edges = np.linspace(0, w, nb + 1).astype(int)
    r = np.minimum.reduceat(r.min(axis=0), edges[:-1])                           # the nearest pixel of each bin
    tan_t = ((edges[:-1] + edges[1:]) / 2.0 - w / 2.0) / f
    th = np.arctan(tan_t)
    if cfg.depth_radial:
        z, x = r * np.cos(th), r * np.sin(th)
    else:
        z, x = r, r * tan_t
    out = _sectors(th, r)
    out["_X"], out["_Z"] = x, z
    return out


def free_distance(x: np.ndarray, z: np.ndarray, phi: float, radius: float) -> float:
    """Distance along the corridor of bearing phi (rad, + = right of the camera axis) to the first point within `radius` of it."""
    fin = np.isfinite(z)
    if not fin.any():
        return float("inf")
    xx, zz = x[fin], z[fin]
    along = zz * math.cos(phi) + xx * math.sin(phi)
    perp = np.abs(xx * math.cos(phi) - zz * math.sin(phi))
    m = (along > 0.0) & (perp < radius)
    return float(along[m].min()) if m.any() else float("inf")


def side_margin(x: np.ndarray, z: np.ndarray, phi: float, span: float, cap: float) -> float:
    """Smallest sideways distance from the corridor axis of bearing phi to any point ahead within `span` (capped): the room on either side."""
    fin = np.isfinite(z)
    if not fin.any():
        return cap
    xx, zz = x[fin], z[fin]
    along = zz * math.cos(phi) + xx * math.sin(phi)
    perp = np.abs(xx * math.cos(phi) - zz * math.sin(phi))
    m = (along > 0.0) & (along < span)
    return min(cap, float(perp[m].min())) if m.any() else cap


def scale(clear_m: float, cfg: AvoidCfg, look_m: Optional[float] = None) -> float:
    """Speed factor from the free distance of the best corridor: 1 at the lookahead, 0 at stop_m."""
    look = cfg.look_min_m if look_m is None else look_m
    if clear_m >= look:
        return 1.0
    if clear_m <= cfg.stop_m:
        return 0.0
    return (clear_m - cfg.stop_m) / max(look - cfg.stop_m, 1e-6)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Avoider:
    def __init__(self, cfg: AvoidCfg = AvoidCfg()):
        self.cfg = cfg
        self.state = "free"                 # free | steer
        self.dev_phi: Optional[float] = None
        self.steer_dir = 0.0
        self.stuck_t = 0.0
        self.blocked_t = 0.0
        self.cool_left = 0.0
        self.yaw_cmd: Optional[float] = None    # when not None the flight loop uses it as the yaw rate (executor sign convention)
        self.n_slowdowns = self.n_sidesteps = self.n_blocked = self.n_steers = self.n_released = 0
        self.side_total_m = 0.0
        self.min_clear_m = float("inf")
        self._mem: List[Tuple[float, np.ndarray, np.ndarray]] = []   # (time, N, E) of remembered obstacle points
        self._clock = 0.0
        self._last_frame = None
        self.n_mem_pts = 0
        self._slow = False

    def stats(self) -> Dict:
        return {"enabled": self.cfg.enabled, "method": "angular_search", "slowdowns": self.n_slowdowns, "sidesteps": self.n_sidesteps,
                "blocked": self.n_blocked, "steers": self.n_steers, "released": self.n_released,
                "sidestep_m": round(self.side_total_m, 1),
                "min_centre_clearance_m": None if math.isinf(self.min_clear_m) else round(self.min_clear_m, 1)}

    def _remember(self, clear: Dict) -> None:
        """Store the points of a NEW frame in the world frame (pose at capture time); expire old ones."""
        c = self.cfg
        pose = clear.get("_pose")
        if c.mem_ttl_s <= 0.0 or pose is None or clear is self._last_frame:
            return
        self._last_frame = clear
        n0, e0, y0 = pose
        x, z = clear["_X"], clear["_Z"]
        m = np.isfinite(z) & (np.hypot(x, z) <= c.mem_range_m)
        if m.any():
            xx, zz = x[m], z[m]
            self._mem.append((self._clock, n0 + zz * math.cos(y0) - xx * math.sin(y0), e0 + zz * math.sin(y0) + xx * math.cos(y0)))
        self._mem = [it for it in self._mem if self._clock - it[0] <= c.mem_ttl_s]

    def _points(self, clear: Dict, pose: Optional[Tuple[float, float]], yaw: float) -> Tuple[np.ndarray, np.ndarray]:
        """Obstacle points (X sideways, Z forward) in the CURRENT drone frame: the remembered ones when the pose is known, else the frame itself."""
        if self.cfg.mem_ttl_s <= 0.0 or pose is None or not self._mem:
            return clear["_X"], clear["_Z"]
        n1, e1 = pose
        N = np.concatenate([it[1] for it in self._mem]); E = np.concatenate([it[2] for it in self._mem])
        dn, de = N - n1, E - e1
        z = dn * math.cos(yaw) + de * math.sin(yaw)
        x = -dn * math.sin(yaw) + de * math.cos(yaw)
        self.n_mem_pts = int(z.size)
        return x, z

    def _candidates(self, phi_des: float) -> List[float]:
        c = self.cfg
        step, lim = math.radians(c.step_deg), max(math.radians(c.max_dev_deg), abs(phi_des) + math.radians(c.step_deg))
        out, k = [phi_des], 1
        while k * step <= 2 * lim:
            for s in (1, -1):
                p = phi_des + s * k * step
                if abs(p) <= lim:
                    out.append(p)
            k += 1
        return out

    def update(self, vn: float, ve: float, yaw: float, clear: Optional[Dict], dt: float,
               pose: Optional[Tuple[float, float]] = None) -> Tuple[float, float, str]:
        """Returns (vn, ve, event); event is '' or deviate_start | deviate_end | slowdown | blocked | steer_start | steer_end | released.
        Also sets self.yaw_cmd (None = leave the executor's yaw command alone)."""
        c = self.cfg
        self.yaw_cmd = None
        if not c.enabled or clear is None:
            return vn, ve, ""
        self.min_clear_m = min(self.min_clear_m, clear["centre"])
        self._clock += dt
        self._remember(clear)
        x, z = self._points(clear, pose, yaw)
        sp = math.hypot(vn, ve)
        look = max(c.look_min_m, sp * c.look_s)
        rad = c.radius_m

        if self.cool_left > 0.0:
            self.cool_left = max(0.0, self.cool_left - dt)
            self.state = "free"
            return vn * c.cooldown_scale, ve * c.cooldown_scale, ""

        if self.state == "steer":
            self.blocked_t += dt
            if self.blocked_t >= c.blocked_hold_s:
                self.state = "free"; self.cool_left = c.cooldown_s; self.n_released += 1; self.blocked_t = 0.0; self.stuck_t = 0.0
                return vn * c.cooldown_scale, ve * c.cooldown_scale, "released"
            near = [p for p in self._candidates(0.0) if abs(p) <= math.radians(c.steer_clear_deg)]
            if any(free_distance(x, z, p, rad) >= look for p in near):
                self.state = "free"; self.stuck_t = 0.0; self.blocked_t = 0.0
                return vn, ve, "steer_end"
            self.yaw_cmd = self.steer_dir * c.steer_rps
            return 0.0, 0.0, ""

        if sp < 1e-6:
            return vn, ve, ""
        phi_des = _wrap(math.atan2(ve, vn) - yaw)
        if abs(phi_des) > math.radians(c.cone_deg):
            self.stuck_t = 0.0
            return vn, ve, ""
        cands = self._candidates(phi_des)
        d = [free_distance(x, z, p, rad) for p in cands]
        if d[0] >= look:                                                   # the commanded direction is free: nothing changes
            self._slow = False
            ev = "deviate_end" if self.dev_phi is not None else ""
            self.dev_phi = None; self.stuck_t = 0.0; self.blocked_t = 0.0
            return vn, ve, ev
        free_idx = [i for i, di in enumerate(d) if di >= look]
        if free_idx:
            self._slow = False
            comfy = [i for i in free_idx if free_distance(x, z, cands[i], c.comfort_radius_m) >= look]
            pool = comfy or free_idx                                       # a comfortable heading if there is one, else the tight ones
            step = math.radians(c.step_deg)

            def cost(i: int) -> float:
                m = side_margin(x, z, cands[i], 1.5 * look, c.margin_cap_m)
                return abs(cands[i] - phi_des) / step + c.margin_weight * (c.margin_cap_m - m)

            costs = {i: cost(i) for i in pool}
            best = min(pool, key=lambda i: costs[i])
            pick = cands[best]
            if self.dev_phi is not None:                                   # hysteresis: stay on the previous deviation if it is still about as good
                for i in pool:
                    if abs(cands[i] - self.dev_phi) < 1e-6 and costs[i] - costs[best] <= c.hyst_deg / c.step_deg:
                        pick = cands[i]
                        break
            ev = "deviate_start" if self.dev_phi is None else ""
            if ev:
                self.n_sidesteps += 1
            self.dev_phi = pick; self.stuck_t = 0.0; self.blocked_t = 0.0
            sp2 = sp * max(0.6, math.cos(pick - phi_des))
            self.side_total_m += sp2 * dt
            b = yaw + pick
            return sp2 * math.cos(b), sp2 * math.sin(b), ev
        # nothing free: go towards the most open corridor, slowed; stop when it is too short
        i = max(range(len(d)), key=lambda j: d[j])
        s = scale(d[i], c, look)
        if s > 0.0:
            self.stuck_t = 0.0
            ev = "" if self._slow else "slowdown"                           # one event per episode, not one per control tick
            if ev:
                self.n_slowdowns += 1
            self._slow = True
            b = yaw + cands[i]
            sp2 = sp * s
            return sp2 * math.cos(b), sp2 * math.sin(b), ev
        first = self.stuck_t <= 0.0
        self.stuck_t += dt
        self.blocked_t += dt
        if first:
            self.n_blocked += 1
        if self.stuck_t >= c.stuck_s:
            left = max((di for p, di in zip(cands, d) if p < 0), default=0.0)
            right = max((di for p, di in zip(cands, d) if p >= 0), default=0.0)
            self.steer_dir = 1.0 if right >= left else -1.0
            self.state = "steer"; self.n_steers += 1
            return 0.0, 0.0, "steer_start"
        return 0.0, 0.0, "blocked" if first else ""
