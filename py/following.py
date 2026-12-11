"""Following model from Lemercier et al. 2012, Eq. (4):
    a(t) = C * dv(t - tau) * rho(t) ** gamma,   rho = 1 / gap
Paper values for simulation: C = 1.3, tau = 0.1 s, gamma = -0.5 (stable when C*tau < 0.5).
"""
from collections import deque


class FollowingModel:
    def __init__(self, dt, C=1.3, tau=0.1, gamma=-0.5, px_per_m=40.0,
                 min_gap_m=0.45, max_speed_m=1.6, head_relax_s=0.5,
                 comfort_brake=0.5):
        self.dt, self.C, self.gamma = dt, C, gamma
        self.px_per_m = px_per_m              # pixels per metre
        self.min_gap_m = min_gap_m            # minimum gap to the leader (m)
        self.max_speed_m = max_speed_m
        self.head_relax_s = head_relax_s
        self.comfort_brake = comfort_brake    # braking for the front person (m/s^2)
        self.delay_steps = max(1, round(tau / dt))   # tau expressed in steps
        self._history = {}                    # id -> recent speeds

    def _record(self, agent_id, speed_m):
        buf = self._history.setdefault(agent_id, deque(maxlen=self.delay_steps + 1))
        buf.append(speed_m)

    def _delayed(self, agent_id, fallback):
        buf = self._history.get(agent_id)
        return buf[0] if buf else fallback    # oldest entry = speed tau seconds ago

    def forget(self, agent_id):
        self._history.pop(agent_id, None)

    def step(self, lane):
        """lane: list from front to back, each item is
        {"id", "s": position along the lane (px), "v": speed (px/s),
         "v_pref": preferred speed (px/s), "hold": standing still,
         "stop_at": where the front person should stop (px)}
        Returns {id: new speed (px/s)}."""
        k = self.px_per_m
        for a in lane:
            self._record(a["id"], a["v"] / k)

        new_speed = {}
        for i, a in enumerate(lane):
            v = a["v"] / k
            if a.get("hold"):                         # standing still, e.g. taking luggage
                acc = (0.0 - v) / self.head_relax_s
            elif i > 0:                               # paper Eq. (4)
                leader = lane[i - 1]
                gap = (leader["s"] - a["s"]) / k
                dv = self._delayed(leader["id"], leader["v"] / k) - self._delayed(a["id"], v)
                rho = 1.0 / max(gap, self.min_gap_m)
                acc = self.C * dv * rho ** self.gamma
            elif a.get("stop_at") is not None:        # front person: walk to the counter, brake in time
                gap = max(0.0, (a["stop_at"] - a["s"]) / k)
                v_stop = (2.0 * self.comfort_brake * gap) ** 0.5
                acc = (min(a["v_pref"] / k, v_stop) - v) / self.head_relax_s
            else:                                     # front person, nothing ahead
                acc = (a["v_pref"] / k - v) / self.head_relax_s
            v_new = min(self.max_speed_m, max(0.0, v + acc * self.dt))   # never walk backwards
            new_speed[a["id"]] = v_new * k
        return new_speed

    def enforce_gaps(self, lane, positions):
        """Hard constraint: keep followers at least min_gap behind their leader.
        positions: id -> new position (px), changed in place."""
        corrected = []
        min_gap = self.min_gap_m * self.px_per_m
        for i in range(1, len(lane)):
            limit = positions[lane[i - 1]["id"]] - min_gap
            if positions[lane[i]["id"]] > limit:
                positions[lane[i]["id"]] = limit
                corrected.append(lane[i]["id"])
        return corrected