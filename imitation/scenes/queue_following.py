"""Queue at a counter, learned from the following model.

Teacher: FollowingQueue in py/queue.py (Lemercier et al. 2012). The first person
stops at the counter for 2 to 5 s, then leaves, and the others move up one after another.
Student: one small network (metres, m/s):
    sees  gap to the person ahead, my speed, their speed, the speed I like, am I first
    gives my acceleration (m/s^2) for the next frame
For the first person the gap is the distance to the counter and "their speed" is 0.

Still rules: how long people are served, how they walk away afterwards, and the
limit that keeps two bodies from overlapping.
"""
import importlib.util
import random
import sys
from pathlib import Path

import numpy as np

# Load py/queue.py by its path: Python has its own module named "queue".
_file = Path(__file__).resolve().parents[2] / "py" / "queue.py"
_spec = importlib.util.spec_from_file_location("queue_scene", _file)
rules = importlib.util.module_from_spec(_spec)
sys.path.append(str(_file.parent))      # its imports; at the end, so Python's own queue wins
_spec.loader.exec_module(rules)

STATE_NAMES = ("gap", "own_speed", "leader_speed", "v_pref", "first")
MAX_GAP = 3.0                    # as in airplane_following.py
MAX_ACCEL = 3.0
TIMESTEP = rules.TIMESTEP
PX_PER_M = rules.PX_PER_M
MIN_GAP_M = 0.45                 # the no-overlap limit of the teacher (following.py)
AT_COUNTER_M = 0.05              # close enough to the counter to be served, as in py/queue.py
SUBSTEPS = round(TIMESTEP / rules.FOLLOW_TIMESTEP)


def observe(agent, leader):
    own, v_pref = agent.velocity.x / PX_PER_M, agent.max_speed / PX_PER_M
    if leader is None:
        gap = (rules.COUNTER_X - agent.position.x) / PX_PER_M
        return (min(max(gap, 0.0), MAX_GAP), own, 0.0, v_pref, 1.0)
    gap = (leader.position.x - agent.position.x) / PX_PER_M
    if gap >= MAX_GAP:           # nobody ahead looks the same as somebody far ahead
        return (MAX_GAP, own, v_pref, v_pref, 0.0)
    return (gap, own, leader.velocity.x / PX_PER_M, v_pref, 0.0)


class TeacherQueue(rules.FollowingQueue):
    """The rule-based queue, one step = one frame. Writes down what everyone sees and does."""

    def __init__(self, count=15, disturb=0.0, spacing=None):
        agents = rules.build_agents(count)
        if spacing:              # different distances at the start, for the training data
            for ahead, agent in zip(agents, agents[1:]):
                agent.position.x = ahead.position.x - random.uniform(*spacing) * PX_PER_M
        super().__init__(agents)
        self.disturb, self.time = disturb, 0.0
        self.states, self.actions = [], []

    def pairs(self):
        return list(zip(self.agents, [None] + self.agents[:-1]))

    def frame(self):
        if self.disturb:
            # Small pushes, so that the data also shows how to recover.
            for agent in self.agents:
                if random.random() < self.disturb:
                    speed = agent.velocity.x / PX_PER_M + random.uniform(-0.3, 0.3)
                    agent.velocity.x = min(max(speed, 0.0), 1.0) * PX_PER_M
        before = [(a, b, observe(a, b)) for a, b in self.pairs()]
        for _ in range(SUBSTEPS):
            if not self.done():
                self.step()
        after = {a.id: b for a, b in self.pairs()}
        for agent, leader, state in before:
            if after.get(agent.id, "gone") is leader:      # still behind the same person
                accel = (agent.velocity.x / PX_PER_M - state[1]) / TIMESTEP
                self.states.append(state)
                self.actions.append(min(max(accel, -MAX_ACCEL), MAX_ACCEL))
        self.time += TIMESTEP


class LearnedQueue(TeacherQueue):
    """The same queue, but a network decides how people walk.

    walk: function from an array of states (n, 5) to n accelerations.
    first_by_rule: the teacher's rule brings the first person to the counter.
    """

    def __init__(self, walk, count=15, first_by_rule=False):
        super().__init__(count)
        self.walk, self.first_by_rule = walk, first_by_rule
        self.stopped_by_limit = self.decisions = 0

    def frame(self):
        front = self.agents[0] if self.agents else None
        if front and front.position.x >= rules.COUNTER_X - AT_COUNTER_M * PX_PER_M \
                and front.velocity.x < 0.05 * PX_PER_M:
            front.setData("service", front.getData("service") - TIMESTEP)
            if front.getData("service") <= 0:
                self.leaving.append(self.agents.pop(0))
        pairs = self.pairs()
        if pairs:
            states = np.array([observe(a, b) for a, b in pairs], np.float32)
            accel = np.array(self.walk(states), float)
            if self.first_by_rule:                         # as in following.py
                gap, own, _, v_pref, _ = states[0]
                accel[0] = (min(v_pref, (2 * 0.5 * gap) ** 0.5) - own) / 0.5
            self.decisions += len(pairs)
            for (agent, leader), a in zip(pairs, accel):
                speed = max(agent.velocity.x / PX_PER_M + a * TIMESTEP, 0.0)
                x, limit = agent.position.x, rules.COUNTER_X
                if leader:
                    limit = leader.position.x - MIN_GAP_M * PX_PER_M
                new_x = x + speed * PX_PER_M * TIMESTEP
                if new_x > limit:                          # no overlap
                    new_x = max(x, limit)
                    self.stopped_by_limit += leader is not None and speed > 0.05
                # At the counter the teacher lets the speed fade out, it does not cut it.
                agent.velocity.x = (new_x - x) / TIMESTEP if leader else speed * PX_PER_M
                agent.position.x = new_x
        for a in list(self.leaving):                       # as in py/queue.py
            a.velocity.x = min(a.max_speed, a.velocity.x + a.max_speed * TIMESTEP / 0.5)
            a.position.x += a.velocity.x * TIMESTEP
            if a.position.x >= rules.EXIT_THRESHOLD_X:
                self.leaving.remove(a)
        self.time += TIMESTEP
