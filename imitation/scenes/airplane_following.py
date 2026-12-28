"""Airplane deboarding learned from the following model.

Teacher: the rules in py/airplane.py (Lemercier et al. 2012 plus our extra rules).
Student: three small networks (metres, m/s):

1. walk: how do I walk in the aisle?
    sees  gap to the person ahead, my speed, their speed, the speed I like
    gives my acceleration (m/s^2) for the next frame
2. step_out: I stand at my seat. Do I step into the aisle now?
    sees  distance to the nearest person ahead and behind, speed of the one behind
    gives yes or no
3. give_way: I am in the aisle. Do I stop and let a waiting row go first?
    sees  distance to the next two waiting rows, my speed, am I polite
    gives yes or no

Still rules: how long people need to stand up, sliding to the aisle seat, and
the limit that keeps two bodies from overlapping.
"""
import random
import sys
from pathlib import Path

import numpy as np
from pygame.math import Vector2

# Added at the end of the path: py/queue.py must not hide Python's own queue.
sys.path.append(str(Path(__file__).resolve().parents[2] / "py"))

from airplane import (AISLE_X, BRAKE_S, DOOR_Y, EXIT_Y, EXITED, EXITING, MIN_GAP_M,  # noqa: E402
                      PX_PER_M, SIDE_SPEED_M, TIMESTEP, AirplaneScene, move_toward)

STATE_NAMES = ("gap", "own_speed", "leader_speed", "v_pref")
MAX_GAP = 3.0                    # nobody ahead looks the same as somebody 3 m ahead
MAX_ACCEL = 3.0                  # labels are cut to this range (m/s^2)
STEP_OUT_NAMES = ("ahead", "behind", "speed_behind")
GIVE_WAY_NAMES = ("row_1", "row_2", "own_speed", "polite")


def observe(agent, leader):
    v_pref = agent.v_pref / PX_PER_M
    own = agent.velocity.y / PX_PER_M
    if leader is None:
        return (MAX_GAP, own, v_pref, v_pref)
    gap = (leader.position.y - agent.position.y) / PX_PER_M
    if gap >= MAX_GAP:
        return (MAX_GAP, own, v_pref, v_pref)
    return (gap, own, leader.velocity.y / PX_PER_M, v_pref)


def observe_aisle(y, lane):
    """What someone standing at row position y sees in the aisle."""
    ahead, behind, speed_behind = MAX_GAP, MAX_GAP, 0.0
    for other in lane:
        distance = (other.position.y - y) / PX_PER_M
        if 0 <= distance < ahead:
            ahead = distance
        elif distance < 0 and -distance < behind:
            behind, speed_behind = -distance, other.velocity.y / PX_PER_M
    return (ahead, behind, speed_behind)


def observe_rows(agent, spots):
    """The next two rows ahead where someone waits to step out."""
    rows = sorted((y - agent.position.y) / PX_PER_M for y in spots if y > agent.position.y)
    rows = [min(r, MAX_GAP) for r in rows[:2]] + [MAX_GAP, MAX_GAP]
    return (rows[0], rows[1], agent.velocity.y / PX_PER_M, float(agent.polite))


class TeacherScene(AirplaneScene):
    """The rule-based scene. Writes down what everyone sees and does."""

    def __init__(self, disturb=0.0, luggage=False):
        super().__init__("following", luggage)     # the networks learned without luggage
        self.disturb = disturb   # chance per person and frame of a small push
        self.states, self.actions = [], []
        self.step_out_log, self.give_way_log = [], []      # (what I see, yes or no)
        self.keep = random.Random(0)                       # does not disturb the scene

    def aisle_is_clear(self, y, lane):
        answer = super().aisle_is_clear(y, lane)
        # "No" is far more common than "yes": keep every yes and one no in ten.
        if answer or self.keep.random() < 0.1:
            self.step_out_log.append((observe_aisle(y, lane), answer))
        return answer

    def log_give_way(self):
        spots = self.waiting_spots()
        for agent in self.get_lane():
            if agent.in_aisle:
                self.give_way_log.append((observe_rows(agent, spots),
                                          self.gives_way(agent, spots)))

    def free_walkers(self):
        """People in the aisle who are not standing still on purpose."""
        lane, spots = self.get_lane(), self.waiting_spots()
        pairs = zip([None] + lane[:-1], lane)
        return [(agent, leader) for leader, agent in pairs
                if agent.in_aisle and agent.luggage <= 0 and not self.gives_way(agent, spots)]

    def step_following(self):
        if self.disturb:
            # Small pushes, so that the data also shows how to recover
            # (the idea of ChauffeurNet, Bansal et al. 2019).
            for agent, _ in self.free_walkers():
                if random.random() < self.disturb:
                    speed = agent.velocity.y / PX_PER_M + random.uniform(-0.4, 0.4)
                    agent.velocity.y = min(max(speed, 0.0), 1.5) * PX_PER_M
        before = [(agent, observe(agent, leader)) for agent, leader in self.free_walkers()]
        self.log_give_way()
        super().step_following()
        still_free = {agent.id for agent, _ in self.free_walkers()}
        for agent, state in before:
            if agent.state == EXITING and agent.id in still_free:
                accel = (agent.velocity.y / PX_PER_M - state[1]) / TIMESTEP
                self.states.append(state)
                self.actions.append(min(max(accel, -MAX_ACCEL), MAX_ACCEL))


class LearnedScene(TeacherScene):
    """The same cabin, but networks decide what people do.

    walk: function from an array of states (n, 4) to n accelerations.
    step_out, give_way: function from one state to True or False.
    Leave step_out or give_way out to use the teacher's rule for it.
    """

    def __init__(self, walk, step_out=None, give_way=None, luggage=False):
        super().__init__(luggage=luggage)
        self.walk, self.step_out, self.give_way = walk, step_out, give_way
        self.agreed = {"step_out": [0, 0], "give_way": [0, 0]}     # same as teacher, all
        self.stopped_by_limit = 0      # times the no-overlap limit had to help
        self.decisions = 0

    def compare(self, name, answer, teacher):
        self.agreed[name][0] += answer == teacher
        self.agreed[name][1] += 1
        return answer

    def aisle_is_clear(self, y, lane):
        teacher = AirplaneScene.aisle_is_clear(self, y, lane)
        if self.step_out is None:
            return teacher
        return self.compare("step_out", self.step_out(observe_aisle(y, lane)), teacher)

    def gives_way(self, agent, spots):
        teacher = AirplaneScene.gives_way(self, agent, spots)
        if self.give_way is None:
            return teacher
        return self.compare("give_way", self.give_way(observe_rows(agent, spots)), teacher)

    def step_following(self):
        walkers = self.free_walkers()
        self.accel = {}
        if walkers:
            states = np.array([observe(a, b) for a, b in walkers], dtype=np.float32)
            self.accel = {a.id: float(x) for (a, _), x in zip(walkers, self.walk(states))}
            self.decisions += len(walkers)
        AirplaneScene.step_following(self)

    def move_aisle(self):
        leader_y = None
        for agent in self.get_lane():
            v, y = agent.velocity.y, agent.position.y
            if agent.id in self.accel and agent.in_aisle:
                v += self.accel[agent.id] * PX_PER_M * self.dt       # the network
            else:
                v -= v / BRAKE_S * self.dt     # stepping in or giving way: same as the teacher
            new_y = y + max(v, 0.0) * self.dt
            if leader_y is not None and new_y > leader_y - MIN_GAP_M * PX_PER_M:
                new_y = max(y, leader_y - MIN_GAP_M * PX_PER_M)      # no overlap
                self.stopped_by_limit += v > 0.05 * PX_PER_M
            elif leader_y is None and not self.door_open():
                new_y = min(new_y, DOOR_Y)
            agent.velocity = Vector2(0, (new_y - y) / self.dt)
            agent.position.y = leader_y = new_y

            if not agent.in_aisle:
                agent.position.x = move_toward(agent.position.x, AISLE_X,
                                               SIDE_SPEED_M * PX_PER_M * self.dt)
                agent.in_aisle = agent.position.x == AISLE_X
            elif agent.luggage > 0:
                agent.luggage -= self.dt
            if agent.position.y >= EXIT_Y:
                agent.state = EXITED
