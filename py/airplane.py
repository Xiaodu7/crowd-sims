"""Airplane deboarding scene.

python py/airplane.py                     # following model (default)
python py/airplane.py --model original    # old behavior, for comparison
python py/airplane.py --no-luggage        # nobody has a bag in the overhead bins
python py/airplane.py --seed 1            # repeatable run
"""
import argparse
import math
import random

import pygame
from pygame.math import Vector2

from agent import Agent
from wall import Wall
from physics import update_agent
from following import FollowingModel

CONFIG = {
    "RADIUS": 3,
    "MAXSPEED": 5,
    "MAXFORCE": 30,
    "HORIZON": 5,
    "K": 2,
    "AVOID": 10,
    "SIDESTEP": 5,
}

SCREEN_WIDTH = 600
SCREEN_HEIGHT = 600
TIMESTEP = 0.05                  # simulated seconds per frame

# Geometry (pixels; a larger y is closer to the exit)
AISLE_X = 300
EXIT_Y = 460
AISLE_SEAT_PX = 12               # aisle seat to aisle center
PX_PER_M = 15 / 0.8              # rows are 15 px = about 0.8 m apart

# Following-mode settings (meters and seconds)
SUBSTEPS = 5                     # small steps to resolve the 0.1 s delay
WALK_SPEED_M = (0.8, 1.3)        # preferred aisle speed, random per person
SIDE_SPEED_M = 0.6               # sideways speed between the seats
EXIT_SPEED_M = 1.3               # speed after leaving the cabin
STAND_UP_S = (0.0, 6.0)          # delay before a person is ready
# Luggage. The aisle delay was measured on real flights (62 passengers, Wald,
# Harmon & Klabjan): the time from leaving the seat until the person has their
# things and starts to walk.
AISLE_DELAY_S = (5.3, 1.3)       # mean, standard deviation
SUITCASE_CHANCE = 0.7            # share with a suitcase, only for the picture (a guess)
DOOR_OPENS_S = 20.0              # until then people fill the aisle and take their bags
DOOR_MOVES_S = 2.0               # the door needs this long to open (only drawn)
DOOR_RECT = [340, 450, 4, 28]    # the door in the cabin wall: x, y, width, height
DOOR_Y = 440                     # the first person waits here until the door opens
CLEAR_BEHIND_M = 0.7             # free aisle needed behind the row
CLEAR_AHEAD_M = 0.5              # free aisle needed ahead of the row
CLOSE_GAP_M = 0.6                # walk up to this distance in the queue
CLOSE_UP_S = 1.5                 # larger = close the gap more slowly
MIN_GAP_M = 0.45                 # smallest center-to-center distance
FOLLOW_RANGE_M = 2.0             # farther than this, walk at own speed
POLITE_CHANCE = 0.8              # share of people who let a row ahead go first
BRAKE_S = 0.5                    # same as head_relax_s in following.py

# Agent states
SEATED = "SEATED"
EXITING = "EXITING"              # in the aisle, or stepping into it
EXITED = "EXITED"


def to_pygame(pos3):
    x, z = pos3[0], pos3[2]
    return Vector2((x + 100) * 3, (z + 100) * 3)


wallsData = [
    (100, 4, False, Vector2(14, 0)),
    (110, 4, False, Vector2(-14, 5)),
    (11, 4, True, Vector2(8.5, 40)),
    (11, 4, True, Vector2(-8.5, 40)),
    (28, 4, True, Vector2(0, -50)),
    (28, 4, True, Vector2(0, 60)),
]

geometry_rows = list(range(-47, 37, 5))
seat_cols = [12, 8, 4, -12, -8, -4]


def move_toward(value, goal, max_step):
    """Move value toward goal by at most max_step."""
    if abs(goal - value) <= max_step:
        return goal
    return value + max_step if goal > value else value - max_step


class AirplaneScene:
    def __init__(self, model="following", luggage=True):
        self.model = model
        self.luggage = luggage   # do people take bags from the overhead bins?
        self.time = 0.0
        self.agents = []
        self.leftRows = []
        self.rightRows = []
        self.orders = []         # per row: which side steps out next
        self.aisle = []
        self.walls = [
            Wall(width * 3, vertical, to_pygame((pos.x, 0, pos.y)))
            for width, height, vertical, pos in wallsData
        ]

        for i, z in enumerate(geometry_rows):
            row = []
            for col, j in enumerate(seat_cols):
                start_pos = to_pygame((j, 0, z))
                maxSpeed = CONFIG["MAXSPEED"] + random.uniform(-2, 2)
                k = CONFIG["K"] + random.uniform(-1.5, 1.5)
                horizon = CONFIG["HORIZON"] + random.uniform(-5, 5)
                agent = Agent(
                    i * len(seat_cols) + col,
                    start_pos,
                    CONFIG["RADIUS"],
                    maxSpeed,
                    CONFIG["MAXFORCE"],
                    horizon,
                    k,
                    CONFIG["AVOID"],
                    CONFIG["SIDESTEP"],
                )
                agent.state = SEATED
                row.append(agent)
                self.agents.append(agent)
            self.leftRows.append(row[:3])
            self.rightRows.append(row[3:])
            self.orders.append([True, True, True, False, False, False])
            random.shuffle(self.orders[-1])
            self.aisle.append(None)

        self.rowNum = len(self.aisle) - 1

        if model == "original":
            for i in range(len(self.aisle)):
                self.shuffle(i, self.orders[i].pop())
        else:
            self.setup_following()

    def step(self):
        """Advance the scene by one frame."""
        if self.model == "original":
            self.step_original()
        else:
            self.step_following()
        self.time += TIMESTEP

    def done(self):
        return all(agent.state == EXITED for agent in self.agents)

    # ---------- Original model (same rules as before) ----------
    def shuffle(self, rowNum, left):
        row = self.leftRows[rowNum] if left else self.rightRows[rowNum]
        for agent in row:
            agent.target.x += -4 if left else 4
        nextAgent = row.pop() if row else None
        if nextAgent:
            self.aisle[rowNum] = nextAgent

    def step_original(self):
        if self.rowNum >= 0:
            rowNum = self.rowNum
            if not self.aisle[rowNum] and self.orders[rowNum]:
                self.shuffle(rowNum, self.orders[rowNum].pop())
            agentInAisle = self.aisle[rowNum]
            if agentInAisle:
                reachedAisle = abs(agentInAisle.position.x - AISLE_X) < 5
                if not reachedAisle:
                    agentInAisle.target.x = AISLE_X
                else:
                    agentInAisle.target.y = EXIT_Y
                    agentInAisle.state = EXITING
                    self.aisle[rowNum] = None
            elif not self.orders[rowNum]:
                self.rowNum -= 1

        for agent in self.agents:
            if agent.state == EXITING:
                if agent.position.y >= EXIT_Y:
                    agent.target.x = 800
                    agent.state = EXITED
                elif agent.position.y < 455:
                    agent.position.x = max(min(agent.position.x, 315), 285)

        for agent in self.agents:
            update_agent(agent, self.agents, TIMESTEP)
        for agent in self.agents:
            for wall in self.walls:
                wall.collision_resolve(agent)

    # ---------- Following model (Lemercier et al. 2012) ----------
    def setup_following(self):
        self.dt = TIMESTEP / SUBSTEPS
        self.following = FollowingModel(
            dt=self.dt, px_per_m=PX_PER_M, min_gap_m=MIN_GAP_M
        )
        for agent in self.agents:
            agent.v_pref = random.uniform(*WALK_SPEED_M) * PX_PER_M
            agent.ready_time = random.uniform(*STAND_UP_S)
            agent.luggage = 0.0  # seconds still needed to collect their things
            agent.suitcase = False
            # Small body sway (visual only, not part of the paper)
            agent.sway_phase = random.uniform(0, 2 * math.pi)
            agent.sway_speed = random.uniform(1.0, 2.0)
            agent.sway_size = 1.0
            agent.in_aisle = False
            agent.polite = random.random() < POLITE_CHANCE
        if self.luggage:
            for agent in self.agents:
                step_in = AISLE_SEAT_PX / PX_PER_M / SIDE_SPEED_M  # part of the delay
                agent.luggage = max(0.0, random.gauss(*AISLE_DELAY_S) - step_in)
                agent.suitcase = random.random() < SUITCASE_CHANCE

    def step_following(self):
        for _ in range(SUBSTEPS):
            self.release_passengers()
            self.move_seated()
            self.move_aisle()
            self.move_exited()
        for agent in self.agents:
            goal = 1.0 if agent.state == SEATED else 2.5
            agent.sway_size = move_toward(agent.sway_size, goal, 0.05)

    def display_position(self, agent):
        """Position to draw: the simulated position plus a small sway."""
        if self.model == "original":
            return agent.position
        t = self.time * agent.sway_speed + agent.sway_phase
        sway = Vector2(math.sin(t), 0.3 * math.sin(1.7 * t))
        return agent.position + sway * agent.sway_size

    def door_open(self):
        return not self.luggage or self.time >= DOOR_OPENS_S

    def taking_luggage(self, agent):
        return agent.state == EXITING and agent.in_aisle and agent.luggage > 0

    def get_lane(self):
        """Everyone in the aisle, front (nearest the exit) to back."""
        lane = [a for a in self.agents if a.state == EXITING]
        lane.sort(key=lambda a: a.position.y, reverse=True)
        return lane

    def release_passengers(self):
        """Any row may send its next person when the aisle there is clear."""
        lane = self.get_lane()
        # Check front rows first, so they win when two rows compete.
        for rowNum in range(len(self.orders) - 1, -1, -1):
            if not self.orders[rowNum]:
                continue
            left = self.orders[rowNum][-1]
            row = self.leftRows[rowNum] if left else self.rightRows[rowNum]
            agent = row[-1]      # the person nearest the aisle
            if self.time < agent.ready_time or not self.at_aisle_seat(agent):
                continue
            if self.aisle_is_clear(agent.position.y, lane):
                self.orders[rowNum].pop()
                row.pop()
                agent.state = EXITING
                lane.append(agent)
                # The next person on this side needs a moment to get up.
                if row:
                    delay = random.uniform(*STAND_UP_S)
                    row[-1].ready_time = max(row[-1].ready_time, self.time + delay)

    def at_aisle_seat(self, agent):
        return abs(abs(agent.position.x - AISLE_X) - AISLE_SEAT_PX) < 0.5

    def aisle_is_clear(self, y, lane):
        for other in lane:
            other_y = other.position.y
            if other_y >= y:                  # ahead of the row
                if other_y - y < CLEAR_AHEAD_M * PX_PER_M:
                    return False
            else:                             # behind: where could they stop?
                stop_y = other_y + other.velocity.y * BRAKE_S
                if y - stop_y < CLEAR_BEHIND_M * PX_PER_M:
                    return False
        return True

    def move_seated(self):
        """Slide the next person on each side over to the aisle seat."""
        step = SIDE_SPEED_M * PX_PER_M * self.dt
        for rows, side in ((self.leftRows, 1), (self.rightRows, -1)):
            for row in rows:
                if row and self.time >= row[-1].ready_time:
                    goal = AISLE_X + side * AISLE_SEAT_PX
                    row[-1].position.x = move_toward(row[-1].position.x, goal, step)

    def waiting_spots(self):
        """The y of every row whose next person is ready to step out."""
        spots = []
        for rowNum, order in enumerate(self.orders):
            if not order:
                continue
            row = self.leftRows[rowNum] if order[-1] else self.rightRows[rowNum]
            agent = row[-1]
            if self.time >= agent.ready_time and self.at_aisle_seat(agent):
                spots.append(agent.position.y)
        return spots

    def gives_way(self, agent, spots):
        """Polite people stop just behind a waiting row (our rule, not the paper's)."""
        if not agent.polite:
            return False
        stop_y = agent.position.y + agent.velocity.y * BRAKE_S
        for y in spots:
            gap = (y - stop_y) / PX_PER_M
            if CLEAR_BEHIND_M < gap < CLEAR_BEHIND_M + 0.3:
                return True
        return False

    def move_aisle(self):
        agents = self.get_lane()
        if not agents:
            return

        spots = self.waiting_spots()
        lane = []
        for agent in agents:
            # Stand still while stepping in, taking luggage, or giving way.
            hold = (not agent.in_aisle or agent.luggage > 0
                    or self.gives_way(agent, spots))
            lane.append({
                "id": agent.id,
                "s": agent.position.y,
                "v": agent.velocity.y,
                "v_pref": agent.v_pref,
                "hold": hold,
                "stop_at": None,
            })
        speeds = self.following.step(lane)

        leader_y = None
        for agent, info in zip(agents, lane):
            v = speeds[agent.id]
            y = agent.position.y

                        # The paper's model only matches the leader's speed, not the
            # distance. Our extra rules: walk freely when the leader is far,
            # and close up when there is still a gap.
            if leader_y is not None and not info["hold"]:
                gap = (leader_y - y) / PX_PER_M
                if gap > FOLLOW_RANGE_M:
                    v = info["v"] + (agent.v_pref - info["v"]) / 0.5 * self.dt
                elif gap > CLOSE_GAP_M:
                    closing = (gap - CLOSE_GAP_M) / CLOSE_UP_S * PX_PER_M
                    closing = min(closing, agent.v_pref)
                    v = max(v, min(closing, info["v"] + PX_PER_M * self.dt))

            new_y = y + v * self.dt
            if leader_y is not None:                  # no overlap
                new_y = min(new_y, leader_y - MIN_GAP_M * PX_PER_M)
            elif not self.door_open():                # the first person waits
                new_y = min(new_y, DOOR_Y)
            new_y = max(new_y, y)                     # never walk backward
            agent.velocity = Vector2(0, (new_y - y) / self.dt)
            agent.position.y = new_y
            leader_y = new_y

            if not agent.in_aisle:
                step = SIDE_SPEED_M * PX_PER_M * self.dt
                agent.position.x = move_toward(agent.position.x, AISLE_X, step)
                agent.in_aisle = agent.position.x == AISLE_X
            elif agent.luggage > 0:
                agent.luggage -= self.dt

            if agent.position.y >= EXIT_Y:
                agent.state = EXITED
                self.following.forget(agent.id)

    def move_exited(self):
        speed = EXIT_SPEED_M * PX_PER_M
        for agent in self.agents:
            if agent.state == EXITED and agent.position.x < 800:
                agent.velocity = Vector2(speed, 0)
                agent.position.x += speed * self.dt

    # ---------- Drawing ----------
    def color(self, agent):
        if self.model == "original":
            return (0, 255, 0)
        if agent.state == SEATED:
            return (110, 130, 160)                    # blue-gray: seated
        if self.taking_luggage(agent):
            return (255, 150, 0)                      # orange: luggage
        # White when stopped, green at full speed
        t = min(agent.velocity.length() / (WALK_SPEED_M[1] * PX_PER_M), 1)
        fade = int(255 * (1 - t))
        return (fade, 255, fade)

    def draw(self, screen):
        screen.fill((30, 30, 30))
        for wall in self.walls:
            pygame.draw.rect(screen, (200, 200, 200), wall.rect)
        if self.model == "following" and not self.door_open():
            pygame.draw.rect(screen, (200, 85, 61), DOOR_RECT)
        for agent in self.agents:
            pos = self.display_position(agent)
            center = (int(pos.x), int(pos.y))
            pygame.draw.circle(screen, self.color(agent), center, int(agent.radius))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["original", "following"],
                        default="following")
    parser.add_argument("--no-luggage", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
    scene = AirplaneScene(args.model, luggage=not args.no_luggage)

    pygame.display.init()        # display only, so no ALSA sound messages
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption(f"Airplane - {args.model}")
    clock = pygame.time.Clock()

    finished = False
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        scene.step()
        if scene.done() and not finished:
            finished = True
            opened = DOOR_OPENS_S if scene.luggage and args.model == "following" else 0
            print(f"Everyone is out {scene.time - opened:.0f} s after the door opened")
        scene.draw(screen)
        pygame.display.flip()
        clock.tick(20)

    pygame.quit()


if __name__ == "__main__":
    main()