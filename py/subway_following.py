"""Subway scene: the train arrives, people get off, others board when there is room.

python py/subway_following.py            # window
python py/subway_following.py --seed 1   # repeatable run

Nobody stands in a neat line. People wait in a loose crowd around each door,
get pushed aside by the people getting off, and squeeze in on one side of
the door as soon as nobody is getting off on that side.
The original scene stays in subway.py for comparison.
Distances are in world units (1 unit = 3 px), the same as the web scenes.
"""
import argparse
import math
import random
from types import SimpleNamespace

from following import FollowingModel

# ---------- People ----------
OFF_PER_DOOR = 10                # people getting off at each door
ON_PER_DOOR = 12                 # people waiting at each door
LATE_SHARE = 0.25                # share who are still walking up to the crowd
DOORS = [-33, -11, 11, 33]       # y of each door center
DOOR_X = 35                      # the side of the train
DOOR_HALF = 5                    # half of the door width
UNITS_PER_M = 6.25               # same scale as the airplane scene
RADIUS = 1

# ---------- Timing (simulated seconds) ----------
TIMESTEP = 0.05
SUBSTEPS = 5
ARRIVE_S = 8.0                   # the train slides in and brakes
ARRIVE_DISTANCE = 150
DOORS_OPEN_S = 9.5               # doors start to open
DOORS_MOVE_S = 1.0               # time the doors need to slide open
REACTION_S = (0.1, 1.5)          # delay before a person starts to move

# ---------- Walking ----------
WALK_SPEED_M = (0.8, 1.4)
MIN_GAP_M = 0.45
CLOSE_GAP_M = 0.55               # walk up to this distance behind someone
CLOSE_UP_S = 1.2
FOLLOW_RANGE_M = 2.0             # farther than this, walk at own speed
BODY_GAP = 2.4                   # people are pushed apart below this distance
WAIT_GAP = 2.9                   # spacing when people choose where to stand
STEP_ASIDE = 3.2                 # waiting people this close to a path make room
STEP_ASIDE_SPEED = 4.0

# States
WALK_UP = "WALK_UP"              # walking to a place in the waiting crowd
WAITING = "WAITING"              # in the train, or in the crowd on the platform
THROUGH = "THROUGH"              # heading through the door
FREE = "FREE"                    # through the door, walking to the final goal
ARRIVED = "ARRIVED"              # standing in the train
GONE = "GONE"                    # left the platform

walls_data = [                   # length, horizontal, center x, center y
    (100, False, 50, 0),
    (15, True, 42.5, -50),
    (15, True, 42.5, 50),
    (12, False, 35, -44),
    (12, False, 35, -22),
    (12, False, 35, 0),
    (12, False, 35, 22),
    (12, False, 35, 44),
]


def to_px(value):
    return (value + 100) * 3


def wall_boxes():
    """Walls as (left, top, right, bottom) in world units."""
    boxes = []
    for length, horizontal, x, y in walls_data:
        w, h = (length, 4 / 3) if horizontal else (4 / 3, length)
        boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return boxes


def wall_rects():
    """Walls as [left, top, width, height] in pixels."""
    return [[round(to_px(a), 2), round(to_px(b), 2),
             round((c - a) * 3, 2), round((d - b) * 3, 2)]
            for a, b, c, d in wall_boxes()]


def door_rects():
    """The two sliding panels of every door, closed, in pixels."""
    rects = []
    for y in DOORS:
        for top in (y - DOOR_HALF, y):
            rects.append([to_px(DOOR_X) - 1, to_px(top), 2, DOOR_HALF * 3])
    return rects


class Person:
    def __init__(self, id, x, y, door, boarding):
        self.id = id
        self.x, self.y = x, y
        self.door = door
        self.boarding = boarding
        self.radius = RADIUS * 3
        self.state = WAITING
        self.v_pref = random.uniform(*WALK_SPEED_M) * UNITS_PER_M
        self.delay = random.uniform(*REACTION_S)
        self.speed = 0.0
        self.goal = (x, y)
        self.file = 0            # which half of the door: -1 or 1
        self.points = []         # points on the way through the door
        self.free_time = 0.0

    @property
    def position(self):          # pixels, as the replay export expects
        return SimpleNamespace(x=to_px(self.x), y=to_px(self.y))

    def remaining(self):
        """Distance left to the end of the way through the door."""
        total, here = 0.0, (self.x, self.y)
        for point in self.points:
            total += math.dist(here, point)
            here = point
        return total


def scattered(count, sample, gap, taken=()):
    """Random places from sample(), at least `gap` apart where possible."""
    places = []
    tries = 0
    while len(places) < count:
        tries += 1
        if tries % 400 == 0:
            gap *= 0.95
        place = sample()
        if all(math.dist(place, other) > gap for other in [*places, *taken]):
            places.append(place)
    return places


class SubwayScene:
    def __init__(self, on_per_door=None):
        self.on_per_door = ON_PER_DOOR if on_per_door is None else on_per_door
        self.time = 0.0
        self.dt = TIMESTEP / SUBSTEPS
        self.people = []
        self.boarding_started = [False] * len(DOORS)
        self.models = {}         # (door, half, boarding) -> FollowingModel
        self.walls = wall_boxes()

        everyone = []            # waiting places so far, all doors
        for door, door_y in enumerate(DOORS):
            def in_train():
                return (random.uniform(37.5, 47.8), door_y + random.uniform(-10, 10))

            for x, y in scattered(OFF_PER_DOOR, in_train, WAIT_GAP):
                self.people.append(Person(len(self.people), x, y, door, False))

            places = self.waiting_places(door_y, everyone)
            everyone += places
            places.sort()        # the places farthest from the train fill last
            late = round(self.on_per_door * LATE_SHARE)
            for i, (x, y) in enumerate(places):
                person = Person(len(self.people), x, y, door, True)
                if i < late:
                    person.x = random.uniform(-25, -5) - 6 * i
                    person.y = y + random.uniform(-12, 12)
                    person.state = WALK_UP
                self.people.append(person)

            for half in (-1, 1):
                for boarding in (False, True):
                    self.models[door, half, boarding] = FollowingModel(
                        self.dt, px_per_m=UNITS_PER_M, min_gap_m=MIN_GAP_M)

    def waiting_places(self, door_y, taken):
        """A loose crowd: denser close to the door, no straight rows."""
        def in_crowd():
            while True:
                x = 31.5 - abs(random.gauss(0, 7))
                y = door_y + random.gauss(0, 5.5)
                if x > 10 and abs(y - door_y) < 11:
                    return x, y

        return scattered(self.on_per_door, in_crowd, WAIT_GAP, taken)

    # ---------- Train ----------
    def train_offset(self):
        """How far the train still is from its stop, in world units."""
        left = max(0.0, 1 - self.time / ARRIVE_S)
        return ARRIVE_DISTANCE * left * left          # brakes evenly to a stop

    def door_opening(self):
        """0 = closed, 1 = fully open."""
        t = (self.time - DOORS_OPEN_S) / DOORS_MOVE_S
        return min(max(t, 0.0), 1.0)

    def step(self):
        for _ in range(SUBSTEPS):
            self.start_moving()
            self.move_through_doors()
            self.move_free()
            self.step_aside()
            self.keep_apart()
            self.time += self.dt

    def done(self):
        return all(p.state in (ARRIVED, GONE) for p in self.people)

    def visible(self):
        return [p for p in self.people if p.state != GONE]

    # ---------- Who may go ----------
    def send_through(self, person, first_x, last_x):
        door_y = DOORS[person.door]
        person.file = 1 if person.y > door_y else -1
        y = door_y + person.file * random.uniform(1.6, 2.6)
        person.points = [(first_x, y), (last_x, y)]
        person.state = THROUGH

    def start_moving(self):
        if self.door_opening() < 1:
            return
        for door in range(len(DOORS)):
            off = [p for p in self.people if p.door == door and not p.boarding]
            on = [p for p in self.people if p.door == door and p.boarding]
            for p in off:
                if p.state == WAITING:
                    self.send_through(p, DOOR_X + 2, DOOR_X - 5)
            # Each half of the door works on its own: as soon as nobody is
            # still getting off on one side, people start boarding there,
            # even if others are still getting off on the other side.
            for half in (-1, 1):
                if any(p.file == half and p.state != GONE and p.x > DOOR_X - 3
                       for p in off):
                    continue
                if not self.boarding_started[door]:
                    self.boarding_started[door] = True
                    self.choose_standing_places(door, on)
                for p in on:
                    side = 1 if p.y > DOORS[door] else -1
                    if side == half and p.state in (WAITING, WALK_UP):
                        self.send_through(p, DOOR_X - 2, DOOR_X + 3.5)

    def choose_standing_places(self, door, people):
        """Places in the train; the first to enter get the far ones."""
        door_y = DOORS[door]

        def in_train():
            return (random.uniform(38.5, 47.8), door_y + random.uniform(-10, 10))

        places = scattered(len(people), in_train, WAIT_GAP)
        entrance = (DOOR_X + 2, door_y)
        places.sort(key=lambda c: math.dist(c, entrance), reverse=True)
        people = sorted(people, key=lambda p: math.dist((p.x, p.y), entrance))
        for person, place in zip(people, places):
            person.goal = place

    # ---------- Through the door (Lemercier et al. 2012) ----------
    def move_through_doors(self):
        files = {}
        for p in self.people:
            if p.state == THROUGH:
                files.setdefault((p.door, p.file, p.boarding), []).append(p)

        for key, people in files.items():
            left = {p.id: p.remaining() for p in people}
            people.sort(key=lambda p: left[p.id])             # front first
            lane = [{"id": p.id, "s": -left[p.id], "v": p.speed,
                     "v_pref": p.v_pref, "hold": p.delay > 0} for p in people]
            speeds = self.models[key].step(lane)

            for i, p in enumerate(people):
                v = speeds[p.id]
                if p.delay > 0:
                    p.delay -= self.dt
                elif i > 0:
                    # Our extra rules: the paper matches speed, not distance.
                    gap = (left[p.id] - left[people[i - 1].id]) / UNITS_PER_M
                    if gap > FOLLOW_RANGE_M:
                        v = p.speed + (p.v_pref - p.speed) / 0.5 * self.dt
                    elif gap > CLOSE_GAP_M:
                        closing = min((gap - CLOSE_GAP_M) / CLOSE_UP_S * UNITS_PER_M,
                                      p.v_pref)
                        v = max(v, min(closing, p.speed + UNITS_PER_M * self.dt))
                    elif gap < MIN_GAP_M:
                        v = min(v, 0.5 * p.speed)
                p.speed = v
                self.walk(p, p.points[0], v * self.dt)
                if math.dist((p.x, p.y), p.points[0]) < 0.8:
                    p.points.pop(0)
                if not p.points:
                    p.state = FREE
                    self.models[key].forget(p.id)
                    if not p.boarding:
                        p.goal = (-40, p.y + random.uniform(-25, 25))

    # ---------- Walking freely ----------
    def walk(self, p, goal, step):
        dx, dy = goal[0] - p.x, goal[1] - p.y
        dist = math.hypot(dx, dy)
        if dist > 1e-6:
            step = min(step, dist)
            p.x += dx / dist * step
            p.y += dy / dist * step

    def move_free(self):
        for p in self.people:
            if p.state == WALK_UP:
                if p.delay > 0:
                    p.delay -= self.dt
                    continue
            elif p.state != FREE:
                continue
            dist = math.dist((p.x, p.y), p.goal)
            p.speed = min(p.v_pref, dist / 0.5)               # slow down to stop
            self.walk(p, p.goal, p.speed * self.dt)
            p.free_time += self.dt
            if p.state == WALK_UP:
                if dist < 0.5 or p.free_time > 14:
                    p.state, p.speed = WAITING, 0.0
                    p.delay = random.uniform(*REACTION_S)
            elif p.boarding:
                # Close enough, or blocked by others: stay here.
                if dist < 0.4 or p.free_time > 8:
                    p.state, p.speed = ARRIVED, 0.0
            elif p.x < -30:
                p.state = GONE

    # ---------- Making room ----------
    def step_aside(self):
        """Waiting people move sideways out of the way of people getting off."""
        leaving = [p for p in self.people if not p.boarding
                   and p.state in (THROUGH, FREE) and p.x < DOOR_X + 4]
        for p in self.people:
            if not p.boarding or p.state != WAITING:
                continue
            for other in leaving:
                ahead = other.x - p.x          # they walk toward smaller x
                side = p.y - other.y
                if -1 < ahead < 8 and abs(side) < STEP_ASIDE:
                    # Step away from the door center, where there is more room.
                    away = 1 if p.y > DOORS[p.door] else -1
                    p.y += away * STEP_ASIDE_SPEED * self.dt
                    p.x -= 0.3 * STEP_ASIDE_SPEED * self.dt
                    break

    def give_way(self, a, b):
        """How much each of two touching people moves. The person who stands
        still gives way more than the walker."""
        share = {WAITING: 0.75, ARRIVED: 0.6}
        return share.get(a.state, 0.3), share.get(b.state, 0.3)

    def body_gap(self, a, b):
        """Two people closer than this push each other apart (at most BODY_GAP)."""
        return BODY_GAP

    def keep_apart(self):
        """Push overlapping people apart and keep everyone out of the walls."""
        here = sorted(self.visible(), key=lambda p: p.x)
        for i, a in enumerate(here):
            for b in here[i + 1:]:
                gap = self.body_gap(a, b)
                if b.x - a.x >= BODY_GAP:
                    break
                dx, dy = a.x - b.x, a.y - b.y
                dist = math.hypot(dx, dy)
                if dist >= gap or dist < 1e-9:
                    continue
                wa, wb = self.give_way(a, b)
                push = (gap - dist) * 0.35 / (wa + wb)
                ux, uy = dx / dist, dy / dist
                # A small sideways part lets two people walk around each other.
                px, py = ux - 0.4 * uy, uy + 0.4 * ux
                a.x += px * push * wa
                a.y += py * push * wa
                b.x -= px * push * wb
                b.y -= py * push * wb

        closed = self.door_opening() < 1
        for p in here:
            if closed and p.boarding:
                p.x = min(p.x, DOOR_X - 2.5)
            if abs(p.x - 42) < 10:
                self.push_out_of_walls(p)

    def push_out_of_walls(self, p):
        for x0, y0, x1, y1 in self.walls:
            cx, cy = min(max(p.x, x0), x1), min(max(p.y, y0), y1)
            dx, dy = p.x - cx, p.y - cy
            dist = math.hypot(dx, dy)
            if 1e-9 < dist < RADIUS:
                p.x = cx + dx / dist * RADIUS
                p.y = cy + dy / dist * RADIUS


def main():
    import pygame

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    scene = SubwayScene()
    pygame.display.init()
    screen = pygame.display.set_mode((600, 600))
    pygame.display.set_caption("Subway - off first, then on")
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        scene.step()

        screen.fill((30, 30, 30))
        offset = scene.train_offset() * 3
        for x, y, w, h in wall_rects():
            pygame.draw.rect(screen, (200, 200, 200), (x, y + offset, w, h))
        for i, (x, y, w, h) in enumerate(door_rects()):
            slide = scene.door_opening() * h * (-1 if i % 2 == 0 else 1)
            pygame.draw.rect(screen, (200, 60, 60), (x, y + offset + slide, w, h))
        for p in scene.visible():
            color = (255, 90, 90) if p.boarding else (0, 255, 0)
            riding = 0 if p.boarding else offset
            center = (int(p.position.x), int(p.position.y + riding))
            pygame.draw.circle(screen, color, center, p.radius)
        pygame.display.flip()
        clock.tick(20)           # 20 frames x 0.05 s = real time
    pygame.quit()


if __name__ == "__main__":
    main()
