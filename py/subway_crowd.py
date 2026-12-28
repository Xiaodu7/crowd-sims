"""Subway scene, second version: people push toward the door, nobody follows.

python py/subway_crowd.py            # window
python py/subway_crowd.py --rush     # people are in a hurry
python py/subway_crowd.py --seed 1   # repeatable run

In subway_following.py people board in two files, one behind the other. Here
everyone only wants to get through the door. Each person looks for the most
open direction toward their own goal (Moussaid, Helbing & Theraulaz 2011,
"How simple rules determine pedestrian behavior and crowd disasters"):
    direction: smallest  D^2 + f(a)^2 - 2 D f(a) cos(a0 - a)
    speed:     v = min(v0, d / tau),  tau = 0.5 s
f(a) = free distance in direction a, a0 = direction of the goal, d = free
distance in the chosen direction. Bodies that touch push each other apart.
How many people push, and how close they stand, comes from real people in front
of an entrance (see CROWDS). The train, the doors and the starting crowd are the
same as in subway_following.py.
"""
import argparse
import math
import random

from subway_following import (ARRIVED, BODY_GAP, DOOR_HALF, DOOR_X, DOORS, FREE, GONE,
                              RADIUS, SUBSTEPS, THROUGH, TIMESTEP, UNITS_PER_M,
                              WAIT_GAP, WAITING, WALK_UP, SubwayScene, scattered)

# ---------- Choosing a direction (Moussaid et al. 2011) ----------
TAU = 0.5
LOOK_AHEAD = 2.5 * UNITS_PER_M   # D; the paper uses 10 m, a waiting crowd sees less
ANGLES = [math.radians(a) for a in range(-75, 76, 15)]
BOARDING_ANGLES = ANGLES[2:-2]    # up to 45 degrees: no detours around a waiting crowd

# ---------- Real people in front of an entrance ----------
# Adrian et al. 2018 (doi:10.34735/ped.2018.1): crowds walk toward a 0.5 m gate.
# Lugering et al. 2022 (doi:10.34735/ped.2022.4): who pushes, rated every second.
# Numbers from py/entrance_data.py, Forschungszentrum Juelich.
#   pushers  share of people who push more than half of the time
#   gap      distance to the nearest person (m): someone who pushes / who does not
#   wait     distance to the nearest person (m) while waiting: before the start (normal),
#            and 2 s after the start, when the crowd has closed up (rush)
# Our choice: people = how many wait at each door. In a video of the Beijing subway
# (youtube.com/watch?v=IRpxsD7QkLI) even more people stand packed at each door.
CROWDS = {
    "normal": {"pushers": 0.19, "gap": (0.36, 0.43), "wait": 0.46, "people": 12},
    "rush": {"pushers": 0.57, "gap": (0.32, 0.37), "wait": 0.41, "people": 24},
}

# ---------- Our rules (not from the paper) ----------
# Adjusted on half of the entrance runs: PUSH_SPEED and KEEP_ORDER for people who push.
PUSH_SPEED = 0.45 * UNITS_PER_M  # people who push keep pressing forward when blocked
CREEP_SPEED = 0.15 * UNITS_PER_M  # the others only shuffle along with the crowd
ACCEL_S = 0.25                   # time to change speed or direction
DOOR_SPEED = 0.7 * UNITS_PER_M   # people step carefully over the gap to the train
PERSONAL_GAP = 2.7               # center distance people try to keep (0.43 m); at the
                                 # door everyone keeps their measured gap instead (CROWDS)
FRONT_ROW = DOOR_X - 3.5         # the first people stand this close to the train
SIDEWAYS = 1.3                   # above 1: rather behind others than beside the door
GET_OFF_DELAY_S = (0.1, 4.0)     # not everyone stands ready at the door
# Real people rarely overtake on the way to a gate (6% of pairs, 11% in a hurry).
# So nobody gets ahead of a person who is closer to the door and within this range (m).
KEEP_ORDER = {False: 1.6, True: 0.7}     # does not push / pushes
KEEP_BEHIND = 0.24               # stay at least this much farther from the door (m)
AT_DOOR = 0.8 * UNITS_PER_M      # this close to the opening nobody waits any more
START_DELAY_S = (0.1, 0.8)       # people watch the door and start quickly
# Assumption: only people who push start before everyone got off. This is how
# many may still be getting off. The experiment had nobody coming out.
EARLY = (1, 6)


class CrowdSubwayScene(SubwayScene):
    def __init__(self, crowd="normal", people=None):
        self.crowd = CROWDS[crowd]
        super().__init__(self.crowd["people"] if people is None else people)
        self.free_places = {}    # door -> standing places in the train
        for p in self.people:
            self.add_crowd_traits(p)

    def add_crowd_traits(self, p):
        p.vx = p.vy = 0.0
        if not p.boarding:
            p.delay = random.uniform(*GET_OFF_DELAY_S)
        p.wish = (0.0, 0.0)
        p.pushes = p.boarding and random.random() < self.crowd["pushers"]
        p.gap = self.crowd["gap"][0 if p.pushes else 1] * UNITS_PER_M
        p.patience = random.randint(*EARLY) if p.pushes else 0
        p.lane_y = random.uniform(-0.6, 0.6)

    def waiting_places(self, door_y, taken):
        """A packed crowd: everyone stands as close to the door as the others allow."""
        gap = self.crowd["wait"] * UNITS_PER_M
        places = []
        while len(places) < self.on_per_door:
            free = []
            while len(free) < 200:                         # a few free spots, take the best
                x = random.uniform(-5, FRONT_ROW)
                y = door_y + random.uniform(-10, 10)
                if all(math.dist((x, y), other) > gap for other in [*places, *taken]):
                    free.append((x, y))
            places.append(min(free, key=lambda c: math.hypot(DOOR_X - c[0], SIDEWAYS * (c[1] - door_y))))
        return places

    def step(self):
        self.start_moving()
        self.choose_directions()
        self.keep_order()
        for _ in range(SUBSTEPS):
            self.move()
            self.step_aside()
            self.keep_apart()
            self.time += self.dt

    # ---------- Who may go ----------
    def start_moving(self):
        for p in self.people:                              # use the nearest door
            if p.boarding and p.state in (WAITING, WALK_UP):
                p.door = min(range(len(DOORS)), key=lambda d: abs(DOORS[d] - p.y))
        if self.door_opening() < 1:
            return
        for door in range(len(DOORS)):
            getting_off = 0
            for p in self.people:
                if p.door == door and not p.boarding:
                    if p.state == WAITING:
                        p.state = THROUGH
                    getting_off += p.state == THROUGH
            for p in self.people:
                if p.door == door and p.boarding and p.state in (WAITING, WALK_UP):
                    if getting_off <= p.patience:
                        p.state = THROUGH
                        p.delay = random.uniform(*START_DELAY_S)

    def standing_place(self, door):
        """The first to get in walk to the far places, the last stay near the door."""
        if door not in self.free_places:
            door_y = DOORS[door]
            places = scattered(self.on_per_door + 4, lambda: (random.uniform(38.5, 47.8),
                                               door_y + random.uniform(-10, 10)), WAIT_GAP)
            places.sort(key=lambda c: math.dist(c, (DOOR_X + 2, door_y)))
            self.free_places[door] = places
        places = self.free_places[door]
        return places.pop() if len(places) > 1 else places[0]

    # ---------- Closer to the door goes first ----------
    def to_door(self, p):
        """Distance to the nearest point of the door opening."""
        side = max(0.0, abs(p.y - DOORS[p.door]) - (DOOR_HALF - 1.6))
        return math.hypot(max(0.0, DOOR_X - p.x), side)

    def goes_first(self, p, q):
        """Both are boarding at the same door and p is closer to it than q."""
        return (p.boarding and q.boarding and p.state == q.state == THROUGH
                and p.door == q.door and self.to_door(p) < self.to_door(q))

    def body_gap(self, a, b):
        if a.boarding and b.boarding and a.state == b.state == THROUGH:
            return min(BODY_GAP, (a.gap + b.gap) / 2)
        return BODY_GAP

    def give_way(self, a, b):
        if a.boarding != b.boarding and a.state == b.state == THROUGH:
            return (0.5, 0.15) if a.boarding else (0.15, 0.5)   # let people get off
        if self.goes_first(a, b):
            return 0.1, 0.5
        if self.goes_first(b, a):
            return 0.5, 0.1
        return super().give_way(a, b)

    # ---------- Where to go ----------
    def target(self, p):
        """The goal right now: the nearest part of the door opening, then beyond."""
        pushed_back = not p.boarding and p.x > DOOR_X - 1  # back in the train
        if p.state != THROUGH and not pushed_back:
            return p.goal
        door_y = DOORS[p.door]
        room = DOOR_HALF - 1.6
        y = min(max(p.y, door_y - room), door_y + room)
        ahead = 3 if p.boarding else -3
        left = (DOOR_X - p.x) * (1 if p.boarding else -1)  # still to go to the door line
        if left > 0 and abs(p.y - door_y) > DOOR_HALF - RADIUS:
            # Beside the door, behind the closed wall: slide along the wall to the
            # opening first, never straight into the wall and never backward.
            return (p.x + (max(0.0, left - 2.2) if p.boarding else -max(0.0, left - 2.2)), y)
        return (DOOR_X if left > 2 else p.x + ahead, y + p.lane_y)

    def free_distance(self, p, ux, uy, v0, others):
        """How far p can walk in direction (ux, uy) before touching someone."""
        free = LOOK_AHEAD
        personal = p.gap if p.boarding and p.state == THROUGH else PERSONAL_GAP
        for q, dx, dy in others:
            # Motion of p seen from q, who keeps walking as now.
            wx, wy = ux * v0 - q.vx, uy * v0 - q.vy
            along = dx * wx + dy * wy
            if along <= 0:
                continue
            speed2 = wx * wx + wy * wy
            gap2 = dx * dx + dy * dy - personal ** 2
            if gap2 <= 0:
                return 0.0
            root = along * along - speed2 * gap2
            if root > 0:
                free = min(free, v0 * (along - math.sqrt(root)) / speed2)
        # The side of the train is closed except at the doors.
        if abs(ux) > 1e-6 and (DOOR_X - p.x) * ux > 0:
            hit = (DOOR_X - p.x) / ux
            y = p.y + uy * hit
            if hit < free and all(abs(y - d) > DOOR_HALF - RADIUS for d in DOORS):
                free = max(0.0, hit - RADIUS)
        return free

    def choose_directions(self):
        here = self.visible()
        for p in here:
            p.wish = (0.0, 0.0)
            if p.state in (WAITING, ARRIVED) or p.delay > 0:
                continue
            goal = self.target(p)
            gx, gy = goal[0] - p.x, goal[1] - p.y
            dist = math.hypot(gx, gy)
            if dist < 1e-6:
                continue
            others = [(q, q.x - p.x, q.y - p.y) for q in here
                      if q is not p and not self.goes_first(p, q)
                      and abs(q.x - p.x) < LOOK_AHEAD and abs(q.y - p.y) < LOOK_AHEAD]
            straight = math.atan2(gy, gx)
            v0 = p.v_pref
            if p.state == THROUGH and abs(p.x - DOOR_X) < 3:
                v0 = min(v0, DOOR_SPEED)
            best = None
            for angle in BOARDING_ANGLES if p.boarding else ANGLES:
                ux, uy = math.cos(straight + angle), math.sin(straight + angle)
                free = self.free_distance(p, ux, uy, v0, others)
                cost = (LOOK_AHEAD ** 2 + free ** 2
                        - 2 * LOOK_AHEAD * free * math.cos(angle))
                cost += 0.01 * abs(angle)                  # equal: go straight
                if best is None or cost < best[0]:
                    best = (cost, ux, uy, free)
            _, ux, uy, free = best
            speed = min(v0, free / TAU)
            at_door = p.boarding and self.to_door(p) < AT_DOOR
            press = PUSH_SPEED if p.pushes or not p.boarding or at_door else CREEP_SPEED
            leaving = p.state == FREE and not p.boarding
            if (p.state == THROUGH or leaving) and speed < press:
                speed = press                              # press toward the door
                ux, uy = gx / dist, gy / dist
            if p.state != THROUGH:
                speed = min(speed, dist / TAU)             # slow down to stop
            p.wish = (ux * speed, uy * speed)

    def keep_order(self):
        """Do not come closer to the door than people who are already closer."""
        going = [(p, self.to_door(p)) for p in self.people
                 if p.boarding and p.state == THROUGH and p.delay <= 0]
        for p, left in going:
            speed = limit = math.hypot(*p.wish)
            reach = KEEP_ORDER[p.pushes] * UNITS_PER_M
            for q, q_left in going:
                if q_left < left and q.door == p.door and math.dist((p.x, p.y), (q.x, q.y)) < reach:
                    spare = left - q_left - KEEP_BEHIND * UNITS_PER_M
                    limit = min(limit, q.speed + 2 * max(0.0, spare))
            if limit < speed:
                p.wish = (p.wish[0] * limit / speed, p.wish[1] * limit / speed)

    # ---------- Moving ----------
    def move(self):
        for p in self.people:
            if p.state in (ARRIVED, GONE):
                continue
            if p.state in (THROUGH, WALK_UP, FREE) and p.delay > 0:
                p.delay -= self.dt
            p.vx += (p.wish[0] - p.vx) * self.dt / ACCEL_S
            p.vy += (p.wish[1] - p.vy) * self.dt / ACCEL_S
            p.speed = math.hypot(p.vx, p.vy)
            p.x += p.vx * self.dt
            p.y += p.vy * self.dt

            if p.state == THROUGH:
                if p.boarding and p.x > DOOR_X + 2:
                    p.state, p.goal = FREE, self.standing_place(p.door)
                elif not p.boarding and p.x < DOOR_X - 4:
                    p.state = FREE
                    p.goal = (-40, p.y + random.uniform(-25, 25))
                continue
            if p.state == WAITING:
                continue
            p.free_time += self.dt
            left = math.dist((p.x, p.y), p.goal)
            if p.state == WALK_UP:
                if left < 0.7 or p.free_time > 14:
                    p.state = WAITING
            elif p.boarding:
                if left < 0.6 or p.free_time > 8:
                    p.state, p.speed, p.vx, p.vy = ARRIVED, 0.0, 0.0, 0.0
            elif p.x < -30:
                p.state = GONE


def main():
    import pygame
    from subway_following import door_rects, wall_rects

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--rush", action="store_true", help="people are in a hurry")
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    scene = CrowdSubwayScene("rush" if args.rush else "normal")
    pygame.display.init()
    screen = pygame.display.set_mode((600, 600))
    pygame.display.set_caption("Subway - everyone pushes toward the door")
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
            pygame.draw.circle(screen, color, (p.position.x, p.position.y + riding), p.radius)
        pygame.display.flip()
        clock.tick(20)           # 20 frames x 0.05 s = real time
    pygame.quit()


if __name__ == "__main__":
    main()
