"""Walkway scene: a moving belt, with the following model on the belt only.

python py/walkway_following.py              # like a real airport (see CROWDS)
python py/walkway_following.py --stand-right # many stand on the right, walk on the left
python py/walkway_following.py --no-passing  # following only: nobody passes
python py/walkway_following.py --no-pairs    # everybody is alone
python py/walkway_following.py --seed 1      # repeatable run

In the hall people are a loose crowd and walk straight to an entrance. The
following model is used only on the belt, where there is no room to walk freely.
The original scene stays in walkway.py for comparison. Distances are in metres.
"""
import argparse
import math
import random
from types import SimpleNamespace

from following import FollowingModel

# ---------- Hall (same layout as walkway.py, 600 x 600 px) ----------
PX_PER_M = 12                    # gives a belt of 15 m x 1.25 m
COUNT = 75
RADIUS = 0.25
START_X = (12.5, 17.0)
START_Y = (12.5, 37.5)
BELT_X = (17.5, 32.5)            # where the belt starts and ends
BELT_Y = [21.875, 28.125]        # center lines of the two walkways
BELT_WIDTH = 1.25
RAIL = 0.1                       # thickness of the handrail
LANE_OFFSET = 0.29               # the two files stand this far from the center
LEAVE_X = 49.0                   # people disappear here

# ---------- Speeds (m/s) ----------
BELT_SPEED = 0.63                # airport belts: about 1.4 mph
WALK_SPEED = (1.0, 1.6)          # on the floor
ON_BELT = 0.75                   # people walk slower on a belt (2.24 vs 3 mph)

# ---------- Who stands, and on which side ----------
#   stand        share of people who stand still on the belt
#   stand_right  share of the standing people who are on the right side
#   walk_left    share of the walking people who start on the left side
#   pairs        share of people who walk or stand next to someone they know
CROWDS = {
    # Measured in a video of Denver airport with walkway_video.py: 6% stand, about
    # as many on the left (45%) as on the right (48%); people walk everywhere.
    # About 15% walk side by side with someone, 0.6 m apart (chance taken off).
    "airport": {"stand": 0.06, "stand_right": 0.5, "walk_left": 0.5, "pairs": 0.15},
    # The rule "stand right, walk left". Numbers are guesses.
    "stand right": {"stand": 0.4, "stand_right": 0.9, "walk_left": 1.0, "pairs": 0.0},
}

# ---------- Our rules (not from the paper) ----------
MIN_GAP = 0.5
CLOSE_GAP = 0.7                  # walk up to this distance behind someone
CLOSE_UP_S = 1.2
FOLLOW_RANGE = 2.0               # farther than this, walk at own speed
ENTRY_GAP = 0.75                 # free belt needed before the next person steps on
BODY_GAP = 0.55                  # people in the hall are pushed apart below this
PASS_GAP = 1.5                   # look for a way around when this close
SIDE_SPEED = 0.5                 # sideways speed when changing file
PAIR_WAIT = 0.3                  # in the hall, wait when the partner is this far behind (m)
ENTRY_WAIT = 4.0                 # wait this long for the partner at the belt (s), then go

TIMESTEP = 0.05
SUBSTEPS = 5

# States
HALL, BELT, LEAVE, GONE = "HALL", "BELT", "LEAVE", "GONE"
LEFT, RIGHT = -1, 1              # sides of the belt, seen by people walking +x


class Person:
    def __init__(self, id, x, y, crowd):
        self.id = id
        self.x, self.y = x, y
        self.state = HALL
        self.radius = RADIUS * PX_PER_M
        self.belt = 0 if y < (BELT_Y[0] + BELT_Y[1]) / 2 else 1   # nearest walkway
        self.v_floor = random.uniform(*WALK_SPEED)
        self.stands = random.random() < crowd["stand"]
        right = crowd["stand_right"] if self.stands else 1 - crowd["walk_left"]
        self.side = RIGHT if random.random() < right else LEFT
        self.speed = 0.0         # own walking speed; on the belt, relative to it
        self.old_side = None     # the file being left while changing sides
        self.since_change = 99.0
        self.partner = None      # someone they walk with
        self.waited = 0.0        # time spent waiting for the partner at the belt
        self.behind = False      # walks behind the partner for a moment, not beside

    @property
    def v_belt(self):
        return 0.0 if self.stands else self.v_floor * ON_BELT

    @property
    def position(self):          # pixels, as the replay export expects
        return SimpleNamespace(x=self.x * PX_PER_M, y=self.y * PX_PER_M)

    def lane_y(self, side=None):
        return BELT_Y[self.belt] + (side or self.side) * LANE_OFFSET


def belt_rects():
    """The belts as [left, top, width, height] in pixels."""
    return [[BELT_X[0] * PX_PER_M, (y - BELT_WIDTH / 2) * PX_PER_M,
             (BELT_X[1] - BELT_X[0]) * PX_PER_M, BELT_WIDTH * PX_PER_M] for y in BELT_Y]


def rail_rects():
    """The handrails as [left, top, width, height] in pixels."""
    rects = []
    for x, y, w, h in belt_rects():
        t = RAIL * PX_PER_M
        rects += [[x, round(y - t / 2, 2), w, t], [x, round(y + h - t / 2, 2), w, t]]
    return rects


class WalkwayScene:
    def __init__(self, crowd="airport", passing=True, pairs=True):
        self.passing = passing   # walk around people who are slower
        self.keep_left = crowd == "stand right"            # go back after passing
        self.time = 0.0
        self.dt = TIMESTEP / SUBSTEPS
        self.lane_changes = 0
        self.people = []
        places = []
        while len(places) < COUNT:
            place = (random.uniform(*START_X), random.uniform(*START_Y))
            if all(math.dist(place, other) > 0.65 for other in places):
                places.append(place)
        for i, (x, y) in enumerate(places):
            self.people.append(Person(i, x, y, CROWDS[crowd]))
        if pairs:
            self.make_pairs(round(COUNT * CROWDS[crowd]["pairs"] / 2))
        self.models = {(belt, side): FollowingModel(self.dt, px_per_m=1.0, min_gap_m=MIN_GAP)
                       for belt in range(2) for side in (LEFT, RIGHT)}

    # ---------- People who walk together (our rules, not from the paper) ----------
    def make_pairs(self, count):
        """Neighbors in the crowd become pairs: same belt, same speed, side by side."""
        for p in random.sample(self.people, len(self.people)):
            free = [q for q in self.people if q is not p and q.belt == p.belt
                    and not q.partner and math.dist((p.x, p.y), (q.x, q.y)) < 1.2]
            if count == 0:
                return
            if p.partner or not free:
                continue
            q = min(free, key=lambda q: math.dist((p.x, p.y), (q.x, q.y)))
            p.partner, q.partner = q, p
            q.v_floor, q.stands = p.v_floor, p.stands
            self.beside_each_other(p, q)
            count -= 1

    def beside_each_other(self, p, q):
        p.side, q.side = (LEFT, RIGHT) if p.y < q.y else (RIGHT, LEFT)

    def blocked(self, p):
        """Is someone much slower close ahead on the same side?"""
        here = [q for q in self.lane(p.belt, p.side) if q.x > p.x and q is not p.partner]
        return bool(here) and here[-1].x - p.x < PASS_GAP and here[-1].speed < 0.5 * p.v_belt

    def walk_with_partner(self, p):
        """Side by side when there is room. If one of the two is blocked by someone
        slower, that one walks behind the partner until there is room again."""
        q = p.partner
        if not p.behind:
            if not q.behind and self.blocked(p) and not self.blocked(q):
                p.behind = True
            return
        other = [r.x - p.x for r in self.lane(p.belt, -p.side) if r is not p]
        gap = q.x - p.x
        if p.side != q.side:                               # get in line behind the partner
            if gap > 0.8 and not any(-0.8 < x < 0.7 for x in other):
                self.swap_side(p)
        elif not any(-0.8 < x < gap + 2.0 for x in other):  # room again: back beside them
            self.swap_side(p)
            p.behind = False

    def swap_side(self, p):
        p.old_side, p.side = p.side, -p.side
        p.since_change = 0.0
        self.lane_changes += 1

    def pair_speed(self, p, v):
        """The one in front waits for the other."""
        q = p.partner
        lead = p.x - q.x
        if q.state == HALL:                                # still to come: go slowly
            return min(v, 0.4 * p.v_belt)
        if p.behind or q.state != BELT:
            return v
        if q.behind:
            return min(v, 0.8 * p.v_belt) if lead > 1.2 else v
        return min(v, max(0.4 * p.v_belt, q.speed - (lead - 0.1))) if lead > 0.1 else v

    def step(self):
        for _ in range(SUBSTEPS):
            self.step_on()
            if self.passing:
                self.change_side()
            self.move_on_belt()
            self.move_on_floor()
            self.keep_apart()
            self.time += self.dt

    def done(self):
        return all(p.state == GONE for p in self.people)

    def visible(self):
        return [p for p in self.people if p.state != GONE]

    def lane(self, belt, side):
        """People on one side of a belt, front first. Someone who is changing
        sides belongs to both files until the change is finished."""
        lane = [p for p in self.people if p.state == BELT and p.belt == belt
                and side in (p.side, p.old_side)]
        return sorted(lane, key=lambda p: -p.x)

    # ---------- Stepping on ----------
    def step_on(self):
        """Whoever is at the opening steps on as soon as their side is free.
        They may start a bit off their side and move over on the belt."""
        for (belt, side) in self.models:
            waiting = [p for p in self.people if p.belt == belt and p.side == side
                       and self.at_opening(p)]
            if not self.free_entry(belt, side, ENTRY_GAP):
                continue
            waiting.sort(key=lambda p: abs(p.y - p.lane_y()))
            for p in waiting:
                if p.partner and p.partner.state == HALL and p.waited < ENTRY_WAIT:
                    p.waited += self.dt                    # the two step on together
                    if self.at_opening(p.partner) and self.free_entry(belt, -side, ENTRY_GAP):
                        self.beside_each_other(p, p.partner)
                        for q in (p, p.partner):
                            q.state = BELT
                            q.speed = max(0.0, q.speed - BELT_SPEED)
                        break
                    continue
                off_side = abs(p.y - p.lane_y()) > 0.1
                if off_side and not self.free_entry(belt, -side, BODY_GAP):
                    continue
                p.state = BELT
                p.speed = max(0.0, p.speed - BELT_SPEED)       # now relative to the belt
                p.old_side = -side if off_side else None       # in both files until in place
                break

    def at_opening(self, p):
        return (p.state == HALL and BELT_X[0] - p.x < 0.4
                and abs(p.y - BELT_Y[p.belt]) < BELT_WIDTH / 2 - 0.1)

    def free_entry(self, belt, side, gap):
        lane = self.lane(belt, side)
        return not lane or lane[-1].x > BELT_X[0] + gap

    # ---------- On the belt (Lemercier et al. 2012) ----------
    def change_side(self):
        """A walker stuck behind someone slower goes around if there is room."""
        for p in self.people:
            if p.state != BELT:
                continue
            p.since_change += self.dt
            if p.stands or p.old_side or p.since_change < 1.5:
                continue
            if p.partner:
                if p.partner.state == BELT:
                    self.walk_with_partner(p)
                continue
            here = [q for q in self.lane(p.belt, p.side) if q.x > p.x]
            there = [q for q in self.lane(p.belt, -p.side) if q is not p]
            ahead = [q.x - p.x for q in there if q.x >= p.x]
            behind = [p.x - q.x for q in there if q.x < p.x]
            room_ahead = min(ahead, default=99)
            if min(behind, default=99) < 0.8 or room_ahead < 0.8:
                continue
            gap = here[-1].x - p.x if here else 99
            stuck = gap < PASS_GAP and here[-1].speed < 0.5 * p.v_belt
            back_to_left = self.keep_left and p.side == RIGHT and room_ahead > 2.5
            if (stuck and room_ahead > gap + 0.8) or back_to_left:
                self.swap_side(p)

    def move_on_belt(self):
        new_speed = {}
        for key, model in self.models.items():
            people = self.lane(*key)
            lane = [{"id": p.id, "s": p.x, "v": p.speed, "v_pref": p.v_belt,
                     "hold": p.stands} for p in people]
            speeds = model.step(lane)
            for i, p in enumerate(people):
                v = speeds[p.id]
                if i > 0 and not p.stands:
                    # Same extra rules as in the other scenes: the paper matches
                    # speed, not distance.
                    gap = people[i - 1].x - p.x
                    if gap > FOLLOW_RANGE:
                        v = p.speed + (p.v_belt - p.speed) / 0.5 * self.dt
                    elif gap > CLOSE_GAP:
                        closing = min((gap - CLOSE_GAP) / CLOSE_UP_S, p.v_belt)
                        v = max(v, min(closing, p.speed + 1.0 * self.dt))
                    # Brake in time when the person ahead is slower.
                    room = max(0.0, gap - MIN_GAP - 0.1)
                    v = min(v, people[i - 1].speed + math.sqrt(2 * 1.0 * room))
                if not p.stands:
                    v = min(v, p.v_belt)
                    if p.partner:
                        v = self.pair_speed(p, v)
                # In two files at once: use the slower speed.
                new_speed[p.id] = min(v, new_speed.get(p.id, v))

        for p in self.people:
            if p.state != BELT:
                continue
            p.speed = new_speed[p.id]
            limit = p.x + p.speed * self.dt
            for side in {p.side, p.old_side or p.side}:        # never overlap
                for q in self.lane(p.belt, side):
                    if q.x > p.x:
                        limit = min(limit, max(p.x, q.x - MIN_GAP))
            p.x = limit + BELT_SPEED * self.dt
            dy = p.lane_y() - p.y
            p.y += max(-SIDE_SPEED * self.dt, min(SIDE_SPEED * self.dt, dy))
            if abs(dy) < 0.02:
                if p.old_side:
                    self.models[p.belt, p.old_side].forget(p.id)
                p.old_side = None
            if p.x > BELT_X[1]:
                p.state = LEAVE
                p.speed += BELT_SPEED                      # back on the floor
                p.old_side = None
                p.exit_y = p.y + random.uniform(-4, 4)
                if p.partner and p.partner.state in (LEAVE, GONE):
                    p.exit_y = p.partner.exit_y + 0.6 * (1 if p.y > p.partner.y else -1)
                for model in self.models.values():
                    model.forget(p.id)

    # ---------- In the hall ----------
    def to_entry(self, p):
        return math.dist((p.x, p.y), (BELT_X[0], BELT_Y[p.belt]))

    def move_on_floor(self):
        here = self.visible()
        for p in here:
            if p.state == HALL:
                goal = (BELT_X[0] - 0.1, p.lane_y())
            elif p.state == LEAVE:
                goal = (LEAVE_X + 1, p.exit_y)
            else:
                continue
            dx, dy = goal[0] - p.x, goal[1] - p.y
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                p.speed = 0.0
                continue
            ux, uy = dx / dist, dy / dist
            # Slow down behind anyone who is straight ahead. In the waiting crowd,
            # only people closer to the entrance count, so two people never
            # stop for each other.
            v = min(p.v_floor, dist / 0.3)
            for q in here:
                if q is p or (p.state == q.state == HALL and p.belt == q.belt
                              and self.to_entry(q) > self.to_entry(p)):
                    continue
                qx, qy = q.x - p.x, q.y - p.y
                ahead = qx * ux + qy * uy
                if 0 < ahead < 1.5 and abs(qx * uy - qy * ux) < 0.35:
                    q_speed = q.speed + (BELT_SPEED if q.state == BELT else 0)
                    v = min(v, 0.5 * q_speed + max(0.0, ahead - 0.55) / 0.6)
            if p.partner and p.partner.state == HALL == p.state:
                # Do not leave the partner behind in the crowd.
                if self.to_entry(p.partner) - self.to_entry(p) > PAIR_WAIT:
                    v *= 0.3
            change = 2.5 * self.dt
            p.speed += max(-2 * change, min(change, v - p.speed))
            p.x += ux * min(p.speed * self.dt, dist)
            p.y += uy * min(p.speed * self.dt, dist)
            if p.x > LEAVE_X:
                p.state = GONE

    def keep_apart(self):
        """Push people in the hall apart; people on the belt are not pushed."""
        here = sorted(self.visible(), key=lambda p: p.x)
        for i, a in enumerate(here):
            for b in here[i + 1:]:
                if b.x - a.x >= BODY_GAP:
                    break
                wa, wb = a.state != BELT, b.state != BELT
                dx, dy = a.x - b.x, a.y - b.y
                dist = math.hypot(dx, dy)
                if dist >= BODY_GAP or dist < 1e-9 or not (wa or wb):
                    continue
                push = (BODY_GAP - dist) * 0.3 / (wa + wb)
                ux, uy = dx / dist, dy / dist
                # A small sideways part lets two people walk around each other.
                px, py = ux - 0.4 * uy, uy + 0.4 * ux
                a.x += px * push * wa
                a.y += py * push * wa
                b.x -= px * push * wb
                b.y -= py * push * wb
        for p in here:
            if p.state == HALL:                            # only step on when it is free
                p.x = min(p.x, BELT_X[0] - 0.05)
            elif p.state == LEAVE:
                p.x = max(p.x, BELT_X[1])


def main():
    import pygame

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stand-right", action="store_true",
                        help="many people stand on the right, the others walk on the left")
    parser.add_argument("--no-passing", action="store_true", help="following only")
    parser.add_argument("--no-pairs", action="store_true", help="everybody is alone")
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    scene = WalkwayScene("stand right" if args.stand_right else "airport",
                         not args.no_passing, not args.no_pairs)
    pygame.display.init()
    screen = pygame.display.set_mode((600, 600))
    pygame.display.set_caption("Walkway - orange stands, green walks, blue walks with a partner")
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        scene.step()

        screen.fill((30, 30, 30))
        for x, y, w, h in belt_rects():
            pygame.draw.rect(screen, (70, 70, 80), (x, y, w, h))
            shift = scene.time * BELT_SPEED * PX_PER_M % 12
            for k in range(int(w // 12)):                  # moving lines on the belt
                line_x = x + k * 12 + shift
                pygame.draw.line(screen, (100, 100, 110), (line_x, y), (line_x, y + h))
        for rect in rail_rects():
            pygame.draw.rect(screen, (200, 200, 200), rect)
        for p in scene.visible():
            color = (255, 165, 60) if p.stands else (90, 160, 255) if p.partner else (0, 255, 0)
            pygame.draw.circle(screen, color, (p.position.x, p.position.y), p.radius)
        pygame.display.flip()
        clock.tick(20)           # 20 frames x 0.05 s = real time
    pygame.quit()


if __name__ == "__main__":
    main()
