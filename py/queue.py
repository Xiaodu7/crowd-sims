import random

import pygame
from pygame.math import Vector2

from agent import Agent
from physics import update_agent

import argparse                        # new
import random

import pygame
from pygame.math import Vector2

from agent import Agent
from following import FollowingModel   # new
from physics import update_agent

CONFIG = {
    "RADIUS": 3,
    "MAXSPEED": 30,
    "MAXFORCE": 50,
    "HORIZON": 10,
    "K": 3,
    "AVOID": 15,
    "SIDESTEP": 15,
}

QUEUE_LENGTH = 10
QUEUE_START_X = 500
QUEUE_Y = 300
SLOT_SPACING = 32

SCREEN_WIDTH = 600
SCREEN_HEIGHT = 600
EXIT_THRESHOLD_X = SCREEN_WIDTH - 50
TIMESTEP = 0.05

# Following model (--model following): the front person stops at a counter,
# is served, then leaves. Each stop sends a slow-down wave back through the queue.
PX_PER_M = 40.0            # SLOT_SPACING of 32 px is about 0.8 m
COUNTER_X = QUEUE_START_X
SERVICE_TIME = (2.0, 5.0)  # seconds at the counter, sampled per person
FOLLOW_TIMESTEP = 0.01     # tau = 0.1 s needs a smaller step than TIMESTEP


def build_agents(count=QUEUE_LENGTH):
    agents = []
    for agent_id in range(count):
        position = Vector2(
            QUEUE_START_X - agent_id * SLOT_SPACING,
            QUEUE_Y,
        )
        max_speed = random.uniform(15, CONFIG["MAXSPEED"])
        agents.append(
            Agent(
                agent_id,
                position,
                CONFIG["RADIUS"],
                max_speed,
                CONFIG["MAXFORCE"],
                CONFIG["HORIZON"],
                CONFIG["K"],
                CONFIG["AVOID"],
                CONFIG["SIDESTEP"],
            )
        )
    return agents


def update_queue(agents):
    for index, agent in enumerate(agents):
        target_x = (
            EXIT_THRESHOLD_X
            if index == 0
            else QUEUE_START_X - index * SLOT_SPACING
        )
        agent.target = Vector2(target_x, QUEUE_Y)

    for agent in agents:
        update_agent(agent, agents, TIMESTEP)

    if agents and agents[0].position.x >= EXIT_THRESHOLD_X:
        agents.pop(0)

class FollowingQueue:
    """Queue driven by the following model of Lemercier et al. 2012."""

    def __init__(self, agents, timestep=FOLLOW_TIMESTEP):
        self.agents = agents          # people still waiting, front first
        self.leaving = []             # people who were served and are walking away
        self.timestep = timestep
        self.model = FollowingModel(timestep, px_per_m=PX_PER_M)
        for agent in agents:
            agent.velocity = Vector2(0, 0)
            agent.setData("service", random.uniform(*SERVICE_TIME))

    def step(self):
        dt = self.timestep
        front = self.agents[0] if self.agents else None

        # Front person reached the counter and stopped: count down the service time
        if front is not None and abs(front.position.x - COUNTER_X) < 2.0 \
                and front.velocity.x < 2.0:
            front.setData("service", front.getData("service") - dt)
            if front.getData("service") <= 0:
                self.leaving.append(self.agents.pop(0))
                self.model.forget(front.id)

        # Build the lane (front first) and get new speeds from the model
        lane = [{"id": a.id, "s": a.position.x, "v": a.velocity.x,
                 "v_pref": a.max_speed,
                 "stop_at": COUNTER_X if i == 0 else None}
                for i, a in enumerate(self.agents)]
        speeds = self.model.step(lane)

        # Move by the new speeds, then apply the no-overlap constraint
        positions = {}
        for a in self.agents:
            a.velocity = Vector2(speeds[a.id], 0)
            positions[a.id] = a.position.x + a.velocity.x * dt
        if lane:
            positions[lane[0]["id"]] = min(positions[lane[0]["id"]], COUNTER_X)
        corrected = set(self.model.enforce_gaps(lane, positions))
        for i, a in enumerate(self.agents):
            if a.id in corrected:
                a.velocity.x = min(a.velocity.x, self.agents[i - 1].velocity.x)
            a.position.x = positions[a.id]

        # People who were served speed up and leave the screen
        for a in list(self.leaving):
            a.velocity.x = min(a.max_speed, a.velocity.x + a.max_speed * dt / 0.5)
            a.position.x += a.velocity.x * dt
            if a.position.x >= EXIT_THRESHOLD_X:
                self.leaving.remove(a)

    def visible(self):
        return self.agents + self.leaving

    def done(self):
        return not self.agents and not self.leaving


def speed_color(agent):
    """White when stopped, green at preferred speed, so the waves are visible."""
    r = max(0.0, min(1.0, agent.velocity.length() / max(agent.max_speed, 1e-6)))
    return (int(255 * (1 - r)), int(80 + 175 * r), int(255 * (1 - r)))


def main():
    parser = argparse.ArgumentParser(description="Queue scene")
    parser.add_argument("--model", choices=["original", "following"],
                        default="following",
                        help="original: slot targets; following: Lemercier et al. 2012")
    parser.add_argument("--count", type=int, default=QUEUE_LENGTH)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    clock = pygame.time.Clock()
    pygame.display.set_caption(f"Queue ({args.model})")

    agents = build_agents(args.count)
    sim = FollowingQueue(agents) if args.model == "following" else None
    substeps = round(TIMESTEP / FOLLOW_TIMESTEP)    # 5 substeps per frame
    paused, running = False, True

    while running:
        clock.tick(60)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                paused = not paused

        if not paused:
            if sim is not None:
                for _ in range(substeps):
                    if not sim.done():
                        sim.step()
            elif agents:
                update_queue(agents)

        screen.fill((30, 30, 30))
        if sim is not None:   # draw the counter
            pygame.draw.line(screen, (200, 200, 200),
                             (COUNTER_X + 6, QUEUE_Y - 12), (COUNTER_X + 6, QUEUE_Y + 12), 2)
        for agent in (sim.visible() if sim is not None else agents):
            color = speed_color(agent) if sim is not None else (0, 255, 0)
            pygame.draw.circle(screen, color,
                               (int(agent.position.x), int(agent.position.y)),
                               int(agent.radius))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
