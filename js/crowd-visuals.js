// Characters for the live, rule-based scenes (room, museum, subway, ...).
//
// Those scenes compute every agent's position each frame and move a green
// cylinder there. One call after the agents exist swaps the cylinders for the
// same characters the 3D replay viewer uses:
//
//   enableCharacters(scene, agents);
//
// The scene's own code is not changed: it keeps moving agent.position and its
// cylinder (now hidden). This module follows agent.position every frame, turns
// each person toward agent.velocity and sets the walk speed from how far the
// agent actually moved. A small menu (top right) switches the character type;
// ?character=people (or rocketbox, mixamo, soldier, cylinders) preselects it.

import * as THREE from 'three';
import { createPerson } from './people.js';
import { loadRocketbox, createRocketboxPerson } from './rocketbox.js';
import { loadMixamo, createMixamoPerson } from './mixamo.js';
import { loadSoldier, createSoldier } from './soldier.js';

const OPTIONS = [
  ['rocketbox', 'Rocketbox characters'],
  ['people', 'Passers-by'],
  ['mixamo', 'Mixamo (local files)'],
  ['soldier', 'Soldier'],
  ['cylinders', 'Cylinders (original)'],
];
const TURN_RATE = 8;          // how quickly people rotate toward where they walk
const MOVING_THRESHOLD = 0.4; // world units per second; slower = standing still
const TELEPORT = 3;           // a jump longer than this in one frame is a respawn, not walking

// Returns a function that makes one character for an agent id, or null for
// the original cylinders. Falls back to passers-by if files cannot be loaded.
async function characterFactory(kind, report) {
  if (kind === 'cylinders') return null;
  const loaders = {
    rocketbox: [loadRocketbox, createRocketboxPerson],
    mixamo: [loadMixamo, createMixamoPerson],
    soldier: [loadSoldier, createSoldier],
  };
  if (loaders[kind]) {
    const [load, create] = loaders[kind];
    if (await load(report)) return create;
    report(`${kind} could not be loaded (see the console, F12); showing passers-by.`);
  }
  return createPerson;
}

function createMenu(initial) {
  const panel = document.createElement('div');
  panel.style.cssText = 'position:absolute;top:10px;right:10px;z-index:20;padding:6px 10px;' +
    'border-radius:8px;background:rgba(255,255,255,0.88);font:14px system-ui,sans-serif;color:#222';
  const label = document.createElement('label');
  label.textContent = 'People ';
  const select = document.createElement('select');
  for (const [value, text] of OPTIONS) select.add(new Option(text, value));
  select.value = OPTIONS.some(([value]) => value === initial) ? initial : 'rocketbox';
  const status = document.createElement('div');
  status.style.cssText = 'font-size:12px;color:#555;max-width:260px';
  label.append(select);
  panel.append(label, status);
  // Inside the lab page (index.html) the top bar chooses the people: show only
  // the loading status here.
  if (window.self !== window.top) {
    label.hidden = true;
    panel.style.background = 'transparent';
    status.style.color = '#c8ccd2';
  }
  document.body.append(panel);
  return { select, status };
}

export function enableCharacters(scene, agents) {
  const params = new URLSearchParams(window.location.search);
  const { select, status } = createMenu(params.get('character'));
  let visuals = [];   // per agent: { agent, person, heading, walk, last }
  let request = 0;    // ignores an older switch that finishes loading late

  async function apply(kind) {
    const id = ++request;
    let failed = false;
    status.textContent = 'Loading…';
    const make = await characterFactory(kind, (text) => {
      status.textContent = text;
      if (text.includes('could not')) failed = true;
    });
    if (id !== request) return;

    for (const v of visuals) scene.remove(v.person.root);
    visuals = [];
    for (const agent of agents) {
      const cylinder = agent.getData('agent');
      if (cylinder) cylinder.visible = !make; // hide it, but leave it for the scene's code
      if (!make) continue;
      const person = make(agent.id);
      scene.add(person.root);
      visuals.push({ agent, person, heading: 0, walk: 0, last: agent.position.clone() });
    }
    if (!failed) status.textContent = '';

    const url = new URL(window.location);
    url.searchParams.set('character', kind);
    history.replaceState(null, '', url);
  }

  select.addEventListener('change', () => apply(select.value));
  apply(select.value);

  const clock = new THREE.Clock();
  function follow() {
    requestAnimationFrame(follow);
    const dt = Math.min(clock.getDelta(), 0.1);
    for (const v of visuals) {
      const p = v.agent.position;
      const moved = Math.hypot(p.x - v.last.x, p.z - v.last.z);
      const speed = dt > 0 && moved < TELEPORT ? moved / dt : 0; // world units per real second
      v.last.copy(p);
      v.person.root.position.set(p.x, 0, p.z); // agents are stored 2 units up (cylinder centre)

      const velocity = v.agent.velocity;
      if (Math.hypot(velocity.x, velocity.z) > 0.05) {
        const target = Math.atan2(velocity.x, velocity.z);
        const diff = Math.atan2(Math.sin(target - v.heading), Math.cos(target - v.heading));
        v.heading += diff * Math.min(1, TURN_RATE * dt);
      }
      v.person.root.rotation.y = v.heading;

      v.walk += ((speed > MOVING_THRESHOLD ? 1 : 0) - v.walk) * Math.min(1, 6 * dt);
      v.person.update(dt, 0, v.walk, speed);
    }
  }
  follow();
}
