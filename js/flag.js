// One network, several settings: the user sets the flag, people react at once.
// The network and the queue are in flag-sim.js, this file only draws them.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { setupRenderer, setupBackground, addStage, addLights, showFps } from './theme.js';
import { FlagNetwork, FlagQueue, makePeople } from './flag-sim.js';
import { createPerson, seededRandom } from './people.js';
import { loadRocketbox, createRocketboxPerson } from './rocketbox.js';
import { loadMixamo, createMixamoPerson } from './mixamo.js';
import { loadSoldier, createSoldier } from './soldier.js';

const UNITS = 6 / 1.8;         // world units per metre: the characters are 6 units = 1.8 m tall
const COUNT = 10;
const SPACING = 1.2;           // metres between people at the start
const LANE = 2.6;              // metres between two lines
const NAMES = { queue: 'Queue', airplane: 'Airplane', oval: 'Real people (oval)' };
const PAUSE_AT_END = 3;        // seconds until it starts again

const $ = (id) => document.getElementById(id);
const flagSelect = $('flag');
const playButton = $('play');
const speedSelect = $('speed');

const renderer = new THREE.WebGLRenderer({ antialias: true });
setupRenderer(renderer);
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.append(renderer.domElement);
const scene = new THREE.Scene();
const length = COUNT * SPACING * UNITS;
const LABEL = 15;              // width of the text to the right of the counter
const LABEL_X = 7;             // where the text starts
const middle = (LABEL_X + LABEL - length) / 2 + 1;
setupBackground(scene, 300);
addStage(scene, { cx: middle, size: 300 });
addLights(scene, { cx: middle, span: length + 20 });
showFps();
const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 1, 2000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI / 2 - 0.05;

function setView() {
  // From the side, far enough away to see the whole line, also in a narrow window.
  const far = Math.max(40, 1.15 * (length + LABEL_X + LABEL) / camera.aspect / (2 * Math.tan(Math.PI / 8)));
  controls.target.set(middle, 0, -3);
  camera.position.set(middle, far * 0.62, far * 0.85);
  controls.update();
}
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

let network = null;
let makeCharacter = createPerson;
let lanes = [];                // { queue, z, group, characters, draw, shown }
let playing = true;
let unused = 0;                // simulated seconds that are not done yet
let ended = 0;

const deskMaterial = new THREE.MeshStandardMaterial({ color: 0x8a6a4a, roughness: 0.7 });

// Text on the floor next to the counter.
function floorText(group, x, z) {
  const canvas = document.createElement('canvas');
  canvas.width = 640;
  canvas.height = 200;
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(LABEL, LABEL * 200 / 640),
    new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false, toneMapped: false }));
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.set(x, 0.1, z);
  group.add(mesh);
  return (title, below) => {
    const pen = canvas.getContext('2d');
    pen.clearRect(0, 0, 640, 200);
    pen.fillStyle = '#fff';
    pen.font = '600 64px system-ui, sans-serif';
    pen.fillText(title, 10, 80, 620);
    pen.font = '50px system-ui, sans-serif';
    pen.fillStyle = '#c8ccd2';
    pen.fillText(below, 10, 160, 620);
    map.needsUpdate = true;
  };
}

function start() {
  for (const { group } of lanes) {
    scene.remove(group);
    group.traverse((o) => { if (o.material?.map?.isCanvasTexture) o.material.map.dispose(); });
  }
  const { settings } = network.data;
  const flags = flagSelect.value === 'all' ? settings : [flagSelect.value];
  lanes = flags.map((setting, k) => {
    const people = makePeople(COUNT, seededRandom(1));
    const z = (k - (flags.length - 1) / 2) * LANE * UNITS;
    const group = new THREE.Group();
    const desk = new THREE.Mesh(new THREE.BoxGeometry(1.6 * UNITS, 1.05 * UNITS, 0.5 * UNITS), deskMaterial);
    desk.position.set(0, 0.525 * UNITS, z - 0.85 * UNITS);
    desk.castShadow = desk.receiveShadow = true;
    group.add(desk);
    const draw = floorText(group, LABEL_X + LABEL / 2, z);
    const characters = people.map((p) => {
      const person = makeCharacter(p.id);
      group.add(person.root);
      return { person, heading: Math.PI / 2, walk: 0 };
    });
    scene.add(group);
    return { queue: new FlagQueue(network, setting, people, SPACING), z, group, characters, draw, shown: '' };
  });
  unused = ended = 0;
}

function draw(dt) {
  for (const lane of lanes) {
    const { queue, characters } = lane;
    const here = new Map([...queue.line, ...queue.leaving].map((p) => [p.id, p]));
    characters.forEach((c, id) => {
      const p = here.get(id);
      c.person.root.visible = Boolean(p);
      if (!p) return;
      // The simulation has 20 steps per second; go on smoothly between two steps.
      const next = p.x + p.v * unused;
      c.person.root.position.set((p === queue.line[0] ? Math.min(0, next) : next) * UNITS, 0, lane.z);
      const served = p === queue.line[0] && p.v < 0.05 && p.x > -0.1;
      const target = served ? Math.PI : Math.PI / 2;         // look at the counter
      c.heading += (target - c.heading) * Math.min(1, 6 * dt);
      c.person.root.rotation.y = c.heading;
      const speed = playing ? p.v * UNITS * Number(speedSelect.value) : 0;
      c.walk += ((speed > 0.25 ? 1 : 0) - c.walk) * Math.min(1, 6 * dt);
      c.person.update(playing ? dt : 0, 0, c.walk, speed, 0);
    });
    const gap = queue.meanGap();
    const text = gap ? `gap ${gap.toFixed(1)} m` : '';
    if (text + queue.setting !== lane.shown) {
      lane.shown = text + queue.setting;
      lane.draw(`Flag: ${NAMES[queue.setting] ?? queue.setting}`, text);
    }
  }
}

flagSelect.addEventListener('change', () => {
  // One line stays one line: only the flag changes, while people are walking.
  if (lanes.length === 1 && flagSelect.value !== 'all') lanes[0].queue.setting = flagSelect.value;
  else start();
});
$('restart').addEventListener('click', start);
playButton.addEventListener('click', () => {
  playing = !playing;
  playButton.textContent = playing ? 'Pause' : 'Play';
});

const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1);
  if (playing) {
    unused += dt * Number(speedSelect.value);
    const step = network.data.timestep;
    while (unused >= step) {
      for (const { queue } of lanes) if (!queue.done) queue.step();
      unused -= step;
    }
    if (lanes.every(({ queue }) => queue.done) && (ended += dt) > PAUSE_AT_END) start();
  }
  draw(dt);
  controls.update();
  renderer.render(scene, camera);
}

async function main() {
  const response = await fetch('../data/networks/settings.json');
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  network = new FlagNetwork(await response.json());
  const params = new URLSearchParams(window.location.search);
  const loaders = {
    rocketbox: [loadRocketbox, createRocketboxPerson],
    mixamo: [loadMixamo, createMixamoPerson],
    soldier: [loadSoldier, createSoldier],
  };
  const chosen = loaders[params.get('character') ?? 'rocketbox'];
  $('status').textContent = 'Loading people…';
  if (chosen && await chosen[0](() => {})) makeCharacter = chosen[1];
  const flag = params.get('flag');
  if ([...flagSelect.options].some((o) => o.value === flag)) flagSelect.value = flag;
  setView();
  start();
  $('status').textContent = 'One network, running live in this page. Same people, only the flag is different. ' +
    'A rule brings the first person to the counter.';
  animate();
}
main().catch((error) => {
  console.error(error);
  $('status').textContent = `Could not start: ${error.message}`;
});
