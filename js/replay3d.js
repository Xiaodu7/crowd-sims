// 3D replay viewer for behavioral-cloning results.
// Reads the same data/replays/*.json files as replay.html and shows the
// learned agents as procedurally generated passers-by (see people.js).

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  buildTracks, samplePosition, sampleVelocity, inferSeats, sceneBounds, toWorld, departureFrame, seatsFromLayout
} from './replay3d-data.js';
import { createPerson, seededRandom, SEAT_DEPTH_OFFSET } from './people.js';
import { loadSoldier, createSoldier } from './soldier.js';
import { loadMixamo, createMixamoPerson } from './mixamo.js';
import { loadRocketbox, createRocketboxPerson } from './rocketbox.js';

// ---------- tunable constants ----------
const MOVING_THRESHOLD = 0.4;   // world units per second; slower = standing still
const TURN_RATE = 8;            // how quickly people rotate toward where they walk
const WALL_HEIGHT = 4;
const SIM_TIMESTEP = 0.05;      // seconds per simulation step (imitation/scenes/*.py)
const STAND_UP_SECONDS = 1.6;   // simulated seconds it takes to get out of a seat
const WAIT_STANDING_MIN = 1;    // after standing, wait this long (random range,
const WAIT_STANDING_MAX = 5;    // simulated seconds) before walking off

// ---------- DOM ----------
const $ = (id) => document.getElementById(id);
const sceneSelect = $('scene');
const layoutControl = $('layout-control');
const layoutSelect = $('layout');
const countSelect = $('count');
const characterSelect = $('character');
const playButton = $('play');
const restartButton = $('restart');
const speedSelect = $('speed');
const timeline = $('timeline');
const statusText = $('status');
const params = new URLSearchParams(window.location.search);

// ---------- renderer, scene, camera ----------
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xdfe5ec);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.5, 2000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI / 2 - 0.05;

scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.bias = -0.0005;
scene.add(sun, sun.target);

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// Everything that belongs to one loaded replay lives in this group.
let environment = new THREE.Group();
scene.add(environment);

// ---------- replay state ----------
let catalog = [];
let replay = null;
let tracks = null;
let people = [];        // per agent: { person, heading, walkWeight, standStart, standEnd }
let framePosition = 0;  // fractional replay frame; negative = pre-roll before frame 0
let preRoll = 0;        // frames of pre-roll so early leavers can stand up first
let playing = false;
let activeLoad = 0;

function layoutName(layout) { return layout.split('x').join('–'); }

// ---------- environment ----------
const wallMaterial = new THREE.MeshStandardMaterial({ color: 0xf4f1ea, roughness: 0.6 });
const floorMaterial = new THREE.MeshStandardMaterial({ color: 0xc3c9d1, roughness: 0.95 });
const cabinFloorMaterial = new THREE.MeshStandardMaterial({ color: 0x9aa3ae, roughness: 0.95 });
const carpetMaterial = new THREE.MeshStandardMaterial({ color: 0x41557a, roughness: 1 });
const seatMaterial = new THREE.MeshStandardMaterial({ color: 0x24324d, roughness: 0.7 });
const seatFrameMaterial = new THREE.MeshStandardMaterial({ color: 0x6b7280, roughness: 0.5, metalness: 0.4 });

function addInstanced(geometry, material, transforms) {
  const mesh = new THREE.InstancedMesh(geometry, material, transforms.length);
  const matrix = new THREE.Matrix4();
  transforms.forEach(([x, y, z], i) => mesh.setMatrixAt(i, matrix.makeTranslation(x, y, z)));
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  environment.add(mesh);
}

function buildEnvironment(bounds) {
  scene.remove(environment);
  environment.traverse((child) => { if (child.geometry) child.geometry.dispose(); });
  environment = new THREE.Group();
  scene.add(environment);

  const cx = (bounds.minX + bounds.maxX) / 2;
  const cz = (bounds.minZ + bounds.maxZ) / 2;
  const span = Math.max(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ, 20);

  const ground = new THREE.Mesh(new THREE.PlaneGeometry(span * 4, span * 4), floorMaterial);
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(cx, 0, cz);
  ground.receiveShadow = true;
  environment.add(ground);

  if (replay.walls?.length) {
    const cabin = new THREE.Mesh(
      new THREE.PlaneGeometry(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ), cabinFloorMaterial);
    cabin.rotation.x = -Math.PI / 2;
    cabin.position.set(cx, 0.01, cz);
    cabin.receiveShadow = true;
    environment.add(cabin);
  }

  for (const [x, y, w, h] of replay.walls ?? []) {
    const [x0, z0] = toWorld(replay, x, y);
    const [x1, z1] = toWorld(replay, x + w, y + h);
    const wall = new THREE.Mesh(
      new THREE.BoxGeometry(Math.max(x1 - x0, 0.4), WALL_HEIGHT, Math.max(z1 - z0, 0.4)), wallMaterial);
    wall.position.set((x0 + x1) / 2, WALL_HEIGHT / 2, (z0 + z1) / 2);
    wall.castShadow = true;
    wall.receiveShadow = true;
    environment.add(wall);
  }

  if (replay.scene === 'airplane') {
    //use the exact layout when the replay records it; older replays without a
    //layout field fall back to guessing seats from where passengers starts.
    const { seats, rows, aisles, seatPitch } = (replay.layout && seatsFromLayout(replay.layout)) || inferSeats(replay, tracks);
    // Seats face +z (toward the exit). The seat sits behind the spot where the
    // passenger stands, so a seated person's hips are SEAT_DEPTH_OFFSET back.
    const width = seatPitch * 0.85;
    addInstanced(new THREE.BoxGeometry(width, 0.5, 2.0), seatMaterial,
      seats.map(([x, z]) => [x, 1.25, z - SEAT_DEPTH_OFFSET]));        // cushion (top at 1.5)
    addInstanced(new THREE.BoxGeometry(width, 3.1, 0.5), seatMaterial,
      seats.map(([x, z]) => [x, 3.05, z - SEAT_DEPTH_OFFSET - 0.8]));  // back rest
    addInstanced(new THREE.BoxGeometry(width * 0.5, 1.0, 1.4), seatFrameMaterial,
      seats.map(([x, z]) => [x, 0.5, z - SEAT_DEPTH_OFFSET]));         // pedestal
    const aisleStart = rows[0] - 4;
    const aisleEnd = bounds.maxZ;
    for (const x of aisles) {
      const carpet = new THREE.Mesh(new THREE.PlaneGeometry(3.2, aisleEnd - aisleStart), carpetMaterial);
      carpet.rotation.x = -Math.PI / 2;
      carpet.position.set(x, 0.02, (aisleStart + aisleEnd) / 2);
      carpet.receiveShadow = true;
      environment.add(carpet);
    }
  }

  // Fit the shadow camera to the scene.
  const half = span * 0.75;
  Object.assign(sun.shadow.camera, { left: -half, right: half, top: half, bottom: -half, near: 1, far: span * 4 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.position.set(cx + span * 0.4, span * 1.2, cz + span * 0.3);
  sun.target.position.set(cx, 0, cz);

  setView('overview', bounds);
}

let lastBounds = null;
function setView(name, bounds = lastBounds) {
  if (!bounds) return;
  lastBounds = bounds;
  const cx = (bounds.minX + bounds.maxX) / 2;
  const cz = (bounds.minZ + bounds.maxZ) / 2;
  const span = Math.max(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ, 20);
  controls.target.set(cx, 0, cz);
  if (name === 'top') {
    camera.position.set(cx, span * 1.25, cz + 0.01);
  } else {
    // Behind and above the back of the cabin, looking toward the exit.
    camera.position.set(cx - span * 0.35, span * 0.55, bounds.minZ - span * 0.35);
  }
  controls.update();
}

// ---------- people ----------
// Which character to use: 'people' (procedural passers-by, people.js),
// 'mixamo' (your local Mixamo files, mixamo.js) or 'soldier' (downloaded
// model, soldier.js). Falls back to people if the files cannot be loaded.
async function chooseCharacter() {
    if (characterSelect.value === 'rocketbox') {
    const ok = await loadRocketbox((text) => { statusText.dataset.note = text; });
    statusText.dataset.note = ok ? '' : 'Rocketbox files could not be loaded (see the console, F12); showing passers-by.';
    if (ok) return (id) => createRocketboxPerson(id);
    characterSelect.value = 'people';
  }
  if (characterSelect.value === 'mixamo') {
    const ok = await loadMixamo((text) => { statusText.dataset.note = text; });
    statusText.dataset.note = ok ? '' : 'Mixamo files could not be loaded (see the console, F12); showing passers-by.';
    if (ok) return (id) => createMixamoPerson(id);
    characterSelect.value = 'people';
  }
  if (characterSelect.value === 'soldier') {
    statusText.dataset.note = 'Downloading the soldier model…';
    const ok = await loadSoldier();
    statusText.dataset.note = ok ? '' : 'Soldier model could not be downloaded; showing passers-by.';
    if (ok) return () => createSoldier();
    characterSelect.value = 'people';
  }
  return (id) => createPerson(id);
}

async function buildPeople() {
  const makeCharacter = await chooseCharacter();
  for (const p of people) environment.remove(p.person.root);
  people = [];

  // Only airplane passengers start seated; other scenes start standing.
  const seated = replay.scene === 'airplane';
  const secondsPerFrame = (replay.frame_stride ?? 1) * SIM_TIMESTEP;
  const standFrames = STAND_UP_SECONDS / secondsPerFrame;
  const rng = seededRandom(1234);
  preRoll = 0;

  for (let a = 0; a < tracks.agentCount; a++) {
    const person = makeCharacter(tracks.ids[a]);
    environment.add(person.root);
    let standStart = -Infinity;
    let standEnd = -Infinity;
    if (seated) {
      // Stand up, wait a little, then walk off exactly when the data says so.
      const wait = (WAIT_STANDING_MIN + rng() * (WAIT_STANDING_MAX - WAIT_STANDING_MIN)) / secondsPerFrame;
      standEnd = departureFrame(tracks, a) - wait;
      standStart = standEnd - standFrames;
      preRoll = Math.max(preRoll, -standStart);
    }
    people.push({ person, heading: 0, walkWeight: 0, standStart, standEnd });
  }
  preRoll = Math.ceil(preRoll);
  timeline.min = -preRoll;
}

// How seated a person is at the current frame: 1 = seated, 0 = standing.
function sitAmount(p) {
  if (framePosition <= p.standStart) return 1;
  if (framePosition >= p.standEnd) return 0;
  const t = (framePosition - p.standStart) / (p.standEnd - p.standStart);
  return 1 - t * t * (3 - 2 * t); // smoothstep: eases in and out
}

function updatePeople(dt) {
  const framesPerSecond = replay.fps * Number(speedSelect.value);
  for (let a = 0; a < people.length; a++) {
    const p = people[a];
    const position = samplePosition(tracks, a, framePosition);
    if (!position) { p.person.root.visible = false; continue; }
    p.person.root.visible = true;

    // Characters without a sitting pose (canSit false) just stand at their seat.
    const sit = p.person.canSit ? sitAmount(p) : 0;
    // Seated people sit slightly behind their standing spot, facing the exit.
    p.person.root.position.set(position[0], 0, position[1] - sit * SEAT_DEPTH_OFFSET);

    let speed = 0;
    if (sit === 0 && framePosition >= 0) {
      const [vx, vz] = sampleVelocity(tracks, a, framePosition, 2);
      speed = playing ? Math.hypot(vx, vz) * framesPerSecond : 0; // world units per real second
      if (Math.hypot(vx, vz) > 0.02) {
        const target = Math.atan2(vx, vz);
        const diff = Math.atan2(Math.sin(target - p.heading), Math.cos(target - p.heading));
        p.heading += diff * Math.min(1, TURN_RATE * dt);
      }
    } else if (framePosition < p.standEnd) {
      p.heading = 0; // facing the front of the plane until getting up
    }
    p.person.root.rotation.y = p.heading;

    const targetWalk = speed > MOVING_THRESHOLD ? 1 : 0;
    p.walkWeight += (targetWalk - p.walkWeight) * Math.min(1, 6 * dt);
    p.person.update(playing ? dt : 0, sit, p.walkWeight, speed);
  }
}

// ---------- loading ----------
function selectedEntry() {
  const count = Number(countSelect.value);
  return catalog.find((entry) => entry.scene === sceneSelect.value && entry.count === count &&
    (entry.scene !== 'airplane' || entry.layout === layoutSelect.value));
}

function fillSelect(select, values, label = (v) => v) {
  select.replaceChildren(...values.map((value) => {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = label(value);
    return option;
  }));
}

function populateLayouts(requested) {
  layoutControl.hidden = sceneSelect.value !== 'airplane';
  const layouts = [...new Set(catalog.filter((e) => e.scene === sceneSelect.value && e.layout).map((e) => e.layout))]
    .sort((p, q) => p.localeCompare(q, undefined, { numeric: true }));
  fillSelect(layoutSelect, layouts, (l) => layoutName(l) + (l.split('x').length === 3 ? ' (two aisles)' : ''));
  if (layouts.length) {
    layoutSelect.value = layouts.includes(requested) ? requested : layouts.includes('3x3') ? '3x3' : layouts[0];
  }
}

function populateCounts(requested) {
  const counts = catalog.filter((e) => e.scene === sceneSelect.value &&
    (sceneSelect.value !== 'airplane' || e.layout === layoutSelect.value))
    .map((e) => e.count).sort((p, q) => p - q);
  fillSelect(countSelect, counts);
  countSelect.value = String(counts.includes(requested) ? requested : counts.at(-1));
}

async function loadReplay(entry) {
  const loadId = ++activeLoad;
  playing = false;
  if (!entry) { statusText.textContent = 'No replay is available for this selection.'; return; }
  statusText.textContent = `Loading ${entry.file}…`;
  const url = new URL(window.location);
  url.searchParams.set('scene', entry.scene);
  url.searchParams.set('count', entry.count);
  if (entry.layout) url.searchParams.set('layout', entry.layout); else url.searchParams.delete('layout');
  history.replaceState(null, '', url);
  try {
    const response = await fetch(`../data/replays/${entry.file}`, { cache: 'no-cache' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const loaded = await response.json();
    if (loadId !== activeLoad) return;
    if (!Array.isArray(loaded.frames) || !loaded.frames.length) throw new Error('replay has no frames');
    replay = { fps: 12, width: 600, height: 600, ...loaded };
    tracks = buildTracks(replay);
    timeline.max = tracks.frameCount - 1;
    buildEnvironment(sceneBounds(replay, tracks));
    await buildPeople();
    if (loadId !== activeLoad) return;
    framePosition = -preRoll;
    playing = true;
    playButton.textContent = 'Pause';
  } catch (error) {
    console.error(error);
    statusText.textContent = 'Could not load this replay. Is python server.py running?';
  }
}

async function loadCatalog() {
  try {
    const response = await fetch('../data/replays/manifest.json', { cache: 'no-cache' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const manifest = await response.json();
    catalog = manifest.replays.map((e) => ({ ...e, layout: e.scene === 'airplane' ? e.layout ?? '3x3' : null }));
    const scenes = [...new Set(catalog.map((e) => e.scene))].sort();
    fillSelect(sceneSelect, scenes, (s) => s[0].toUpperCase() + s.slice(1));
    sceneSelect.value = scenes.includes(params.get('scene')) ? params.get('scene') : scenes[0];
    populateLayouts(params.get('layout'));
    populateCounts(Number(params.get('count')));
    if (['soldier', 'mixamo', 'rocketbox'].includes(params.get('character'))) characterSelect.value = params.get('character');
    await loadReplay(selectedEntry());
  } catch (error) {
    console.error(error);
    statusText.textContent = 'No replays found. Run python server.py from the project folder.';
  }
}

// ---------- controls ----------
sceneSelect.addEventListener('change', () => { populateLayouts(); populateCounts(); loadReplay(selectedEntry()); });
layoutSelect.addEventListener('change', () => { populateCounts(Number(countSelect.value)); loadReplay(selectedEntry()); });
countSelect.addEventListener('change', () => loadReplay(selectedEntry()));
// Switching character keeps the current playback position.
characterSelect.addEventListener('change', () => { if (tracks) buildPeople(); });
playButton.addEventListener('click', () => {
  if (!tracks) return;
  if (framePosition >= tracks.frameCount - 1) framePosition = -preRoll;
  playing = !playing;
  playButton.textContent = playing ? 'Pause' : 'Play';
});
restartButton.addEventListener('click', () => {
  framePosition = -preRoll; playing = true; playButton.textContent = 'Pause';
});
timeline.addEventListener('input', () => { framePosition = Number(timeline.value); });
$('view-overview').addEventListener('click', () => setView('overview'));
$('view-top').addEventListener('click', () => setView('top'));

// ---------- main loop ----------
const clock = new THREE.Clock();
function animate() {
  const dt = Math.min(clock.getDelta(), 0.1);
  if (tracks) {
    if (playing) {
      framePosition += dt * replay.fps * Number(speedSelect.value);
      if (framePosition >= tracks.frameCount - 1) {
        framePosition = tracks.frameCount - 1;
        playing = false;
        playButton.textContent = 'Play';
      }
      timeline.value = Math.floor(framePosition);
    }
    updatePeople(dt);
    const frame = Math.max(0, Math.floor(framePosition));
    const remaining = replay.frames[frame]?.length ?? 0;
    statusText.textContent =
      `${replay.scene}${replay.layout ? ` · ${layoutName(replay.layout)} seating` : ''} · ` +
      `${replay.agent_count ?? tracks.agentCount} agents · ${remaining} remaining · ` +
      (framePosition < 0 ? 'getting ready' : `frame ${frame + 1}/${tracks.frameCount}`) +
      (statusText.dataset.note ? ` · ${statusText.dataset.note}` : '');
  }
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}

loadCatalog();
animate();
