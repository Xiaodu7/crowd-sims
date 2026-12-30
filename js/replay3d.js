// 3D replay viewer for behavioral-cloning results.
// Reads the same data/replays/*.json files as replay.html and shows the
// learned agents as procedurally generated passers-by (see people.js).

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { setupRenderer, setupBackground, addStage, addLights, fitSun, showFps } from './theme.js';
import {
  buildTracks, samplePosition, sampleVelocity, inferSeats, sceneBounds, toWorld, PX_PER_UNIT, departureFrame, seatsFromLayout,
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
// Inside the lab page (index.html) the top bar chooses the people, so hide this one.
if (window.self !== window.top) characterSelect.closest('label').hidden = true;
const playButton = $('play');
const restartButton = $('restart');
const speedSelect = $('speed');
const timeline = $('timeline');
const statusText = $('status');

// Made here and not in the page, so an older page in the browser cache still works.
const doorButton = $('view-door') ?? document.createElement('button');
doorButton.id = 'view-door';
doorButton.type = 'button';
doorButton.textContent = 'Door view';
doorButton.hidden = true;
$('view-top').after(doorButton);
const params = new URLSearchParams(window.location.search);

// Credit for the Juelich data. CC BY 4.0 asks for the source, the licence and the changes.
const credit = document.createElement('p');
credit.id = 'credit';
credit.hidden = true;
credit.style.cssText = 'position:fixed;right:70px;bottom:12px;max-width:calc(100vw - 430px);margin:0;padding:0.35rem 0.7rem;' +
  'border-radius:8px;background:rgba(255,255,255,0.85);color:#333;font-size:13px';
credit.innerHTML = 'Real people: ' +
  '<a href="https://doi.org/10.34735/ped.2021.5" target="_blank" rel="noopener">Paetzke et al., Forschungszentrum Jülich</a>, ' +
  '<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>. ' +
  'Changed: positions smoothed, 100 s, 20 frames per second.<span id="credit-video"> Video cut out, straightened, brighter, no sound.</span>';
document.body.append(credit);

// ---------- renderer, scene, camera ----------
// Colours, floor, lights and the frame-rate label come from theme.js,
// the same as in every live scene.
const renderer = new THREE.WebGLRenderer({ antialias: true });
setupRenderer(renderer);
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
showFps();

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 1, 2000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI / 2 - 0.05;

const sun = addLights(scene);

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// Everything that belongs to one loaded replay lives in this group.
let train = null;       // { group, panels } when the replay has a moving train
let belts = [];         // moving belts, when the replay has them
let ovals = [];         // ovals on the floor, when the replay has them
let film = null;        // { video, url, floor } when the replay has the original video
let cabinDoor = null;   // { panel, x, z, length } when the airplane has a door that opens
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
const cabinFloorMaterial = new THREE.MeshStandardMaterial({ color: 0x9aa3ae, roughness: 0.95 });
const carpetMaterial = new THREE.MeshStandardMaterial({ color: 0x41557a, roughness: 1 });
const seatMaterial = new THREE.MeshStandardMaterial({ color: 0x24324d, roughness: 0.7 });
const counterMaterial = new THREE.MeshStandardMaterial({ color: 0x8a6a4a, roughness: 0.7 });
const doorMaterial = new THREE.MeshStandardMaterial({ color: 0xc8553d, roughness: 0.5 });
const seatFrameMaterial = new THREE.MeshStandardMaterial({ color: 0x6b7280, roughness: 0.5, metalness: 0.4 });

function addInstanced(geometry, material, transforms) {
  const mesh = new THREE.InstancedMesh(geometry, material, transforms.length);
  const matrix = new THREE.Matrix4();
  transforms.forEach(([x, y, z], i) => mesh.setMatrixAt(i, matrix.makeTranslation(x, y, z)));
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  environment.add(mesh);
}

// Floor and sliding doors of a moving train. Returns the door panels.
function buildTrainParts(group) {
  const box = new THREE.Box2();
  for (const [x, y, w, h] of replay.walls) {
    box.expandByPoint(new THREE.Vector2(...toWorld(replay, x, y)));
    box.expandByPoint(new THREE.Vector2(...toWorld(replay, x + w, y + h)));
  }
  const size = box.getSize(new THREE.Vector2());
  const center = box.getCenter(new THREE.Vector2());
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(size.x, size.y), carpetMaterial);
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(center.x, 0.1, center.y);
  floor.receiveShadow = true;
  group.add(floor);

  return replay.train.doors.map(([x, y, w, h], i) => {
    const [x0, z0] = toWorld(replay, x, y);
    const [x1, z1] = toWorld(replay, x + w, y + h);
    const panel = new THREE.Mesh(
      new THREE.BoxGeometry(x1 - x0, WALL_HEIGHT * 0.95, z1 - z0), doorMaterial);
    panel.position.set((x0 + x1) / 2, WALL_HEIGHT * 0.475, (z0 + z1) / 2);
    panel.castShadow = true;
    group.add(panel);
    // Panels come in pairs; the first slides one way, the second the other.
    return { panel, closedZ: panel.position.z, slide: (z1 - z0) * (i % 2 === 0 ? -1 : 1) };
  });
}

// Value of a per-frame list at a fractional frame.
function sampleList(list, frame) {
  const f = Math.max(0, Math.min(frame, list.length - 1));
  const i = Math.floor(f);
  const next = list[Math.min(i + 1, list.length - 1)];
  return list[i] + (next - list[i]) * (f - i);
}

function updateTrain() {
  if (!train) return;
  train.group.position.z = sampleList(replay.train.offsets, framePosition) / PX_PER_UNIT;
  const open = sampleList(replay.train.openings, framePosition);
  for (const { panel, closedZ, slide } of train.panels) panel.position.z = closedZ + open * slide;
}

// Airplane door: it moves out a little and then slides along the outside of the
// cabin. replay.door = { rect: [x, y, w, h], open: [first frame, last frame] }
const DOOR_OUT = 1.3;
function buildCabinDoor() {
  const [x, y, w, h] = replay.door.rect;
  const [x0, z0] = toWorld(replay, x, y);
  const [x1, z1] = toWorld(replay, x + w, y + h);
  const panel = new THREE.Mesh(
    new THREE.BoxGeometry(Math.max(x1 - x0, 0.4) * 0.8, WALL_HEIGHT * 0.95, z1 - z0), doorMaterial);
  panel.castShadow = true;
  environment.add(panel);
  return { panel, x: (x0 + x1) / 2, z: (z0 + z1) / 2, length: z1 - z0 };
}

function updateCabinDoor() {
  if (!cabinDoor) return;
  const [first, last] = replay.door.open;
  const t = Math.max(0, Math.min(1, (framePosition - first) / (last - first)));
  const out = Math.min(1, t / 0.3);                   // first 30%: move out
  const along = Math.max(0, (t - 0.3) / 0.7);         // then slide to the side
  cabinDoor.panel.position.set(
    cabinDoor.x + DOOR_OUT * out, WALL_HEIGHT * 0.475, cabinDoor.z - cabinDoor.length * along);
}

// Text for the status line, for example "door opens in 12 s".
function doorText() {
  if (!replay.door) return '';
  const [first, last] = replay.door.open;
  if (framePosition >= last) return ' · door open';
  if (framePosition >= first) return ' · door opening';
  return ` · door opens in ${Math.ceil((first - framePosition) / (replay.fps ?? 20))} s`;
}

// Moving belts: a dark strip with thin lines that travel in +x.
const beltMaterial = new THREE.MeshStandardMaterial({ color: 0x3b3f46, roughness: 0.9 });
const beltLineMaterial = new THREE.MeshStandardMaterial({ color: 0x8b929c, roughness: 0.9 });
const BELT_LINE_GAP = 2;        // world units between two lines

function buildBelts() {
  return replay.belts.rects.map(([x, y, w, h]) => {
    const [x0, z0] = toWorld(replay, x, y);
    const [x1, z1] = toWorld(replay, x + w, y + h);
    const strip = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0, z1 - z0), beltMaterial);
    strip.rotation.x = -Math.PI / 2;
    strip.position.set((x0 + x1) / 2, 0.1, (z0 + z1) / 2);
    strip.receiveShadow = true;
    environment.add(strip);
    const count = Math.floor((x1 - x0) / BELT_LINE_GAP);
    const lines = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.12, 0.02, z1 - z0), beltLineMaterial, count);
    for (let i = 0; i < count; i++) {
      lines.setMatrixAt(i, new THREE.Matrix4().makeTranslation(x0 + i * BELT_LINE_GAP, 0.12, (z0 + z1) / 2));
    }
    environment.add(lines);
    return { lines, x0, x1, z0, z1 };
  });
}

function updateBelts() {
  if (!belts.length) return;
  const moved = Math.max(0, framePosition) * replay.belts.speed / PX_PER_UNIT;
  for (const { lines } of belts) lines.position.x = moved % BELT_LINE_GAP;
}

// Ovals side by side (Juelich experiment). In the middle of each one stands who
// walks there and how fast they are on average at this moment.
// replay.ovals = [{ label, center, straight, radius, width, way, ids: [first, last], speed }]
const ovalMaterial = new THREE.MeshStandardMaterial({ color: 0x566072, roughness: 1 });

function stadium(PathType, half, radius) {
  const path = new PathType();
  path.absarc(0, half, radius, 0, Math.PI, false);
  path.absarc(0, -half, radius, Math.PI, 2 * Math.PI, false);
  path.closePath();
  return path;
}

// Text that lies on the floor. draw(lines) changes it.
function floorText(x, z, size) {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  const text = new THREE.Mesh(new THREE.PlaneGeometry(size, size / 2),
    new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false, toneMapped: false }));
  text.rotation.x = -Math.PI / 2;
  text.position.set(x, 0.14, z);
  environment.add(text);
  return (title, below) => {
    const pen = canvas.getContext('2d');
    pen.clearRect(0, 0, canvas.width, canvas.height);
    pen.fillStyle = '#ffffff';
    pen.textAlign = 'center';
    pen.shadowColor = 'rgba(0, 0, 0, 0.8)';           // readable on the video too
    pen.shadowBlur = 10;
    pen.font = '600 76px system-ui, sans-serif';
    pen.fillText(title, 256, 110, 500);
    pen.font = '64px system-ui, sans-serif';
    pen.fillText(below, 256, 205, 500);
    texture.needsUpdate = true;
  };
}

function buildOvals() {
  return replay.ovals.map((info) => {
    const [x, z] = toWorld(replay, ...info.center);
    const half = info.straight / 2 / PX_PER_UNIT;
    const radius = info.radius / PX_PER_UNIT;
    const width = info.width / PX_PER_UNIT;
    const shape = stadium(THREE.Shape, half, radius + width / 2);
    shape.holes.push(stadium(THREE.Path, half, radius - width / 2));
    const floor = new THREE.Mesh(new THREE.ShapeGeometry(shape, 48), ovalMaterial);
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(x, 0.1, z);
    floor.receiveShadow = true;
    environment.add(floor);

    return { info, x, z, half, draw: floorText(x, z, 2 * radius - width - 1), shown: null };
  });
}

function updateOvals() {
  for (const oval of ovals) {
    const { info } = oval;
    const second = Math.floor(Math.max(0, framePosition) / replay.fps);
    const speed = info.speed[Math.min(second, info.speed.length - 1)].toFixed(2);
    if (speed === oval.shown) continue;
    oval.shown = speed;
    oval.draw(info.label, `${speed} m/s`);
  }
}

// Counter of a queue. replay.counter = [x, y, w, h]
const COUNTER_HEIGHT = 3.5;                           // 1.05 m
function buildCounter() {
  const [x, y, w, h] = replay.counter;
  const [x0, z0] = toWorld(replay, x, y);
  const [x1, z1] = toWorld(replay, x + w, y + h);
  const desk = new THREE.Mesh(new THREE.BoxGeometry(x1 - x0, COUNTER_HEIGHT, z1 - z0), counterMaterial);
  desk.position.set((x0 + x1) / 2, COUNTER_HEIGHT / 2, (z0 + z1) / 2);
  desk.castShadow = true;
  desk.receiveShadow = true;
  environment.add(desk);
}

// Is somebody who stands at x right in front of the counter?
function atCounter(x) {
  if (!replay.counter) return false;
  const [left, , width] = replay.counter;
  const [middle] = toWorld(replay, left + width / 2, 0);
  return Math.abs(x - middle) < 0.5;
}

// The original video lies on the floor next to the ovals, seen from above and
// at the same size. replay.video = { file, label, rect: [x, y, w, h] }
function removeFilm() {
  if (!film) return;
  film.video.pause();
  film.video.removeAttribute('src');
  film.floor.material.map.dispose();
  if (film.url) URL.revokeObjectURL(film.url);
  film = null;
}

function buildFilm() {
  const [x, y, w, h] = replay.video.rect;
  const [x0, z0] = toWorld(replay, x, y);
  const [x1, z1] = toWorld(replay, x + w, y + h);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  const map = new THREE.VideoTexture(video);
  map.colorSpace = THREE.SRGBColorSpace;
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0, z1 - z0),
    new THREE.MeshBasicMaterial({ map, toneMapped: false }));
  floor.rotation.x = -Math.PI / 2;
  floor.position.set((x0 + x1) / 2, 0.1, (z0 + z1) / 2);
  floor.visible = false;                              // until the video is here
  environment.add(floor);
  const draw = floorText((x0 + x1) / 2, (z0 + z1) / 2, 8);
  draw(replay.video.label, 'loading…');
  const mine = { video, floor, url: null };
  // Load the whole file first: python server.py cannot jump inside a video.
  fetch(`../data/${replay.video.file}`)
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.blob();
    })
    .then((blob) => {
      if (film !== mine) return;                      // another replay was chosen
      video.addEventListener('loadeddata', () => { floor.visible = true; draw(replay.video.label, ''); }, { once: true });
      video.addEventListener('seeked', () => { map.needsUpdate = true; });
      mine.url = URL.createObjectURL(blob);
      video.src = mine.url;
    })
    .catch((error) => { console.error(error); draw(replay.video.label, 'not available'); });
  return mine;
}

// Keep the video at the same moment as the people.
function updateFilm() {
  if (!film || film.video.readyState < 2) return;
  const { video } = film;
  const time = Math.max(0, Math.min(framePosition / replay.fps, video.duration - 0.05));
  video.playbackRate = Number(speedSelect.value);
  if (playing && video.paused) video.play().catch(() => { /* jumps below still work */ });
  if (!playing && !video.paused) video.pause();
  const allowed = playing ? 0.2 * Math.max(1, video.playbackRate) : 0.02;
  if (!video.seeking && Math.abs(video.currentTime - time) > allowed) video.currentTime = time;
}

// The direction of the path at (x, z). People look there, also when they stand.
function ovalHeading(id, x, z) {
  const oval = ovals.find(({ info }) => id >= info.ids[0] && id <= info.ids[1]);
  const dx = x - oval.x;
  const dz = z - oval.z;
  const fromMiddle = dz - Math.max(-oval.half, Math.min(oval.half, dz)); // 0 on the straight parts
  return Math.atan2(fromMiddle * oval.info.way, -dx * oval.info.way);
}

function buildEnvironment(bounds) {
  removeFilm();
  scene.remove(environment);
  environment.traverse((child) => { if (child.geometry) child.geometry.dispose(); });
  environment = new THREE.Group();
  scene.add(environment);
  train = null;
  belts = replay.belts ? buildBelts() : [];
  ovals = replay.ovals ? buildOvals() : [];
  film = replay.video ? buildFilm() : null;
  if (replay.counter) buildCounter();
  credit.hidden = !ovals.length;
  $('credit-video').hidden = !film;
  cabinDoor = replay.door ? buildCabinDoor() : null;
  doorButton.hidden = !cabinDoor;                     // only scenes with a door need it

  const cx = (bounds.minX + bounds.maxX) / 2;
  const cz = (bounds.minZ + bounds.maxZ) / 2;
  const span = Math.max(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ, 20);

  setupBackground(scene, span * 4);
  addStage(environment, { cx, cz, size: span * 4 });

  if (replay.walls?.length) {
    const cabin = new THREE.Mesh(
      new THREE.PlaneGeometry(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ), cabinFloorMaterial);
    cabin.rotation.x = -Math.PI / 2;
    cabin.position.set(cx, 0.05, cz); // above the shared grid
    cabin.receiveShadow = true;
    environment.add(cabin);
  }

  // With a moving train, the walls belong to the train and slide with it.
  let wallParent = environment;
  if (replay.train) {
    wallParent = new THREE.Group();
    environment.add(wallParent);
    train = { group: wallParent, panels: buildTrainParts(wallParent) };
  }

  const wallHeight = replay.wall_height ?? WALL_HEIGHT;
  for (const [x, y, w, h] of replay.walls ?? []) {
    const [x0, z0] = toWorld(replay, x, y);
    const [x1, z1] = toWorld(replay, x + w, y + h);
    const wall = new THREE.Mesh(
      new THREE.BoxGeometry(Math.max(x1 - x0, 0.4), wallHeight, Math.max(z1 - z0, 0.4)), wallMaterial);
    wall.position.set((x0 + x1) / 2, wallHeight / 2, (z0 + z1) / 2);
    wall.castShadow = true;
    wall.receiveShadow = true;
    wallParent.add(wall);
  }

  if (replay.scene.startsWith('airplane')) {
    // Use the exact layout when the replay records it; older replays without a
    // layout field fall back to guessing seats from where passengers start.
    const { seats, rows, aisles, seatPitch } =
      (replay.layout && seatsFromLayout(replay.layout)) || inferSeats(replay, tracks);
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
      carpet.position.set(x, 0.1, (aisleStart + aisleEnd) / 2);
      carpet.receiveShadow = true;
      environment.add(carpet);
    }
  }

  fitSun(sun, { cx, cz, span }); // shadows cover this replay's area

  setView('overview', bounds);
}

let lastBounds = null;
function setView(name, bounds = lastBounds) {
  if (!bounds) return;
  lastBounds = bounds;
  const cx = (bounds.minX + bounds.maxX) / 2;
  const cz = (bounds.minZ + bounds.maxZ) / 2;
  const span = Math.max(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ, 20);
  // Ovals and queues: just far enough away to see everything, also in a narrow window.
  const far = Math.max(1.6 * (bounds.maxZ - bounds.minZ), 1.25 * (bounds.maxX - bounds.minX) / camera.aspect)
    / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
  controls.target.set(cx, 0, cz);
  if (name === 'door' && cabinDoor) {
    // Outside the cabin, close to the door, looking back into the aisle.
    controls.target.set(cabinDoor.x - 6, 1, cabinDoor.z - 5);
    camera.position.set(cabinDoor.x + 13, 14, cabinDoor.z + 14);
  } else if (name === 'top') {
    if (ovals.length) controls.target.z -= far * 0.03;  // leave room for the panel at the top
    camera.position.set(cx, ovals.length ? far + 6 : span * 1.25, controls.target.z + 0.01);
  } else if (ovals.length) {
    // From the front, so that left and right are the same as in the top view.
    controls.target.z -= far * 0.05;
    camera.position.set(cx, far * 0.9, cz + far * 0.55);
  } else if (replay.counter) {
    // From the side: the line walks to the right, the counter is behind it.
    camera.position.set(cx - far * 0.25, far * 0.6, cz + far);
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
  const seated = replay.scene.startsWith('airplane');
  const secondsPerFrame = (replay.frame_stride ?? 1) * SIM_TIMESTEP;
  const standFrames = STAND_UP_SECONDS / secondsPerFrame;
  const rng = seededRandom(1234);
  preRoll = 0;

  for (let a = 0; a < tracks.agentCount; a++) {
    // On the ovals the same person looks the same on both sides.
    const look = replay.ovals ? tracks.ids[a] % replay.agent_count : tracks.ids[a];
    const person = makeCharacter(look);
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
    const luggage = replay.luggage?.[tracks.ids[a]]; // [first frame, last frame] of taking it down
    let suitcase = null;
    if (luggage) {
      suitcase = new THREE.Mesh(suitcaseGeometry, suitcaseMaterials[tracks.ids[a] % suitcaseMaterials.length]);
      suitcase.castShadow = true;
      person.root.add(suitcase);
    }
    people.push({ person, heading: 0, walkWeight: 0, standStart, standEnd, luggage, suitcase });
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

// Overhead bag: comes down in front of the person, then rolls behind them.
// Returns how far the arms are up (1 = at the bin, 0 = down).
const suitcaseGeometry = new THREE.BoxGeometry(1.0, 1.6, 0.6);
const suitcaseMaterials = [0x2f4b7c, 0x8c3b3b, 0x3d3d3d, 0x4f7a5b].map(
  (color) => new THREE.MeshStandardMaterial({ color, roughness: 0.7 }));
function updateSuitcase(p) {
  if (!p.luggage) return 0;
  const [first, last] = p.luggage;
  const t = (framePosition - first) / (last - first); // 0 = starts, 1 = bag is down
  p.suitcase.visible = t >= 0.4;                      // before that it is still in the bin
  if (t <= 0 || t >= 1) {
    p.suitcase.position.set(0, 0.8, -1.2);
    return 0;
  }
  const down = Math.max(0, (t - 0.4) / 0.6);
  p.suitcase.position.set(0, THREE.MathUtils.lerp(5.2, 0.8, down), 1.1);
  return t < 0.4 ? Math.min(1, t / 0.15) : 1 - down;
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

    const reach = updateSuitcase(p);
    let speed = 0;
    if (sit === 0 && framePosition >= 0) {
      let [vx, vz] = sampleVelocity(tracks, a, framePosition, 2);
      const inTrain = replay.train && position[0] > 35;
      if (inTrain) { // riding is not walking: subtract the train's own motion
        const { offsets } = replay.train;
        const f = Math.max(0, Math.min(Math.floor(framePosition), offsets.length - 3));
        vz -= (offsets[f + 2] - offsets[f]) / 2 / PX_PER_UNIT;
      }
      const onBelt = belts.some((b) => position[0] > b.x0 && position[0] < b.x1 &&
        position[1] > b.z0 && position[1] < b.z1);
      if (onBelt) vx -= replay.belts.speed / PX_PER_UNIT; // carried, not walking
      speed = playing ? Math.hypot(vx, vz) * framesPerSecond : 0; // world units per real second
      // In the subway crowd, ignore small pushes so people do not spin around.
      const moving = Math.hypot(vx, vz) > (replay.train || replay.belts ? 0.08 : 0.02);
      const standingInSubway = !moving && replay.train;
      const standingInCabin = !moving &&
        ['airplane-following', 'airplane-luggage', 'airplane-learned-following', 'airplane-learned-people'].includes(replay.scene);
      const standingInQueue = !moving && replay.scene.startsWith('queue-');
      const standingOnBelt = !moving && onBelt;
      if (ovals.length) {
        p.heading = ovalHeading(tracks.ids[a], position[0], position[1]);
      } else if (moving || standingOnBelt || standingInCabin || standingInQueue || standingInSubway) {
        let target = Math.atan2(vx, vz);          // face where they walk
        if (standingOnBelt) target = Math.PI / 2;  // face the end of the belt (+x)
        // In a queue: look at the person ahead (+x). At the counter: look at the counter.
        if (standingInQueue) target = atCounter(position[0]) ? Math.PI : Math.PI / 2;
        if (standingInSubway) {
          // Platform: roughly face the train. In the train: roughly face the doors.
          const turn = ((tracks.ids[a] * 0.618) % 1 - 0.5) * 1.2;
          target = (inTrain ? -Math.PI / 2 : Math.PI / 2) + turn;
        }
        if (standingInCabin) {
          const inAisle = Math.abs(position[0]) < 1.5;
          // In the aisle: face the exit. Between the seats: face the aisle.
          target = inAisle ? 0 : Math.atan2(-position[0], 0);
          if (reach > 0) target = tracks.ids[a] % 6 < 3 ? Math.PI / 2 : -Math.PI / 2; // face the bin over the own seat
        }
        const diff = Math.atan2(Math.sin(target - p.heading), Math.cos(target - p.heading));
        p.heading += diff * Math.min(1, TURN_RATE * dt);
      }
    } else if (framePosition < p.standEnd) {
      p.heading = 0; // facing the front of the plane until getting up
    }
    p.person.root.rotation.y = p.heading;

    // On a full oval people move forward in very small steps.
    const targetWalk = speed > (ovals.length ? 0.1 : MOVING_THRESHOLD) ? 1 : 0;
    p.walkWeight += (targetWalk - p.walkWeight) * Math.min(1, 6 * dt);
    p.person.update(playing ? dt : 0, sit, p.walkWeight, speed, reach);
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
    let bounds = sceneBounds(replay, tracks);
    if (replay.counter) {
      const [x, y, w] = replay.counter;
      const [x1, z0] = toWorld(replay, x + w, y);
      bounds.maxX = Math.max(bounds.maxX, x1);
      bounds.minZ = Math.min(bounds.minZ, z0);
    }
    if (replay.video) {
      const [x0, z0] = toWorld(replay, ...replay.video.rect);
      bounds.minX = Math.min(bounds.minX, x0);
      bounds.minZ = Math.min(bounds.minZ, z0);
    }
    if (replay.view) { // the replay says which area matters
      const [x, y, w, h] = replay.view;
      const [minX, minZ] = toWorld(replay, x, y);
      const [maxX, maxZ] = toWorld(replay, x + w, y + h);
      bounds = { minX, maxX, minZ, maxZ };
    }
    buildEnvironment(bounds);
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
doorButton.addEventListener('click', () => setView('door'));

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
    updateTrain();
    updateCabinDoor();
    updateBelts();
    updateOvals();
    updateFilm();
    updatePeople(dt);
    const frame = Math.max(0, Math.floor(framePosition));
    const remaining = replay.frames[frame]?.length ?? 0;
    const who = replay.ovals ? `${replay.agent_count} people on each oval`
      : `${replay.agent_count ?? tracks.agentCount} agents · ${remaining} remaining`;
    statusText.textContent =
      `${replay.scene}${replay.layout ? ` · ${layoutName(replay.layout)} seating` : ''} · ` +
      `${who} · ` +
      (framePosition < 0 ? 'getting ready' : `frame ${frame + 1}/${tracks.frameCount}`) +
      doorText() +
      (statusText.dataset.note ? ` · ${statusText.dataset.note}` : '');
  }
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}

loadCatalog();
animate();
