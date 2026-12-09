// One shared look for every scene: background, floor, grid, lights, frame rate.
// The live scenes (environment.js) and the replay viewer (replay3d.js) both use
// this file, so changing a colour here changes it everywhere.

import * as THREE from 'three';

export const COLORS = {
  background: 0x2b2d31, // dark grey, like Crowd.lab
  floor: 0x3a3d42,
  gridMajor: 0x60646c,
  gridMinor: 0x484b51,
};

export const LIGHTS = {
  sky: 0xffffff,
  ground: 0x50545c,
  hemisphere: 1.4,  // soft light from above and below
  sun: 2.0,         // the one light that casts shadows
};

export function setupRenderer(renderer) {
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
}

// Background colour and a distance fog of the same colour, so the floor's edge
// fades out instead of ending in a hard line.
export function setupBackground(scene, size) {
  scene.background = new THREE.Color(COLORS.background);
  scene.fog = new THREE.Fog(COLORS.background, size * 0.6, size * 1.6);
}

// A large dark floor with a grid, centred on (cx, cz). `size` is its width in
// world units; the grid has a line every 5 units. Added to `parent`.
export function addStage(parent, { cx = 0, cz = 0, size = 200 } = {}) {
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(size, size),
    new THREE.MeshStandardMaterial({ color: COLORS.floor, roughness: 1 }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(cx, 0, cz);
  floor.receiveShadow = true;

  const lines = Math.round(size / 5);
  const grid = new THREE.GridHelper(lines * 5, lines, COLORS.gridMajor, COLORS.gridMinor);
  grid.position.set(cx, 0.03, cz); // just above the floor, so it is not hidden by it
  grid.material.transparent = true;
  grid.material.opacity = 0.5;

  parent.add(floor, grid);
  return { floor, grid };
}

// Hemisphere light plus one shadow-casting "sun" covering `span` units around
// (cx, cz). Returns the sun so a scene can move it later.
export function addLights(scene, { cx = 0, cz = 0, span = 100 } = {}) {
  scene.add(new THREE.HemisphereLight(LIGHTS.sky, LIGHTS.ground, LIGHTS.hemisphere));
  const sun = new THREE.DirectionalLight(0xffffff, LIGHTS.sun);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.0005;
  scene.add(sun, sun.target);
  fitSun(sun, { cx, cz, span });
  return sun;
}

export function fitSun(sun, { cx = 0, cz = 0, span = 100 }) {
  const half = span * 0.75;
  Object.assign(sun.shadow.camera, { left: -half, right: half, top: half, bottom: -half, near: 1, far: span * 4 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.position.set(cx + span * 0.4, span * 1.2, cz + span * 0.3);
  sun.target.position.set(cx, 0, cz);
}

// Frames per second in the bottom-right corner, updated twice a second.
export function showFps() {
  const label = document.createElement('div');
  label.style.cssText = 'position:fixed;right:10px;bottom:8px;z-index:20;' +
    'font:12px ui-monospace,monospace;color:#c8ccd2;opacity:0.8;pointer-events:none';
  document.body.append(label);
  let frames = 0;
  let since = performance.now();
  function count(now) {
    frames++;
    if (now - since >= 500) {
      label.textContent = `${Math.round((frames * 1000) / (now - since))} fps`;
      frames = 0;
      since = now;
    }
    requestAnimationFrame(count);
  }
  requestAnimationFrame(count);
}
