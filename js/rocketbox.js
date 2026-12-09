// Realistic people from Microsoft Rocketbox (MIT licence), stored in
// resources/rocketbox/ by tools/prepare_rocketbox.py.
//
// Same interface as people.js, soldier.js and mixamo.js:
//   { root, canSit, update(dt, sit, walk, speed) }
//
// Because the licence allows redistribution, these files are committed to
// the repository and also work on the published GitHub Pages site.
//
// How this differs from mixamo.js:
// 1. Every Rocketbox file uses the same 3ds Max "Bip01" skeleton, so bone
//    names already match. The root bone that carries the body is "Bip01".
// 2. Women and men have their own animations (f_... and m_...), listed per
//    sex in resources/rocketbox/manifest.json.
// 3. The FBX files point at .tga textures in a folder that only existed on
//    the original artist's computer. A URL modifier sends those requests to
//    the resized .jpg / .png copies in resources/rocketbox/textures/.

import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import { seededRandom } from './people.js';

const BASE = '../resources/rocketbox/';
const ROOT = 'Bip01';     // the bone that moves the whole body
const PERSON_HEIGHT = 6;  // world units for a 180 cm person

// "..\..\temp\Humans\f001\textures\f001_body_color.tga"
//   -> "../resources/rocketbox/textures/f001_body_color.jpg"
function textureURL(url) {
  if (!/\.tga$/i.test(url)) return url;
  const name = url.split(/[\\/]/).pop().replace(/\.tga$/i, '');
  return `${BASE}textures/${name}${/opacity/i.test(name) ? '.png' : '.jpg'}`;
}

let avatars = null;   // prepared avatars, once loaded
let loading = null;   // shared promise, so files are loaded only once

// Load everything listed in manifest.json. onProgress(text) reports progress.
// Resolves to true on success, false if something could not be loaded.
export function loadRocketbox(onProgress = () => {}) {
  if (!loading) loading = loadAll(onProgress).catch((error) => {
    console.error('Rocketbox characters could not be loaded:', error);
    loading = null;
    return false;
  });
  return loading;
}

async function loadAll(onProgress) {
  const response = await fetch(BASE + 'manifest.json', { cache: 'no-cache' });
  if (!response.ok) throw new Error(`manifest.json: HTTP ${response.status} (run tools/prepare_rocketbox.py)`);
  const manifest = await response.json();

  // The FBX loader asks for a ".tga" handler; a normal TextureLoader works,
  // because the URL modifier turns every .tga request into a .jpg or .png.
  const manager = new THREE.LoadingManager();
  manager.setURLModifier(textureURL);
  manager.addHandler(/\.tga$/i, new THREE.TextureLoader(manager));
  const loader = new FBXLoader(manager);

  const files = [...new Set([
    ...manifest.avatars.map((a) => a.file),
    ...Object.values(manifest.animations).flatMap((set) => Object.values(set)),
  ])];
  const loaded = new Map();
  for (const [i, file] of files.entries()) {
    onProgress(`Loading Rocketbox: file ${i + 1}/${files.length} (${file})…`);
    loaded.set(file, await loader.loadAsync(BASE + file));
  }
  onProgress('Preparing characters…');

  avatars = manifest.avatars.map((entry) => {
    const model = loaded.get(entry.file);
    fixMaterials(model);
    const boneNames = new Set();
    model.traverse((child) => boneNames.add(child.name));
    const hips = restHips(model);
    const scale = modelScale(model);
    const set = manifest.animations[entry.sex];
    const clipOf = (state) => loaded.get(set[state]).animations[0];

    // The animations were recorded on a standard skeleton. Compare its
    // standing hip height (first frame of the idle clip) with this avatar's.
    const clipHips = rootTrack(clipOf('idle')).values[hips.up];
    const ratio = hips.height / clipHips;

    return {
      name: entry.name,
      model,
      scale,
      // Walking speed the walk clip was recorded at, in world units per second,
      // so the legs can be sped up or slowed down to match the replay.
      walkSpeed: recordedSpeed(clipOf('walk'), hips.up) * ratio * scale,
      clips: {
        sit: retarget(clipOf('sit'), boneNames, ratio, hips.up),
        standUp: retarget(clipOf('standUp'), boneNames, ratio, hips.up),
        idle: retarget(clipOf('idle'), boneNames, ratio, hips.up),
        walk: retarget(clipOf('walk'), boneNames, ratio, hips.up),
      },
    };
  });
  onProgress('');
  return true;
}

// The FBX materials carry 3ds Max transparency settings that make the whole
// body see-through in three.js. Only the *_opacity material (hair, eyelashes)
// should use transparency, and alpha testing (cut out, no blending) avoids
// sorting problems between many people.
function fixMaterials(model) {
  // The FBX loader turns the file's ambient colour setting into a light inside
  // the model. Every person is a copy of the model, so 100 people would add
  // 100 lights and wash out the whole scene. Remove them.
  const lights = [];
  model.traverse((child) => { if (child.isLight) lights.push(child); });
  for (const light of lights) light.removeFromParent();

  model.traverse((child) => {
    if (!child.isMesh) return;
    child.castShadow = true;
    child.frustumCulled = false; // animated meshes can be hidden by mistake otherwise
    const materials = Array.isArray(child.material) ? child.material : [child.material];
    for (const material of materials) {
      // 3ds Max ignores the base colour when a texture is attached, but three.js
      // multiplies them, and the files store black. White shows the texture as is.
      material.color.set(0xffffff);
      material.transparent = false;
      material.opacity = 1;
      material.alphaMap = null;
      if (/opacity/i.test(material.name)) {
        material.alphaTest = 0.5;
        material.side = THREE.DoubleSide;
      }
      material.needsUpdate = true;
    }
  });
}

function rootTrack(clip) {
  const track = clip.tracks.find((t) => t.name === `${ROOT}.position`);
  if (!track) throw new Error(`animation "${clip.name}" has no ${ROOT}.position track`);
  return track;
}

// Resting position of the root bone: which axis points up and how high it is.
function restHips(model) {
  const root = model.getObjectByName(ROOT);
  if (!root) throw new Error(`avatar has no ${ROOT} bone`);
  const p = root.position.toArray().map(Math.abs);
  const up = p.indexOf(Math.max(...p));
  return { up, height: p[up] };
}

// Rocketbox files are in centimetres: keep relative heights.
function modelScale(model) {
  model.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(model);
  const height = box.max.y - box.min.y;
  return height > 100 && height < 250 ? PERSON_HEIGHT / 180 : PERSON_HEIGHT / height;
}

// Horizontal distance the walk clip covers per second (in the file's units).
function recordedSpeed(clip, up) {
  const v = rootTrack(clip).values;
  const last = v.length - 3;
  let distance = 0;
  for (let axis = 0; axis < 3; axis++) {
    if (axis !== up) distance += (v[last + axis] - v[axis]) ** 2;
  }
  return Math.sqrt(distance) / clip.duration;
}

// Make a clip fit this avatar, as in mixamo.js:
// - keep the rotation of every bone the avatar has
// - keep the root bone's height (scaled to this avatar) but remove its
//   horizontal movement, because the viewer moves the person itself
// - drop everything else (other position tracks, helper objects)
function retarget(clip, boneNames, hipRatio, up) {
  const tracks = [];
  for (const track of clip.tracks) {
    const dot = track.name.lastIndexOf('.');
    const bone = track.name.slice(0, dot);
    const property = track.name.slice(dot + 1);
    if (!boneNames.has(bone)) continue;
    if (property === 'quaternion') {
      tracks.push(track.clone());
    } else if (property === 'position' && bone === ROOT) {
      const copy = track.clone();
      for (let i = 0; i < copy.values.length; i += 3) {
        for (let axis = 0; axis < 3; axis++) {
          copy.values[i + axis] = axis === up ? copy.values[i + axis] * hipRatio : 0;
        }
      }
      tracks.push(copy);
    }
  }
  return new THREE.AnimationClip(clip.name, clip.duration, tracks);
}

// Create one person. Call only after loadRocketbox() resolved to true.
// The animation logic is the same as createMixamoPerson in mixamo.js.
export function createRocketboxPerson(seed) {
  const rng = seededRandom(seed * 6151 + 5);
  const avatar = avatars[Math.floor(rng() * avatars.length)];

  const model = SkeletonUtils.clone(avatar.model);
  model.scale.multiplyScalar(avatar.scale);
  const root = new THREE.Group();
  root.add(model);

  const mixer = new THREE.AnimationMixer(model);
  const actions = {};
  for (const [name, clip] of Object.entries(avatar.clips)) {
    actions[name] = mixer.clipAction(clip);
    actions[name].play();
  }
  // Stand-up follows the replay (sit goes from 1 to 0) instead of playing.
  actions.standUp.setLoop(THREE.LoopOnce);
  actions.standUp.clampWhenFinished = true;
  actions.standUp.paused = true;
  for (const name of ['sit', 'idle', 'walk']) actions[name].time = rng() * avatar.clips[name].duration;

  function setWeights(sitW, standW, idleW, walkW) {
    actions.sit.setEffectiveWeight(sitW);
    actions.standUp.setEffectiveWeight(standW);
    actions.idle.setEffectiveWeight(idleW);
    actions.walk.setEffectiveWeight(walkW);
  }

  return {
    root,
    canSit: true,
    update(dt, sit, walk, speed) {
      if (sit >= 0.999) {
        setWeights(1, 0, 0, 0);
      } else if (sit > 0.001) {
        actions.standUp.time = (1 - sit) * avatar.clips.standUp.duration;
        setWeights(0, 1, 0, 0);
      } else {
        setWeights(0, 0, 1 - walk, walk);
      }
      actions.walk.setEffectiveTimeScale(THREE.MathUtils.clamp(speed / avatar.walkSpeed, 0.4, 2.5));
      mixer.update(dt);
    },
  };
}
