// Realistic people from Mixamo characters stored in resources/characters/.
//
// Same interface as people.js and soldier.js:
//   { root, canSit, update(dt, sit, walk, speed) }
//
// Mixamo files are NOT downloaded from the internet: they are your own local
// files. Mixamo's terms allow using them in projects but not redistributing
// the raw files, so resources/characters/ is listed in .gitignore.
//
// Three things this file has to deal with:
// 1. Each Mixamo download names its bones with a different prefix
//    (mixamorig:Hips, mixamorig12:Hips, ...). Animations are matched to bones
//    by name, so every name is normalised to the part after the prefix.
// 2. Every downloaded file contains the whole character (about 30-55 MB). To
//    keep loading time reasonable, each character is loaded from ONE file
//    (its "Sitting Idle"), and the stand-up, idle and walk animations come
//    from one source character and are shared by everyone.
// 3. Mixamo animations move the hips around the room ("root motion"). The
//    viewer already moves each person along the replay data, so the hips'
//    horizontal movement is removed and only the height is kept.

import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import { seededRandom } from './people.js';

const BASE = '../resources/characters/';

// One entry per character folder. `model` is the file the character is loaded
// from; its animation is used as that character's seated pose.
const CHARACTERS = [
  { folder: 'Brian mixamo', model: 'Sitting Idle.fbx' },
  { folder: 'Jody mixamo', model: 'Sitting Idle.fbx', walk: 'animations/Female Walk.fbx' },
  { folder: 'Joe mixamo', model: 'Sitting Idle.fbx' },
  { folder: 'Martha mixamo', model: 'Sitting Idle.fbx', walk: 'animations/Female Walk.fbx'},
  { folder: 'Remy mixamo', model: 'Sitting Idle.fbx' },
  { folder: 'suzie mixamo', model: 'Sitting Idle.fbx' , walk: 'animations/Female Walk.fbx'},
];

// Animations shared by every character, taken from one character's files.
const SHARED = {
  folder: 'Remy mixamo',
  idle: 'Idle.fbx',
  standUp: 'Stand Up.fbx',
  walk: 'Walking.fbx',
};

const PERSON_HEIGHT = 6;        // world units for a 180 cm person
const WALK_SPEED_NATURAL = 4.5; // world units per second at which the walk looks right

// "mixamorig12Hips" or "mixamorig:Hips" -> "Hips"
const stripPrefix = (name) => name.replace(/^mixamorig\d*:?/, '');

let characters = null;  // prepared characters, once loaded
let loading = null;     // shared promise, so files are loaded only once

// Load every file. onProgress(text) reports progress for the status bar.
// Resolves to true on success, false if something could not be loaded.
export function loadMixamo(onProgress = () => {}) {
  if (!loading) loading = loadAll(onProgress).catch((error) => {
    console.error('Mixamo characters could not be loaded:', error);
    loading = null; // allow another try later
    return false;
  });
  return loading;
}

async function loadAll(onProgress) {
  const loader = new FBXLoader();
  const files = [
    ...CHARACTERS.map((c) => c.folder + '/' + c.model),
    SHARED.folder + '/' + SHARED.idle,
    SHARED.folder + '/' + SHARED.standUp,
    SHARED.folder + '/' + SHARED.walk,
    // Walk animations some characters use instead of the shared one (each file once).
    ...new Set(CHARACTERS.filter((c) => c.walk).map((c) => c.walk)),
  ];
  const loaded = new Map();
  for (const [i, file] of files.entries()) {
    const url = BASE + encodeURI(file);
    const object = await loader.loadAsync(url, (event) => {
      const mb = (event.loaded / 1e6).toFixed(0);
      onProgress(`Loading characters: file ${i + 1}/${files.length} (${file}, ${mb} MB)…`);
    });
    loaded.set(file, object);
  }
  onProgress('Preparing characters…');

  // Source of the shared animations, and its hip height to rescale them.
  const source = loaded.get(SHARED.folder + '/' + SHARED.idle);
  normaliseNames(source);
  const sourceHips = restHips(source);
  const shared = {
    idle: source.animations[0],
    standUp: loaded.get(SHARED.folder + '/' + SHARED.standUp).animations[0],
    walk: loaded.get(SHARED.folder + '/' + SHARED.walk).animations[0],
  };

  characters = CHARACTERS.map((c) => {
    const model = loaded.get(c.folder + '/' + c.model);
    normaliseNames(model);
    model.traverse((child) => {
      if (child.isMesh) {
        child.castShadow = true;
        child.frustumCulled = false; // animated meshes can be hidden by mistake otherwise
      }
    });
    const hips = restHips(model);
    // Shorter characters have lower hips: scale the shared hip height to fit.
    const ratio = hips.height / sourceHips.height;
        // A character can have its own walk (the `walk` field in CHARACTERS).
    let walkClip = shared.walk;
    let walkRatio = ratio;
    if (c.walk) {
      const walkFile = loaded.get(c.walk);
      normaliseNames(walkFile);
      walkClip = walkFile.animations[0];
      walkRatio = hips.height / restHips(walkFile).height;
    }
    return {
      model,
      scale: modelScale(model),
      clips: {
        sit: retarget(model.animations[0], 1, hips.up),
        standUp: retarget(shared.standUp, ratio, hips.up),
        idle: retarget(shared.idle, ratio, hips.up),
        walk: retarget(walkClip, walkRatio, hips.up),
      },
    };
  });
  onProgress('');
  return true;
}

function normaliseNames(object) {
  object.traverse((child) => { child.name = stripPrefix(child.name); });
}

// Resting position of the hip bone: which axis points up, and how high it is.
function restHips(model) {
  const hips = model.getObjectByName('Hips');
  if (!hips) throw new Error('character has no Hips bone');
  const p = hips.position.toArray().map(Math.abs);
  const up = p.indexOf(Math.max(...p));
  return { up, height: p[up] };
}

// Size the character so a 180 cm person is PERSON_HEIGHT units tall.
// Mixamo files are in centimetres, so relative heights are kept.
function modelScale(model) {
  model.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(model);
  const height = box.max.y - box.min.y;
  return height > 100 && height < 250 ? PERSON_HEIGHT / 180 : PERSON_HEIGHT / height;
}

// Make an animation clip usable on any character:
// - bone names without the mixamorig prefix
// - keep rotations of every bone, which is what poses the body
// - keep only the hips' height: horizontal root motion is removed, because
//   the viewer moves the person; the height is scaled for the character
// - drop other position and scale tracks, which would stretch bones
function retarget(clip, hipRatio, up) {
  const tracks = [];
  for (const track of clip.tracks) {
    const dot = track.name.lastIndexOf('.');
    const bone = stripPrefix(track.name.slice(0, dot));
    const property = track.name.slice(dot + 1);
    if (property === 'quaternion') {
      const copy = track.clone();
      copy.name = `${bone}.quaternion`;
      tracks.push(copy);
    } else if (property === 'position' && bone === 'Hips') {
      const copy = track.clone();
      copy.name = 'Hips.position';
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

// Create one person. Call only after loadMixamo() resolved to true.
export function createMixamoPerson(seed) {
  const rng = seededRandom(seed * 7919 + 3);
  const character = characters[Math.floor(rng() * characters.length)];

  const model = SkeletonUtils.clone(character.model); // copies the mesh and its skeleton
  model.scale.multiplyScalar(character.scale);
  const root = new THREE.Group();
  root.add(model);

  const mixer = new THREE.AnimationMixer(model);
  const actions = {};
  for (const [name, clip] of Object.entries(character.clips)) {
    actions[name] = mixer.clipAction(clip);
    actions[name].play();
  }
  // Stand-up is not played on its own: the viewer tells us how far up the
  // person is (sit goes from 1 to 0) and we jump to that point in the clip.
  // This keeps it in step with the replay when pausing or seeking.
  actions.standUp.setLoop(THREE.LoopOnce);
  actions.standUp.clampWhenFinished = true;
  actions.standUp.paused = true;
  // Start looping animations at different points so people do not move in sync.
  for (const name of ['sit', 'idle', 'walk']) actions[name].time = rng() * character.clips[name].duration;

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
        setWeights(1, 0, 0, 0);                       // sitting
      } else if (sit > 0.001) {
        actions.standUp.time = (1 - sit) * character.clips.standUp.duration;
        setWeights(0, 1, 0, 0);                       // getting up
      } else {
        setWeights(0, 0, 1 - walk, walk);             // standing or walking
      }
      actions.walk.setEffectiveTimeScale(THREE.MathUtils.clamp(speed / WALK_SPEED_NATURAL, 0.4, 2.5));
      mixer.update(dt);
    },
  };
}
