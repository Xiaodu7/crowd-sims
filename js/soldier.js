// Example of using a downloaded, animated 3D model instead of the procedural
// people in people.js.
//
// The "Soldier" comes from the three.js example models. It is downloaded
// when the page needs it, so this option needs an internet connection.
// Before using it in a paper or video, check the model's licence terms.
//
// A model plugs into the viewer by returning the same interface as
// createPerson() in people.js:   { root, canSit, update(dt, sit, walk, speed) }
// This model has no sitting animation, so canSit is false and passengers
// stand at their seat until they leave.

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';

const MODEL_URLS = [
  'https://cdn.jsdelivr.net/gh/mrdoob/three.js@r178/examples/models/gltf/Soldier.glb',
  'https://threejs.org/examples/models/gltf/Soldier.glb',
];
const PERSON_HEIGHT = 6;        // world units, same as the procedural people
const WALK_SPEED_NATURAL = 4.5; // world units per second at which the walk clip looks right
// The model faces -Z while the viewer treats +Z as forward, so turn it around.
const MODEL_YAW = Math.PI;

let asset = null;     // { scene, idle, walk, scale } once downloaded
let loading = null;   // shared promise, so the model downloads only once

// Download the model. Resolves to true on success, false if every URL failed.
export function loadSoldier() {
  if (!loading) {
    loading = (async () => {
      const loader = new GLTFLoader();
      for (const url of MODEL_URLS) {
        try {
          const gltf = await loader.loadAsync(url);
          const clip = (name) => gltf.animations.find((c) => c.name.toLowerCase() === name);
          if (!clip('idle') || !clip('walk')) throw new Error('model has no Idle/Walk animations');
          const box = new THREE.Box3().setFromObject(gltf.scene);
          let height = box.max.y - box.min.y;
          if (!(height > 0.1 && height < 1000)) height = 1.8;
          asset = { scene: gltf.scene, idle: clip('idle'), walk: clip('walk'), scale: PERSON_HEIGHT / height };
          return true;
        } catch (error) {
          console.warn(`Soldier model failed from ${url}:`, error);
        }
      }
      return false;
    })();
  }
  return loading;
}

// Create one soldier. Call only after loadSoldier() resolved to true.
export function createSoldier() {
  const model = SkeletonUtils.clone(asset.scene); // copies the mesh and its skeleton
  model.scale.setScalar(asset.scale);
  model.rotation.y = MODEL_YAW;
  model.traverse((child) => {
    if (child.isMesh) {
      child.castShadow = true;
      child.frustumCulled = false; // animated meshes can be hidden by mistake otherwise
    }
  });
  const root = new THREE.Group();
  root.add(model);

  // Play both animations at once and mix them with weights.
  const mixer = new THREE.AnimationMixer(model);
  const idle = mixer.clipAction(asset.idle);
  const walk = mixer.clipAction(asset.walk);
  idle.play();
  walk.play();
  // Start everyone at a different point so the crowd is not in lockstep.
  idle.time = Math.random() * asset.idle.duration;
  walk.time = Math.random() * asset.walk.duration;

  return {
    root,
    canSit: false,
    update(dt, sit, walkWeight, speed) {
      idle.setEffectiveWeight(1 - walkWeight);
      walk.setEffectiveWeight(walkWeight);
      // Faster walking = faster leg cycle, so feet do not slide.
      walk.setEffectiveTimeScale(THREE.MathUtils.clamp(speed / WALK_SPEED_NATURAL, 0.4, 2.5));
      mixer.update(dt);
    },
  };
}
