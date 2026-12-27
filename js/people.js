// Procedural "passer-by" characters built from simple shapes and joints.
//
// Every person is a small hierarchy of THREE.Group joints:
//
//   root (position on the floor + heading)
//   └─ body (overall size)
//      └─ hips (height above the floor)
//         ├─ pelvis
//         ├─ torso joint ── torso, head, hair, backpack
//         │                └─ shoulder joints ── arms
//         └─ hip joints ── thighs
//                          └─ knee joints ── shins, shoes
//
// Posing = rotating those joints. Sitting, standing up and walking are all
// just different joint angles, blended by the update() function below.
// Everything is in world units; a standing person is about 6 units tall.
//
// createPerson() returns { root, canSit, update(dt, sit, walk, speed, reach) }.
// Any other character (for example soldier.js) only needs the same interface.

import * as THREE from 'three';

// ---- body measurements (before the per-person size scale) ----
const THIGH = 1.45;
const SHIN = 1.35;
// The hip joints hang 0.1 below the hips and the shoe is 0.2 tall, so a
// standing person's shoe soles touch the floor when the hips are at 3.0.
const STANDING_HIP = 0.1 + THIGH + SHIN + 0.1; // 3.0
export const SEATED_HIP = 1.6;                 // just above the seat cushion (top at 1.5)
export const SEAT_DEPTH_OFFSET = 1.5;      // seated hips sit this far behind the standing spot

// ---- random appearance ----
const SKIN = [0xf1c27d, 0xe0ac69, 0xc68642, 0x8d5524, 0xffdbac, 0x6b4423];
const SHIRT = [0x3d5a80, 0xee6c4d, 0x98c1d9, 0x293241, 0x8d6a9f, 0x5c946e,
  0xc9ada7, 0xe0a458, 0x4a4e69, 0xb56576, 0xf4f1de, 0x81b29a];
const TROUSERS = [0x2b2d42, 0x3a506b, 0x1c1c1c, 0x8b7d6b, 0x5c5c5c, 0x34495e];
const HAIR = [0x1b1b1b, 0x3b2314, 0x6a4e23, 0xa67b5b, 0xd6c08d, 0x8c8c8c];
const BAGS = [0x22313f, 0x7f1d1d, 0x14532d, 0x52525b];

// A tiny seeded random generator, so agent 17 looks the same on every reload.
export function seededRandom(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const pick = (rng, list) => list[Math.floor(rng() * list.length)];

// Shared geometries: one copy used by every person.
const G = {
  pelvis: new THREE.BoxGeometry(1.2, 0.5, 0.75),
  torso: new THREE.CapsuleGeometry(0.55, 0.9, 4, 12),
  head: new THREE.SphereGeometry(0.46, 16, 12),
  neck: new THREE.CylinderGeometry(0.18, 0.2, 0.3, 8),
  hairShort: new THREE.SphereGeometry(0.5, 16, 8, 0, Math.PI * 2, 0, Math.PI * 0.55),
  hairLong: new THREE.BoxGeometry(0.9, 0.9, 0.3),
  arm: new THREE.CapsuleGeometry(0.17, 1.35, 4, 8),
  hand: new THREE.SphereGeometry(0.17, 8, 6),
  thigh: new THREE.CapsuleGeometry(0.24, THIGH - 0.4, 4, 8),
  shin: new THREE.CapsuleGeometry(0.2, SHIN - 0.35, 4, 8),
  shoe: new THREE.BoxGeometry(0.36, 0.2, 0.7),
  bag: new THREE.BoxGeometry(0.95, 1.15, 0.45),
};
const materialCache = new Map();
function mat(color) {
  if (!materialCache.has(color)) {
    materialCache.set(color, new THREE.MeshStandardMaterial({ color, roughness: 0.85 }));
  }
  return materialCache.get(color);
}
function part(geometry, color, x = 0, y = 0, z = 0) {
  const mesh = new THREE.Mesh(geometry, mat(color));
  mesh.position.set(x, y, z);
  mesh.castShadow = true;
  return mesh;
}

// Two-bone inverse kinematics for one leg, in the side view.
// down:    how far the ankle is below the hip joint
// forward: how far the ankle is in front of the hip joint
// Returns [thigh angle, knee angle] in the joint convention used here:
// a negative thigh angle swings the leg forward, a positive knee angle bends
// the shin backward.
function solveLeg(down, forward) {
  const reach = Math.min(Math.hypot(down, forward), THIGH + SHIN - 1e-4);
  const towardAnkle = Math.atan2(forward, down);   // 0 = straight down
  // Law of cosines: angle at the hip between the thigh and the hip-ankle line,
  // and the inside angle of the knee.
  const atHip = Math.acos((THIGH ** 2 + reach ** 2 - SHIN ** 2) / (2 * THIGH * reach));
  const atKnee = Math.acos((THIGH ** 2 + SHIN ** 2 - reach ** 2) / (2 * THIGH * SHIN));
  return [-towardAnkle - atHip, Math.PI - atKnee];
}

export function createPerson(seed) {
  const rng = seededRandom(seed * 9973 + 1);
  const size = 0.9 + rng() * 0.2;          // overall height scale
  const build = 0.9 + rng() * 0.25;        // shoulder width scale
  const skin = pick(rng, SKIN);
  const shirt = pick(rng, SHIRT);
  const trousers = pick(rng, TROUSERS);
  const hair = pick(rng, HAIR);
  const hairStyle = rng();                 // < 0.15 bald, < 0.55 short, else long
  const hasBag = rng() < 0.35;

  const root = new THREE.Group();
  const body = new THREE.Group();
  body.scale.setScalar(size);
  root.add(body);

  const hips = new THREE.Group();
  body.add(hips);
  hips.add(part(G.pelvis, trousers));

  // Torso and everything attached to it.
  const torsoJoint = new THREE.Group();
  torsoJoint.position.y = 0.15;
  hips.add(torsoJoint);
  const torso = part(G.torso, shirt, 0, 1.0, 0);
  torso.scale.set(1.2 * build, 1, 0.7);
  torsoJoint.add(torso, part(G.neck, skin, 0, 2.0, 0), part(G.head, skin, 0, 2.45, 0));
  if (hairStyle >= 0.15) {
    torsoJoint.add(part(G.hairShort, hair, 0, 2.5, -0.02));
    if (hairStyle >= 0.55) torsoJoint.add(part(G.hairLong, hair, 0, 2.15, -0.32));
  }
  if (hasBag) torsoJoint.add(part(G.bag, pick(rng, BAGS), 0, 1.05, -0.6));

  const shoulders = [-1, 1].map((side) => {
    const joint = new THREE.Group();
    joint.position.set(side * 0.78 * build, 1.75, 0);
    joint.add(part(G.arm, shirt, 0, -0.75, 0), part(G.hand, skin, 0, -1.6, 0));
    torsoJoint.add(joint);
    return joint;
  });

  // Legs: hip joint -> thigh -> knee joint -> shin + shoe.
  const legs = [-1, 1].map((side) => {
    const hipJoint = new THREE.Group();
    hipJoint.position.set(side * 0.32, -0.1, 0);
    hipJoint.add(part(G.thigh, trousers, 0, -THIGH / 2, 0));
    const knee = new THREE.Group();
    knee.position.y = -THIGH;
    knee.add(part(G.shin, trousers, 0, -SHIN / 2, 0), part(G.shoe, 0x222222, 0, -SHIN, 0.15));
    hipJoint.add(knee);
    hips.add(hipJoint);
    return { hipJoint, knee };
  });

  let phase = rng() * Math.PI * 2; // walk-cycle position, randomised per person
  const lerp = THREE.MathUtils.lerp;

  // sit: 1 = seated, 0 = standing (values in between = getting up)
  // walk: 0 = standing still, 1 = walking; speed in world units per second
  // reach: 1 = both arms up at the overhead bin, 0 = arms down
  function update(dt, sit, walk, speed, reach = 0) {
    phase += dt * (speed / 1.6) * Math.PI;
    const swing = Math.sin(phase);

    // Walking joint angles (scaled by `walk`, so 0 = neutral standing).
    const thighWalk = [swing * 0.5 * walk, -swing * 0.5 * walk];
    const kneeWalk = [Math.max(0, -swing) * 0.8 * walk, Math.max(0, swing) * 0.8 * walk];
    const armWalk = [-swing * 0.4 * walk, swing * 0.4 * walk];
    const bob = Math.abs(Math.cos(phase)) * 0.08 * walk;
    const breathe = Math.sin(phase * 0.3) * 0.015 * (1 - walk);

    // Hips go from seated height up to standing height.
    hips.position.y = lerp(STANDING_HIP + bob, SEATED_HIP / size, sit);
    if (sit > 0) {
      // Sitting or getting up: the feet stay planted on the floor while the
      // hips move. The caller moves the whole person back by
      // sit * SEAT_DEPTH_OFFSET, so seen from the hips the feet are that far
      // in front. Two-bone inverse kinematics finds the leg angles.
      const [thigh, knee] = solveLeg(
        hips.position.y - 0.1 - 0.1,          // hip joint height above the ankle
        (sit * SEAT_DEPTH_OFFSET) / size,     // ankle distance in front of the hips
      );
      legs.forEach((leg) => {
        leg.hipJoint.rotation.x = thigh;
        leg.knee.rotation.x = knee;
      });
    } else {
      legs.forEach((leg, i) => {
        leg.hipJoint.rotation.x = thighWalk[i];
        leg.knee.rotation.x = kneeWalk[i];
      });
    }
    shoulders.forEach((joint, i) => {
      joint.rotation.x = lerp(lerp(armWalk[i], -0.8, sit), -2.7, reach);
    });
    // Leaning forward is how people get out of a chair: strongest halfway up.
    const standUpLean = Math.sin(Math.PI * sit) * 0.6;
    torsoJoint.rotation.x = lerp(0.05 * walk + breathe, -0.1, sit) + standUpLean;
  }

  update(0, 0, 0, 0);
  return { root, canSit: true, update };
}
