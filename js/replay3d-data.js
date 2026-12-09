// Pure data helpers for the 3D replay viewer.
// No three.js imports here, so this file can be tested with plain Node.
//
// Replay JSON (written by imitation/inference.py --export-json):
//   width, height      canvas size in pygame pixels (600 x 600)
//   fps                replay frames shown per second at 1x speed
//   walls              [[x, y, w, h], ...] rectangles in pixels
//   frames             [[[id, x, y, radius], ...], ...] one list per frame
//
// World units follow the original scenes: 1 world unit = 3 pixels, and the
// centre of the pygame canvas is the world origin. Pygame y becomes world z.

export const PX_PER_UNIT = 3;

export function toWorld(replay, px, py) {
  return [
    (px - replay.width / 2) / PX_PER_UNIT,
    (py - replay.height / 2) / PX_PER_UNIT,
  ];
}

// Build one track per agent: x/z position for every frame (NaN = not present).
export function buildTracks(replay) {
  const frameCount = replay.frames.length;
  const idToIndex = new Map();
  for (const frame of replay.frames) {
    for (const [id] of frame) {
      if (!idToIndex.has(id)) idToIndex.set(id, idToIndex.size);
    }
  }
  const agentCount = idToIndex.size;
  const xs = new Float32Array(agentCount * frameCount).fill(NaN);
  const zs = new Float32Array(agentCount * frameCount).fill(NaN);
  const radius = new Float32Array(agentCount).fill(1);

  replay.frames.forEach((frame, f) => {
    for (const [id, px, py, r] of frame) {
      const a = idToIndex.get(id);
      const [x, z] = toWorld(replay, px, py);
      xs[a * frameCount + f] = x;
      zs[a * frameCount + f] = z;
      radius[a] = r / PX_PER_UNIT;
    }
  });

  return { agentCount, frameCount, xs, zs, radius, ids: [...idToIndex.keys()] };
}

function at(tracks, a, f) {
  const i = a * tracks.frameCount + f;
  return [tracks.xs[i], tracks.zs[i]];
}

// Position of agent `a` at a fractional frame. Linear interpolation between
// recorded frames keeps motion smooth even when frames were strided.
export function samplePosition(tracks, a, frame) {
  const last = tracks.frameCount - 1;
  const f = Math.max(0, Math.min(frame, last));
  const i = Math.floor(f);
  const t = f - i;
  const [x0, z0] = at(tracks, a, i);
  if (Number.isNaN(x0)) return null; // not in the scene (already exited)
  if (i === last || t === 0) return [x0, z0];
  const [x1, z1] = at(tracks, a, i + 1);
  if (Number.isNaN(x1)) {
    // Agent leaves after this frame: hide it for the second half of the gap.
    return t < 0.5 ? [x0, z0] : null;
  }
  return [x0 + (x1 - x0) * t, z0 + (z1 - z0) * t];
}

// Displacement per replay frame, looking `span` frames ahead (or back at the
// end of a track). Used for heading and walk-cycle speed.
export function sampleVelocity(tracks, a, frame, span = 1) {
  const last = tracks.frameCount - 1;
  const i = Math.max(0, Math.min(Math.floor(frame), last));
  const [x0, z0] = at(tracks, a, i);
  if (Number.isNaN(x0)) return [0, 0];
  let j = Math.min(i + span, last);
  while (j > i && Number.isNaN(tracks.xs[a * tracks.frameCount + j])) j--;
  if (j === i) {
    let k = Math.max(i - span, 0);
    while (k < i && Number.isNaN(tracks.xs[a * tracks.frameCount + k])) k++;
    if (k === i) return [0, 0];
    const [xk, zk] = at(tracks, a, k);
    return [(x0 - xk) / (i - k), (z0 - zk) / (i - k)];
  }
  const [xj, zj] = at(tracks, a, j);
  return [(xj - x0) / (j - i), (zj - z0) / (j - i)];
}

// First frame at which agent `a` has moved more than `threshold` world units
// from where it started. Because a replay is pre-computed, the viewer knows
// this in advance and can start the stand-up animation before it happens.
export function departureFrame(tracks, a, threshold = 0.3) {
  const base = a * tracks.frameCount;
  let start = -1;
  for (let f = 0; f < tracks.frameCount; f++) {
    if (Number.isNaN(tracks.xs[base + f])) continue;
    if (start < 0) { start = f; continue; }
    const dx = tracks.xs[base + f] - tracks.xs[base + start];
    const dz = tracks.zs[base + f] - tracks.zs[base + start];
    if (Math.hypot(dx, dz) > threshold) return f;
  }
  return tracks.frameCount; // never moved
}

// seat grid rebuilt from the replay's "layout" field(for example "3x3")
//This copics the reules in imitation/scenes/airplane.py, so it is exactr even
//when only some seats are occupied. Returns null for an unknown layout.
export const CABIN_ROWS = 17; //airplane.py: CabinLayout.rows default

export function seatsFromLayout(layout, rowCount = CABIN_ROWS){
  const blocks = String(layout).split('x').map(Number); //"3x3" -> [3,3]
  if (blocks.some(Number.isNaN)) return null;
  let columns, aisles;
  if (blocks.length === 2){
    //single aisle at x =0, seats every 4 units on each side (seat_columns).
    const [left, right] = blocks;
    columns = [];
    for (let i = left; i >=1; i--) columns.push(-4 * i);
    for (let i = 1; i <= right; i++) columns.push(4 * i);
    aisles = [0];
  } else if (blocks.length === 3) {
  // Two aisles; airplane.py only supports 3x4x3 and lists the seats directly.
    columns = [-22, -18, -14, -6, -2, 2, 6, 14, 18, 22];
    aisles = [-10, 10];
  } else {
    return null;
  }
  const rows = [];
  for (let i = 0; i < rowCount; i++) rows.push(-47 + 5 * i);  // geometry_rows
  const seats = [];
  for (const x of columns) for (const z of rows) seats.push([x, z]);
  return { seats, columns, rows, aisles, seatPitch: 4 };
}

// Seat grid for the airplane: every passenger starts in a seat, so the seat
// columns and rows are the distinct starting x and z values. Taking every
// column x row combination also restores seats left empty at partial occupancy.
export function inferSeats(replay, tracks) {
  const xs = new Set();
  const zs = new Set();
  for (let a = 0; a < tracks.agentCount; a++) {
    for (let f = 0; f < tracks.frameCount; f++) {
      const x = tracks.xs[a * tracks.frameCount + f];
      if (!Number.isNaN(x)) {
        xs.add(Math.round(x * 2) / 2);
        zs.add(Math.round(tracks.zs[a * tracks.frameCount + f] * 2) / 2);
        break; // first appearance = seat
      }
    }
  }
  const columns = [...xs].sort((p, q) => p - q);
  const rows = [...zs].sort((p, q) => p - q);
  const seats = [];
  for (const x of columns) for (const z of rows) seats.push([x, z]);

  // Aisles sit in the gaps between seat columns that are wider than a seat.
  const gaps = columns.slice(1).map((x, i) => x - columns[i]);
  const seatPitch = gaps.length ? Math.min(...gaps) : 4;
  const aisles = [];
  columns.slice(1).forEach((x, i) => {
    if (x - columns[i] > seatPitch * 1.5) aisles.push((x + columns[i]) / 2);
  });
  return { seats, columns, rows, aisles, seatPitch };
}

// World-space bounding box of walls and every recorded position.
export function sceneBounds(replay, tracks) {
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  const grow = (x, z) => {
    minX = Math.min(minX, x); maxX = Math.max(maxX, x);
    minZ = Math.min(minZ, z); maxZ = Math.max(maxZ, z);
  };
  for (const [x, y, w, h] of replay.walls ?? []) {
    const [x0, z0] = toWorld(replay, x, y);
    const [x1, z1] = toWorld(replay, x + w, y + h);
    grow(x0, z0); grow(x1, z1);
  }
  for (let i = 0; i < tracks.xs.length; i++) {
    if (!Number.isNaN(tracks.xs[i])) grow(tracks.xs[i], tracks.zs[i]);
  }
  return { minX, maxX, minZ, maxZ };
}
