// The network with the flag, and a queue that it walks in. No drawing here.
//
// The network is trained in imitation/train_settings.py and saved as JSON by
// imitation/export_settings.py. It runs live in the browser, so the flag can be
// changed at any moment. All numbers are in metres and seconds.

export class FlagNetwork {
  constructor(data) { this.data = data; }

  // state = [gap, own speed, speed of the person ahead, preferred speed, first in line]
  acceleration(state, setting) {
    const { settings, mean, std, layers } = this.data;
    const flag = settings.map((name) => (name === setting ? 1 : 0)); // one switch per setting
    let x = [...state, ...flag].map((v, i) => (v - mean[i]) / std[i]);
    layers.forEach(({ weights, bias }, k) => {
      const last = k === layers.length - 1;
      x = weights.map((row, i) => {
        let sum = bias[i];
        for (let j = 0; j < row.length; j++) sum += row[j] * x[j];
        return last ? Math.tanh(sum) : Math.max(0, sum);
      });
    });
    return x[0] * this.data.max_acceleration;
  }
}

const SERVICE = [2, 5];        // seconds at the counter, as in py/queue.py
const AT_COUNTER = 0.05;       // close and slow enough to be served
const LEAVE_AT = 1.6;          // metres behind the counter: gone

// people: [{ id, vPref, service }], the first one is at the counter (x = 0).
export class FlagQueue {
  constructor(network, setting, people, spacing) {
    this.network = network;
    this.setting = setting;    // the flag; may change at any time
    this.time = 0;
    this.line = people.map((p, i) => ({ ...p, x: -i * spacing, v: 0 }));
    this.leaving = [];
  }

  get done() { return this.line.length === 0 && this.leaving.length === 0; }

  meanGap() {
    const n = this.line.length;
    return n > 1 ? (this.line[0].x - this.line[n - 1].x) / (n - 1) : null;
  }

  step() {
    const { timestep: dt, max_gap: maxGap, min_gap: minGap } = this.network.data;
    const { line } = this;
    const front = line[0];
    if (front && front.x >= -AT_COUNTER && front.v < AT_COUNTER) {
      front.service -= dt;
      if (front.service <= 0) this.leaving.push(line.shift());
    }
    // Everyone looks first, then everyone moves.
    const accelerations = line.map((me, i) => {
      if (i === 0) {           // a rule brings the first person to the counter
        const wanted = Math.min(me.vPref, Math.sqrt(Math.max(0, -me.x)));
        return (wanted - me.v) / 0.5;
      }
      const ahead = line[i - 1];
      const gap = ahead.x - me.x;
      const far = gap >= maxGap;
      return this.network.acceleration(
        [Math.min(gap, maxGap), me.v, far ? me.vPref : ahead.v, me.vPref, 0], this.setting);
    });
    line.forEach((me, i) => {
      const speed = Math.max(0, me.v + accelerations[i] * dt);
      const limit = i === 0 ? 0 : line[i - 1].x - minGap;       // no overlap
      const x = Math.max(me.x, Math.min(me.x + speed * dt, limit));
      // At the counter the speed fades out, as in py/queue.py.
      me.v = i === 0 ? speed : (x - me.x) / dt;
      me.x = x;
    });
    for (const p of this.leaving) {
      p.v = Math.min(p.vPref, p.v + p.vPref * dt / 0.5);
      p.x += p.v * dt;
    }
    this.leaving = this.leaving.filter((p) => p.x < LEAVE_AT);
    this.time += dt;
  }
}

// The same people for every flag, so that only the flag is different.
export function makePeople(count, random) {
  return Array.from({ length: count }, (_, id) => ({
    id,
    vPref: 0.6 + 0.3 * random(),
    service: SERVICE[0] + (SERVICE[1] - SERVICE[0]) * random(),
  }));
}
