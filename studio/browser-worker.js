'use strict';

// Single-colony browser execution for static hosting. Experiments in the
// comparison tab still come from the archived Python runs, never from this worker.
const f = Math.fround;
const streamIds = { arm: 2556329620, reward: 1322349139, partner: 824917526, copy: 1304083330 };

// With seed <= 1e6 the NumPy SeedSequence entropy is two 32-bit words.
// The CPU generator uses the low 32 bits of the resulting seed.
function seedWord(seed, stream) {
  const entropy = [seed, streamIds[stream], 0, 0];
  let constant = 0x43b0d7e5;
  function mix(x) {
    x ^= constant;
    constant = Math.imul(constant, 0x931e8875);
    x = Math.imul(x, constant);
    return x ^ (x >>> 16);
  }
  const pool = entropy.map(mix);
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      if (i === j) continue;
      const y = Math.imul(0xca01f9dd, pool[j]) - Math.imul(0x4973f715, mix(pool[i]));
      pool[j] = y ^ (y >>> 16);
    }
  }
  const first = Math.imul(pool[0] ^ 0x8b51f9dd, Math.imul(0x8b51f9dd, 0x58f38ded));
  return (first ^ (first >>> 16)) >>> 0;
}

// MT19937, with the same float32 sampling convention as torch.rand on CPU.
function uniform(seed, name) {
  const mt = new Uint32Array(624);
  mt[0] = seedWord(seed, name);
  for (let i = 1; i < mt.length; i++) {
    const prev = mt[i - 1];
    mt[i] = Math.imul(1812433253, prev ^ (prev >>> 30)) + i;
  }
  let slot = 0;
  return () => {
    const next = (slot + 1) % 624;
    const pair = (mt[slot] & 0x80000000) | (mt[next] & 0x7fffffff);
    let x = (mt[slot] = mt[(slot + 397) % 624] ^ (pair >>> 1) ^ (pair & 1 ? 0x9908b0df : 0));
    slot = next;
    x ^= x >>> 11;
    x ^= (x << 7) & 0x9d2c5680;
    x ^= (x << 15) & 0xefc60000;
    x ^= x >>> 18;
    return (x & 0xffffff) / 16777216;
  };
}

const presets = { 'near zero': [0.1, 0.4], 'evenly spaced': [0.4, 0.7], 'near one': [0.6, 0.9] };
function simulate({ common, algorithm, params = {}, preset }) {
  const { n_bees: n, n_nests: m, seed, alpha, theta, gap, max_steps: horizon } = common;
  const beta = algorithm === 'cl_only' ? 0 : common.beta;
  const { eta = 0.2, s = 30, eta_b = 0.003, cap = 3, tau = 750, eps = 0.0001 } = params;
  if (
    !['baseline', 'cl_only', 'neutral', 'hu1', 'hu2', 'ac1', 'ac2'].includes(algorithm) ||
    !Number.isInteger(n) ||
    n < 2 ||
    n > 200 ||
    !Number.isInteger(m) ||
    m < 2 ||
    m > 12 ||
    !Number.isInteger(horizon) ||
    horizon < 10 ||
    horizon > 3000 ||
    !Number.isInteger(seed) ||
    seed < 0 ||
    seed > 1e6 ||
    alpha < 0 ||
    beta < 0 ||
    (algorithm === 'ac2' ? cap : 1) * alpha + beta > 1 + 1e-12 ||
    theta < 0.51 ||
    theta > 0.999 ||
    gap < 0 ||
    gap > 0.1 ||
    !presets[preset]
  ) {
    throw Error('Hãy kiểm tra cấu hình mô phỏng.');
  }
  const [lo, hi] = presets[preset];
  const q = Array.from({ length: m }, (_, i) =>
    i === m - 1 ? hi : lo + ((hi - lo) / (m - 1)) * i,
  );
  const arm = uniform(seed, 'arm'),
    noise = uniform(seed, 'reward');
  const partner = uniform(seed, 'partner'),
    coin = uniform(seed, 'copy');
  const rewards = new Float32Array(n),
    values = new Float32Array(n);
  const arms = new Uint8Array(n);
  let policy = new Float32Array(n * m).fill(1 / m),
    next = new Float32Array(n * m);
  let t90 = null;
  const frames = [[f(1 / m), 0, 0, 0, Array(m).fill(0), Array(m).fill(f(1 / m)), '@'.repeat(n)]];
  const ema = (old, r, k) => f(f(f(1 - k) * old) + f(f(k) * r));

  for (let t = 0; t < horizon; t++) {
    const visits = Array(m).fill(0);
    let total = 0,
      choices = '';
    for (let i = 0; i < n; i++) {
      const u = arm();
      let a = 0,
        cdf = policy[i * m];
      while (a < m - 1 && u > f(cdf)) cdf += policy[i * m + ++a];
      arms[i] = a;
      visits[a]++;
      choices += String.fromCharCode(a + 65);
      rewards[i] = f(q[a]) + f(f(gap) * f(2 * noise() - 1));
      total += rewards[i];
    }
    const rewardMean = f(total / n);
    const weight = f(algorithm === 'hu1' ? beta * Math.exp(-t / tau) : beta);
    let ok = 0,
      locked = 0;
    const means = Array(m).fill(0);
    for (let i = 0; i < n; i++) {
      const jump = 1 + Math.min(n - 2, Math.floor(f(partner() * (n - 1))));
      const j = (i + jump) % n;
      let copyChance = rewards[j],
        gain = rewards[i];
      if (algorithm === 'neutral') copyChance = rewardMean;
      if (algorithm === 'ac1') {
        // The first choice uses immediate rewards. Later choices use the previous EMA.
        const value = t ? values : rewards;
        const score = f(f(s) * f(value[j] - value[i]));
        copyChance = f(1 / f(1 + f(Math.exp(-score))));
      }
      if (algorithm === 'ac2') {
        values[i] = t ? ema(values[i], rewards[i], eta_b) : rewards[i];
        gain = Math.min(f(cap), f(rewards[i] / Math.max(values[i], f(0.001))));
      }
      const imitation = coin() < copyChance ? weight : 0;
      const rate = f(f(alpha) * gain);
      let top = -1,
        best = -1;
      for (let a = 0; a < m; a++) {
        const index = i * m + a,
          own = policy[index];
        const learn = f(rate * f(Number(arms[i] === a) - own));
        const copy = f(imitation * f(policy[j * m + a] - own));
        let p = f(f(own + learn) + copy);
        if (algorithm === 'hu2') p = f(f(f(1 - m * eps) * p) + f(eps));
        next[index] = p;
        means[a] += p;
        if (p > top) {
          top = p;
          best = a;
        }
      }
      if (top > f(theta)) {
        if (best === m - 1) ok++;
        else locked++;
      }
    }
    if (algorithm === 'ac1') {
      for (let i = 0; i < n; i++) values[i] = t ? ema(values[i], rewards[i], eta) : rewards[i];
    }
    [policy, next] = [next, policy];
    for (let a = 0; a < m; a++) means[a] = f(means[a] / n);
    const optimal = means[m - 1];
    if (t90 === null && optimal > 0.9) t90 = t + 1;
    frames.push([optimal, ok, locked, rewardMean, visits, means, choices]);
  }
  const config = {
    population: { size: n, runs: 1 },
    env: { preset, gap, n_action: m },
    seed,
    theta,
    rl: { alpha },
    coupling: { beta },
  };
  return { algorithm, q, frames, t90, config };
}

if (typeof module !== 'undefined') module.exports = simulate;
else
  self.onmessage = ({ data }) => {
    try {
      self.postMessage({ result: simulate(data) });
    } catch (e) {
      self.postMessage({ error: e.message });
    }
  };
