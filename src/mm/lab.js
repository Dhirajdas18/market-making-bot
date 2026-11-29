// The market-making simulator: the same steps as mm/sim.py and quotes as mm/quoting.py,
// checked against Python in CI (tests/test_lab_js.py). No inputs leave the page.
const MM = (() => {
  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), a | 1) >>> 0;
      t = ((t + (Math.imul(t ^ (t >>> 7), t | 61) >>> 0)) >>> 0) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const asSpread = (g, sig, tau, k) => g * sig * sig * tau + (2 / g) * Math.log1p(g / k);
  function asQuotes(s, q, g, sig, tau, k) {
    const r = s - q * g * sig * sig * tau, h = asSpread(g, sig, tau, k) / 2;
    return [r - h, r + h];
  }
  // exp(-M*tau)*1 by scaling and squaring a Taylor series; M tridiagonal (alpha*q^2, -eta)
  function expmVec(Q, alpha, eta, tau) {
    const n = 2 * Q + 1, M = [];
    let norm = 0;
    for (let i = 0; i < n; i++) {
      M.push(new Float64Array(n));
      const q = i - Q;
      M[i][i] = -alpha * q * q * tau;
      if (i > 0) M[i][i - 1] = eta * tau;
      if (i < n - 1) M[i][i + 1] = eta * tau;
      norm = Math.max(norm, Math.abs(M[i][i]) + 2 * eta * tau);
    }
    const sq = Math.max(0, Math.ceil(Math.log2(norm)) + 1), sc = 2 ** -sq;
    const mul = (A, B) => A.map((row) => {
      const out = new Float64Array(n);
      for (let k = 0; k < n; k++) if (row[k] !== 0) for (let j = 0; j < n; j++) out[j] += row[k] * B[k][j];
      return out;
    });
    const As = M.map((r) => r.map((x) => x * sc));
    let E = As.map((_, i) => { const r = new Float64Array(n); r[i] = 1; return r; });
    let term = E.map((r) => r.slice());
    for (let m = 1; m <= 20; m++) {
      term = mul(term, As).map((r) => r.map((x) => x / m));
      E = E.map((r, i) => r.map((x, j) => x + term[i][j]));
    }
    for (let i = 0; i < sq; i++) {
      E = mul(E, E);
      const big = Math.max(...E.map((r) => Math.max(...r)));  // rescale: only ratios matter
      if (big > 1e100 || big < 1e-100) E = E.map((r) => r.map((x) => x / big));
    }
    return E.map((r) => r.reduce((a, b) => a + b, 0));
  }
  function glftExact(Q, g, sig, A, k, tau) {
    const alpha = k * g * sig * sig / 2, eta = A * (1 + g / k) ** -(1 + k / g);
    const v = expmVec(Q, alpha, eta, tau), base = Math.log1p(g / k) / g, n = 2 * Q + 1;
    const bid = new Array(n).fill(Infinity), ask = new Array(n).fill(Infinity);
    for (let i = 0; i < n - 1; i++) bid[i] = (Math.log(v[i]) - Math.log(v[i + 1])) / k + base;
    for (let i = 1; i < n; i++) ask[i] = (Math.log(v[i]) - Math.log(v[i - 1])) / k + base;
    return [bid, ask];
  }
  function avgSpread(p) {
    const n = Math.round(p.T / p.dt);
    let s = 0;
    for (let i = 0; i < n; i++) s += asSpread(p.gamma, p.sigma, p.T - i * p.dt, p.k);
    return s / n;
  }
  // One strategy over nPaths paths; uniforms drawn step by step, path by path, 3 per path-step.
  function simulate(strategy, p, nPaths, seed) {
    const rnd = mulberry32(seed), n = Math.round(p.T / p.dt), half = avgSpread(p) / 2, Q = p.q_max;
    const s = new Float64Array(nPaths).fill(p.s0), q = new Int32Array(nPaths), cash = new Float64Array(nPaths);
    const path = { s: [], bid: [], ask: [], q: [] };
    for (let i = 0; i < n; i++) {
      const tau = p.T - i * p.dt;
      const tab = strategy === "glft" ? glftExact(Q, p.gamma, p.sigma, p.A, p.k, tau) : null;
      for (let j = 0; j < nPaths; j++) {
        let bid, ask;
        if (strategy === "inventory") [bid, ask] = asQuotes(s[j], q[j], p.gamma, p.sigma, tau, p.k);
        else if (strategy === "symmetric") [bid, ask] = [s[j] - half, s[j] + half];
        else [bid, ask] = [s[j] - tab[0][q[j] + Q], s[j] + tab[1][q[j] + Q]];
        const u0 = rnd(), u1 = rnd(), u2 = rnd();
        const hitA = u1 < p.A * Math.exp(-p.k * (ask - s[j])) * p.dt;
        const hitB = u2 < p.A * Math.exp(-p.k * (s[j] - bid)) * p.dt;
        if (hitA) { cash[j] += ask; q[j] -= 1; }
        if (hitB) { cash[j] -= bid; q[j] += 1; }
        if (j === 0) { path.s.push(s[0]); path.bid.push(bid); path.ask.push(ask); path.q.push(q[0]); }
        s[j] += (u0 < 0.5 ? 1 : -1) * p.sigma * Math.sqrt(p.dt);
      }
    }
    const profit = Array.from(cash, (c, j) => c + q[j] * s[j]);
    return { profit, finalQ: Array.from(q), path };
  }
  // Inputs the simulator accepts: positive finite numbers, an integer inventory cap of 1 to 30.
  function validParams(p) {
    const pos = ["gamma", "sigma", "k", "A", "seed"].every((key) => Number.isFinite(p[key]) && p[key] > 0);
    return pos && Number.isInteger(p.q_max) && p.q_max >= 1 && p.q_max <= 30;
  }
  return { mulberry32, asSpread, asQuotes, glftExact, simulate, validParams };
})();
if (typeof module !== "undefined") module.exports = MM;
