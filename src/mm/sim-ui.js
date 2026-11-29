(() => {
  const D = JSON.parse(document.getElementById("mm-model").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const base = (x, y, extra = {}) => Object.assign({ margin: { l: 56, r: 16, t: 8, b: narrow() ? 120 : 72 },
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
    xaxis: Object.assign({ gridcolor: css("--grid"), automargin: true }, x),
    yaxis: Object.assign({ gridcolor: css("--grid"), automargin: true }, y),
    legend: { orientation: "h", y: narrow() ? -0.45 : -0.3, yanchor: "top" } }, extra);
  const cfg = { displaylogo: false, responsive: true };
  const names = { inventory: "Avellaneda–Stoikov", symmetric: "Symmetric", glft: "GLFT (exact)" };
  const col = () => ({ inventory: css("--accent"), symmetric: css("--accent-2"), glft: css("--green") });
  const $ = (id) => document.getElementById(id);
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const sd = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((x) => (x - m) ** 2))); };
  let last = null;
  function params() {
    return { s0: 100, T: 1, dt: 0.005, gamma: +$("p-gamma").value, sigma: +$("p-sigma").value, k: +$("p-k").value,
             A: +$("p-A").value, q_max: +$("p-Q").value };
  }
  function run() {
    const p = params(), n = +$("p-n").value, seed = +$("p-seed").value;
    if (!MM.validParams(Object.assign({ seed }, p))) {
      $("sim-status").textContent = "Every input must be a positive number, and the inventory cap a whole number from 1 to 30.";
      return;
    }
    $("sim-status").textContent = "Running…";
    setTimeout(() => {
      last = {};
      for (const st of Object.keys(names)) last[st] = MM.simulate(st, p, n, seed);
      $("sim-rows").innerHTML = Object.keys(names).map((st) => {
        const r = last[st], m = mean(r.profit), s = sd(r.profit);
        return `<tr><th scope="row">${names[st]}</th><td>${m.toFixed(1)}</td><td>${s.toFixed(1)}</td>` +
          `<td>${(m / s).toFixed(1)}</td><td>${sd(r.finalQ).toFixed(1)}</td></tr>`;
      }).join("");
      $("sim-status").textContent = `${n} simulated days per strategy, the same random numbers for each.`;
      draw();
    }, 20);
  }
  function draw() {
    const c = col();
    if (last) {
      const st = $("p-show").value, r = last[st].path, t = r.s.map((_, i) => i * 0.005);
      const fin = (a) => a.map((x) => (isFinite(x) ? x : null));
      Plotly.react("c-sim-path", [
        { x: t, y: fin(r.ask), name: "ask", line: { color: css("--accent-2"), width: 1.5 }, hovertemplate: "%{y:.2f}<extra>ask</extra>" },
        { x: t, y: r.s, name: "mid", line: { color: css("--text"), width: 2 }, hovertemplate: "%{y:.2f}<extra>mid</extra>" },
        { x: t, y: fin(r.bid), name: "bid", line: { color: css("--accent"), width: 1.5 }, hovertemplate: "%{y:.2f}<extra>bid</extra>" },
        { x: t, y: r.q, name: "inventory", yaxis: "y2", line: { color: css("--green"), width: 1.5, shape: "hv" },
          hovertemplate: "%{y}<extra>inventory</extra>" }],
        base({ title: "Time (fraction of the day)", anchor: "y2" }, { title: "Price", domain: [0.38, 1] },
          { yaxis2: { title: "Units", domain: [0, 0.28], gridcolor: css("--grid"), zeroline: true } }), cfg);
      const all = Object.values(last).flatMap((r) => r.profit);
      const lo = Math.min(...all), hi = Math.max(...all), bins = { start: lo, end: hi, size: (hi - lo) / 40 || 1 };
      Plotly.react("c-sim-hist", Object.keys(names).map((s) => ({ type: "histogram", x: last[s].profit, name: names[s],
        opacity: 0.55, marker: { color: c[s] }, xbins: bins, hovertemplate: "%{x}: %{y} days<extra>" + names[s] + "</extra>" })),
        base({ title: "Profit at the end of the day" }, { title: "Days" }, { barmode: "overlay" }), cfg);
    }
    const short = { inventory: "AS", symmetric: "symmetric", glft: "GLFT" };
    const rows = D.rows.slice().reverse();  // first row at the top
    const lab = rows.map((r) => `γ ${r.gamma} ${short[r.strategy]}`);
    Plotly.react("c-paper", [
      { type: "bar", orientation: "h", name: "this simulator", showlegend: false, y: lab, x: rows.map((r) => r.profit),
        error_x: { type: "data", array: rows.map((r) => r.sd_profit), color: css("--text-2") },
        marker: { color: rows.map((r) => c[r.strategy]) }, hovertemplate: "%{y}: %{x:.1f}<extra>this simulator</extra>" },
      { type: "scatter", mode: "markers", name: "paper (1,000 days)", y: lab, x: rows.map((r) => (r.paper ? r.paper[1] : null)),
        marker: { color: css("--text"), symbol: "diamond", size: 10, line: { color: css("--surface"), width: 2 } },
        hovertemplate: "%{y}: %{x:.1f}<extra>paper</extra>" }],
      base({ title: "Mean profit (± 1 sd)", rangemode: "tozero" }, {}, { showlegend: true }), cfg);
  }
  $("sim-run").addEventListener("click", run);
  $("p-show").addEventListener("change", draw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  run();
})();
