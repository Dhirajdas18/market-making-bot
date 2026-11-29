(() => {
  const D = JSON.parse(document.getElementById("mm-fills").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const base = (x, y, extra = {}) => Object.assign({ margin: { l: 56, r: 16, t: 8, b: narrow() ? 120 : 72 },
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
    xaxis: Object.assign({ gridcolor: css("--grid"), automargin: true }, x),
    yaxis: Object.assign({ gridcolor: css("--grid"), automargin: true }, y),
    legend: { orientation: "h", y: narrow() ? -0.45 : -0.3, yanchor: "top" } }, extra);
  const cfg = { displaylogo: false, responsive: true };
  const names = { through: "trade-through", fifo: "queue (FIFO)", capped: "queue, capped", touch: "any touch trade" };
  const sel = document.getElementById("fi-sym"), metric = document.getElementById("fi-metric");
  function rules() {
    const c = [css("--accent"), css("--accent-2"), css("--green"), css("--violet")], m = metric.value;
    const pct = m === "fill_rate";
    Plotly.react("c-fillrules", D.rules.map((r, i) => ({ type: "bar", name: names[r], x: D.symbols,
      y: D.symbols.map((s) => D.stats[s].rules[r][m] * (pct ? 100 : 1)), marker: { color: c[i] },
      hovertemplate: "%{x}: %{y:.2f}" + (pct ? "%" : " bp") + "<extra>" + names[r] + "</extra>" })),
      base({}, { title: pct ? "Filled within 60 s (%)" : "Maker gain (bp)" }, { barmode: "group" }), cfg);
  }
  function intensity() {
    const s = D.stats[sel.value];
    Plotly.react("c-intensity", [
      ...s.blocks.map((b, i) => ({ x: s.deltas, y: b.pred, mode: "lines", name: "fit without those days",
        showlegend: i === 0, line: { color: css("--accent-2"), width: 1, dash: "dot" }, hoverinfo: "skip" })),
      { x: s.deltas, y: s.fit, mode: "lines", name: "A·e^(−kδ), all days", line: { color: css("--accent-2"), width: 2 },
        hovertemplate: "%{x} bp: %{y:.4f}/s<extra>fit</extra>" },
      { x: s.deltas, y: s.obs, mode: "markers", name: "observed", marker: { color: css("--accent"), size: 8,
        line: { color: css("--surface"), width: 2 } }, hovertemplate: "%{x} bp: %{y:.4f}/s<extra>observed</extra>" }],
      base({ title: "Distance from the mid (bp)" }, { title: "Trades reaching it /s", type: "log" }), cfg);
  }
  function draw() { rules(); intensity(); }
  sel.addEventListener("change", intensity);
  metric.addEventListener("change", rules);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
