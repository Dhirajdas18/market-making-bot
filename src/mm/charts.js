(() => {
  const D = JSON.parse(document.getElementById("mm-charts").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const base = (x, y, extra = {}) => Object.assign({ margin: { l: 56, r: 16, t: 8, b: narrow() ? 120 : 72 },
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
    xaxis: Object.assign({ gridcolor: css("--grid"), automargin: true }, x),
    yaxis: Object.assign({ gridcolor: css("--grid"), automargin: true }, y),
    legend: { orientation: "h", y: narrow() ? -0.45 : -0.3, yanchor: "top" } }, extra);
  const cfg = { displaylogo: false, responsive: true };
  const pal = () => [css("--accent"), css("--accent-2"), css("--green"), css("--violet"), css("--muted")];
  const sel = document.getElementById("mi-sym");
  function impact() {
    const s = D.stats[sel.value], hs = [0, 1, 10, 60], c = pal();
    const ramp = [0.35, 0.5, 0.65, 0.82, 1];
    Plotly.react("c-impact", s.by_size.map((b, i) => ({
      x: hs, y: [0, b.impact_1s, b.impact_10s, b.impact_60s], mode: "lines+markers",
      name: "~" + Math.round(b.median_notional).toLocaleString() + " USDT",
      line: { color: c[0], width: 2 }, opacity: ramp[i], marker: { size: 8 },
      hovertemplate: "%{x} s: %{y:.3f} bp<extra>size fifth " + b.quintile + "</extra>" })),
      base({ title: "Seconds after the trade" }, { title: "Mid move (bp)" }), cfg);
  }
  function draw() {
    const c = pal(), syms = D.symbols;
    Plotly.react("c-decomp", [
      { type: "bar", name: "spread earned", x: syms, y: syms.map((s) => D.stats[s].touch.effective),
        marker: { color: c[0] }, hovertemplate: "%{x}: %{y:.3f} bp<extra>earned</extra>" },
      { type: "bar", name: "mid move against, 60 s", x: syms, y: syms.map((s) => D.stats[s].touch.impact_60s),
        marker: { color: c[1] }, hovertemplate: "%{x}: %{y:.3f} bp<extra>move in 60 s</extra>" }],
      base({}, { title: "bp of the mid" }, { barmode: "group" }), cfg);
    impact();
    Plotly.react("c-hourly", syms.map((s, i) => ({ x: [...Array(24).keys()],
      y: D.stats[s].hourly_bp.map((v) => v / D.stats[s].spread_bp), mode: "lines", name: s,
      line: { color: c[i], width: 2 }, hovertemplate: "%{x}:00 UTC: %{y:.2f}×<extra>" + s + "</extra>" })),
      base({ title: "Hour (UTC)", dtick: 3 }, { title: "Spread ÷ median" }), cfg);
    const pts = syms.map((s) => D.stats[s].roll_vs_true.filter((r) => r.roll !== null));
    const all = pts.flat().flatMap((r) => [r.roll, r.effective]);
    const lo = Math.min(...all) * 0.8, hi = Math.max(...all) * 1.25;
    Plotly.react("c-roll", [
      ...syms.map((s, i) => ({ x: pts[i].map((r) => r.effective), y: pts[i].map((r) => r.roll), mode: "markers", name: s,
        marker: { color: c[i], size: 9, line: { color: css("--surface"), width: 2 } },
        hovertemplate: "true %{x:.3f} bp, Roll %{y:.3f} bp<extra>" + s + "</extra>" })),
      { x: [lo, hi], y: [lo, hi], mode: "lines", name: "Roll = true", line: { color: css("--muted"), dash: "dash", width: 1 },
        hoverinfo: "skip" }],
      base({ title: "True spread (bp)", type: "log" }, { title: "Roll (bp)", type: "log" }), cfg);
  }
  sel.addEventListener("change", impact);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
