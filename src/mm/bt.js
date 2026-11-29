(() => {
  const D = JSON.parse(document.getElementById("mm-bt").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const base = (x, y, extra = {}) => Object.assign({ margin: { l: 56, r: 16, t: 8, b: narrow() ? 120 : 72 },
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
    xaxis: Object.assign({ gridcolor: css("--grid"), automargin: true }, x),
    yaxis: Object.assign({ gridcolor: css("--grid"), automargin: true }, y),
    legend: { orientation: "h", y: narrow() ? -0.45 : -0.3, yanchor: "top" } }, extra);
  const cfg = { displaylogo: false, responsive: true };
  const sel = document.getElementById("bt-sym");
  const label = (v) => v.replace("g", "γ ").replace("-micro", " micro").replace("-mid", " mid")
    .replace("-pull", " pull").replace("-all", "");
  function variants() {
    const st = D.stats[sel.value], names = Object.keys(st.variants).sort((a, b) => st.variants[a].mean - st.variants[b].mean);
    Plotly.react("c-bt-variants", [{ type: "bar", orientation: "h", y: names.map(label), x: names.map((v) => st.variants[v].mean),
      marker: { color: names.map((v) => (v === st.chosen ? css("--accent-2") : css("--accent"))) },
      hovertemplate: "%{y}: %{x:.1f} USDT/day<extra></extra>" }],
      base({ title: "Mean P&L per day (USDT)", zeroline: true }, {}, { showlegend: false }), cfg);
  }
  function parts() {
    const syms = D.symbols, c = [css("--accent"), css("--accent-2"), css("--green"), css("--violet")];
    const keys = [["spread", "spread earned", 1], ["inventory", "inventory moves", 1], ["fees", "fees", -1], ["funding", "funding", -1]];
    Plotly.react("c-bt-parts", keys.map(([k, n, s], i) => ({ type: "bar", name: n, x: syms,
      y: syms.map((x) => s * D.stats[x].parts[k]), marker: { color: c[i] },
      hovertemplate: "%{x}: %{y:+.1f} USDT/day<extra>" + n + "</extra>" })),
      base({}, { title: "USDT per day" }, { barmode: "group" }), cfg);
  }
  function check() {
    if (!D.check) return;
    const syms = Object.keys(D.check.results), c = [css("--accent"), css("--accent-2"), css("--green")];
    Plotly.react("c-bt-check", syms.map((s, i) => ({ type: "box", name: s, y: D.check.results[s].daily, marker: { color: c[i] },
      boxpoints: "all", jitter: 0.4, pointpos: 0, hovertemplate: "%{y:.1f} USDT<extra>" + s + "</extra>" })),
      base({}, { title: "P&L per check day (USDT)", zeroline: true }, { showlegend: false }), cfg);
  }
  function live() {
    if (!D.live) return;
    const lab = D.live.map((r) => r.symbol.replace("USDT", "") + " " + r.variant.replace("-micro", "")
      .replace("-all", "").replace("-pull", " pull") + ", " + Math.round(r.hours * 60) + " min");
    const mk = (name, key, color) => ({ type: "bar", orientation: "h", name, y: lab,
      x: D.live.map((r) => r[key]), marker: { color },
      hovertemplate: "%{y}: %{x:+.2f} USDT/h<extra>" + name + "</extra>" });
    Plotly.react("c-bt-live", [mk("live", "pnl_per_hour", css("--accent")), mk("2023 days", "fit_per_hour", css("--muted")),
      mk("2024 check", "check_per_hour", css("--accent-2"))],
      base({ title: "USDT per hour" }, { autorange: "reversed", automargin: true }, { barmode: "group" }), cfg);
  }
  function draw() { variants(); parts(); check(); live(); }
  sel.addEventListener("change", variants);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
