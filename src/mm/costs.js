(() => {
  const D = JSON.parse(document.getElementById("mm-costs").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const base = (x, y, extra = {}) => Object.assign({ margin: { l: 56, r: 16, t: 8, b: narrow() ? 120 : 72 },
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
    xaxis: Object.assign({ gridcolor: css("--grid"), automargin: true }, x),
    yaxis: Object.assign({ gridcolor: css("--grid"), automargin: true }, y),
    legend: { orientation: "h", y: narrow() ? -0.45 : -0.3, yanchor: "top" } }, extra);
  const cfg = { displaylogo: false, responsive: true };
  const sel = document.getElementById("co-est");
  function est() {
    const k = sel.value, floor = 0.1;
    const m = D.months, x = m.map((r) => Math.max(r[k], floor));
    Plotly.react("c-est", [
      { type: "scatter", mode: "markers", x, y: m.map((r) => r.truth), text: m.map((r) => r.symbol + " " + r.month),
        marker: { color: css("--accent"), size: 7, opacity: 0.8 }, name: "symbol-month",
        hovertemplate: "%{text}<br>estimate %{x:.2f} bp, true %{y:.2f} bp<extra></extra>" },
      { type: "scatter", mode: "lines", x: [0.1, 1000], y: [0.1, 1000], line: { color: css("--muted"), dash: "dash" },
        name: "estimate = truth", hoverinfo: "skip" }],
      base({ type: "log", title: "Estimate from daily bars (bp)", range: [-1, 3] },
        { type: "log", title: "True quoted spread (bp)" }), cfg);
  }
  function nse() {
    const yr = D.yearly.map((r) => r.year);
    const line = (k, name, color, dash) => ({ type: "scatter", mode: "lines+markers", name, x: yr,
      y: D.yearly.map((r) => r[k]), line: { color, width: 2, dash }, hovertemplate: "%{x}: %{y:.1f} bp<extra>" + name + "</extra>" });
    Plotly.react("c-nse", [line("imp1", "1 lakh, square-root law", css("--accent"), "solid"),
      line("imp10", "10 lakh, square-root law", css("--accent-2"), "solid"),
      line("pow1", "1 lakh, Binance slope", css("--accent"), "dot"),
      line("pow10", "10 lakh, Binance slope", css("--accent-2"), "dot"),
      { type: "scatter", mode: "lines", name: "flat 0.05%", x: [yr[0], yr[yr.length - 1]], y: [D.flat, D.flat],
        line: { color: css("--muted"), dash: "dash" }, hoverinfo: "skip" }],
      base({ title: "Year" }, { title: "bp of the order", rangemode: "tozero" }), cfg);
  }
  function draw() { est(); nse(); }
  sel.addEventListener("change", est);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
