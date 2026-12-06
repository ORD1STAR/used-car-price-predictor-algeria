"use strict";

// Small SVG chart helpers, no external library.
const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}, text) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== undefined) el.textContent = text;
  return el;
}

function shortDA(value) {
  const m = value / 1e6;
  return `${m.toFixed(m < 10 ? 1 : 0)} M`;
}

// Scatter of mileage (x) vs price (y). `user` is highlighted, `predicted` is a horizontal line.
function scatterChart(container, points, user, predicted) {
  const W = 640, H = 320, M = { top: 16, right: 16, bottom: 40, left: 56 };
  const xs = [...points.map((p) => p.mileage), user.mileage];
  const ys = [...points.map((p) => p.price), predicted, ...(user.price ? [user.price] : [])];
  const xMin = Math.min(...xs), xMax = Math.max(...xs) || 1;
  const yMin = Math.min(...ys) * 0.9, yMax = Math.max(...ys) * 1.1;
  const x = (v) => M.left + ((v - xMin) / (xMax - xMin || 1)) * (W - M.left - M.right);
  const y = (v) => H - M.bottom - ((v - yMin) / (yMax - yMin || 1)) * (H - M.top - M.bottom);

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Voitures similaires" });
  svg.appendChild(svgEl("line", { x1: M.left, y1: H - M.bottom, x2: W - M.right, y2: H - M.bottom, class: "axis" }));
  svg.appendChild(svgEl("line", { x1: M.left, y1: M.top, x2: M.left, y2: H - M.bottom, class: "axis" }));
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + ((yMax - yMin) * i) / 4;
    svg.appendChild(svgEl("text", { x: M.left - 6, y: y(yv) + 4, class: "tick", "text-anchor": "end" }, shortDA(yv)));
    const xv = xMin + ((xMax - xMin) * i) / 4;
    svg.appendChild(svgEl("text", { x: x(xv), y: H - M.bottom + 16, class: "tick", "text-anchor": "middle" }, `${Math.round(xv / 1000)}k`));
  }
  svg.appendChild(svgEl("text", { x: W / 2, y: H - 4, class: "axis-label", "text-anchor": "middle" }, "Kilométrage (km)"));

  svg.appendChild(svgEl("line", { x1: M.left, y1: y(predicted), x2: W - M.right, y2: y(predicted), class: "predicted-line" }));
  for (const p of points) {
    const dot = svgEl("circle", { cx: x(p.mileage), cy: y(p.price), r: 5, class: "dot" });
    dot.appendChild(svgEl("title", {}, `${p.model} ${p.year} – ${p.mileage} km – ${shortDA(p.price)} DA`));
    svg.appendChild(dot);
  }
  const userY = user.price ? user.price : predicted;
  svg.appendChild(svgEl("circle", { cx: x(user.mileage), cy: y(userY), r: 8, class: "dot user" }));

  container.replaceChildren(svg);
}

// Horizontal bars for price factors: positive = green, negative = red.
function barChart(container, factors) {
  const W = 640, row = 30, M = { left: 140, right: 90 };
  const H = row * factors.length + 10;
  const maxAbs = Math.max(...factors.map((f) => Math.abs(f.impact_da)), 1);
  const mid = M.left + (W - M.left - M.right) / 2;
  const half = (W - M.left - M.right) / 2;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Facteurs du prix" });
  svg.appendChild(svgEl("line", { x1: mid, y1: 0, x2: mid, y2: H, class: "axis" }));
  factors.forEach((f, i) => {
    const w = (Math.abs(f.impact_da) / maxAbs) * half;
    const yTop = 5 + i * row;
    const up = f.impact_da >= 0;
    svg.appendChild(svgEl("text", { x: M.left - 8, y: yTop + 17, class: "bar-label", "text-anchor": "end" }, f.label));
    svg.appendChild(svgEl("rect", { x: up ? mid : mid - w, y: yTop + 4, width: Math.max(w, 1), height: row - 10, class: up ? "bar up" : "bar down" }));
    const sign = up ? "+" : "−";
    svg.appendChild(svgEl("text", { x: W - 4, y: yTop + 17, class: "bar-value", "text-anchor": "end" },
      `${sign}${new Intl.NumberFormat("fr-DZ").format(Math.abs(Math.round(f.impact_da)))} DA`));
  });
  container.replaceChildren(svg);
}
