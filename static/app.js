"use strict";

const $ = (id) => document.getElementById(id);

function num(value, digits = 2) {
  if (value === null || value === undefined) return "—";
  return Number(value).toFixed(digits);
}

function metric(label, value, suffix = "", good = false) {
  return `<div class="metric">
    <div class="metric-label">${label}</div>
    <div class="metric-value${good ? " good" : ""}">${value}${suffix}</div>
  </div>`;
}

function shapeRows(shape) {
  const m = shape.measured;
  const g = shape.gt;
  const rows = [];
  const push = (label, meas, gt) => {
    const good = Math.abs(meas - gt) < 0.5;
    rows.push(`<tr><td>${label}</td>
      <td>${num(meas, 2)}</td><td>${num(gt, 2)}</td>
      <td class="${good ? "good" : "bad"}">${num(Math.abs(meas - gt), 3)}</td></tr>`);
  };
  if ("width" in m) {
    push("width (mm)", m.width, g.width);
    push("height (mm)", m.height, g.height);
  } else if ("diameter" in m) {
    push("diameter (mm)", m.diameter, g.diameter);
  } else if ("edges" in m) {
    m.edges.forEach((e, i) => push(`edge ${i + 1} (mm)`, e, g.edges[i]));
  }
  return rows.join("");
}

function renderObjects(objects) {
  $("object-rig").textContent =
    `Calibrated rig: f = ${num(objects.rig.f, 0)} px · baseline B = ${objects.rig.B_mm} mm · ` +
    `principal point (${objects.rig.cx}, ${objects.rig.cy}).`;

  const container = $("object-cards");
  container.innerHTML = "";

  const order = ["rectangle", "circle", "pentagon"];
  order.forEach((name) => {
    const s = objects[name];
    const card = document.createElement("section");
    card.className = "obj-card";

    const title = document.createElement("h3");
    title.textContent = `${name.charAt(0).toUpperCase() + name.slice(1)} · depth ${num(s.Z_gt, 0)} mm`;

    const metrics = document.createElement("div");
    metrics.className = "metrics metrics-2";
    metrics.innerHTML =
      metric("Triangulated depth Z", num(s.Z, 1), " mm", true) +
      metric("Disparity d", num(s.disparity, 2), " px");

    const figure = document.createElement("figure");
    figure.className = "panel";
    const img = document.createElement("img");
    img.src = objects.figures[name];
    img.alt = `${name} stereo measurement`;
    img.loading = "lazy";
    const cap = document.createElement("figcaption");
    cap.textContent = "left (measured, green) + right camera";
    figure.appendChild(img);
    figure.appendChild(cap);

    const table = document.createElement("div");
    table.className = "table-wrap";
    table.innerHTML =
      "<table><thead><tr><th>Quantity</th><th>Measured</th><th>Ground truth</th><th>|err|</th></tr></thead>" +
      `<tbody>${shapeRows(s)}</tbody></table>`;

    card.appendChild(title);
    card.appendChild(metrics);
    card.appendChild(figure);
    card.appendChild(table);
    container.appendChild(card);
  });
}

function renderRoom(room, frames, figures) {
  // headline metrics: measured (final frame) vs ground truth
  const f = frames[frames.length - 1];
  $("room-metrics").innerHTML =
    metric("Width", `${num(f.width, 2)} / ${num(room.gt.width, 1)}`, " m", true) +
    metric("Height", `${num(f.height, 2)} / ${num(room.gt.height, 1)}`, " m", true) +
    metric("Length", `${num(f.length, 2)} / ${num(room.gt.length, 1)}`, " m", true) +
    metric("Length max err", num(room.length.max, 3), " m", true);

  // error table
  const table = document.createElement("div");
  table.className = "table-wrap";
  const row = (label, gt, s) =>
    `<tr><td>${label}</td><td>${num(gt, 1)} m</td><td>${num(s.mean, 3)} m</td><td>${num(s.max, 3)} m</td></tr>`;
  table.innerHTML =
    "<table><thead><tr><th>Dimension</th><th>Ground truth</th><th>Mean |err|</th><th>Max |err|</th></tr></thead>" +
    `<tbody>
      ${row("width", room.gt.width, room.width)}
      ${row("height", room.gt.height, room.height)}
      ${row("length", room.gt.length, room.length)}
    </tbody></table>`;
  $("room-metrics").insertAdjacentElement("afterend", table);

  $("room-frame").src = figures.frame;
  $("room-trajectory").src = figures.trajectory;
  $("room-preview").src = figures.preview;
  $("room-frame-cap").textContent =
    `Detected far wall (orange) + colourised disparity for a mid-walk frame · ` +
    `W=${num(frames[Math.floor(frames.length / 2)].width, 2)} m · ` +
    `H=${num(frames[Math.floor(frames.length / 2)].height, 2)} m · ` +
    `L=${num(frames[Math.floor(frames.length / 2)].length, 2)} m`;
}

async function loadResults() {
  try {
    const resp = await fetch("/api/results");
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const data = await resp.json();
    if (data.error) throw new Error(data.error);

    renderObjects(data);
    renderRoom(data.room, data.room_frames, data.figures);

    $("objects").hidden = false;
    $("room").hidden = false;
  } catch (err) {
    const el = $("error");
    el.textContent = "Error: " + err.message;
    el.hidden = false;
  }
}

loadResults();
