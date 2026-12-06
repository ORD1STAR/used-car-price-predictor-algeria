"use strict";

const $ = (id) => document.getElementById(id);

function fillSelect(select, values) {
  select.innerHTML = "";
  for (const v of values) {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    select.appendChild(opt);
  }
}

function formatDA(value) {
  return new Intl.NumberFormat("fr-DZ").format(value) + " DA";
}

async function loadMeta() {
  const meta = await (await fetch("/meta")).json();
  fillSelect($("brand"), Object.keys(meta.brands));
  const updateModels = () => fillSelect($("model"), meta.brands[$("brand").value] || []);
  $("brand").addEventListener("change", updateModels);
  updateModels();
  fillSelect($("wilaya"), meta.wilayas);
  if (meta.wilayas.includes("Alger")) $("wilaya").value = "Alger";
  fillSelect($("fuel"), meta.fuels);
  fillSelect($("gearbox"), meta.gearboxes);
}

function readForm() {
  const body = {
    brand: $("brand").value,
    model: $("model").value,
    year: Number($("year").value),
    mileage: Number($("mileage").value),
    wilaya: $("wilaya").value,
    fuel: $("fuel").value,
    gearbox: $("gearbox").value,
  };
  if ($("price").value) body.price = Number($("price").value);
  return body;
}

async function onSubmit(event) {
  event.preventDefault();
  $("error").hidden = true;
  const resp = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(readForm()),
  });
  const data = await resp.json();
  if (!resp.ok) {
    $("error").textContent = typeof data.detail === "string" ? data.detail : "Entrée invalide";
    $("error").hidden = false;
    return;
  }
  renderResult(data);
  barChart($("factors"), data.factors);
  await renderSimilar(readForm(), data.predicted_price);
}

async function renderSimilar(car, predicted) {
  const params = new URLSearchParams({
    brand: car.brand, model: car.model, year: car.year, mileage: car.mileage, fuel: car.fuel,
  });
  const resp = await fetch(`/similar?${params}`);
  if (!resp.ok) return;
  const body = await resp.json();
  scatterChart($("scatter"), body.listings, car, predicted);
}

function renderResult(data) {
  $("predicted").textContent = formatDA(data.predicted_price);
  $("range").textContent = `${formatDA(data.low)} – ${formatDA(data.high)}`;
  const verdictBox = $("verdict");
  if (data.verdict) {
    verdictBox.className = `verdict verdict-${data.verdict.label}`;
    verdictBox.dataset.label = data.verdict.label;
    $("verdict-label").textContent = data.verdict.message;
    const pct = (data.verdict.gap * 100).toFixed(1);
    $("gap").textContent = `${data.verdict.gap > 0 ? "+" : ""}${pct} %`;
    verdictBox.hidden = false;
    $("gap-card").hidden = false;
  } else {
    verdictBox.hidden = true;
    $("gap-card").hidden = true;
  }
  $("result").hidden = false;
}

$("car-form").addEventListener("submit", onSubmit);
loadMeta();
