import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0";
import { EXACT, NAME, matchVehicle, rankAll, rankVehicle, similarities } from "./search.js";

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = "./models/";

const $ = (id) => document.getElementById(id);
const SHOWN = 3;
const EXAMPLES = [
  ["Fire while parked", "Smoke came from under the hood while the car was parked and switched off overnight. The fire department said it started near the engine.", "HYUNDAI", "TUCSON", "2019"],
  ["Phantom braking", "Driving on the highway with nothing in front of me, the car suddenly slammed on the brakes by itself. I was almost hit from behind.", "TESLA", "MODEL 3", "2021"],
  ["Blank backup camera", "My 2021 Ford Explorer has a problem with the backup camera. When I shift into reverse the screen stays black, so I cannot see behind the car. The dealer could not fix it."],
  ["BMW brakes", "A brake warning came on and the pedal went hard. I had to push with all my strength to stop.", "BMW", "X5", "2024"],
];
let recalls, cars, settings, vehiclesOf;
const engines = {};

const say = (text) => { $("status").textContent = text; };
const getJson = async (name) => {
  const response = await fetch(`data/${name}.json`);
  if (!response.ok) throw new Error(`${name}.json: ${response.status}`);
  return response.json();
};

function engine(name) {
  // A failed download is forgotten, so that the next click tries again.
  engines[name] ??= loadEngine(name).catch((e) => { delete engines[name]; throw e; });
  return engines[name];
}

async function loadEngine(name) {
  const bar = $("bar");
  const progress = (e) => {
    if (e.status === "progress" && e.file.endsWith(".onnx") && e.total) {
      bar.hidden = false;
      bar.value = e.loaded / e.total;
    }
  };
  try {
    const [response, embed] = await Promise.all([
      fetch(`data/${name}.bin`),
      pipeline("feature-extraction", name, { dtype: "q8", device: "wasm", progress_callback: progress }),
    ]);
    if (!response.ok) throw new Error(`${name}.bin: ${response.status}`);
    return { embed, vectors: new Int8Array(await response.arrayBuffer()), ...settings.models[name] };
  } finally {
    bar.hidden = true;
  }
}

async function search(name, text, car) {
  const { embed, vectors, dim, spread } = await engine(name);
  const output = await embed(settings.prompt + text, { pooling: "cls", normalize: true });
  const sims = similarities(vectors, dim, output.data);
  if (!car.model) return rankAll(sims);
  const matched = matchVehicle(cars, car.make, car.model, car.year);
  const today = Math.floor(Date.now() / 86400000);
  return rankVehicle(matched, sims, recalls.issued, today, settings, spread);
}

function element(tag, text, className) {
  const e = document.createElement(tag);
  if (text) e.textContent = text;
  if (className) e.className = className;
  return e;
}

function carLine(row, match, car) {
  if (match !== null) {
    if (match === EXACT) return `Covers the ${car.make} ${car.model}${car.year ? ` ${car.year}` : ""}`;
    return match === NAME ? "Covers a car with a similar model name" : "Covers this model, one year earlier or later";
  }
  const list = vehiclesOf[row];
  const rest = list.length - SHOWN;
  return `Cars: ${list.slice(0, SHOWN).join(", ")}${rest > 0 ? ` and ${rest} more` : ""}`;
}

function card(hit, rank, car) {
  const { row, match } = hit, id = recalls.campaign[row];
  const item = element("li", "", "hit"), title = element("h3", `${rank}. Recall `);
  const link = element("a", id);
  link.href = `https://www.nhtsa.gov/recalls?nhtsaId=${encodeURIComponent(id)}`;
  link.target = "_blank";
  link.rel = "noopener";
  title.append(link);
  const issued = new Date(recalls.issued[row] * 86400000);
  const day = issued.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  const count = recalls.affected[row];
  item.append(
    title,
    element("p", `${day}${count ? `, ${count.toLocaleString("en-US")} vehicles` : ""}`, "meta"),
    element("p", carLine(row, match, car), "meta"),
    element("p", recalls.defect[row]),
    element("p", recalls.consequence[row], "meta"),
  );
  return item;
}

function column(title, hits, car) {
  const box = element("div", "", "column"), list = element("ol");
  box.append(element("h2", title));
  if (!hits.length) box.append(element("p", "No recall in the data covers this car. Try another year, or search without a car."));
  const cards = hits.map((h, i) => card(h, i + 1, car));
  list.append(...cards.slice(0, 5));
  box.append(list);
  if (cards.length > 5) {
    const more = element("button", `Show ${cards.length - 5} more`, "more");
    more.type = "button";
    more.onclick = () => { list.append(...cards.slice(5)); more.remove(); };
    box.append(more);
  }
  return box;
}

function fill(select, first, values) {
  select.replaceChildren(new Option(first, ""), ...values.map((v) => new Option(v, v)));
  select.disabled = !values.length;
}

function showModels() {
  const make = $("make").value;
  fill($("model"), make ? "Choose a model" : "Choose a make first", Object.keys(cars[make] ?? {}).filter(Boolean));
  showYears();
}

function showYears() {
  const years = Object.keys(cars[$("make").value]?.[$("model").value] ?? {});
  // 9999 is how the data writes an unknown year.
  fill($("year"), "Any year", years.filter((y) => y !== "9999").reverse());
}

async function submit(event) {
  event?.preventDefault();
  const text = $("text").value.trim();
  if (!text || $("go").disabled) return;
  const year = $("year").value;
  const car = { make: $("make").value, model: $("model").value, year: year ? Number(year) : null };
  if (car.make && !car.model) {
    say("Choose a model too, or set the make back to “Any make”.");
    $("model").focus();
    return;
  }
  const both = $("compare").checked;
  $("go").disabled = true;
  say(both && !engines.untuned ? "Loading the second model (about 43 MB, once)…" : "Searching…");
  try {
    const columns = [column(both ? "After fine-tuning" : "Closest recalls", await search("tuned", text, car), car)];
    if (both) columns.push(column("Before fine-tuning", await search("untuned", text, car), car));
    $("results").classList.toggle("two", both);
    $("results").replaceChildren(...columns);
    say(car.model ? "Searched the recalls of this car." : "Searched the recalls of all cars. Name the car in the text or choose it above for better results.");
  } catch (error) {
    console.error(error);
    say("The search did not work. Check your connection and try again.");
  }
  $("go").disabled = false;
}

function example([, text, make = "", model = "", year = ""]) {
  $("text").value = text;
  $("make").value = make;
  showModels();
  $("model").value = model;
  showYears();
  $("year").value = year;
  submit();
}

async function start() {
  say("Loading the search model (about 50 MB, only on the first visit)…");
  [recalls, cars, settings] = await Promise.all(["recalls", "cars", "settings"].map(getJson));
  // The library keeps models in this cache by file name: a new build needs a new cache.
  env.cacheKey = `qualitune-${settings.version}`;
  vehiclesOf = recalls.campaign.map(() => new Set());
  for (const [make, models] of Object.entries(cars)) {
    for (const [model, years] of Object.entries(models)) {
      for (const rows of Object.values(years)) rows.forEach((r) => vehiclesOf[r].add(`${make} ${model}`));
    }
  }
  vehiclesOf = vehiclesOf.map((s) => [...s]);
  $("count").textContent = recalls.campaign.length.toLocaleString("en-US");
  $("newest").textContent = settings.newest;
  fill($("make"), "Any make", Object.keys(cars).filter(Boolean));
  $("make").onchange = showModels;
  $("model").onchange = showYears;
  await engine("tuned");
  for (const e of EXAMPLES) {
    const button = element("button", e[0]);
    button.type = "button";
    button.onclick = () => example(e);
    $("examples").append(button);
  }
  $("form").onsubmit = submit;
  $("go").disabled = false;
  say("Ready.");
}

start().catch((error) => {
  console.error(error);
  say("The page could not load its data. Reload it to try again.");
});
