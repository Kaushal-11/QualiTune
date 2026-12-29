// The search rules of src/qualitune/embed/fuse.py. tests/test_demo.py checks that both agree.

export const EXACT = 0, NAME = 1, YEAR = 2;

// Equal without punctuation, or one name extends the other: FOCUS and FOCUS ELECTRIC.
export function sameName(a, b) {
  const plain = (s) => s.replace(/[^\p{L}\p{N}_]/gu, "");
  if (plain(a) === plain(b)) return true;
  const words = (s) => s.split(/\s+/).filter(Boolean);
  const x = words(a), y = words(b), n = Math.min(x.length, y.length);
  return n > 0 && x.slice(0, n).join(" ") === y.slice(0, n).join(" ");
}

// Recall row to kind of match, closest kind first. A year of null matches any year.
export function matchVehicle(cars, make, model, year) {
  const models = cars[make] ?? {};
  const rowsOf = (m, y) =>
    y === null ? Object.values(models[m] ?? {}).flat() : (models[m]?.[y] ?? []);
  const out = new Map();
  const add = (rows, kind) => rows.forEach((r) => out.has(r) || out.set(r, kind));
  add(rowsOf(model, year), EXACT);
  for (const m of Object.keys(models)) {
    if (m && m !== model && sameName(m, model)) add(rowsOf(m, year), NAME);
  }
  if (year !== null) [year - 1, year + 1].forEach((y) => add(rowsOf(model, y), YEAR));
  return new Map([...out].sort((a, b) => a[0] - b[0]));
}

// Cosine similarity of one unit query with every int8 recall vector.
export function similarities(vectors, dim, query) {
  const out = new Float64Array(vectors.length / dim);
  for (let row = 0, at = 0; row < out.length; row++) {
    let dot = 0, norm = 0;
    for (let i = 0; i < dim; i++, at++) {
      dot += vectors[at] * query[i];
      norm += vectors[at] * vectors[at];
    }
    out[row] = dot / Math.sqrt(norm);
  }
  return out;
}

const top = (hits, k) => hits.sort((a, b) => b.score - a.score || a.row - b.row).slice(0, k);

// Text only: every recall, by similarity.
export function rankAll(sims, k = 10) {
  return top(Array.from(sims, (score, row) => ({ row, score, match: null })), k);
}

// Known vehicle: similarity, minus recall age, minus a penalty for a less exact match.
export function rankVehicle(matched, sims, issued, today, { weight, penalties }, spread, k = 10) {
  const hits = [];
  for (const [row, match] of matched) {
    const age = today - issued[row];
    if (age < 0) continue;
    const score = sims[row] / spread - weight * Math.log1p(age / 30) - penalties[match];
    hits.push({ row, score, match });
  }
  return top(hits, k);
}
