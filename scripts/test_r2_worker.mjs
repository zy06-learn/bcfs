// Tests for the round 2 survey API (worker/r2.js) against an in-memory SQLite stand-in for D1.
// Run: node scripts/test_r2_worker.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { handleR2, decodeRow, R2_DIMENSIONS } from "../worker/r2.js";
import { R2_BATCHES, R2_ITEMS, R2_BLIND_KEY } from "../worker/r2_data.js";

function makeD1() {
  const db = new DatabaseSync(":memory:");
  db.exec(readFileSync(new URL("../migrations/0004_create_r2_tables.sql", import.meta.url), "utf8"));
  const stmt = (sql, params = []) => ({
    bind: (...p) => stmt(sql, p),
    async run() {
      await Promise.resolve();
      const r = db.prepare(sql).run(...params);
      return { meta: { changes: Number(r.changes) } };
    },
    async first() {
      await Promise.resolve();
      return db.prepare(sql).get(...params) ?? null;
    },
    async all() {
      await Promise.resolve();
      return { results: db.prepare(sql).all(...params) };
    },
  });
  return { raw: db, prepare: (sql) => stmt(sql), batch: async (list) => Promise.all(list.map((s) => s.run())) };
}

const env = { DB: makeD1(), SURVEY_ADMIN_TOKEN: "secret", R2_NOW: "2026-12-01T10:00:00.000Z" };
const json = (value, status = 200) => new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });

async function call(method, path, body) {
  const url = new URL(`http://localhost${path}`);
  const req = new Request(url, { method, headers: { "Content-Type": "application/json" }, body: body ? JSON.stringify(body) : undefined });
  const res = await handleR2(req, env, url, json);
  const text = await res.text();
  return { status: res.status, data: res.headers.get("Content-Type")?.includes("json") ? JSON.parse(text) : text };
}

function fullAnswer(name, evalId, preference = "A_better", score = 4) {
  const ratings = {};
  for (const side of ["A", "B"]) for (const d of R2_DIMENSIONS) ratings[`${side}_${d}`] = score;
  return { name, eval_id: evalId, preference, ratings, comment: "" };
}

// Data shape
assert.equal(Object.keys(R2_ITEMS).length, 50);
assert.equal(R2_BATCHES.length, 67);
const perItem = {};
for (const b of R2_BATCHES) {
  assert.equal(new Set(b).size, b.length, "no repeated item inside a batch");
  for (const e of b) perItem[e] = (perItem[e] || 0) + 1;
}
assert.ok(Object.values(perItem).every((n) => n === 4), "four copies of every item");
assert.ok(Object.values(R2_ITEMS).every((it) => !("summary_A_source" in it)), "public items carry no labels");

// 0. Before anyone starts: every batch is open and 67 people are needed for 200 annotations.
let fresh = await call("GET", "/api/r2/progress?token=secret");
assert.equal(fresh.data.people_still_needed, 67);
assert.equal(fresh.data.responses_target, 200);
assert.equal(fresh.data.target_per_item, 4);

// 1. New name gets a batch with its items; same name (case/space variants) resumes it.
let r = await call("POST", "/api/r2/start", { name: "Alice  Smith" });
assert.equal(r.status, 200);
const aliceBatch = r.data.batch_id;
assert.deepEqual(r.data.items.map((x) => x.eval_id), R2_BATCHES[aliceBatch]);
r = await call("POST", "/api/r2/save", fullAnswer("alice smith", R2_BATCHES[aliceBatch][0]));
assert.equal(r.status, 200);
r = await call("POST", "/api/r2/start", { name: " ALICE SMITH " });
assert.equal(r.data.batch_id, aliceBatch, "re-entry keeps the batch");
assert.ok(r.data.saved[R2_BATCHES[aliceBatch][0]], "re-entry restores saved answers");

// 2. Validation: incomplete ratings, unassigned item, unknown name, empty name.
const partial = fullAnswer("Alice Smith", R2_BATCHES[aliceBatch][1]);
delete partial.ratings.B_coherence;
assert.equal((await call("POST", "/api/r2/save", partial)).status, 400);
const other = Object.keys(R2_ITEMS).find((e) => !R2_BATCHES[aliceBatch].includes(e));
assert.equal((await call("POST", "/api/r2/save", fullAnswer("Alice Smith", other))).status, 403);
assert.equal((await call("POST", "/api/r2/save", fullAnswer("Nobody", other))).status, 403);
assert.equal((await call("POST", "/api/r2/start", { name: "   " })).status, 400);

// 3. Concurrent first starts by 66 different people: every batch is held by exactly one person.
const names = Array.from({ length: 66 }, (_, i) => `Student ${i + 1}`);
const results = await Promise.all(names.map((n) => call("POST", "/api/r2/start", { name: n })));
const batchIds = [aliceBatch, ...results.map((x) => x.data.batch_id)];
assert.equal(new Set(batchIds).size, 67, "67 people get 67 different batches");

// 4. Concurrent double start by the same new name yields one annotator and one batch.
env.R2_NOW = "2026-12-01T11:00:00.000Z";
const twin = await Promise.all([call("POST", "/api/r2/start", { name: "Bob" }), call("POST", "/api/r2/start", { name: "bob" })]);
assert.equal(twin[0].data.batch_id, twin[1].data.batch_id);
const bobRows = env.DB.raw.prepare("SELECT COUNT(*) AS n FROM r2_annotators WHERE name_key = 'bob'").get();
assert.equal(bobRows.n, 1);
// All 67 batches were held, so Bob gets an extra copy of a batch.
const bobBatch = twin[0].data.batch_id;

// 5. Completion marks the batch done; a finished batch is never reclaimed.
for (const e of R2_BATCHES[aliceBatch]) await call("POST", "/api/r2/save", fullAnswer("Alice Smith", e));
let row = env.DB.raw.prepare("SELECT completed_at FROM r2_batches WHERE batch_id = ?").get(aliceBatch);
assert.ok(row.completed_at, "batch completed");

// 6. Timeout reclaim: after 48 h without activity, an unfinished batch goes to the next new person.
const idle = results[0].data.batch_id; // Student 1 never saved anything
env.R2_NOW = "2026-12-03T10:30:00.000Z"; // > 48 h after 10:00 on Dec 1
r = await call("POST", "/api/r2/start", { name: "Carol" });
assert.notEqual(r.data.batch_id, aliceBatch, "completed batch is not reclaimed");
const carolBatch = r.data.batch_id;
row = env.DB.raw.prepare("SELECT holder_key FROM r2_batches WHERE batch_id = ?").get(carolBatch);
assert.equal(row.holder_key, "carol");
assert.equal(carolBatch, idle, "idle unfinished batch is reclaimed");
// The original holder can still come back and finish their own batch.
r = await call("POST", "/api/r2/start", { name: "Student 1" });
assert.equal(r.data.batch_id, idle);
assert.equal((await call("POST", "/api/r2/save", fullAnswer("Student 1", R2_BATCHES[idle][0]))).status, 200);

// 7. Exports are protected; decoding follows the blind key.
assert.equal((await call("GET", "/api/r2/export.csv")).status, 401);
assert.equal((await call("GET", "/api/r2/progress?token=wrong")).status, 401);
r = await call("GET", "/api/r2/progress?token=secret");
assert.equal(r.status, 200);
// Alice completed; Carol holds the reclaimed batch; Student 1 still holds nothing new.
assert.equal(r.data.batch_count, 67);
assert.equal(r.data.batches_completed, 1);
assert.equal(r.data.batches_unclaimed, 0);
assert.equal(r.data.people_still_needed, r.data.batches_stale, "only idle batches still need people");
assert.ok(r.data.people.some((p) => p.display_name === "Alice Smith" && p.saved === p.total));
assert.deepEqual(r.data.people.find((p) => p.display_name === "Alice Smith").answers, [...R2_BATCHES[aliceBatch]].sort());
assert.ok(r.data.responses >= R2_BATCHES[aliceBatch].length);
r = await call("GET", "/api/r2/export.csv?token=secret");
assert.equal(r.status, 200);
assert.ok(!r.data.includes("Alice"), "decoded export has no names");
r = await call("GET", "/api/r2/annotators.csv?token=secret");
assert.ok(r.data.includes("Alice Smith"));

// 8. Orientation: "A_better" maps to whichever system the key puts in A; ratings follow it.
for (const [evalId, k] of Object.entries(R2_BLIND_KEY)) {
  const rowIn = { eval_id: evalId, preference: "A_better" };
  for (const d of R2_DIMENSIONS) { rowIn[`A_${d}`] = 5; rowIn[`B_${d}`] = 1; }
  const out = decodeRow(rowIn);
  assert.equal(out.preferred_system, k.summary_A_source);
  assert.equal(out[`${k.summary_A_source}_consistency`], 5);
  assert.equal(out[`${k.summary_B_source}_consistency`], 1);
}

// 9. Admin delete: protected, dry run changes nothing, one answer, whole annotator.
const codeOf = (key) => env.DB.raw.prepare("SELECT annotator_code FROM r2_annotators WHERE name_key = ?").get(key)?.annotator_code;
assert.equal((await call("POST", "/api/r2/admin/delete", { annotator_code: codeOf("alice smith") })).status, 401);
const aliceCode = codeOf("alice smith");
const countAlice = () => env.DB.raw.prepare("SELECT COUNT(*) AS n FROM r2_responses WHERE name_key = 'alice smith'").get().n;
const before = countAlice();
r = await call("POST", "/api/r2/admin/delete?token=secret", { annotator_code: aliceCode, dry_run: true });
assert.equal(r.data.answers_removed.length, before);
assert.equal(countAlice(), before, "dry run keeps everything");
r = await call("POST", "/api/r2/admin/delete?token=secret", { annotator_code: aliceCode, eval_id: R2_BATCHES[aliceBatch][0] });
assert.equal(r.status, 200);
assert.equal(countAlice(), before - 1);
row = env.DB.raw.prepare("SELECT holder_key, completed_at FROM r2_batches WHERE batch_id = ?").get(aliceBatch);
assert.equal(row.holder_key, "alice smith");
assert.equal(row.completed_at, null, "batch no longer complete after removing an answer");
r = await call("POST", "/api/r2/admin/delete?token=secret", { annotator_code: aliceCode, eval_id: R2_BATCHES[aliceBatch][0] });
assert.equal(r.status, 404, "same answer cannot be removed twice");
r = await call("POST", "/api/r2/admin/delete?token=secret", { annotator_code: aliceCode });
assert.equal(r.data.batch_released, true);
assert.equal(countAlice(), 0);
assert.equal(codeOf("alice smith"), undefined);
row = env.DB.raw.prepare("SELECT holder_key FROM r2_batches WHERE batch_id = ?").get(aliceBatch);
assert.equal(row.holder_key, null, "batch is free again");
r = await call("POST", "/api/r2/start", { name: "Dave" });
assert.equal(r.data.batch_id, aliceBatch, "freed batch goes to the next new person");
r = await call("POST", "/api/r2/start", { name: "Alice Smith" });
assert.ok(r.data.ok && !Object.keys(r.data.saved).length, "a deleted name can start fresh");
assert.equal((await call("POST", "/api/r2/admin/delete?token=secret", { annotator_code: "r2_ann_999" })).status, 404);

console.log("All round 2 worker tests passed.", { bobBatch, carolBatch, idle });
