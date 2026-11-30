// Round 2 human evaluation API: name entry, automatic batch assignment with timeout
// reclaim, per-item saving, and token-protected exports.
import { R2_ITEMS, R2_BATCHES, R2_BLIND_KEY } from "./r2_data.js";

export const R2_DIMENSIONS = ["consistency", "relevance", "coherence", "clarity", "conciseness"];
const PREFERENCES = new Set(["A_better", "B_better", "same", "not_sure"]);
export const RECLAIM_HOURS = 48;

const RATING_COLUMNS = ["A", "B"].flatMap((side) => R2_DIMENSIONS.map((d) => `${side}_${d}`));

export function nameKey(name) {
  return String(name || "").normalize("NFKC").trim().replace(/\s+/g, " ").toLowerCase();
}

function nowIso(env) {
  // Tests may pin the clock with env.R2_NOW.
  return env.R2_NOW || new Date().toISOString();
}

function hoursBefore(iso, hours) {
  return new Date(new Date(iso).getTime() - hours * 3600 * 1000).toISOString();
}

function batchItems(batchId) {
  return R2_BATCHES[batchId].map((evalId) => R2_ITEMS[evalId]);
}

async function ensureBatchRows(env) {
  await env.DB.batch(
    R2_BATCHES.map((_, i) => env.DB.prepare("INSERT OR IGNORE INTO r2_batches (batch_id) VALUES (?)").bind(i))
  );
}

async function claimBatch(env, key, now) {
  await ensureBatchRows(env);
  const cutoff = hoursBefore(now, RECLAIM_HOURS);
  const candidates = await env.DB.prepare(
    `SELECT batch_id FROM r2_batches
     WHERE holder_key IS NULL OR (completed_at IS NULL AND last_active < ?)
     ORDER BY CASE WHEN holder_key IS NULL THEN 0 ELSE 1 END, batch_id`
  ).bind(cutoff).all();
  for (const { batch_id: batchId } of candidates.results) {
    const res = await env.DB.prepare(
      `UPDATE r2_batches SET holder_key = ?, claimed_at = ?, last_active = ?, completed_at = NULL
       WHERE batch_id = ? AND (holder_key IS NULL OR (completed_at IS NULL AND last_active < ?))`
    ).bind(key, now, now, batchId, cutoff).run();
    if (res.meta.changes === 1) return batchId;
  }
  // Every batch is held or done: give an extra copy of the batch with the fewest annotators.
  const least = await env.DB.prepare(
    `SELECT b.batch_id, COUNT(a.name_key) AS n FROM r2_batches b
     LEFT JOIN r2_annotators a ON a.batch_id = b.batch_id
     GROUP BY b.batch_id ORDER BY n, b.batch_id LIMIT 1`
  ).first();
  return least.batch_id;
}

async function savedFor(env, key) {
  const rows = await env.DB.prepare("SELECT * FROM r2_responses WHERE name_key = ?").bind(key).all();
  const saved = {};
  for (const r of rows.results) {
    saved[r.eval_id] = {
      preference: r.preference,
      ratings: Object.fromEntries(RATING_COLUMNS.map((c) => [c, r[c]])),
      comment: r.comment,
    };
  }
  return saved;
}

async function start(request, env, json) {
  const body = await request.json().catch(() => null);
  const displayName = String(body?.name || "").normalize("NFKC").trim().replace(/\s+/g, " ");
  const key = nameKey(displayName);
  if (!key || key.length > 60) return json({ ok: false, error: "invalid_name" }, 400);
  const now = nowIso(env);

  const inserted = await env.DB.prepare(
    "INSERT OR IGNORE INTO r2_annotators (name_key, display_name, created_at) VALUES (?, ?, ?)"
  ).bind(key, displayName, now).run();

  let annotator;
  if (inserted.meta.changes === 1) {
    const batchId = await claimBatch(env, key, now);
    const row = await env.DB.prepare("SELECT rowid AS n FROM r2_annotators WHERE name_key = ?").bind(key).first();
    const code = `r2_ann_${String(row.n).padStart(2, "0")}`;
    await env.DB.prepare("UPDATE r2_annotators SET batch_id = ?, annotator_code = ? WHERE name_key = ?")
      .bind(batchId, code, key).run();
  }
  // The same name resumes its own batch; a concurrent first call may still be claiming.
  for (let i = 0; i < 20; i += 1) {
    annotator = await env.DB.prepare("SELECT * FROM r2_annotators WHERE name_key = ?").bind(key).first();
    if (annotator?.batch_id !== null && annotator?.batch_id !== undefined) break;
    await new Promise((r) => setTimeout(r, 100));
  }
  if (annotator?.batch_id === null || annotator?.batch_id === undefined) {
    return json({ ok: false, error: "assignment_pending" }, 503);
  }
  await env.DB.prepare("UPDATE r2_batches SET last_active = ? WHERE batch_id = ? AND holder_key = ?")
    .bind(now, annotator.batch_id, key).run();
  return json({
    ok: true,
    name: annotator.display_name,
    batch_id: annotator.batch_id,
    items: batchItems(annotator.batch_id),
    saved: await savedFor(env, key),
  });
}

function toScore(value) {
  const n = Number(value);
  return Number.isInteger(n) && n >= 1 && n <= 5 ? n : null;
}

async function save(request, env, json) {
  const body = await request.json().catch(() => null);
  const key = nameKey(body?.name);
  const annotator = key
    ? await env.DB.prepare("SELECT * FROM r2_annotators WHERE name_key = ?").bind(key).first()
    : null;
  if (!annotator || annotator.batch_id === null) return json({ ok: false, error: "unknown_annotator" }, 403);
  const evalId = String(body?.eval_id || "");
  if (!R2_BATCHES[annotator.batch_id].includes(evalId)) return json({ ok: false, error: "item_not_assigned" }, 403);
  if (!PREFERENCES.has(body?.preference)) return json({ ok: false, error: "invalid_preference" }, 400);
  const scores = RATING_COLUMNS.map((c) => toScore(body?.ratings?.[c]));
  if (scores.some((s) => s === null)) return json({ ok: false, error: "all_ratings_required" }, 400);
  const comment = String(body?.comment || "").slice(0, 2000);
  const now = nowIso(env);

  await env.DB.prepare(
    `INSERT OR REPLACE INTO r2_responses
     (name_key, batch_id, eval_id, preference, ${RATING_COLUMNS.join(", ")}, comment, saved_at)
     VALUES (?, ?, ?, ?, ${RATING_COLUMNS.map(() => "?").join(", ")}, ?, ?)`
  ).bind(key, annotator.batch_id, evalId, body.preference, ...scores, comment, now).run();

  const done = await env.DB.prepare(
    "SELECT COUNT(*) AS n FROM r2_responses WHERE name_key = ? AND batch_id = ?"
  ).bind(key, annotator.batch_id).first();
  const complete = done.n >= R2_BATCHES[annotator.batch_id].length;
  await env.DB.prepare(
    `UPDATE r2_batches SET last_active = ?, completed_at = CASE WHEN ? THEN COALESCE(completed_at, ?) ELSE completed_at END
     WHERE batch_id = ? AND holder_key = ?`
  ).bind(now, complete ? 1 : 0, now, annotator.batch_id, key).run();
  return json({ ok: true, saved_count: done.n, total: R2_BATCHES[annotator.batch_id].length, complete });
}

// Same secret as the round 1 admin routes (SURVEY_ADMIN_TOKEN), passed as ?token= or a Bearer header.
function authorized(request, env) {
  const expected = typeof env.SURVEY_ADMIN_TOKEN === "string" ? env.SURVEY_ADMIN_TOKEN.trim() : "";
  const header = request.headers.get("Authorization") || "";
  const token = new URL(request.url).searchParams.get("token") || (header.startsWith("Bearer ") ? header.slice(7) : "");
  return Boolean(expected) && token === expected;
}

function csvEscape(value) {
  const s = value === null || value === undefined ? "" : String(value);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function csvResponse(rows, fields, filename) {
  const text = [fields.join(","), ...rows.map((r) => fields.map((f) => csvEscape(r[f])).join(","))].join("\n") + "\n";
  return new Response(text, {
    headers: { "Content-Type": "text/csv; charset=utf-8", "Content-Disposition": `attachment; filename="${filename}"` },
  });
}

const EXPORT_FIELDS = [
  "annotator_code", "batch_id", "eval_id", "setting", "preference",
  "summary_A_source", "summary_B_source", "preferred_system",
  ...RATING_COLUMNS, ...R2_DIMENSIONS.flatMap((d) => [`dpp_${d}`, `direct_${d}`]),
  "comment", "saved_at",
];

export function decodeRow(row) {
  const key = R2_BLIND_KEY[row.eval_id];
  const out = { ...row, setting: key.setting, summary_A_source: key.summary_A_source, summary_B_source: key.summary_B_source };
  out.preferred_system =
    row.preference === "A_better" ? key.summary_A_source :
    row.preference === "B_better" ? key.summary_B_source : row.preference;
  for (const d of R2_DIMENSIONS) {
    const bySource = { [key.summary_A_source]: row[`A_${d}`], [key.summary_B_source]: row[`B_${d}`] };
    out[`dpp_${d}`] = bySource.dpp;
    out[`direct_${d}`] = bySource.direct;
  }
  return out;
}

async function exportCsv(request, env, json) {
  if (!authorized(request, env)) return json({ ok: false, error: "unauthorized" }, 401);
  const rows = await env.DB.prepare(
    `SELECT a.annotator_code, r.* FROM r2_responses r JOIN r2_annotators a ON a.name_key = r.name_key
     ORDER BY r.eval_id, a.annotator_code`
  ).all();
  return csvResponse(rows.results.map(decodeRow), EXPORT_FIELDS, "r2_responses_decoded.csv");
}

async function annotatorsCsv(request, env, json) {
  if (!authorized(request, env)) return json({ ok: false, error: "unauthorized" }, 401);
  const rows = await env.DB.prepare(
    `SELECT a.annotator_code, a.display_name, a.batch_id, a.created_at,
            (SELECT COUNT(*) FROM r2_responses r WHERE r.name_key = a.name_key) AS saved
     FROM r2_annotators a ORDER BY a.created_at`
  ).all();
  return csvResponse(rows.results, ["annotator_code", "display_name", "batch_id", "created_at", "saved"], "r2_annotators.csv");
}

// Admin deletion. Body: {"annotator_code": "r2_ann_03"} removes that person, all their
// answers, and frees their batch; add "eval_id" to remove only that one answer.
// "dry_run": true reports what would be removed without changing anything.
async function adminDelete(request, env, json) {
  if (!authorized(request, env)) return json({ ok: false, error: "unauthorized" }, 401);
  const body = await request.json().catch(() => null);
  const code = String(body?.annotator_code || "");
  const annotator = code
    ? await env.DB.prepare("SELECT * FROM r2_annotators WHERE annotator_code = ?").bind(code).first()
    : null;
  if (!annotator) return json({ ok: false, error: "unknown_annotator_code" }, 404);
  const evalId = body?.eval_id ? String(body.eval_id) : null;
  const key = annotator.name_key;

  const answers = await env.DB.prepare(
    `SELECT eval_id FROM r2_responses WHERE name_key = ?${evalId ? " AND eval_id = ?" : ""}`
  ).bind(...(evalId ? [key, evalId] : [key])).all();
  const batch = await env.DB.prepare("SELECT * FROM r2_batches WHERE batch_id = ?").bind(annotator.batch_id).first();
  const holdsBatch = batch?.holder_key === key;
  const plan = {
    annotator_code: annotator.annotator_code,
    display_name: annotator.display_name,
    batch_id: annotator.batch_id,
    scope: evalId ? "one_answer" : "annotator",
    answers_removed: answers.results.map((r) => r.eval_id),
    batch_released: !evalId && holdsBatch,
  };
  if (evalId && answers.results.length === 0) return json({ ok: false, error: "answer_not_found", ...plan }, 404);
  if (body?.dry_run) return json({ ok: true, dry_run: true, ...plan });

  if (evalId) {
    await env.DB.batch([
      env.DB.prepare("DELETE FROM r2_responses WHERE name_key = ? AND eval_id = ?").bind(key, evalId),
      env.DB.prepare("UPDATE r2_batches SET completed_at = NULL WHERE batch_id = ? AND holder_key = ?").bind(annotator.batch_id, key),
    ]);
  } else {
    await env.DB.batch([
      env.DB.prepare("DELETE FROM r2_responses WHERE name_key = ?").bind(key),
      env.DB.prepare("DELETE FROM r2_annotators WHERE name_key = ?").bind(key),
      env.DB.prepare(
        "UPDATE r2_batches SET holder_key = NULL, claimed_at = NULL, last_active = NULL, completed_at = NULL WHERE batch_id = ? AND holder_key = ?"
      ).bind(annotator.batch_id, key),
    ]);
  }
  return json({ ok: true, dry_run: false, ...plan });
}

export const TARGET_PER_ITEM = 4;

async function progress(request, env, json) {
  if (!authorized(request, env)) return json({ ok: false, error: "unauthorized" }, 401);
  const now = nowIso(env);
  const cutoff = hoursBefore(now, RECLAIM_HOURS);
  const perItem = await env.DB.prepare("SELECT eval_id, COUNT(*) AS n FROM r2_responses GROUP BY eval_id").all();
  const counts = Object.fromEntries(Object.keys(R2_ITEMS).map((id) => [id, 0]));
  for (const r of perItem.results) counts[r.eval_id] = r.n;
  const rows = await env.DB.prepare("SELECT * FROM r2_batches").all();
  const byId = Object.fromEntries(rows.results.map((b) => [b.batch_id, b]));
  const batches = R2_BATCHES.map((ids, batchId) => {
    const b = byId[batchId] || {};
    const status = !b.holder_key ? "unclaimed"
      : b.completed_at ? "completed"
      : b.last_active < cutoff ? "stale"
      : "in_progress";
    return { batch_id: batchId, size: ids.length, status, last_active: b.last_active || null };
  });
  const people = await env.DB.prepare(
    `SELECT a.annotator_code, a.display_name, a.batch_id, a.created_at,
            COUNT(r.eval_id) AS saved, MAX(r.saved_at) AS last_saved, GROUP_CONCAT(r.eval_id) AS answers
     FROM r2_annotators a LEFT JOIN r2_responses r ON r.name_key = a.name_key
     GROUP BY a.name_key ORDER BY a.created_at`
  ).all();
  const values = Object.values(counts);
  const status = (s) => batches.filter((b) => b.status === s).length;
  return json({
    ok: true,
    now,
    target_per_item: TARGET_PER_ITEM,
    reclaim_hours: RECLAIM_HOURS,
    batch_count: R2_BATCHES.length,
    batches_unclaimed: status("unclaimed"),
    batches_in_progress: status("in_progress"),
    batches_stale: status("stale"),
    batches_completed: status("completed"),
    // New people still needed if everyone now working finishes: open batches plus idle ones.
    people_still_needed: status("unclaimed") + status("stale"),
    annotators: people.results.length,
    responses: values.reduce((a, b) => a + b, 0),
    responses_target: R2_BATCHES.reduce((a, b) => a + b.length, 0),
    items_at_target: values.filter((n) => n >= TARGET_PER_ITEM).length,
    min_per_item: Math.min(...values),
    per_item: counts,
    batches,
    people: people.results.map((p) => ({
      ...p,
      answers: p.answers ? String(p.answers).split(",").sort() : [],
      total: R2_BATCHES[p.batch_id]?.length ?? null,
    })),
  });
}

// Returns a Response for /api/r2/* paths, or null for other paths.
export async function handleR2(request, env, url, json) {
  if (!url.pathname.startsWith("/api/r2/")) return null;
  const route = `${request.method} ${url.pathname}`;
  if (route === "POST /api/r2/start") return start(request, env, json);
  if (route === "POST /api/r2/save") return save(request, env, json);
  if (route === "GET /api/r2/progress") return progress(request, env, json);
  if (route === "GET /api/r2/export.csv") return exportCsv(request, env, json);
  if (route === "GET /api/r2/annotators.csv") return annotatorsCsv(request, env, json);
  if (route === "POST /api/r2/admin/delete") return adminDelete(request, env, json);
  return json({ ok: false, error: "not_found" }, 404);
}
