#!/usr/bin/env python3
"""Round 2 human evaluation: sample 50 direct-vs-DPP pairs from the Table 1 outputs
(only pairs in the top quarter of the DPP-minus-direct AlignScore difference per setting),
blind them as A/B, and build 67 overlapping annotation batches (4 annotations per item, about 3 items per batch).

Reads only existing outputs (the per-sample files behind Table 1 on dgxspark). No models run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

REMOTE_HOST = "dgxspark"
REMOTE_DIR = "/home/zeyu/projects/NLP_ilp_dpp_mmr_experiment/outputs/aaai27_table1_significance_20260709/per_sample"

# setting -> (dataset, backbone, number of items)
SETTINGS = {
    "cnn_bart": ("CNN/DailyMail", "BART", 13),
    "cnn_llama": ("CNN/DailyMail", "Llama-3-8B", 12),
    "mn_primera": ("Multi-News", "PRIMERA", 13),
    "mn_llama": ("Multi-News", "Llama-3-8B", 12),
}

REMOTE_CODE = r"""
import csv, json, sys, hashlib
csv.field_size_limit(10**9)
root, mode = sys.argv[1], sys.argv[2]
wanted = set(sys.argv[3].split(",")) if mode == "rows" else None
sha = lambda t: hashlib.sha256(t.strip().encode("utf-8")).hexdigest()
for setting in ("cnn_bart", "cnn_llama", "mn_primera", "mn_llama"):
    direct = {r["id"]: r for r in csv.DictReader(open(f"{root}/{setting}_direct.csv"))}
    dpp = {r["id"]: r for r in csv.DictReader(open(f"{root}/{setting}_dpp12.csv"))}
    for doc_id, d in direct.items():
        p = dpp.get(doc_id)
        if p is None:
            continue
        assert d["article"] == p["article"] and d["reference"] == p["reference"], (setting, doc_id)
        if mode == "index":
            print(json.dumps({"setting": setting, "doc_id": doc_id, "article_sha256": sha(d["article"]),
                "delta_alignscore": float(p["alignscore"]) - float(d["alignscore"]),
                "delta_minicheck": float(p["minicheck"]) - float(d["minicheck"]),
                "delta_rlsum": float(p["rlsum"]) - float(d["rlsum"]),
                "usable": bool(d["summary"].strip()) and bool(p["summary"].strip()) and d["summary"].strip() != p["summary"].strip()}))
        elif f"{setting}:{doc_id}" in wanted:
            print(json.dumps({"setting": setting, "doc_id": doc_id, "article": d["article"],
                "reference": d["reference"], "direct": d["summary"], "dpp": p["summary"]}))
"""


def sha(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def remote(*args: str) -> list[dict]:
    out = subprocess.run(
        ["ssh", REMOTE_HOST, "nice", "python3", "-", REMOTE_DIR, *args],
        input=REMOTE_CODE, capture_output=True, text=True, check=True,
    ).stdout
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def sample_items(pool: list[dict], exclude_sources: set[str], seed: int) -> list[dict]:
    rng = random.Random(seed)
    thresholds: dict[str, float] = {}
    used_docs: dict[str, set[str]] = {"CNN/DailyMail": set(), "Multi-News": set()}
    items = []
    for setting, (dataset, backbone, n) in SETTINGS.items():
        # Only pairs where DPP has a clearly higher AlignScore: the top quarter of the
        # DPP-minus-direct AlignScore difference within the setting.
        deltas = sorted(r["delta_alignscore"] for r in pool if r["setting"] == setting and r["usable"])
        threshold = deltas[int(0.75 * len(deltas))]
        thresholds[setting] = threshold
        cands = [
            r for r in pool
            if r["setting"] == setting
            and r["delta_alignscore"] >= threshold
            and r["usable"]
            and r["article_sha256"] not in exclude_sources
            and r["doc_id"] not in used_docs[dataset]
        ]
        cands.sort(key=lambda r: int(r["doc_id"]))
        picked = rng.sample(cands, n)
        for r in picked:
            used_docs[dataset].add(r["doc_id"])
            items.append({**r, "dataset": dataset, "backbone": backbone})
    print("AlignScore-difference thresholds (top 25%):", {k: round(v, 2) for k, v in thresholds.items()})
    return items


def blind(items: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed + 1)
    rng.shuffle(items)
    # Exactly half of the items show DPP as Summary A.
    dpp_is_a = [True] * (len(items) // 2) + [False] * (len(items) - len(items) // 2)
    rng.shuffle(dpp_is_a)
    public, key = [], []
    for i, (r, a_is_dpp) in enumerate(zip(items, dpp_is_a), start=1):
        eval_id = f"r2_{i:03d}"
        a, b = (r["dpp"], r["direct"]) if a_is_dpp else (r["direct"], r["dpp"])
        public.append({
            "eval_id": eval_id, "dataset": r["dataset"],
            "source_text": r["article"], "reference_summary": r["reference"],
            "summary_A": a, "summary_B": b,
        })
        key.append({
            "eval_id": eval_id, "setting": r["setting"], "dataset": r["dataset"],
            "backbone": r["backbone"], "doc_id": r["doc_id"],
            "summary_A_source": "dpp" if a_is_dpp else "direct",
            "summary_B_source": "direct" if a_is_dpp else "dpp",
            "summary_A_sha256": sha(a), "summary_B_sha256": sha(b),
            "dpp_sha256": sha(r["dpp"]), "direct_sha256": sha(r["direct"]),
            "article_sha256": sha(r["article"]),
            "delta_alignscore": r["delta_alignscore"], "delta_minicheck": r["delta_minicheck"],
            "delta_rlsum": r["delta_rlsum"],
        })
    return public, key


def build_batches(items: list[dict], n_batches: int, per_item: int, seed: int) -> list[list[str]]:
    """Spread per_item copies of each item over n_batches: no repeats inside a batch,
    batch sizes differ by at most one, and each batch mixes both datasets."""
    rng = random.Random(seed + 2)
    for _ in range(10000):
        slots = []
        for ds in ("CNN/DailyMail", "Multi-News"):
            ids = [x["eval_id"] for x in items if x["dataset"] == ds]
            copies = [i for i in ids for _ in range(per_item)]
            rng.shuffle(copies)
            slots.extend(copies)
        batches: list[list[str]] = [[] for _ in range(n_batches)]
        ok = True
        for k, eid in enumerate(slots):
            # round-robin start, then the smallest batch that does not hold the item yet
            order = sorted(range(n_batches), key=lambda b: (len(batches[b]), (b - k) % n_batches))
            for b in order:
                if eid not in batches[b]:
                    batches[b].append(eid)
                    break
            else:
                ok = False
                break
        if ok:
            for b in batches:
                rng.shuffle(b)
            return batches
    raise RuntimeError("could not build batches")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs/human_eval_r2")
    ap.add_argument("--worker_data", default="worker/r2_data.js")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batches", type=int, default=67)
    ap.add_argument("--per_item", type=int, default=4)
    ap.add_argument("--reuse_items", action="store_true",
                    help="keep the sampled, blinded items in out_dir and only rebuild the batches")
    ap.add_argument("--round1_items", default="survey/survey_items.json")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.reuse_items:
        public = json.load(open(out / "r2_items_blind.json", encoding="utf-8"))
        key = [json.loads(line) for line in open(out / "r2_blind_key.jsonl", encoding="utf-8")]
        batches = build_batches(public, args.batches, args.per_item, args.seed)
        json.dump(batches, open(out / "r2_batches.json", "w"), indent=1)
        write_worker_data(args.worker_data, public, key, batches)
        report(public, key, batches)
        return

    r1 = json.load(open(args.round1_items, encoding="utf-8"))
    exclude = {sha(x["source_text"]) for x in r1}

    index = remote("index")
    picked = sample_items(index, exclude, args.seed)
    rows = {(r["setting"], r["doc_id"]): r for r in remote("rows", ",".join(f"{r['setting']}:{r['doc_id']}" for r in picked))}
    items = []
    for r in picked:
        full = rows[(r["setting"], r["doc_id"])]
        assert sha(full["article"]) == r["article_sha256"]
        items.append({**full, "dataset": r["dataset"], "backbone": r["backbone"],
                      "delta_alignscore": r["delta_alignscore"], "delta_minicheck": r["delta_minicheck"],
                      "delta_rlsum": r["delta_rlsum"]})
    public, key = blind(items, args.seed)
    batches = build_batches(public, args.batches, args.per_item, args.seed)

    with open(out / "r2_items_unblinded.jsonl", "w", encoding="utf-8") as f:
        for r in items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "r2_blind_key.jsonl", "w", encoding="utf-8") as f:
        for k in key:
            f.write(json.dumps(k) + "\n")
    json.dump(public, open(out / "r2_items_blind.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(batches, open(out / "r2_batches.json", "w"), indent=1)

    write_worker_data(args.worker_data, public, key, batches)
    report(public, key, batches)


def write_worker_data(path, public, key, batches) -> None:
    Path(path).write_text(
        "// Generated by scripts/build_human_eval_r2.py. Do not edit by hand.\n"
        f"export const R2_ITEMS = {json.dumps({x['eval_id']: x for x in public}, ensure_ascii=False)};\n"
        f"export const R2_BATCHES = {json.dumps(batches)};\n"
        f"export const R2_BLIND_KEY = {json.dumps({k['eval_id']: {'summary_A_source': k['summary_A_source'], 'summary_B_source': k['summary_B_source'], 'setting': k['setting']} for k in key})};\n",
        encoding="utf-8",
    )


def report(public, key, batches) -> None:
    counts = Counter(e for b in batches for e in b)
    print("items", len(public), Counter(k["setting"] for k in key))
    print("DPP shown as A:", sum(k["summary_A_source"] == "dpp" for k in key))
    print("batches", len(batches), "sizes", Counter(len(b) for b in batches))
    print("annotations per item", Counter(counts.values()))
    print("MN items per batch", Counter(sum(e in {x['eval_id'] for x in public if x['dataset'] == 'Multi-News'} for e in b) for b in batches))


if __name__ == "__main__":
    main()
