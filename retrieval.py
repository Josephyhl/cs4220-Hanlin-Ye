"""Rank bilingual passages, prepare judgments, and calculate retrieval metrics."""

import csv
import hashlib
import json
import math

from rank_bm25 import BM25Okapi

from data_processing import (
    DATA,
    OUT,
    ROOT,
    read_jsonl,
    stable_id,
    tokenize,
    translate_text,
    write_csv,
    write_jsonl,
)


def build_index():
    passages = read_jsonl(DATA / "passages.jsonl")
    texts = [tokenize(p["section"] + "\n" + p["text"]) for p in passages]
    if not passages or any(not tokens for tokens in texts):
        raise ValueError("The corpus must contain nonempty tokenized passages")
    return passages, BM25Okapi(texts, k1=1.5, b=0.75)



def ranked(index, passages, query, k=10):
    scores = index.get_scores(tokenize(query))
    # Ties use passage IDs, making the output independent of accidental array ordering.
    order = sorted(range(len(passages)), key=lambda i: (-scores[i], passages[i]["passage_id"]))[:k]
    return [{"passage_id": passages[i]["passage_id"], "rank": rank, "score": float(scores[i])}
            for rank, i in enumerate(order, 1)]



def retrieve():
    passages, index = build_index()
    translations = {t["query_id"]: t["en"] for t in read_jsonl(DATA / "translations.jsonl")}
    rows = []
    for query in read_jsonl(DATA / "queries.jsonl"):
        for method, text in [("baseline", query["query"]), ("bilingual", query["query"] + " " + translations[query["query_id"]])]:
            rows.extend({"query_id": query["query_id"], "method": method, **result}
                        for result in ranked(index, passages, text))
    write_jsonl(OUT / "rankings.jsonl", rows)
    write_jsonl(OUT / "run_config.jsonl", [{"implementation": "rank-bm25 BM25Okapi", "k1": 1.5, "b": 0.75,
                                           "top_k": 10, "tokenizer": "jieba + lowercase English identifiers and numbers",
                                           "query_weighting": "one concatenation, token repetitions retained",
                                           "indexed_fields": ["section", "text"], "passages_sha256": hashlib.sha256((DATA / "passages.jsonl").read_bytes()).hexdigest()}])
    result_payload = {"queries": read_jsonl(DATA / "queries.jsonl"), "translations": translations,
                      "rankings": rows, "passages": {p["passage_id"]: p for p in passages}}
    rendered = (ROOT / "results_template.html").read_text(encoding="utf-8").replace("__DATA__", json.dumps(result_payload, ensure_ascii=False).replace("<", "\\u003c"))
    (OUT / "retrieval_results.html").write_text(rendered, encoding="utf-8")
    pool()



def pool():
    passages = {p["passage_id"]: p for p in read_jsonl(DATA / "passages.jsonl")}
    queries = {q["query_id"]: q for q in read_jsonl(DATA / "queries.jsonl")}
    ranks = {}
    for row in read_jsonl(OUT / "rankings.jsonl"):
        key = row["query_id"], row["passage_id"]
        ranks.setdefault(key, {})[row["method"]] = row["rank"]
    rows = []
    # Hash ordering hides the system and original ranks during annotation.
    for (qid, pid), methods in sorted(ranks.items(), key=lambda pair: (pair[0][0], stable_id("", "|".join(pair[0])))):
        p = passages[pid]
        rows.append({"query_id": qid, "query": queries[qid]["query"], "narrative": queries[qid]["narrative"],
                     "passage_id": pid, "language": p["language"], "title": p["title"], "section": p["section"],
                     "url": p["url"], "text": p["text"], "grade": "", "reason": ""})
    path = OUT / "annotations.csv"
    old = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            old = {(r["query_id"], r["passage_id"]): r for r in csv.DictReader(handle)}
    for row in rows:
        previous = old.get((row["query_id"], row["passage_id"]), {})
        row["grade"] = previous.get("grade", "")
        row["reason"] = previous.get("reason", "")
    write_csv(path, rows)
    write_jsonl(OUT / "pool_membership.jsonl", [{"query_id": qid, "passage_id": pid, "ranks": methods}
                                                 for (qid, pid), methods in sorted(ranks.items())])
    make_review(rows)
    print(f"Pooled {len(rows)} unique query–passage pairs. Review outputs/annotation_review.html")



def make_review(rows):
    template = (ROOT / "review_template.html").read_text(encoding="utf-8")
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    rendered = template.replace("__ROWS__", payload)
    (OUT / "annotation_review.html").write_text(rendered, encoding="utf-8")



def evaluate(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        annotations = list(csv.DictReader(handle))
    qrels = {}
    for row in annotations:
        key = row["query_id"], row["passage_id"]
        if key in qrels:
            raise ValueError(f"Duplicate judgment: {key}")
        if row["grade"] not in ("0", "1", "2"):
            raise ValueError(f"Unjudged or invalid grade for {key}. Fill every pooled grade first.")
        qrels[key] = int(row["grade"])
    rankings = read_jsonl(OUT / "rankings.jsonl")
    expected = {(r["query_id"], r["passage_id"]) for r in rankings}
    if set(qrels) != expected:
        raise ValueError("The annotation file does not match the current ranking pool. Regenerate or complete the pool.")
    records = []
    for query in read_jsonl(DATA / "queries.jsonl"):
        qid = query["query_id"]
        ideal = sorted([g for (q, _), g in qrels.items() if q == qid], reverse=True)[:10]
        idcg = dcg(ideal)
        for method in ("baseline", "bilingual"):
            run = sorted([r for r in rankings if r["query_id"] == qid and r["method"] == method], key=lambda r: r["rank"])
            grades = [qrels[qid, r["passage_id"]] for r in run]
            records.append({"query_id": qid, "topic": query["topic"], "method": method,
                            "P@10": sum(g > 0 for g in grades) / 10,
                            "nDCG@10": dcg(grades) / idcg if idcg else 0.0,
                            "no_relevant_in_pool": idcg == 0})
    write_csv(OUT / "per_query_metrics.csv", records)
    summary = {"judgments_file": path.name, "judgments_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "queries": len(records) // 2, "pooled_pairs": len(qrels), "gain": "2^grade - 1",
               "discount": "log2(rank + 1)", "IDCG_scope": "union of both top-10 pools", "methods": {}}
    for method in ("baseline", "bilingual"):
        selected = [r for r in records if r["method"] == method]
        summary["methods"][method] = {metric: sum(r[metric] for r in selected) / len(selected) for metric in ("P@10", "nDCG@10")}
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))



def dcg(grades):
    return sum((2 ** grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(grades, 1))



def search(query, method):
    passages, index = build_index()
    text = query
    if method == "bilingual":
        known = {q["query"]: q["query_id"] for q in read_jsonl(DATA / "queries.jsonl")}
        cached = {r["query_id"]: r["en"] for r in read_jsonl(DATA / "translations.jsonl")}
        english = cached[known[query]] if query in known else translate_text(query)
        print("English translation:", english)
        text += " " + english
    lookup = {p["passage_id"]: p for p in passages}
    for result in ranked(index, passages, text):
        passage = lookup[result["passage_id"]]
        print(f'\n{result["rank"]}. [{passage["language"]}] {passage["title"]} / {passage["section"]}')
        print(passage["text"])
        print(passage["url"])

