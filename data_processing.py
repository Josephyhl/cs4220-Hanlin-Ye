"""Collect tutorial passages and process Chinese and English query text."""

import csv
import hashlib
import json
import logging
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import jieba
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; PythonTutorialCourseProject/1.0)"}
jieba.setLogLevel(logging.ERROR)

TOKEN_PATTERN = re.compile(r"[\u3400-\u9fff]+|[a-zA-Z_][a-zA-Z_0-9]*(?:\.[a-zA-Z_][a-zA-Z_0-9]*)*|\d+")



def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]



def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")



def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)



def stable_id(prefix, text):
    return prefix + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]



def fetch(url):
    last_error = None
    for attempt in range(3):
        try:
            response = requests.get(url, headers=HEADERS, timeout=(15, 45))
            response.raise_for_status()
            response.encoding = response.apparent_encoding or "utf-8"
            return response
        except requests.RequestException as error:
            last_error = error
            time.sleep(attempt + 1)
    raise last_error



def selected_root(soup, source):
    if source["provider"] == "programiz":
        return soup.select_one(".editor-contents__body")
    if source["provider"] == "runoob":
        return soup.select_one("#content")
    root = soup.select_one('div[role="main"]') or soup.select_one(".body")
    if root is None:
        return None
    if source.get("sections"):
        wrapper = soup.new_tag("div")
        for section_id in source["sections"]:
            section = root.find(id=section_id)
            if section:
                wrapper.append(section.extract())
        return wrapper
    return root



def extract_passages(raw_html, source):
    soup = BeautifulSoup(raw_html, "html.parser")
    root = selected_root(soup, source)
    if root is None:
        raise ValueError("Expected article container was missing")
    for node in root.select("script,style,nav,.headerlink,.runcode,.navup,button,.ad-inserter,.w3-example .w3-btn"):
        node.decompose()
    title_node = root.find("h1") or soup.find("h1") or soup.find("title")
    title = title_node.get_text(" ", strip=True) if title_node else source["url"]
    heading = title
    anchor = ""
    method_container = None
    blocks = []
    chunks = []

    def flush():
        if not blocks:
            return
        text = "\n\n".join(blocks).strip()
        if len(text) >= 6:
            chunks.append({"section": heading, "anchor": anchor, "text": text})
        blocks.clear()

    # Select terminal content blocks so code, tables, and nested lists appear once.
    selector = "h1,h2,h3,h4,h5,h6,dt,p,pre,li,table,.example_code"
    for node in root.select(selector):
        is_heading = re.fullmatch(r"h[1-6]", node.name) or node.name == "dt"
        ancestors = list(node.parents)
        if any(p.name in ("pre", "table", "li", "dt") or "example_code" in p.get("class", []) for p in ancestors if p is not root):
            continue
        if node.name == "p" and node.find(["h1", "h2", "h3", "pre", "table"]):
            continue
        if is_heading:
            flush()
            heading = node.get_text("", strip=True).replace("¶", "").strip()
            method_container = node.find_parent("dl") if node.name == "dt" else None
            own_anchor = node.get("id")
            parent_section = node.find_parent("section")
            anchor = own_anchor or (parent_section.get("id", "") if parent_section else "")
            continue
        if method_container is not None and method_container not in ancestors:
            flush()
            parent_section = node.find_parent("section")
            section_heading = parent_section.find(re.compile(r"^h[1-6]$"), recursive=False) if parent_section else None
            heading = section_heading.get_text(" ", strip=True).replace("¶", "").strip() if section_heading else title
            anchor = parent_section.get("id", "") if parent_section else ""
            method_container = None
        if node.name == "pre" or "example_code" in node.get("class", []):
            for br in node.find_all("br"):
                br.replace_with("\n")
            text = node.get_text("", strip=False).strip()
        else:
            text = node.get_text(" ", strip=True)
        if not text or text in ("Python3 列表", "Python3 字典") or text.startswith(("运行实例", "Try it Yourself", "Previous Tutorial", "Next Tutorial")):
            continue
        # A paragraph or a code example is kept intact, even when it exceeds the target.
        if sum(map(len, blocks)) + len(text) > 1800:
            flush()
        blocks.append(text)
    flush()
    passages = []
    for index, chunk in enumerate(chunks):
        pid = stable_id("p_", source["url"] + "\n" + chunk["section"] + "\n" + chunk["text"])
        passages.append({"passage_id": pid, "source_id": source["source_id"], "page_url": source["url"],
                         "url": source["url"] + ("#" + chunk["anchor"] if chunk["anchor"] else ""),
                         "title": title, "language": source["language"], "topic": source["topic"],
                         "section": chunk["section"], "text": chunk["text"], "order_in_page": index})
    if not passages:
        raise ValueError("No substantive passages extracted")
    return passages



def collect():
    sources = read_jsonl(DATA / "sources.jsonl")
    raw_dir = DATA / "raw"
    raw_dir.mkdir(exist_ok=True)

    def process(source):
        raw_path = raw_dir / (source["source_id"] + ".html")
        receipt_path = raw_dir / (source["source_id"] + ".json")
        try:
            if not raw_path.exists():
                response = fetch(source["url"])
                raw_path.write_bytes(response.content)
                receipt = {"requested_url": source["url"], "resolved_url": response.url,
                           "retrieved_at": datetime.now(timezone.utc).isoformat(), "status_code": response.status_code,
                           "sha256": hashlib.sha256(response.content).hexdigest()}
                receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            else:
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            passages = extract_passages(raw_path.read_bytes(), source)
            print(f'{source["source_id"]}: {len(passages)} passages', flush=True)
            return passages, {**source, **receipt, "extracted_passages": len(passages), "error": None}
        except (requests.RequestException, ValueError, OSError) as error:
            print(f'{source["source_id"]}: FAILED {error}', flush=True)
            return [], {**source, "extracted_passages": 0, "error": str(error)}

    # Four concurrent requests keep collection responsive. HTTP failures are retried.
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(process, sources))
    seen = set()
    passages = []
    ledger = []
    for candidates, receipt in results:
        contributed = 0
        for passage in candidates:
            fingerprint = re.sub(r"\s+", " ", passage["text"]).strip()
            if fingerprint not in seen:
                seen.add(fingerprint)
                passages.append(passage)
                contributed += 1
        ledger.append({**receipt, "retained_passages": contributed})
    write_jsonl(DATA / "passages.jsonl", passages)
    write_jsonl(OUT / "collection_log.jsonl", ledger)
    stats()
    if any(row["error"] for row in ledger):
        raise SystemExit("Some pages failed. Consult outputs/collection_log.jsonl and rerun collect.")



def stats():
    passages = read_jsonl(DATA / "passages.jsonl")
    ledger = read_jsonl(OUT / "collection_log.jsonl")
    summary = {"downloaded_pages": sum(not x["error"] for x in ledger), "failed_pages": sum(bool(x["error"]) for x in ledger),
               "pages_with_retained_passages": sum(x["retained_passages"] > 0 for x in ledger), "passages": len(passages),
               "passages_by_language": dict(Counter(p["language"] for p in passages)),
               "pages_by_language": dict(Counter(x["language"] for x in ledger if not x["error"])),
               "passages_by_page_topic": dict(Counter(p["topic"] for p in passages)),
               "median_passage_characters": sorted(len(p["text"]) for p in passages)[len(passages) // 2] if passages else 0}
    (OUT / "corpus_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))



def tokenize(text):
    tokens = []
    for match in TOKEN_PATTERN.finditer(text.lower()):
        token = match.group()
        if re.search(r"[\u3400-\u9fff]", token):
            tokens.extend(piece for piece in jieba.cut(token) if piece.strip())
        else:
            tokens.append(token)
            # A qualified identifier also matches descriptions that use its method name.
            if "." in token:
                tokens.extend(token.split("."))
    return tokens



def translate_text(text):
    response = requests.get("https://translate.googleapis.com/translate_a/single", headers=HEADERS,
                            params={"client": "gtx", "sl": "zh-CN", "tl": "en", "dt": "t", "q": text}, timeout=30)
    response.raise_for_status()
    payload = response.json()
    return "".join(part[0] for part in payload[0] if part[0])



def translate():
    path = DATA / "translations.jsonl"
    cached = {row["query_id"]: row for row in read_jsonl(path)} if path.exists() else {}
    for query in read_jsonl(DATA / "queries.jsonl"):
        if query["query_id"] in cached and cached[query["query_id"]]["zh"] == query["query"]:
            continue
        # Retain the exact provider output, including translation mistakes.
        english = translate_text(query["query"])
        cached[query["query_id"]] = {"query_id": query["query_id"], "zh": query["query"],
                                   "en": english, "provider": "Google Translate web endpoint (client=gtx)",
                                   "translated_at": datetime.now(timezone.utc).isoformat(), "manually_edited": False}
        write_jsonl(path, list(cached.values()))
        print(query["query_id"], english, flush=True)
        time.sleep(0.3)

