"""Run the two follow-up queries against the unchanged project index."""
import csv
import json
import math
from pathlib import Path
from retrieval import build_index, ranked, dcg
from data_processing import DATA, OUT, read_jsonl, write_csv
HERE = Path(__file__).resolve().parent

def main():
    rewrites = json.loads((HERE / 'reformulations.json').read_text(encoding='utf-8'))
    zh = {q['query_id']:q['query'] for q in read_jsonl(DATA/'queries.jsonl')}
    en = {q['query_id']:q['en'] for q in read_jsonl(DATA/'translations.jsonl')}
    passages,index = build_index()
    by_id = {p['passage_id']:p for p in passages}
    saved = read_jsonl(OUT/'rankings.jsonl')
    with (OUT/'annotations.csv').open(encoding='utf-8-sig', newline='') as f:
        judgments = {(r['query_id'],r['passage_id']):r for r in csv.DictReader(f)}
    extra_path = HERE/'additional_judgments.json'
    extra = json.loads(extra_path.read_text(encoding='utf-8')) if extra_path.exists() else {}
    pool, rows, missing, metrics = {}, [], [], []
    traces = []
    targets = {"q07":"p_0245498951cfa6bb", "q15":"p_087449e78db0198e"}
    for q, rewrite in rewrites.items():
        runs = {}
        for method, text in [('baseline',zh[q]),('bilingual',zh[q]+' '+en[q]),('rewrite',zh[q]+' '+rewrite)]:
            full = ranked(index,passages,text,k=len(passages))
            results = full[:10]
            target = next(r for r in full if r["passage_id"] == targets[q])
            traces.append(dict(query_id=q,method=method,**target,url=by_id[targets[q]]["url"]))
            if method != 'rewrite':
                old = sorted([r for r in saved if r['query_id']==q and r['method']==method],key=lambda r:r['rank'])
                if len(old)!=10 or not all(r['passage_id']==s['passage_id'] and math.isclose(r['score'],s['score'],abs_tol=1e-9) for r,s in zip(results,old)):
                    raise ValueError(f'Unable to reproduce {q} {method}')
            runs[method] = results
            for hit in results:
                pid = hit['passage_id']
                pair = (q,pid)
                p = by_id[pid]
                if pair not in pool:
                    label = judgments.get(pair, extra.get(q+'/'+pid))
                    if label is None:
                        missing.append(dict(query_id=q,passage_id=pid,section=p['section'],text=p['text'],url=p['url']))
                        continue
                    grade = int(label['grade'])
                    if grade not in (0,1,2): raise ValueError(pair)
                    pool[pair] = dict(query_id=q,passage_id=pid,grade=grade,reason=label['reason'],origin='main' if pair in judgments else 'additional',language=p['language'],section=p['section'],url=p['url'],text=p['text'])
                rows.append(dict(query_id=q,method=method,query=text,**hit,grade=pool[pair]['grade'],section=p['section'],url=p['url']))
        if missing: continue
        grades = [p['grade'] for (qid,pid),p in pool.items() if qid==q]
        ideal = dcg(sorted(grades, reverse=True)[:10])
        for method,hits in runs.items():
            gs = [pool[q,h['passage_id']]['grade'] for h in hits]
            metrics.append(dict(query_id=q,method=method,pool_size=len(grades),idcg10=ideal,precision10=sum(g>0 for g in gs)/10,ndcg10=dcg(gs)/ideal if ideal else 0.0))
    if missing:
        for m in missing: print(json.dumps(m,ensure_ascii=False))
        raise SystemExit("Missing judgments. Add grades and reasons before scoring.")
    if set(extra)!={q+'/'+pid for (q,pid),p in pool.items() if p['origin']=='additional'}:
        raise ValueError('Extra judgments do not match the new candidates.')
    write_csv(HERE/'passage_traces.csv',traces)
    write_csv(HERE/'followup_rankings.csv',rows)
    write_csv(HERE/'followup_pool.csv',list(pool.values()))
    write_csv(HERE/'followup_metrics.csv',metrics)
    for row in metrics: print(row)

if __name__=='__main__':
    main()
