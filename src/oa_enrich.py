# -*- coding: utf-8 -*-
"""阶段2.5：用 OpenAlex 批量富集全部文章的外部元数据（被引、主题、机构/国家、引用年份分布、FWCI 等）。
输出 data/processed/openalex_works.jsonl，每行一篇（doi_suffix, cited_by_count, topics, concepts, ...）。
"""
import os
import re
import csv
import json
import time
import argparse
import subprocess
import concurrent.futures as cf
from urllib.parse import urlencode

from common import PROC_DIR, RAW_DIR, log

OA_DIR = os.path.join(RAW_DIR, 'openalex')
os.makedirs(OA_DIR, exist_ok=True)

SELECT = ('doi,cited_by_count,publication_year,type,concepts,topics,primary_topic,open_access,'
          'authorships,counts_by_year,referenced_works_count,fwci,citation_normalized_percentile,'
          'keywords,is_retracted,language')
BASE = 'https://api.openalex.org/works'
MAILTO = 'research@example.org'


def curl_json(url, timeout=60):
    p = subprocess.run(['curl.exe', '-s', '--compressed', '--max-time', str(timeout), url],
                       capture_output=True)
    try:
        return json.loads(p.stdout.decode('utf-8', 'ignore'))
    except Exception:
        return None


def fetch_chunk(dois, retries=4):
    """dois: list[str] 形如 10.1038/s41597-026-09105-y；返回 work 列表。缓存到磁盘。"""
    key = re.sub(r'[^a-zA-Z0-9]', '_', dois[0]) + '_%d' % len(dois)
    fn = os.path.join(OA_DIR, key + '.json')
    if os.path.exists(fn):
        try:
            with open(fn, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    params = [
        ('filter', 'doi:' + '|'.join(('10.1038/' + d if not d.startswith('10.') else d).lower() for d in dois)),
        ('per-page', '50'),
        ('select', SELECT),
        ('mailto', MAILTO),
    ]
    url = BASE + '?' + urlencode(params)
    for attempt in range(retries):
        data = curl_json(url, timeout=90)
        if data and 'results' in data:
            with open(fn, 'w', encoding='utf-8') as f:
                json.dump(data['results'], f, ensure_ascii=False)
            time.sleep(0.1)
            return data['results']
        time.sleep(2.0 * (attempt + 1))
    return None


def suffix_from_doi(doi):
    d = (doi or '').lower().replace('https://doi.org/', '').strip()
    return d.split('/')[-1] if '/' in d else d


def norm_suffix(s):
    """把早期 sdata.2014.1 与 sdata20141 等不同写法归一为纯字母数字。"""
    return re.sub(r'[^a-z0-9]', '', str(s or '').lower())


def flatten(work):
    doi = (work.get('doi') or '').replace('https://doi.org/', '')
    names = []
    countries = set()
    insts = {}
    for a in work.get('authorships') or []:
        for inst in a.get('institutions') or []:
            nm = inst.get('display_name') or ''
            cc = inst.get('country_code') or ''
            if nm:
                insts[nm] = cc or insts.get(nm, '')
            if cc:
                countries.add(cc)
    topics = [{'name': t.get('display_name'), 'score': t.get('score')} for t in (work.get('topics') or [])]
    concepts = [[c.get('display_name'), c.get('score')] for c in (work.get('concepts') or [])]
    cby = work.get('counts_by_year') or []
    cnp = work.get('citation_normalized_percentile') or {}
    return {
        'doi_suffix': suffix_from_doi(doi),
        'doi_suffix_norm': norm_suffix(suffix_from_doi(doi)),
        'doi': doi,
        'openalex_id': work.get('id'),
        'cited_by_count': work.get('cited_by_count', 0) or 0,
        'publication_year': work.get('publication_year'),
        'oa_type': work.get('type'),
        'topics': topics,
        'concepts': concepts,
        'primary_topic': (work.get('primary_topic') or {}).get('display_name', ''),
        'primary_topic_field': ((work.get('primary_topic') or {}).get('field') or {}).get('display_name', ''),
        'primary_topic_domain': ((work.get('primary_topic') or {}).get('domain') or {}).get('display_name', ''),
        'keywords': [k.get('display_name') for k in (work.get('keywords') or [])],
        'oa_countries': sorted(countries),
        'oa_institutions': sorted(insts.keys()),
        'n_oa_institutions': len(insts),
        'n_oa_countries': len(countries),
        'is_oa': (work.get('open_access') or {}).get('is_oa'),
        'oa_status': (work.get('open_access') or {}).get('oa_status'),
        'referenced_works_count': work.get('referenced_works_count'),
        'fwci': work.get('fwci'),
        'citation_percentile': cnp.get('value') if isinstance(cnp, dict) else cnp,
        'counts_by_year': {str(x.get('year')): x.get('cited_by_count', 0) for x in cby},
        'is_retracted': work.get('is_retracted'),
        'language': work.get('language'),
        'authors_full': [{'name': a.get('author', {}).get('display_name'),
                          'countries': sorted({i.get('country_code') for i in (a.get('institutions') or []) if i.get('country_code')})}
                         for a in (work.get('authorships') or [])],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chunk', type=int, default=40)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    with open(os.path.join(PROC_DIR, 'index.csv'), encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    dois = sorted({r['doi_suffix'] for r in rows})
    log('index 去重 doi_suffix: %d' % len(dois))

    # 优先使用文章 JSON 中解析出的真实 DOI（早期 sdata.2014.1 等写法与列表页后缀不同）
    from common import ART_JSON_DIR
    doi_of = {}
    for s in dois:
        full = ''
        fn = os.path.join(ART_JSON_DIR, s + '.json')
        if os.path.exists(fn):
            try:
                with open(fn, encoding='utf-8') as f:
                    full = (json.load(f).get('doi') or '').strip()
            except Exception:
                full = ''
        if not full:
            full = ('10.1038/' + s) if not s.startswith('10.') else s
        doi_of[s] = full
    keys = sorted(dois)
    chunks = [[doi_of[s] for s in keys[i:i + args.chunk]] for i in range(0, len(keys), args.chunk)]
    out = {}
    failed = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_chunk, ch): ch for ch in chunks}
        done = 0
        for fut in cf.as_completed(futs):
            ch = futs[fut]
            res = fut.result()
            done += 1
            if res is None:
                failed.append(ch)
            else:
                for w in res:
                    r = flatten(w)
                    if r.get('doi_suffix_norm'):
                        out[r['doi_suffix_norm']] = r
            if done % 20 == 0:
                log('OpenAlex 分块 %d/%d, 已获取 %d, 失败 %d' % (done, len(chunks), len(out), len(failed)))

    if failed:
        log('重试失败分块 %d 个（彼此错开）' % len(failed))
        for ch in failed:
            res = fetch_chunk(ch, retries=5)
            if res:
                for w in res:
                    r = flatten(w)
                    if r.get('doi_suffix_norm'):
                        out[r['doi_suffix_norm']] = r

    out_fn = os.path.join(PROC_DIR, 'openalex_works.jsonl')
    with open(out_fn, 'w', encoding='utf-8') as f:
        for k in sorted(out):
            f.write(json.dumps(out[k], ensure_ascii=False) + '\n')
    hit = sum(1 for d in dois if norm_suffix(d) in out)
    log('写入 %s: %d/%d 命中 (%.1f%%)' % (out_fn, hit, len(dois), 100.0 * hit / max(len(dois), 1)))
    log('总被引(已命中) 中位数: %s' % sorted([v['cited_by_count'] for v in out.values()])[len(out) // 2] if out else 'NA')


if __name__ == '__main__':
    main()
