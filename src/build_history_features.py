# -*- coding: utf-8 -*-
"""阶段3.5：在 articles_master.csv（2014–2026 全历史）基础上追加文献学/数据画像/影响力衍生特征。
输出 data/processed/history_features.csv。
输入：data/processed/articles_master.csv、articles_json/*.json、openalex_works.jsonl
"""
import os
import re
import csv
import json
import math
from collections import Counter

from common import PROC_DIR, ART_JSON_DIR, log

SNAPSHOT_YEAR = 2026

SECTION_PATTERNS = {
    'sec_background': r'background\s*(&|and)\s*summary|background',
    'sec_methods': r'\bmethods?\b|methodology',
    'sec_data_records': r'data\s*records?',
    'sec_validation': r'technical\s*validation|validation',
    'sec_usage_notes': r'usage\s*notes?',
    'sec_data_avail': r'data\s*availability',
    'sec_code_avail': r'code\s*availability',
    'sec_ethics': r'\bethics?\b|ethical',
    'sec_funding': r'funding',
    'sec_limitations': r'limitations?',
    'sec_related_work': r'related\s*work',
    'sec_isa': r'isa[- ]?tab',
}

REPO_FLAGS = ['figshare', 'zenodo', 'dryad', 'osf', 'mendeley_data', 'dataverse', 'pangaea',
              'github', 'gitlab', 'kaggle', 'huggingface', 'ncbi', 'ebi', 'noaa_nasa', 'usgs',
              'gbif', 'dandi', 'physionet', 'openneuro', 'supplementary', 'other_repo']

AI_RE = re.compile(r'\b(artificial intelligence|machine learning|deep learning|neural network|'
                   r'large language model|llm|transformer|foundation model|benchmark|computer vision|'
                   r'natural language processing|nlp)\b', re.I)

ON_REQUEST_RE = re.compile(r'(available (?:up)?on (?:reasonable )?request|upon reasonable request|'
                           r'available from the corresponding author)', re.I)

LICENSE_RE = re.compile(r'\b(CC0|CC[- ]BY|Creative Commons Attribution)\b', re.I)


def main():
    master_fn = os.path.join(PROC_DIR, 'articles_master.csv')
    with open(master_fn, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    log('读入 master %d 篇' % len(rows))

    oa = {}
    oa_fn = os.path.join(PROC_DIR, 'openalex_works.jsonl')
    if os.path.exists(oa_fn):
        with open(oa_fn, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        w = json.loads(line)
                        key = w.get('doi_suffix_norm') or re.sub(r'[^a-z0-9]', '', str(w.get('doi_suffix', '')).lower())
                        oa[key] = w
                    except Exception:
                        pass
    log('OpenAlex 记录 %d 条' % len(oa))

    out = []
    for r in rows:
        s = r['doi_suffix']
        fn = os.path.join(ART_JSON_DIR, s + '.json')
        rec = {}
        if os.path.exists(fn):
            try:
                with open(fn, encoding='utf-8') as f:
                    rec = json.load(f)
            except Exception:
                rec = {}
        sections = rec.get('sections') or {}
        stitles = ' | '.join(rec.get('section_titles') or []).lower()
        blob = ' '.join(sections.values())
        # 章节标题里可能含子标题（如 "Data Records: xxx"），按子串匹配
        for k, pat in SECTION_PATTERNS.items():
            r[k] = bool(re.search(pat, stitles))
        r['n_sections'] = len(rec.get('section_titles') or [])
        r['n_external_links'] = len(rec.get('external_links') or [])

        repos = rec.get('repos') or {}
        for rf in REPO_FLAGS:
            r['repo_' + rf] = int(bool(repos.get(rf)))
        r['n_repo_types'] = sum(int(bool(repos.get(rf))) for rf in REPO_FLAGS if rf not in ('supplementary', 'other_repo'))
        r['has_data_repo_evidence'] = int(any(bool(repos.get(k)) for k in
                                               ['figshare', 'zenodo', 'dryad', 'osf', 'mendeley_data', 'dataverse',
                                                'pangaea', 'kaggle', 'huggingface', 'ncbi', 'ebi', 'noaa_nasa',
                                                'usgs', 'gbif', 'dandi', 'physionet', 'openneuro']))
        r['has_code_repo_evidence'] = int(bool(repos.get('github') or repos.get('gitlab')))

        r['upon_request'] = int(bool(ON_REQUEST_RE.search(blob)))
        r['mentions_cc0'] = int(bool(re.search(r'\bCC0\b', blob)))
        r['mentions_ccby'] = int(bool(re.search(r'CC[- ]BY|Creative Commons Attribution', blob)))
        text_ai = (r.get('title', '') + ' ' + r.get('abstract', ''))
        r['is_ai_ml'] = int(bool(AI_RE.search(text_ai)))
        r['mentions_llm'] = int(bool(re.search(r'large language model|\bLLM\b', text_ai, re.I)))

        # OpenAlex 外部指标
        w = oa.get(re.sub(r'[^a-z0-9]', '', s.lower()))
        r['oa_indexed'] = int(w is not None)
        r['cited_by_count'] = int(w.get('cited_by_count', 0)) if w else ''
        r['oa_primary_topic'] = w.get('primary_topic', '') if w else ''
        r['oa_topic_field'] = w.get('primary_topic_field', '') if w else ''
        r['oa_topic_domain'] = w.get('primary_topic_domain', '') if w else ''
        r['oa_status_'] = w.get('oa_status', '') if w else ''
        r['n_oa_institutions'] = w.get('n_oa_institutions', '') if w else ''
        r['n_oa_countries'] = w.get('n_oa_countries', '') if w else ''
        r['oa_countries'] = ';'.join(w.get('oa_countries', [])) if w else ''
        r['oa_institutions'] = ';'.join(w.get('oa_institutions', [])) if w else ''
        r['referenced_works_count'] = w.get('referenced_works_count', '') if w else ''
        r['fwci'] = w.get('fwci', '') if w else ''
        r['cites_2024'] = (w.get('counts_by_year') or {}).get('2024', '') if w else ''
        r['cites_2025'] = (w.get('counts_by_year') or {}).get('2025', '') if w else ''
        r['cites_2026'] = (w.get('counts_by_year') or {}).get('2026', '') if w else ''

        # 派生数值
        year = int(r['year']) if str(r.get('year', '')).isdigit() else None
        r['type_group'] = 'Analysis' if r.get('article_type') == 'Analysis' else 'Data paper'
        r['subject_primary'] = (r.get('subjects') or '').split(';')[0].strip()
        r['subjects_list'] = [x.strip() for x in (r.get('subjects') or '').split(';') if x.strip()]
        if w:
            age = max(1, SNAPSHOT_YEAR - (year or SNAPSHOT_YEAR) + 1)
            r['cite_age_years'] = age
            r['cites_per_year'] = round(int(w.get('cited_by_count', 0)) / age, 2)
        else:
            r['cite_age_years'] = ''
            r['cites_per_year'] = ''
        out.append(r)

    def num(v):
        try:
            return float(v)
        except Exception:
            return None

    for r in out:
        for src, dst in [('n_authors', 'log_authors'), ('n_references', 'log_refs'), ('full_text_chars', 'log_chars'),
                         ('rows_estimate', 'log_rows'), ('features_estimate', 'log_features'), ('size_mb', 'log_size'),
                         ('n_oa_institutions', 'log_n_inst')]:
            v = num(r.get(src))
            r[dst] = round(math.log1p(max(v, 0)), 3) if v is not None else ''
        for k in ['rows_estimate', 'features_estimate', 'size_mb', 'n_files', 'n_authors', 'n_references',
                  'n_figures', 'n_tables', 'full_text_chars', 'n_countries', 'n_repo_hosts', 'integration_score']:
            v = num(r.get(k))
            r[k] = (int(v) if v is not None and v == int(v) else v) if v is not None else ''

    fn_out = os.path.join(PROC_DIR, 'history_features.csv')
    # 去掉 list 字段后写盘
    fields = []
    for r in out:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(fn_out, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in out:
            w.writerow({k: ('; '.join(v) if isinstance(v, list) else v) for k, v in r.items()})
    log('写入 %s: %d 行, %d 列' % (fn_out, len(out), len(fields)))
    log('OpenAlex 覆盖 %d/%d' % (sum(r['oa_indexed'] for r in out), len(out)))
    log('章节覆盖: ' + ', '.join('%s=%.0f%%' % (k, 100.0 * sum(r[k] for r in out) / len(out))
                               for k in ['sec_background', 'sec_methods', 'sec_data_records', 'sec_validation',
                                         'sec_usage_notes', 'sec_data_avail', 'sec_code_avail']))


if __name__ == '__main__':
    main()
