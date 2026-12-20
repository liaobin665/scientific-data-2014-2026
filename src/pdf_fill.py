# -*- coding: utf-8 -*-
"""补全全文：对仅有摘要页的论文（主要为 2026 年 article-in-press）下载出版社 PDF，
按标题切分章节并回填 articles_json。可断点续跑。

用法（Python 3.12）：
  python src/pdf_fill.py --workers 8            # 下载并解析全部缺全文论文
  python src/pdf_fill.py --audit-only           # 只审计已解析/待解析清单
"""
import os, re, sys, json, time, shutil, argparse, unicodedata
import concurrent.futures as cf
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, 'data', 'processed')
RAW_PDF = os.path.join(ROOT, 'data', 'raw', 'pdfs')
ART_JSON = os.path.join(PROC, 'articles_json')
BACKUP = os.path.join(ROOT, 'data', 'raw', 'articles_json_before_pdf')
sys.path.insert(0, os.path.join(ROOT, 'src'))
from fetch import curl_get

HEAD_SPECS = [
    ('Background & Summary', r'^background\s*(?:&|and)\s*summary\s*:?$'),
    ('Introduction', r'^introduction\s*:?$'),
    ('Methods', r'^(?:materials?\s+and\s+)?methods?(?:\s+and\s+materials?)?\s*:?$|^research\s+design\s*:?$'),
    ('Data Records', r'^data\s+records?\s*:?$'),
    ('Technical Validation', r'^technical\s+validation\s*:?$|^validation\s*:?$'),
    ('Usage Notes', r'^usage\s+notes?\s*:?$|^potential\s+use\s*:?$'),
    ('Data availability', r'^data\s+availability(?:\s+statement)?\s*:?$'),
    ('Code availability', r'^code\s+availability(?:\s+statement)?\s*:?$'),
    ('Ethics', r'^ethics(?:\s+declarations?)?\s*:?$'),
    ('Funding', r'^funding(?:\s+information)?\s*:?$'),
    ('Author contributions', r'^author\s+contributions?\s*:?$'),
    ('Competing interests', r'^(?:competing\s+interests?|conflict\s+of\s+interest)\s*:?$'),
    ('Acknowledgements', r'^acknowledge?ments?\s*:?$'),
    ('References', r'^references\s*:?$'),
    ('Related work', r'^related\s+work\s*:?$'),
    ('Results', r'^results\s*:?$'),
    ('Discussion', r'^(?:discussion(?:\s+and\s+conclusions?)?|conclusions?)\s*:?$'),
]
HEAD_RE = [(name, re.compile(pat, re.I)) for name, pat in HEAD_SPECS]


def norm_line(s):
    s = unicodedata.normalize('NFKC', s or '')
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def parse_pdf(path):
    import fitz
    doc = fitz.open(path)
    lines = []
    for page in doc:
        for ln in page.get_text('text').splitlines():
            s = norm_line(ln)
            if not s:
                continue
            if s.upper() == 'ARTICLE IN PRESS':
                continue
            lines.append(s)
    n_pages = doc.page_count
    doc.close()
    # 定位标题行
    hits = []
    for i, s in enumerate(lines):
        for name, rx in HEAD_RE:
            if len(s) <= 70 and rx.match(s):
                hits.append((i, name))
                break
    if not hits:
        return {}, lines, n_pages
    sections = {}
    for j, (idx, name) in enumerate(hits):
        end = hits[j + 1][0] if j + 1 < len(hits) else len(lines)
        body = ' '.join(lines[idx + 1:end])
        body = re.sub(r'(\w)-\s+(\w)', r'\1\2', body)
        body = re.sub(r'\s+', ' ', body).strip()
        if not body:
            continue
        if name in sections:
            sections[name] = sections[name] + ' ' + body
        else:
            sections[name] = body
    return sections, lines, n_pages


def load_targets():
    m = pd.read_csv(os.path.join(PROC, 'history_features.csv'), low_memory=False)
    c = pd.read_csv(os.path.join(PROC, 'paper_clean.csv'), usecols=['doi_suffix', 'fulltext_ok'])
    d = m.merge(c, on='doi_suffix', how='left')
    ex = d[d['fulltext_ok'] == 0][['doi_suffix', 'year', 'article_type', 'url']].copy()
    return ex


def download(suffix, timeout=60, retries=2):
    os.makedirs(RAW_PDF, exist_ok=True)
    fn = os.path.join(RAW_PDF, suffix + '.pdf')
    if os.path.exists(fn) and os.path.getsize(fn) > 10000 and open(fn, 'rb').read(5) == b'%PDF-':
        return fn, 'cached'
    url = f'https://www.nature.com/articles/{suffix}.pdf'
    for attempt in range(retries + 1):
        code, body = curl_get(url, timeout=timeout, retries=1)
        if code == '200' and body[:5] == b'%PDF-' and len(body) > 10000:
            with open(fn, 'wb') as f:
                f.write(body)
            return fn, 'ok:%d' % len(body)
        time.sleep(2 * (attempt + 1))
    return None, 'fail:%s' % code


def one(row):
    suffix = row['doi_suffix']
    fn, st = download(suffix)
    if not fn:
        return dict(doi_suffix=suffix, status='download_' + st, n_pages=0, chars=0, n_sections=0, titles='')
    try:
        sections, lines, n_pages = parse_pdf(fn)
    except Exception as e:
        return dict(doi_suffix=suffix, status='parse_err:' + repr(e)[:80], n_pages=0, chars=0, n_sections=0, titles='')
    # 合并原有 JSON（保留 HTML 上已有的可用章节）
    js = os.path.join(ART_JSON, suffix + '.json')
    rec = json.load(open(js, encoding='utf-8'))
    old_secs = rec.get('sections') or {}
    merged = dict(old_secs)
    for k, v in sections.items():
        if k in ('Data availability', 'Code availability') or len(v) > len(str(merged.get(k, ''))):
            merged[k] = v
    # 仅保留有实质内容的章节（>20 字符）
    merged = {k: v for k, v in merged.items() if isinstance(v, str) and len(v.strip()) > 20}
    chars = sum(len(v) for v in sections.values())
    key_secs = [k for k in ['Background & Summary', 'Methods', 'Data Records', 'Technical Validation', 'Usage Notes'] if k in merged and len(merged[k]) > 50]
    ok = len(sections) >= 2 and chars >= 2000 and len(key_secs) >= 2
    if not ok:
        return dict(doi_suffix=suffix, status='weak_parse', n_pages=n_pages, chars=chars, n_sections=len(sections), titles=' | '.join(sections.keys())[:100])
    # 备份原 JSON
    os.makedirs(BACKUP, exist_ok=True)
    bfn = os.path.join(BACKUP, suffix + '.json')
    if not os.path.exists(bfn):
        shutil.copy2(js, bfn)
    rec['sections'] = merged
    rec['section_titles'] = list(merged.keys())
    rec['full_text_available'] = True
    rec['full_text_chars'] = int(sum(len(v) for v in merged.values()))
    rec['full_text_source'] = 'publisher_pdf'
    rec['pdf_pages'] = int(n_pages)
    rec['pdf_parsed_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(js, 'w', encoding='utf-8') as f:
        json.dump(rec, f, ensure_ascii=False)
    return dict(doi_suffix=suffix, status='ok', n_pages=n_pages, chars=chars, n_sections=len(merged), titles=' | '.join(merged.keys())[:120])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--audit-only', action='store_true')
    args = ap.parse_args()
    targets = load_targets()
    print('待补全文目标:', len(targets))
    if args.audit_only:
        print(targets.groupby(['year', 'article_type']).size().to_string())
        return
    rows = targets.to_dict('records')
    # 断点：已回填 full_text_source=publisher_pdf 的跳过
    todo = []
    for r in rows:
        js = os.path.join(ART_JSON, r['doi_suffix'] + '.json')
        try:
            rec = json.load(open(js, encoding='utf-8'))
        except Exception:
            rec = {}
        if rec.get('full_text_source') == 'publisher_pdf':
            continue
        todo.append(r)
    print('本轮处理:', len(todo))
    results = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(one, todo), 1):
            results.append(res)
            if i % 25 == 0 or i == len(todo):
                print(f'progress {i}/{len(todo)} elapsed={time.time()-t0:.0f}s', flush=True)
    df = pd.DataFrame(results)
    out = os.path.join(PROC, 'pdf_fill_results.csv')
    if os.path.exists(out):
        old = pd.read_csv(out)
        df = pd.concat([old, df], ignore_index=True).drop_duplicates('doi_suffix', keep='last')
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print(df['status'].value_counts().to_string())
    bad = df[df['status'] != 'ok']
    if len(bad):
        print('\nNOT OK:')
        print(bad.head(30).to_string(index=False))


if __name__ == '__main__':
    main()
