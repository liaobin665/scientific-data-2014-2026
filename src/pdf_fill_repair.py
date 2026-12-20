# -*- coding: utf-8 -*-
"""修复被截断或解析不足的 PDF：按 %%EOF 检查完整性，重新下载完整 PDF 并回填 JSON。
运行环境：Python 3.12
"""
import os, re, sys, json, time, shutil, argparse
import concurrent.futures as cf
import pandas as pd
import fitz

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, 'data', 'processed')
RAW_PDF = os.path.join(ROOT, 'data', 'raw', 'pdfs')
ART_JSON = os.path.join(PROC, 'articles_json')
BACKUP = os.path.join(ROOT, 'data', 'raw', 'articles_json_before_pdf')
sys.path.insert(0, os.path.join(ROOT, 'src'))
from fetch import curl_get
from pdf_fill import parse_pdf

fitz.TOOLS.mupdf_display_errors(False)


def pdf_complete(fn):
    if not os.path.exists(fn) or os.path.getsize(fn) < 10000:
        return False
    with open(fn, 'rb') as f:
        head = f.read(5)
        f.seek(max(0, os.path.getsize(fn) - 4096))
        tail = f.read()
    return head == b'%PDF-' and b'%%EOF' in tail


def redownload(suffix, timeout=300, retries=3):
    os.makedirs(RAW_PDF, exist_ok=True)
    fn = os.path.join(RAW_PDF, suffix + '.pdf')
    tmp = fn + '.tmp'
    url = f'https://www.nature.com/articles/{suffix}.pdf'
    for attempt in range(retries + 1):
        code, body = curl_get(url, timeout=timeout, retries=1)
        if code == '200' and body[:5] == b'%PDF-' and len(body) > 10000 and b'%%EOF' in body[-4096:]:
            with open(tmp, 'wb') as f:
                f.write(body)
            os.replace(tmp, fn)
            return fn, 'ok:%d' % len(body)
        time.sleep(3 * (attempt + 1))
    return None, 'fail:%s' % code


def apply_one(row):
    suffix = row['doi_suffix']
    fn = os.path.join(RAW_PDF, suffix + '.pdf')
    st = 'cached'
    if not pdf_complete(fn):
        fn, st = redownload(suffix)
        if not fn:
            return dict(doi_suffix=suffix, status='download_' + st, pages=0, chars=0, nsec=0, titles='')
    try:
        sections, lines, n_pages = parse_pdf(fn)
    except Exception as e:
        return dict(doi_suffix=suffix, status='parse_err:' + repr(e)[:80], pages=0, chars=0, nsec=0, titles='')
    js = os.path.join(ART_JSON, suffix + '.json')
    rec = json.load(open(js, encoding='utf-8'))
    old_secs = rec.get('sections') or {}
    merged = dict(old_secs)
    for k, v in sections.items():
        if k in ('Data availability', 'Code availability') or len(v) > len(str(merged.get(k, ''))):
            merged[k] = v
    merged = {k: v for k, v in merged.items() if isinstance(v, str) and len(v.strip()) > 20}
    chars = sum(len(v) for v in sections.values())
    has_body = any(k in merged and len(merged[k]) > 50 for k in ['Methods', 'Data Records', 'Technical Validation', 'Results', 'Background & Summary'])
    ok = chars >= 5000 and has_body and len(sections) >= 2
    if not ok:
        return dict(doi_suffix=suffix, status='weak_parse', pages=n_pages, chars=chars, nsec=len(sections), titles=' | '.join(sections.keys())[:120])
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
    return dict(doi_suffix=suffix, status='ok', pages=n_pages, chars=chars, nsec=len(merged), titles=' | '.join(merged.keys())[:120])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    d = pd.read_csv(os.path.join(PROC, 'pdf_fill_results.csv'))
    bad = [s for s in d['doi_suffix'] if not pdf_complete(os.path.join(RAW_PDF, s + '.pdf'))]
    # 加上状态非 ok 但可能完整（如 Article 型）的项目
    extra = [s for s in d.loc[d['status'] != 'ok', 'doi_suffix'] if s not in bad]
    targets = list(dict.fromkeys(bad + extra))
    print('需修复 PDF:', len(targets), '(截断', len(bad), '+ 其他', len(extra), ')')
    rows = [dict(doi_suffix=s) for s in targets]
    res = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(apply_one, rows), 1):
            res.append(r)
            if i % 5 == 0 or i == len(rows):
                print('progress %d/%d elapsed=%.0fs' % (i, len(rows), time.time() - t0), flush=True)
    out = pd.DataFrame(res)
    out.to_csv(os.path.join(PROC, 'pdf_fill_repair_results.csv'), index=False, encoding='utf-8-sig')
    print(out['status'].value_counts().to_string())
    if (out['status'] != 'ok').any():
        print(out[out['status'] != 'ok'].to_string(index=False))


if __name__ == '__main__':
    main()
