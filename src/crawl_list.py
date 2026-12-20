# -*- coding: utf-8 -*-
"""阶段1：抓取 Scientific Data 2023-2026 的 Research Articles 列表页，生成文章索引 index.csv。
列表入口: https://www.nature.com/sdata/research-articles?year=YYYY&page=N (每页20篇)
"""
import os
import re
import csv
import time
import random
import argparse
import concurrent.futures as cf
from urllib.parse import urlparse

from common import SEARCH_DIR, PROC_DIR, save_gz, load_gz, log
from fetch import curl_get

BASE = 'https://www.nature.com/sdata/research-articles?year={year}&page={page}'
YEARS = [2023, 2024, 2025, 2026]


def is_challenge(html):
    return ('Client Challenge' in html) or (len(html) < 20000)


def parse_list_page(html):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, 'html.parser')
    last_page = 1
    for li in soup.select('li.c-pagination__item[data-page]'):
        p = li.get('data-page', '')
        if p.isdigit():
            last_page = max(last_page, int(p))
    items = []
    for card in soup.find_all('article'):
        a = card.find('a', href=re.compile(r'^/articles/'))
        if not a:
            continue
        href = a['href'].split('?')[0].split('#')[0]
        title = a.get_text(' ', strip=True)
        authors = [x.get_text(' ', strip=True) for x in card.select('[data-test="author-list"] li')]
        t = card.find('time')
        date = t.get('datetime') if t else ''
        typ = card.select_one('[data-test="article.type"] .c-meta__type')
        items.append({
            'url': 'https://www.nature.com' + href,
            'doi_suffix': href.rstrip('/').split('/')[-1],
            'title': title,
            'list_authors': '; '.join(authors),
            'date': date,
            'year': date[:4],
            'list_type': typ.get_text(strip=True) if typ else '',
        })
    return items, last_page


def fetch_page(year, page, retries=3):
    fn = os.path.join(SEARCH_DIR, 'y%d_p%03d.html.gz' % (year, page))
    cached = load_gz(fn)
    if cached and len(cached) > 20000:
        return year, page, cached.decode('utf-8', 'ignore')
    url = BASE.format(year=year, page=page)
    for attempt in range(retries):
        code, body = curl_get(url, timeout=60, retries=1)
        txt = body.decode('utf-8', 'ignore')
        if code == '200' and not is_challenge(txt):
            save_gz(fn, body)
            time.sleep(0.1 + random.random() * 0.2)
            return year, page, txt
        time.sleep(3.0 * (attempt + 1))
    return year, page, ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--years', default='2023,2024,2025,2026')
    ap.add_argument('--no-merge', action='store_true', help='不再与已有 index.csv 合并')
    args = ap.parse_args()
    years = [int(y) for y in args.years.split(',')]

    # 每年第一页拿总页数
    max_pages = {}
    first_html = {}
    for y in years:
        _, _, h = fetch_page(y, 1)
        if not h:
            log('年份 %d 首页抓取失败' % y)
            continue
        items, lp = parse_list_page(h)
        max_pages[y] = lp
        first_html[y] = h
        log('年份 %d: 共 %d 页 (首页 %d 篇, 日期 %s ~ %s)' % (
            y, lp, len(items), items[0]['date'] if items else '?', items[-1]['date'] if items else '?'))

    tasks = []
    for y, lp in max_pages.items():
        for p in range(2, lp + 1):
            tasks.append((y, p))

    pages_html = {}
    done = 0
    failed = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_page, y, p): (y, p) for y, p in tasks}
        for fut in cf.as_completed(futs):
            y, p, h = fut.result()
            done += 1
            if not h:
                failed.append((y, p))
            else:
                pages_html[(y, p)] = h
            if done % 30 == 0:
                log('列表页进度 %d/%d, 失败 %d' % (done, len(tasks), len(failed)))

    if failed:
        log('首次失败页重试: %s' % failed[:20])
        for y, p in list(failed):
            _, _, h = fetch_page(y, p)
            if h:
                pages_html[(y, p)] = h
                failed.remove((y, p))
        log('重试后仍失败: %s' % failed)

    seen = set()
    rows = []
    for (y, p) in sorted(pages_html):
        its, _ = parse_list_page(pages_html[(y, p)])
        for it in its:
            if it['doi_suffix'] in seen:
                continue
            seen.add(it['doi_suffix'])
            it['list_page'] = '%d-%d' % (y, p)
            rows.append(it)
    for y, h in first_html.items():
        its, _ = parse_list_page(h)
        for it in its:
            if it['doi_suffix'] in seen:
                continue
            seen.add(it['doi_suffix'])
            it['list_page'] = '%d-1' % y
            rows.append(it)

    # 与已有 index.csv 合并（保留其它年份），同一 doi_suffix 以本次抓取为准
    out_csv = os.path.join(PROC_DIR, 'index.csv')
    if os.path.exists(out_csv) and not args.no_merge:
        with open(out_csv, encoding='utf-8-sig') as f:
            merged = {r['doi_suffix']: r for r in csv.DictReader(f)}
        for r in rows:
            merged[r['doi_suffix']] = r
        rows = list(merged.values())
    rows.sort(key=lambda r: (r.get('date', ''), r['doi_suffix']))
    with open(out_csv, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['url', 'doi_suffix', 'title', 'list_authors', 'date', 'year', 'list_type', 'list_page'])
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    log('索引写入 %s: %d 篇; 年份分布 %s; 类型分布 %s' % (
        out_csv, len(rows), dict(Counter(r['year'] for r in rows)), dict(Counter(r['list_type'] for r in rows))))


if __name__ == '__main__':
    main()
