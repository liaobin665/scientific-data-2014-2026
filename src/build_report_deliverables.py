# -*- coding: utf-8 -*-
"""生成综合研究报告 HTML（内嵌图表）+ 统计分析附 Excel + 中性数据集 CSV + Top150 高被引 CSV。
运行环境：Python 3.12
"""
import os
import re
import json
import base64
import html as htmlmod
from datetime import datetime

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, 'data', 'processed')
OUT = os.path.join(ROOT, 'outputs')
FIG = os.path.join(OUT, 'figures')
REPORT_MD = os.path.join(OUT, 'ScientificData_2014-2026_综合研究报告.md')
FONT_CN = 'Microsoft YaHei'


# ---------------- Markdown -> HTML ----------------
def inline(s):
    s = htmlmod.escape(s, quote=False)
    s = re.sub(r'`([^`]+)`', r'<code>\1</code>', s)
    s = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', s)
    s = re.sub(r'(?<!\*)\*([^*\n]+)\*(?!\*)', r'<em>\1</em>', s)
    return s


def md_to_html(md_text):
    lines = md_text.splitlines()
    out = []
    i = 0
    n = len(lines)
    toc = []
    hcount = 0
    pending_list = []  # ('ul'|'ol', [items])

    def flush_list():
        nonlocal pending_list
        if pending_list:
            items = pending_list
            tag = items[0][0]
            out.append('<%s>%s</%s>' % (tag, ''.join('<li>%s</li>' % x for x in [i[1] for i in items]), tag))
            pending_list = []

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if stripped == '':
            flush_list()
            i += 1
            continue
        if stripped == '---':
            flush_list()
            out.append('<hr>')
            i += 1
            continue
        # headings
        m = re.match(r'^(#{1,4})\s+(.*)$', stripped)
        if m:
            flush_list()
            lvl = len(m.group(1))
            txt = m.group(2)
            if lvl == 1:
                out.append('<h1 class="doc-title">%s</h1>' % inline(txt))
            else:
                hcount += 1
                hid = 'sec%d' % hcount
                if lvl == 2:
                    toc.append((hid, re.sub(r'<[^>]+>', '', inline(txt))))
                out.append('<h%d id="%s">%s</h%d>' % (lvl, hid, inline(txt), lvl))
            i += 1
            continue
        # image
        m = re.match(r'^!\[(.*?)\]\((.*?)\)\s*$', stripped)
        if m:
            flush_list()
            cap, src = m.group(1), m.group(2)
            fp = os.path.join(OUT, src.replace('/', os.sep))
            if os.path.exists(fp):
                b64 = base64.b64encode(open(fp, 'rb').read()).decode('ascii')
                out.append('<figure><img src="data:image/png;base64,%s" alt="%s"><figcaption>%s</figcaption></figure>' % (
                    b64, htmlmod.escape(cap), inline(cap)))
            else:
                out.append('<div class="note">[缺失图片 %s]</div>' % htmlmod.escape(src))
            i += 1
            continue
        # table
        if stripped.startswith('|') and i + 1 < n and re.match(r'^\s*\|[\s:\-\|]+\|\s*$', lines[i + 1]):
            flush_list()
            header = [c.strip() for c in stripped.strip('|').split('|')]
            rows = []
            j = i + 2
            while j < n and lines[j].strip().startswith('|'):
                rows.append([c.strip() for c in lines[j].strip().strip('|').split('|')])
                j += 1
            t = ['<div class="table-wrap"><table><thead><tr>']
            for h in header:
                t.append('<th>%s</th>' % inline(h))
            t.append('</tr></thead><tbody>')
            for r in rows:
                # pad/trim to header length
                r = (r + [''] * len(header))[:len(header)]
                t.append('<tr>' + ''.join('<td>%s</td>' % inline(c) for c in r) + '</tr>')
            t.append('</tbody></table></div>')
            out.append(''.join(t))
            i = j
            continue
        # blockquote
        if stripped.startswith('>'):
            flush_list()
            buf = []
            while i < n and lines[i].strip().startswith('>'):
                buf.append(lines[i].strip().lstrip('>').strip())
                i += 1
            out.append('<blockquote>%s</blockquote>' % inline(' '.join(buf)))
            continue
        # lists
        m = re.match(r'^([-*])\s+(.*)$', stripped)
        if m:
            # 若前面是另一个列表类型，先 flush
            if pending_list and pending_list[0][0] != 'ul':
                flush_list()
            pending_list.append(('ul', inline(m.group(2))))
            i += 1
            continue
        m = re.match(r'^(\d+)\.\s+(.*)$', stripped)
        if m:
            if pending_list and pending_list[0][0] != 'ol':
                flush_list()
            pending_list.append(('ol', inline(m.group(2))))
            i += 1
            continue
        # paragraph
        flush_list()
        buf = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if nxt == '' or nxt.startswith('#') or nxt.startswith('|') or nxt.startswith('![') or \
               nxt.startswith('>') or nxt == '---' or re.match(r'^([-*]|\d+\.)\s+', nxt):
                break
            buf.append(nxt)
            i += 1
        out.append('<p>%s</p>' % inline(' '.join(buf)))
    flush_list()
    return '\n'.join(out), toc


CSS = """
:root{--ink:#1b2437;--muted:#667085;--line:#e4e9f2;--bg:#f4f6fa;--card:#ffffff;--brand:#17365d;--accent:#2e6da4;--soft:#eef4fb}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:14.5px/1.8 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:26px 22px 80px}
.hero{background:linear-gradient(135deg,#12304f,#1f4e79 55%,#2f6fa6);color:#fff;border-radius:18px;padding:34px 38px 28px}
.hero h1{margin:0 0 8px;font-size:27px;line-height:1.35;letter-spacing:.2px}
.hero .sub{opacity:.92;font-size:14px;margin:0 0 14px}
.badges span{display:inline-block;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.25);color:#fff;border-radius:999px;padding:3px 12px;font-size:12.3px;margin:3px 6px 0 0}
.toc{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 22px;margin:16px 0 6px}
.toc h4{margin:0 0 6px;font-size:13px;color:var(--muted);font-weight:600;letter-spacing:.5px}
.toc a{display:inline-block;color:var(--brand);text-decoration:none;font-size:13px;margin:3px 14px 3px 0;border-bottom:1px dashed #c9d5e6}
.toc a:hover{color:var(--accent)}
.doc{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:10px 38px 42px;margin-top:14px}
.doc-title{font-size:22px;margin:24px 0 4px;color:var(--brand)}
.doc h2{font-size:20px;margin:34px 0 10px;padding-bottom:8px;border-bottom:2px solid #dbe6f3;color:var(--brand);scroll-margin-top:16px}
.doc h3{font-size:16px;margin:24px 0 8px;color:#1d4e7a;scroll-margin-top:16px}
.doc h4{font-size:14px;margin:16px 0 6px;color:#27496d}
.doc p{margin:8px 0}
.doc code{background:#f2f5fa;border:1px solid #e1e8f2;border-radius:4px;padding:1px 5px;font:12.5px Consolas,monospace;color:#23456b}
.doc ul,.doc ol{padding-left:24px;margin:8px 0}
.doc li{margin:5px 0}
.doc hr{border:0;border-top:1px solid var(--line);margin:26px 0}
.doc blockquote{margin:12px 0;padding:12px 18px;background:#f3f8fc;border-left:4px solid var(--accent);border-radius:0 10px 10px 0;color:#254463}
.doc blockquote p{margin:0}
.table-wrap{overflow-x:auto;margin:12px 0 16px;border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:12.6px;background:#fff}
thead th{background:#eef4fb;color:var(--brand);font-weight:600;text-align:left;padding:8px 10px;border-bottom:2px solid #d6e2f0;white-space:nowrap}
tbody td{padding:6px 10px;border-bottom:1px solid #edf1f7;vertical-align:top}
tbody tr:nth-child(even) td{background:#fbfcfe}
tbody tr:hover td{background:#f5f9ff}
figure{margin:22px 0;padding:14px;border:1px solid var(--line);border-radius:12px;background:#fff;text-align:center}
figure img{max-width:100%;height:auto;display:block;margin:0 auto}
figcaption{font-size:12.5px;color:#5a6b82;margin-top:8px;text-align:left;line-height:1.65}
.note{background:#fff8e6;border:1px solid #f0dca8;border-radius:10px;padding:10px 14px;margin:10px 0;font-size:13px}
footer{color:#8a96aa;font-size:12px;text-align:center;margin-top:24px}
@media print{body{background:#fff}.doc{border:0;padding:0}.hero{border-radius:0}figure{break-inside:avoid}table{font-size:11px}}
@media(max-width:900px){.doc{padding:8px 16px 30px}.hero{padding:24px 20px}}
"""


def build_html():
    md = open(REPORT_MD, encoding='utf-8').read()
    body, toc = md_to_html(md)
    # 去掉 MD 中第一个 H1（已在 hero 展示）
    body = re.sub(r'<h1 class="doc-title">.*?</h1>', '', body, count=1)
    toc_html = ''.join('<a href="#%s">%s</a>' % (hid, htmlmod.escape(t)) for hid, t in toc)
    html_doc = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scientific Data 2014–2026 综合研究报告</title><style>{CSS}</style></head><body><div class="wrap">
<div class="hero"><h1>Scientific Data 2014–2026 全历史研究论文分析<br>综合研究报告（论文写作前准备稿）</h1>
<p class="sub">全语料 9,398 篇 ｜ OpenAlex 匹配 99.9% ｜ 中立、描述性、可复现 ｜ 供外部 AI 与同行评议</p>
<div class="badges"><span>语料快照 2026-12-17</span><span>全文解析子集 8,855 篇</span><span>引用模型 n = 6,785</span><span>6 张主图 · 7 张附表</span><span>报告生成 {datetime.now().strftime('%Y-%m-%d %H:%M')}</span></div></div>
<div class="toc"><h4>目录</h4>{toc_html}</div>
<div class="doc">{body}</div>
<footer>数据来源：nature.com/sdata 公开论文页面 + OpenAlex 开放元数据 ｜ 仅使用公开文献与开放元数据 ｜ 复现代码见 src/</footer>
</div></body></html>"""
    out = os.path.join(OUT, 'ScientificData_2014-2026_综合研究报告.html')
    open(out, 'w', encoding='utf-8').write(html_doc)
    print('HTML:', out, round(len(html_doc) / 1024, 1), 'KB')


# ---------------- Excel ----------------
def write_sheet(wb, name, headers, rows, widths=None, wrap_cols=None):
    ws = wb.create_sheet(name)
    thin = Side(style='thin', color='D9E2EF')
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for j, h in enumerate(headers, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT_CN, bold=True, color='FFFFFF', size=10)
        c.fill = PatternFill('solid', fgColor='1F4E79')
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        c.border = border
    ws.row_dimensions[1].height = 28
    for i, r in enumerate(rows, 2):
        for j, h in enumerate(headers, 1):
            v = r.get(h, '') if isinstance(r, dict) else r[j - 1]
            if v is None:
                v = ''
            if isinstance(v, (dict, list)):
                v = str(v)
            if isinstance(v, str) and len(v) > 900:
                v = v[:900] + '…'
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT_CN, size=9)
            c.border = border
            c.alignment = Alignment(vertical='top', wrap_text=bool(wrap_cols and h in wrap_cols))
    ws.freeze_panes = 'A2'
    if rows:
        ws.auto_filter.ref = 'A1:%s%d' % (get_column_letter(len(headers)), len(rows) + 1)
    for j, h in enumerate(headers, 1):
        ws.column_dimensions[get_column_letter(j)].width = (widths or {}).get(h, 14)
    return ws


def build_excel(res):
    wb = Workbook()
    wb.remove(wb.active)
    ws = wb.create_sheet('00_说明')
    ws.column_dimensions['A'].width = 26
    ws.column_dimensions['B'].width = 110
    items = [
        ('项目', 'Scientific Data 2014–2026 全历史研究论文统计分析附表（中性版）'),
        ('生成时间', datetime.now().strftime('%Y-%m-%d %H:%M')),
        ('语料', '全部研究论文 9,398 篇（2014–2026）；全文可解析子集 8,855 篇（94.2%）'),
        ('外部数据', 'OpenAlex 被引/主题/机构（匹配 9,389 篇，99.9%；快照 2026-12-17）'),
        ('口径', 'cpy = cited_by_count / (2026 − 发表年 + 1)；比例趋势为逐篇 Logit OR/年 + BH-FDR'),
        ('模型', 'OLS: log1p(cpy) ~ C(year) + C(domain) + C(primary_modality) + 标准化连续变量 + 二值特征；HC3 稳健 SE'),
        ('注意', '规则抽取字段保留证据列，详见报告中方法/局限；2026 年论文引用窗口不完整；Data availability 章节因模板差异未作覆盖率指标'),
    ]
    for i, (a, b) in enumerate(items, 1):
        ws.cell(row=i, column=1, value=a).font = Font(name=FONT_CN, bold=True, size=10)
        c = ws.cell(row=i, column=2, value=b)
        c.font = Font(name=FONT_CN, size=10)
        c.alignment = Alignment(wrap_text=True, vertical='top')

    # 年度
    ycols = list(res['yearly'][0].keys())
    write_sheet(wb, '01_年度指标', ycols, res['yearly'], widths={c: 12 for c in ycols})

    # 领域/模态逐年
    def year_matrix(items, key, name, title):
        ys = [str(y) for y in range(2014, 2027)]
        rows = []
        for it in items:
            d = {title: it[key], '总数': it.get('n'), '占比%': it.get('pct')}
            d.update({('%s年' % y): v for y, v in zip(ys, [None] * len(ys))})
            rows.append(d)
        return rows
    dom = res['domains']
    dby = res['domain_by_year']
    rows = []
    for i, d in enumerate(dby['domains']):
        base = {'领域': d}
        base.update({'%d年' % y: v for y, v in zip(dby['years'], dby['values'][i])})
        base['总数'] = next((x['n'] for x in dom if x['domain'] == d), '')
        base['占比%'] = next((x['pct'] for x in dom if x['domain'] == d), '')
        rows.append(base)
    cols = ['领域', '总数', '占比%'] + ['%d年' % y for y in dby['years']]
    write_sheet(wb, '02_领域逐年', cols, rows, widths={'领域': 24})
    mby = res['modality_by_year']
    rows = []
    for i, m in enumerate(mby['modalities']):
        base = {'模态': m}
        base.update({'%d年' % y: v for y, v in zip(mby['years'], mby['values'][i])})
        mm = next((x for x in res['modalities'] if x['modality'] == m), {})
        base['总数'] = mm.get('n', '')
        base['占比%'] = mm.get('pct', '')
        rows.append(base)
    cols = ['模态', '总数', '占比%'] + ['%d年' % y for y in mby['years']]
    write_sheet(wb, '03_模态逐年', cols, rows, widths={'模态': 20})

    # 规模与抽取审计
    rows = []
    sc = res['scale']
    for k in ['rows_bins', 'features_bins', 'size_bins']:
        for b in sc[k]:
            rows.append({'指标': k.replace('_bins', ''), '分箱': b['bin'], '论文数': b['n']})
    write_sheet(wb, '04_数据规模分箱', ['指标', '分箱', '论文数'], rows)
    rows = [{'字段': k, **v} for k, v in res['extraction_audit'].items()]
    write_sheet(wb, '04b_抽取审计', ['字段', 'n_extracted', 'extract_pct', 'evidence_present_pct'], rows,
                widths={'字段': 20})

    # 规范性与仓库
    ys = [str(y) for y in range(2014, 2027)]
    rows = []
    for s in res['section_coverage']:
        base = {'章节': s['label'], '总数': s['n'], '覆盖率%': s['pct']}
        base.update({'%s年%%' % y: s['by_year'].get(y) for y in ys})
        rows.append(base)
    write_sheet(wb, '05_章节覆盖率', ['章节', '总数', '覆盖率%'] + ['%s年%%' % y for y in ys], rows,
                widths={'章节': 24})
    doc = res['documentation']
    rows = [{'doc_score': k, '论文数': v} for k, v in doc['doc_score_dist'].items()]
    write_sheet(wb, '05b_文档完备度分布', ['doc_score', '论文数'], rows)
    rows = []
    for r in res['repositories']:
        base = {'仓库/平台': r['repo'], '篇数': r['n'], '占比%': r['pct']}
        base.update({'%s年' % y: r['by_year'].get(y) for y in ys})
        rows.append(base)
    write_sheet(wb, '06_仓库使用逐年', ['仓库/平台', '篇数', '占比%'] + ['%s年%%' % y for y in ys],
                rows, widths={'仓库/平台': 22})

    # 国家合作
    rows = res['first_country_top']
    write_sheet(wb, '07a_第一作者国家Top30', ['country', 'n', 'pct'], rows)
    rows = res['participating_country_top']
    write_sheet(wb, '07b_参与国家Top30', ['country', 'n', 'pct'], rows)
    rows = res['collaboration_by_year']
    write_sheet(wb, '07c_合作年度', list(rows[0].keys()), rows)

    # 网络
    net = res['collaboration_network']
    write_sheet(wb, '08a_网络节点度Top15', ['country', 'weighted_degree'], net['top_degree'])
    write_sheet(wb, '08b_中介中心性Top15', ['country', 'betweenness'], net['top_betweenness'])
    rows = [{'社区': c['id'], '规模': c['size'], '成员(前15)': '; '.join(c['members'])} for c in net['communities']]
    write_sheet(wb, '08c_共作者社区', ['社区', '规模', '成员(前15)'], rows, widths={'成员(前15)': 90})

    # 引用
    co = res['citation_overall']
    write_sheet(wb, '09a_引用总体', list(co.keys()), [co], widths={k: 16 for k in co.keys()})
    rows = res['citation_by_year']
    write_sheet(wb, '09b_引用年度队列', list(rows[0].keys()), rows)
    rows = res['citation_accumulation']
    write_sheet(wb, '09c_引用积累曲线', list(rows[0].keys()), rows)

    # 回归
    cm = res['citation_model']
    rows = cm['focal_effects']
    write_sheet(wb, '10a_引用回归主模型', list(rows[0].keys()), rows,
                widths={'feature': 26})
    rows = cm.get('domain_effects', [])
    if rows:
        write_sheet(wb, '10b_领域效应', list(rows[0].keys()), rows, widths={'domain': 24})
    # 敏感性
    sens = res['sensitivity']
    allkeys = []
    for k, v in sens.items():
        if isinstance(v, dict):
            for kk in v:
                if kk not in allkeys:
                    allkeys.append(kk)
    rows = []
    for k, v in sens.items():
        if isinstance(v, dict):
            row = {'model': k}
            row.update(v)
            rows.append(row)
    write_sheet(wb, '11_敏感性分析', ['model'] + allkeys, rows, widths={'model': 26})

    # 主题
    rows = []
    for t in res['topics']:
        base = {'排名': t['rank'], '主题标签': t['label'], 'Top12词': ', '.join(t['top_terms'][:12]),
                '主归属文档数': t['n_docs'], '语料占比%': t['share_pct'], '斜率(pp/年)': t['slope_pp_per_year'],
                '斜率q(BH)': t['slope_q_bh']}
        base.update({'%s年%%' % y: t['by_year'].get(y) for y in ys})
        base['代表文章'] = '；'.join('%s (%s)' % (a['title'][:70], a.get('cited_by_count')) for a in t.get('top_articles', []))
        rows.append(base)
    cols = ['排名', '主题标签', 'Top12词', '主归属文档数', '语料占比%', '斜率(pp/年)', '斜率q(BH)'] + ['%s年%%' % y for y in ys] + ['代表文章']
    write_sheet(wb, '12_NMF主题', cols, rows, widths={'主题标签': 30, 'Top12词': 55, '代表文章': 60},
                wrap_cols={'Top12词', '代表文章'})
    rows = [{'k': k}]
    write_sheet(wb, '12b_主题k评估', ['k', 'reconstruction_err', 'coherence_umass'],
                [{'k': x['k'], 'reconstruction_err': x['reconstruction_err'], 'coherence_umass': x['coherence_umass']}
                 for x in res['topic_k_eval']])

    # 关键词
    rows = []
    for k in res['keyword_trends']:
        base = {'关键词': k['keyword'], '总占比%': k['pct'], '早期(2014-18)%': k['early_pct'],
                '近期(2024-26)%': k['recent_pct'], 'OR/年': k['or_per_year'], 'q(BH)': k['q_bh'], '总篇数': k['n']}
        base.update({'%s年%%' % y: k['by_year'].get(y) for y in ys})
        rows.append(base)
    write_sheet(wb, '13_关键词趋势', ['关键词', '总占比%', '早期(2014-18)%', '近期(2024-26)%', 'OR/年', 'q(BH)', '总篇数'] + ['%s年%%' % y for y in ys],
                rows, widths={'关键词': 24})

    # 高被引 Top30/150
    df = pd.read_csv(os.path.join(PROC, 'paper_clean.csv'), low_memory=False)
    oa = df[df['oa_indexed'] == 1].sort_values('cited_by_count', ascending=False).head(150)
    cols = ['doi_suffix', 'title', 'year', 'article_type', 'domain', 'primary_modality', 'cited_by_count',
            'cites_per_year', 'n_authors', 'first_author_country', 'countries', 'oa_primary_topic', 'rows_estimate',
            'features_estimate', 'has_labels', 'is_integration', 'has_data_repo_evidence', 'repo_figshare',
            'repo_zenodo', 'repo_ncbi', 'repo_github', 'doi', 'url']
    cols = [c for c in cols if c in oa.columns]
    write_sheet(wb, '14_高被引Top150', cols, oa[cols].fillna('').to_dict(orient='records'),
                widths={'title': 55, 'oa_primary_topic': 28, 'doi': 26, 'url': 34},
                wrap_cols={'title'})
    rows = res['impact_compare']
    write_sheet(wb, '15_特征描述性对比', ['feature', 'label', 'value', 'n', 'cited_median', 'cpy_median', 'cpy_mean', 'mw_p'],
                rows, widths={'label': 26, 'feature': 20})
    rows = res['proportion_trends']
    write_sheet(wb, '16_比例趋势检验', ['label', 'col', 'n', 'or_per_year', 'pct_per_year', 'p', 'q_bh'],
                rows, widths={'label': 28})
    out = os.path.join(OUT, 'ScientificData_2014-2026_统计分析附表.xlsx')
    wb.save(out)
    print('Excel:', out)


def build_csvs():
    df = pd.read_csv(os.path.join(PROC, 'paper_clean.csv'), low_memory=False)
    drop = [c for c in df.columns if 'china' in c.lower() and c != 'keywords']
    df = df.drop(columns=drop)
    out = os.path.join(OUT, 'ScientificData_2014-2026_分析数据集_中性版.csv')
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print('CSV:', out, df.shape)
    top = df[df['oa_indexed'] == 1].sort_values('cited_by_count', ascending=False).head(150)
    out2 = os.path.join(OUT, 'ScientificData_2014-2026_高被引Top150_中性版.csv')
    top.to_csv(out2, index=False, encoding='utf-8-sig')
    print('CSV:', out2, top.shape)


def main():
    res = json.load(open(os.path.join(PROC, 'paper_analysis.json'), encoding='utf-8'))
    build_html()
    build_excel(res)
    build_csvs()


if __name__ == '__main__':
    main()
