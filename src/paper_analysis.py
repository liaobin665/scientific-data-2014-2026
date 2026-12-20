# -*- coding: utf-8 -*-
"""顶刊导向的全历史统计分析（中立口径；不包含中国主导等地域立场指标）。
运行环境：C:/Users/liaobin/AppData/Local/Programs/Python/Python312/python.exe（含 matplotlib/seaborn/statsmodels）
输出：
  data/processed/paper_clean.csv       中性分析主表（用于绘图/复核）
  data/processed/paper_analysis.json   全部统计结果（趋势检验/NB-OLS 回归/敏感性/主题/关键词/合作网络等）
"""
import os
import re
import json
import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.metrics import mean_squared_log_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, 'data', 'processed')
OUT = os.path.join(ROOT, 'outputs')
SNAP_YEAR = 2026
YEARS = list(range(2014, 2027))
RNG = 42


def norm_suffix(s):
    return re.sub(r'[^a-z0-9]', '', str(s or '').lower())


def f2(x, nd=2):
    if x is None:
        return None
    try:
        x = float(x)
    except Exception:
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return round(x, nd)


def load_data():
    df = pd.read_csv(os.path.join(PROC, 'history_features.csv'), low_memory=False)
    df['year'] = df['year'].astype(int)
    # OpenAlex 逐年被引（用于引用积累曲线）
    cby = {}
    fn = os.path.join(PROC, 'openalex_works.jsonl')
    if os.path.exists(fn):
        with open(fn, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    w = json.loads(line)
                except Exception:
                    continue
                cby[w.get('doi_suffix_norm') or norm_suffix(w.get('doi_suffix'))] = w.get('counts_by_year') or {}
    df['norm'] = df['doi_suffix'].map(norm_suffix)
    df['counts_by_year'] = df['norm'].map(cby)

    # 数值化
    num_cols = ['cited_by_count', 'cites_per_year', 'n_authors', 'n_references', 'n_figures', 'n_tables',
                'full_text_chars', 'n_countries', 'rows_estimate', 'features_estimate', 'size_mb', 'n_files',
                'n_oa_institutions', 'n_oa_countries', 'oa_indexed', 'is_integration', 'is_international_collab',
                'is_ai_ml', 'mentions_llm', 'sec_background', 'sec_methods', 'sec_data_records', 'sec_validation',
                'sec_usage_notes', 'sec_data_avail', 'sec_code_avail', 'n_repo_types', 'repo_github', 'repo_figshare',
                'repo_zenodo', 'repo_dryad', 'repo_ncbi', 'repo_ebi', 'repo_osf', 'repo_pangaea', 'repo_mendeley_data',
                'repo_supplementary', 'repo_other_repo', 'has_data_repo_evidence', 'has_code_repo_evidence',
                'integration_score', 'funder_count' if 'funder_count' in df.columns else 'integration_score']
    def to_num(s):
        if s.dtype == bool:
            return s.astype(int).astype(float)
        return pd.to_numeric(s.map(lambda v: {'True': 1, 'False': 0}.get(str(v), v) if isinstance(v, str) else v),
                             errors='coerce')
    for c in set(num_cols):
        if c in df.columns:
            df[c] = to_num(df[c])

    # 全文可解析标识：部分最新文章（约 2026 年 9 月后）页面仅输出摘要/摘要性章节，需在全文派生指标中剔除
    df['fulltext_ok'] = ((df['sec_methods'].fillna(0) == 1) | (df['sec_data_records'].fillna(0) == 1) |
                         (df['sec_validation'].fillna(0) == 1) | (df['full_text_chars'].fillna(0) >= 8000)).astype(int)

    # 严格数据论文口径：全部 Data Descriptor（2019–2026），加上 2019 年及以前以 Article 类型发表、
    # 但具有数据论文模板（Data Records 或 Background & Summary）的早期数据论文。
    # 排除：117 篇 Analysis（独立文章类型，非数据论文）与 289 篇无数据论文模板的常规 Article
    # （2016–2026 的研究/评论文章，多为 Introduction–Results–Discussion–Methods 结构）。
    df['is_datapaper'] = (
        (df['article_type'] == 'Data Descriptor') |
        ((df['article_type'] == 'Article') & (df['year'] <= 2019) &
         ((df['sec_data_records'] == 1) | (df['sec_background'] == 1)))
    ).astype(int)
    df['has_labels_yes'] = (df['has_labels'].astype(str).str.lower() == 'yes').astype(int)
    df['has_labels_weak'] = (df['has_labels'].astype(str).str.lower() == 'weak').astype(int)
    df['labels_known'] = ((df['has_labels_yes'] == 1) | (df['has_labels_weak'] == 1)).astype(int)

    # 文档规范完备度（仅使用可稳定解析的模板章节）
    sec6 = ['sec_background', 'sec_methods', 'sec_data_records', 'sec_validation', 'sec_usage_notes', 'sec_code_avail']
    df['doc_score'] = df[sec6].fillna(0).sum(axis=1).astype(int)
    df['doc_complete'] = (df['doc_score'] >= 5).astype(int)
    # 复用友好度（规范化验证 + 使用说明 + 代码/数据仓库可获取）
    reuse_parts = ['sec_validation', 'sec_usage_notes', 'sec_code_avail', 'has_data_repo_evidence',
                   'has_code_repo_evidence', 'has_labels_yes']
    df['reuse_score'] = df[reuse_parts].fillna(0).sum(axis=1).astype(int)

    # 缺失标识与对数
    for c in ['rows_estimate', 'features_estimate', 'size_mb']:
        df[c + '_avail'] = df[c].notna().astype(int)
    for c in ['n_authors', 'n_references', 'full_text_chars', 'n_figures', 'n_tables',
              'rows_estimate', 'features_estimate', 'size_mb', 'n_oa_institutions']:
        df['log_' + c] = np.log1p(df[c].clip(lower=0))
    df['log_cites'] = np.log1p(df['cited_by_count'].clip(lower=0))
    df['log_cpy'] = np.log1p(df['cites_per_year'].clip(lower=0))

    # 引用积累曲线：首次 k 年引用占总引用比例（仅 2014–2021 队列、总被引>0）
    def early_share(row, k=3):
        cb = row['counts_by_year']
        if not isinstance(cb, dict) or not cb:
            return np.nan
        y0 = int(row['year'])
        tot = sum(float(v or 0) for v in cb.values())
        if tot <= 0:
            return np.nan
        e = sum(float(v or 0) for yy, v in cb.items() if str(yy).isdigit() and int(yy) <= y0 + k - 1)
        return e / tot
    df['share_first3'] = df.apply(lambda r: early_share(r, 3), axis=1)

    # 国家字段（中性）
    df['country_list'] = df['countries'].fillna('').map(lambda s: sorted({x.strip() for x in str(s).split(';') if x.strip()}))
    df['first_country'] = df['first_author_country'].fillna('').astype(str)
    df['corr_country_list'] = df['corresponding_countries'].fillna('').map(
        lambda s: sorted({x.strip() for x in str(s).split(';') if x.strip()}))
    # 主分析只保留模板型数据论文；Analysis 与非数据论文的常规 Article 仅计入期刊产出背景。
    df = df[df['is_datapaper'] == 1].copy()
    return df


# ---------------- 统计工具 ----------------
def gini(x):
    x = np.sort(np.asarray([v for v in x if pd.notna(v) and v >= 0], dtype=float))
    if len(x) == 0 or x.sum() == 0:
        return None
    n = len(x)
    cum = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


def trend_binary(df, col):
    """按篇的 logit 趋势：logit(p) ~ year，返回每年 OR 与 p。"""
    d = df[[col, 'year']].dropna()
    y = d[col].astype(float).values
    if y.min() == y.max():
        return {'col': col, 'n': int(len(d)), 'or_per_year': None, 'p': None}
    X = sm.add_constant(d['year'].astype(float).values - 2014)
    try:
        m = sm.Logit(y, X).fit(disp=0, maxiter=100)
        b, se, p = m.params[1], m.bse[1], m.pvalues[1]
        return {'col': col, 'n': int(len(d)), 'or_per_year': f2(math.exp(b), 3), 'p': f2(p, 6),
                'pct_per_year': f2((math.exp(b) - 1) * 100, 2)}
    except Exception as e:
        return {'col': col, 'n': int(len(d)), 'error': repr(e)[:80]}


def trend_count(df, col='year', agg='count'):
    yr = df.groupby('year').size()
    tau, p = stats.kendalltau(yr.index.values, yr.values)
    return {'n_years': int(len(yr)), 'kendall_tau': f2(tau, 3), 'p': f2(p, 6),
            'first': int(yr.iloc[0]), 'last': int(yr.iloc[-1]),
            'cagr_pct': f2(((yr.iloc[-1] / yr.iloc[0]) ** (1.0 / (len(yr) - 1)) - 1) * 100, 2)}


def bh_adjust(pvals):
    pvals = np.array(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(n)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = pvals[order[i]] * n / rank
        prev = min(prev, val)
        q[order[i]] = prev
    return q


def main():
    all_df = load_data()
    df = all_df[all_df['fulltext_ok'] == 1].copy()     # 全文派生指标的分析子集
    _types = pd.read_csv(os.path.join(PROC, 'history_features.csv'), low_memory=False)
    _initial_n = int(len(_types)); _analysis_n = int((_types['article_type'] == 'Analysis').sum())
    _inc = ((_types['article_type'] == 'Data Descriptor') |
            ((_types['article_type'] == 'Article') & (_types['year'] <= 2019) &
             ((_types['sec_data_records'] == 1) | (_types['sec_background'] == 1))))
    _excl_non_data_article = int((_types['article_type'] == 'Article').sum() -
                                 int((_inc & (_types['article_type'] == 'Article')).sum()))
    res = {'meta': {
        'initial_research_articles': _initial_n,
        'excluded_analysis_articles': _analysis_n,
        'excluded_non_data_articles': _excl_non_data_article,
        'total': int(len(all_df)), 'year_min': int(all_df['year'].min()), 'year_max': int(all_df['year'].max()),
        'snapshot': '2026-12-17', 'snapshot_year': SNAP_YEAR,
        'oa_indexed': int(all_df['oa_indexed'].sum()),
        'oa_coverage_pct': f2(100 * all_df['oa_indexed'].sum() / len(all_df), 1),
        'datapapers': int(all_df['is_datapaper'].sum()),
        'analysis_articles': 0,
        'fulltext_analysis_n': int(len(df)),
        'fulltext_excluded_n': int(len(all_df) - len(df)),
        'fulltext_excluded_pct': f2(100 * (len(all_df) - len(df)) / len(all_df), 1),
    }}

    # ---------- 1. 年度规模与结构 ----------
    yearly = []
    for y in YEARS:
        g_all = all_df[all_df['year'] == y]
        g = df[df['year'] == y]
        n = len(g_all)
        yearly.append({
            'year': y, 'n': n, 'n_ft': int(len(g)),
            'n_datapaper': int(g_all['is_datapaper'].sum()),
            'n_analysis': int((g_all['type_group'] == 'Analysis').sum()),
            'median_authors': f2(g['n_authors'].median(), 1),
            'mean_authors': f2(g['n_authors'].mean(), 2),
            'median_refs': f2(g['n_references'].median(), 1),
            'median_figures': f2(g['n_figures'].median(), 1),
            'median_tables': f2(g['n_tables'].median(), 1),
            'median_chars': f2(g['full_text_chars'].median(), 0),
            'international_pct': f2(100 * g['is_international_collab'].mean(), 1),
            'integration_pct': f2(100 * g['is_integration'].mean(), 1),
            'ai_ml_pct': f2(100 * g['is_ai_ml'].mean(), 1),
            'llm_pct': f2(100 * g['mentions_llm'].mean(), 1),
            'labels_yes_pct': f2(100 * g['has_labels_yes'].mean(), 1),
            'code_avail_pct': f2(100 * g['sec_code_avail'].mean(), 1),
            'usage_notes_pct': f2(100 * g['sec_usage_notes'].mean(), 1),
            'validation_pct': f2(100 * g['sec_validation'].mean(), 1),
            'data_records_pct': f2(100 * g['sec_data_records'].mean(), 1),
            'data_repo_pct': f2(100 * g['has_data_repo_evidence'].mean(), 1),
            'code_repo_pct': f2(100 * g['has_code_repo_evidence'].mean(), 1),
            'figshare_pct': f2(100 * g['repo_figshare'].mean(), 1),
            'zenodo_pct': f2(100 * g['repo_zenodo'].mean(), 1),
            'ncbi_pct': f2(100 * g['repo_ncbi'].mean(), 1),
            'github_pct': f2(100 * g['repo_github'].mean(), 1),
            'doc_score_mean': f2(g['doc_score'].mean(), 2),
            'doc_complete_pct': f2(100 * g['doc_complete'].mean(), 1),
            'reuse_score_mean': f2(g['reuse_score'].mean(), 2),
            'median_rows': f2(g['rows_estimate'].median(), 0),
            'rows_avail_pct': f2(100 * g['rows_estimate_avail'].mean(), 1),
            'median_features': f2(g['features_estimate'].median(), 0),
            'features_avail_pct': f2(100 * g['features_estimate_avail'].mean(), 1),
            'median_size_mb': f2(g['size_mb'].median(), 1),
            'size_avail_pct': f2(100 * g['size_mb_avail'].mean(), 1),
            'oa_indexed': int(g_all['oa_indexed'].sum()),
            'cited_mean': f2(g_all['cited_by_count'].mean(), 1),
            'cited_median': f2(g_all['cited_by_count'].median(), 1),
            'cited_p90': f2(g_all['cited_by_count'].quantile(0.90), 0),
            'cpy_mean': f2(g_all['cites_per_year'].mean(), 1),
            'cpy_median': f2(g_all['cites_per_year'].median(), 2),
            'pct_cited': f2(100 * (g_all['cited_by_count'] >= 1).mean(), 1),
            'share_first3_mean': f2(g['share_first3'].mean() * 100, 1) if g['share_first3'].notna().any() else None,
        })
    res['yearly'] = yearly

    # 增长趋势（全部研究论文）
    res['growth'] = {
        'count_trend': trend_count(all_df),
        'yearly_counts': {str(r['year']): r['n'] for r in yearly},
        'yearly_ft_counts': {str(r['year']): r['n_ft'] for r in yearly},
    }

    # 比例指标趋势检验（Logit）+ BH；标题/摘要类指标用全量，全文派生指标用 fulltext_ok 子集
    prop_cols = {
        'is_international_collab': ('international_collaboration', False),
        'is_integration': ('data_integration', True),
        'is_ai_ml': ('ai_ml_mention', False),
        'mentions_llm': ('llm_mention', False),
        'has_labels_yes': ('supervised_labels', True),
        'sec_code_avail': ('code_availability_section', True),
        'sec_usage_notes': ('usage_notes_section', True),
        'sec_validation': ('technical_validation_section', True),
        'sec_data_records': ('data_records_section', True),
        'has_data_repo_evidence': ('data_repository_evidence', True),
        'has_code_repo_evidence': ('code_repository_evidence', True),
        'repo_figshare': ('repo_figshare', True),
        'repo_zenodo': ('repo_zenodo', True),
        'repo_ncbi': ('repo_ncbi', True),
        'repo_github': ('repo_github', True),
        'doc_complete': ('doc_score_ge5', True),
    }
    trends = []
    for col, (label, use_ft) in prop_cols.items():
        t = trend_binary(df if use_ft else all_df, col)
        t['label'] = label
        trends.append(t)
    pvals = [t['p'] if t.get('p') is not None else 1.0 for t in trends]
    qs = bh_adjust(pvals)
    for t, q in zip(trends, qs):
        t['q_bh'] = f2(q, 6)
    res['proportion_trends'] = trends

    # ---------- 2. 领域 / 模态 / 规模 ----------
    res['domains'] = [{'domain': str(k), 'n': int(v), 'pct': f2(100 * v / len(df), 1)}
                      for k, v in df['domain'].fillna('Unknown').value_counts().items()]
    res['modalities'] = [{'modality': str(k), 'n': int(v), 'pct': f2(100 * v / len(df), 1)}
                         for k, v in df['primary_modality'].fillna('Unknown').value_counts().items()]
    # 领域逐年
    dom_list = [d['domain'] for d in res['domains'][:10]]
    res['domain_by_year'] = {
        'domains': dom_list,
        'years': YEARS,
        'values': [[int(((df['year'] == y) & (df['domain'].fillna('Unknown') == d)).sum()) for y in YEARS] for d in dom_list],
    }
    mod_list = [m['modality'] for m in res['modalities']]
    res['modality_by_year'] = {
        'modalities': mod_list,
        'years': YEARS,
        'values': [[int(((df['year'] == y) & (df['primary_modality'].fillna('Unknown') == m)).sum()) for y in YEARS] for m in mod_list],
    }
    # 规模分箱
    def bins_stats(s, edges, labels):
        out = []
        for i, lb in enumerate(labels):
            n = int(((s >= edges[i]) & (s < edges[i + 1])).sum())
            out.append({'bin': lb, 'n': n})
        return out
    rows = df['rows_estimate'].dropna()
    feats = df['features_estimate'].dropna()
    size = df['size_mb'].dropna()
    res['scale'] = {
        'rows_available_pct': f2(100 * df['rows_estimate_avail'].mean(), 1),
        'rows_median': f2(rows.median(), 1) if len(rows) else None,
        'rows_p25': f2(rows.quantile(0.25), 1) if len(rows) else None,
        'rows_p75': f2(rows.quantile(0.75), 1) if len(rows) else None,
        'rows_p90': f2(rows.quantile(0.90), 1) if len(rows) else None,
        'rows_bins': bins_stats(rows, [0, 100, 1e3, 1e4, 1e5, 1e6, 1e12], ['<100', '100–1k', '1k–10k', '10k–100k', '100k–1M', '>1M']),
        'features_available_pct': f2(100 * df['features_estimate_avail'].mean(), 1),
        'features_median': f2(feats.median(), 1) if len(feats) else None,
        'features_bins': bins_stats(feats, [0, 10, 50, 200, 1e4], ['<10', '10–50', '50–200', '≥200']),
        'size_available_pct': f2(100 * df['size_mb_avail'].mean(), 1),
        'size_median_mb': f2(size.median(), 1) if len(size) else None,
        'size_bins': bins_stats(size, [0, 1, 100, 1024, 102400, 1e12], ['<1 MB', '1–100 MB', '100 MB–1 GB', '1–100 GB', '>100 GB']),
    }
    # 抽取证据可用性审计（自动）
    audit = {}
    for col in ['rows_estimate', 'features_estimate', 'size_mb']:
        sub = df[df[col].notna()]
        ev_col = col.replace('size_mb', 'size_evidence')
        ev = sub[ev_col].fillna('').astype(str)
        audit[col] = {'n_extracted': int(len(sub)), 'extract_pct': f2(100 * len(sub) / len(df), 1),
                      'evidence_present_pct': f2(100 * (ev.str.len() > 2).mean(), 1)}
    res['extraction_audit'] = audit

    # ---------- 3. 文档规范性与开放实践 ----------
    sec_specs = [('sec_background', 'Background & Summary'), ('sec_methods', 'Methods'),
                 ('sec_data_records', 'Data Records'), ('sec_validation', 'Technical Validation'),
                 ('sec_usage_notes', 'Usage Notes'), ('sec_code_avail', 'Code availability')]
    res['section_coverage'] = []
    for k, lb in sec_specs:
        res['section_coverage'].append({
            'key': k, 'label': lb, 'n': int(df[k].sum()), 'pct': f2(100 * df[k].mean(), 1),
            'by_year': {str(y): f2(100 * df.loc[df['year'] == y, k].mean(), 1) for y in YEARS}})
    res['documentation'] = {
        'doc_score_dist': {str(k): int(v) for k, v in df['doc_score'].value_counts().sort_index().items()},
        'doc_score_mean': f2(df['doc_score'].mean(), 2),
        'doc_complete_pct': f2(100 * df['doc_complete'].mean(), 1),
        'reuse_score_dist': {str(k): int(v) for k, v in df['reuse_score'].value_counts().sort_index().items()},
        'reuse_score_mean': f2(df['reuse_score'].mean(), 2),
        'data_repo_evidence_pct': f2(100 * df['has_data_repo_evidence'].mean(), 1),
        'code_repo_evidence_pct': f2(100 * df['has_code_repo_evidence'].mean(), 1),
        'labels_yes_pct': f2(100 * df['has_labels_yes'].mean(), 1),
        'labels_weak_pct': f2(100 * df['has_labels_weak'].mean(), 1),
        'integration_pct': f2(100 * df['is_integration'].mean(), 1),
        'integration_n': int(df['is_integration'].sum()),
        'ai_ml_pct': f2(100 * df['is_ai_ml'].mean(), 1),
        'llm_n': int(df['mentions_llm'].sum()),
        'ml_tasks_top': [{'task': str(k), 'n': int(v)} for k, v in
                         df['ml_task_primary'].fillna('').replace('', np.nan).dropna().value_counts().head(12).items()],
    }
    # 仓库使用（中性）
    repo_specs = [('repo_figshare', 'Figshare'), ('repo_zenodo', 'Zenodo'), ('repo_ncbi', 'NCBI/SRA/GenBank'),
                  ('repo_ebi', 'EBI/PRIDE/ArrayExpress'), ('repo_osf', 'OSF'), ('repo_dryad', 'Dryad'),
                  ('repo_pangaea', 'PANGAEA'), ('repo_mendeley_data', 'Mendeley Data'), ('repo_other_repo', 'Other repository'),
                  ('repo_supplementary', 'Supplementary only'), ('repo_github', 'GitHub/GitLab')]
    res['repositories'] = [{'key': k, 'repo': lb, 'n': int(df[k].sum()), 'pct': f2(100 * df[k].mean(), 1),
                            'by_year': {str(y): f2(100 * df.loc[df['year'] == y, k].mean(), 1) for y in YEARS}}
                           for k, lb in repo_specs]

    # ---------- 4. 地理与合作（中性：不以任何单一国家为中心） ----------
    # 第一作者国家（中性：仅作地理分布描述）
    fa = all_df[all_df['first_country'] != '']['first_country'].value_counts()
    res['first_country_top'] = [{'country': str(k), 'n': int(v), 'pct': f2(100 * v / len(all_df), 1)} for k, v in fa.head(30).items()]
    # 所有参与国
    part = Counter()
    for cl in all_df['country_list']:
        for c in cl:
            part[c] += 1
    res['participating_country_top'] = [{'country': str(k), 'n': int(v), 'pct': f2(100 * v / len(all_df), 1)} for k, v in part.most_common(30)]
    # 年度合作指标：国际合作率、篇均国家数、有效国家数（第一作者国度的 Shannon 多样性）
    collab_year = []
    for y in YEARS:
        g = all_df[all_df['year'] == y]
        vc = g['first_country'][g['first_country'] != ''].value_counts()
        p = vc / vc.sum() if len(vc) else None
        eff = float(np.exp(-(p * np.log(p)).sum())) if p is not None else None
        collab_year.append({'year': y, 'n': int(len(g)),
                            'international_pct': f2(100 * g['is_international_collab'].mean(), 1),
                            'mean_countries': f2(g['n_countries'].mean(), 2),
                            'effective_first_countries': f2(eff, 1),
                            'n_unique_first_countries': int(g['first_country'].replace('', np.nan).nunique())})
    res['collaboration_by_year'] = collab_year
    # 第一作者国家多样性趋势（log 有效国家数 ~ year）
    eff_vals = np.array([c['effective_first_countries'] for c in collab_year if c['effective_first_countries']])
    years_arr = np.array([c['year'] for c in collab_year if c['effective_first_countries']])
    if len(eff_vals) > 2:
        sl = sm.OLS(np.log(eff_vals), sm.add_constant(years_arr - 2014)).fit()
        res['diversity_trend'] = {'slope_log_eff_per_year': f2(sl.params[1], 4), 'p': f2(sl.pvalues[1], 6),
                                  'first_eff': f2(eff_vals[0], 1), 'last_eff': f2(eff_vals[-1], 1)}
    # 国家共现网络
    import networkx as nx
    G = nx.Graph()
    pair = Counter()
    for cl in all_df['country_list']:
        for c in cl:
            if part[c] >= 25:
                G.add_node(c)
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                a, b = sorted([cl[i], cl[j]])
                if part[a] >= 25 and part[b] >= 25:
                    pair[(a, b)] += 1
    for (a, b), w in pair.items():
        if w >= 5:
            G.add_edge(a, b, weight=w)
    if G.number_of_nodes() > 0:
        deg = dict(G.degree(weight='weight'))
        bet = nx.betweenness_centrality(G, weight=None, normalized=True)
        comms = list(nx.algorithms.community.greedy_modularity_communities(G, weight='weight'))
        cmap = {}
        for i, c in enumerate(comms):
            for n in c:
                cmap[n] = i
        res['collaboration_network'] = {
            'n_nodes': G.number_of_nodes(), 'n_edges': G.number_of_edges(),
            'density': f2(nx.density(G), 4),
            'communities': [{'id': i, 'size': len(c), 'members': sorted(c)[:15]} for i, c in enumerate(comms)],
            'top_degree': [{'country': k, 'weighted_degree': int(v)} for k, v in sorted(deg.items(), key=lambda x: -x[1])[:15]],
            'top_betweenness': [{'country': k, 'betweenness': f2(v, 4)} for k, v in sorted(bet.items(), key=lambda x: -x[1])[:15]],
            'community_map': cmap,
            'edges': [{'source': a, 'target': b, 'weight': int(w)} for (a, b), w in pair.items() if w >= 5],
        }

    # ---------- 5. 引用与影响力 ----------
    oa = all_df[all_df['oa_indexed'] == 1].copy()
    oa_ft = oa[oa['fulltext_ok'] == 1].copy()
    cites = oa['cited_by_count'].dropna().astype(float)
    res['citation_overall'] = {
        'n': int(len(oa)), 'total': int(cites.sum()), 'mean': f2(cites.mean(), 1),
        'median': f2(cites.median(), 1), 'p25': f2(cites.quantile(0.25), 1), 'p75': f2(cites.quantile(0.75), 1),
        'p90': f2(cites.quantile(0.90), 1), 'max': int(cites.max()),
        'pct_cited': f2(100 * (cites >= 1).mean(), 1),
        'gini': f2(gini(cites), 3),
        'top10_share_pct': f2(100 * cites.nlargest(max(1, int(len(cites) * 0.1))).sum() / cites.sum(), 1),
        'median_cpy': f2(oa['cites_per_year'].median(), 2),
        'mean_cpy': f2(oa['cites_per_year'].mean(), 1),
    }
    # 逐年队列
    res['citation_by_year'] = []
    for y in YEARS:
        g = oa[oa['year'] == y]
        if len(g) == 0:
            continue
        res['citation_by_year'].append({
            'year': y, 'n': int(len(g)), 'mean': f2(g['cited_by_count'].mean(), 1),
            'median': f2(g['cited_by_count'].median(), 1),
            'p25': f2(g['cited_by_count'].quantile(0.25), 1), 'p75': f2(g['cited_by_count'].quantile(0.75), 1),
            'p90': f2(g['cited_by_count'].quantile(0.90), 1),
            'cpy_mean': f2(g['cites_per_year'].mean(), 1), 'cpy_median': f2(g['cites_per_year'].median(), 2),
            'pct_cited': f2(100 * (g['cited_by_count'] >= 1).mean(), 1)})
    # 引用积累曲线（首次 k 年累计被引占比均值）
    accum = []
    for k in range(1, 9):
        sub = oa[(oa['year'] <= 2021) & (oa['cited_by_count'] > 0)].copy()
        def cum_share(row):
            cb = row['counts_by_year']
            if not isinstance(cb, dict) or not cb:
                return np.nan
            tot = sum(float(v or 0) for v in cb.values())
            if tot <= 0:
                return np.nan
            y0 = int(row['year'])
            return sum(float(v or 0) for yy, v in cb.items() if str(yy).isdigit() and int(yy) <= y0 + k - 1) / tot
        vals = sub.apply(cum_share, axis=1).dropna()
        accum.append({'lag_years': k, 'n': int(len(vals)), 'cum_share_pct': f2(vals.mean() * 100, 1),
                      'median_share_pct': f2(vals.median() * 100, 1)})
    res['citation_accumulation'] = accum
    res['share_first3_overall'] = f2(oa.loc[oa['year'] <= 2021, 'share_first3'].mean() * 100, 1)

    # 领域/模态影响力（中性分组描述 + Kruskal-Wallis）
    def group_impact(col, min_n=20):
        out = []
        groups = []
        for v, g in oa_ft.groupby(oa_ft[col].fillna('Unknown')):
            if len(g) < min_n:
                continue
            vals = g['cites_per_year'].dropna()
            groups.append(vals.values)
            out.append({'group': str(v), 'n': int(len(g)),
                        'cited_median': f2(g['cited_by_count'].median(), 1),
                        'cited_mean': f2(g['cited_by_count'].mean(), 1),
                        'cpy_median': f2(g['cites_per_year'].median(), 2),
                        'cpy_mean': f2(g['cites_per_year'].mean(), 1)})
        out.sort(key=lambda x: -(x['cpy_median'] or 0))
        kw = None
        if len(groups) > 1:
            try:
                h, p = stats.kruskal(*groups)
                kw = {'H': f2(h, 1), 'p': f2(p, 12)}
            except Exception:
                pass
        return out, kw
    res['impact_by_domain'], res['impact_domain_kw'] = group_impact('domain')
    res['impact_by_modality'], res['impact_modality_kw'] = group_impact('primary_modality')

    # 二值特征对比
    binary_specs = [
        ('sec_code_avail', 'Code availability section'),
        ('sec_usage_notes', 'Usage Notes section'),
        ('sec_validation', 'Technical Validation section'),
        ('sec_data_records', 'Data Records section'),
        ('has_data_repo_evidence', 'Data repository identified'),
        ('has_code_repo_evidence', 'Code repository identified'),
        ('is_integration', 'Integrated data paper'),
        ('is_ai_ml', 'AI/ML mentioned'),
        ('mentions_llm', 'LLM mentioned'),
        ('has_labels_yes', 'Supervised labels'),
        ('is_international_collab', 'International collaboration'),
        ('repo_figshare', 'Figshare'),
        ('repo_zenodo', 'Zenodo'),
        ('repo_ncbi', 'NCBI/SRA'),
    ]
    comp = []
    for col, lb in binary_specs:
        for val, tag in [(1, 'yes'), (0, 'no')]:
            g = oa_ft[oa_ft[col] == val]
            comp.append({'feature': col, 'label': lb, 'value': tag, 'n': int(len(g)),
                         'cited_median': f2(g['cited_by_count'].median(), 1),
                         'cpy_median': f2(g['cites_per_year'].median(), 2),
                         'cpy_mean': f2(g['cites_per_year'].mean(), 1)})
    res['impact_compare'] = comp
    # 组间 Mann-Whitney p 值
    for col, lb in binary_specs:
        a = oa_ft.loc[oa_ft[col] == 1, 'cites_per_year'].dropna()
        b = oa_ft.loc[oa_ft[col] == 0, 'cites_per_year'].dropna()
        pval = None
        if len(a) > 5 and len(b) > 5:
            try:
                u, pval = stats.mannwhitneyu(a, b, alternative='two-sided')
                pval = f2(pval, 12)
            except Exception:
                pass
        for r in comp:
            if r['feature'] == col:
                r['mw_p'] = pval

    # Top 30 高被引数据集论文
    top_cols = ['doi_suffix', 'doi', 'title', 'year', 'article_type', 'domain', 'primary_modality', 'cited_by_count',
                'cites_per_year', 'n_authors', 'first_country', 'countries', 'oa_primary_topic', 'dataset_size',
                'rows_estimate', 'features_estimate', 'has_labels', 'is_integration', 'has_data_repo_evidence',
                'sec_code_avail', 'sec_usage_notes', 'repo_figshare', 'repo_zenodo', 'repo_ncbi', 'repo_github', 'url']
    top = oa.sort_values('cited_by_count', ascending=False).head(30)
    res['top_cited'] = []
    for _, r in top.iterrows():
        d = {}
        for c in top_cols:
            v = r.get(c)
            if pd.isna(v):
                v = None
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.floating,)):
                v = float(v)
            d[c] = v
        res['top_cited'].append(d)

    # ---------- 6. 被引归因模型（OLS on log1p(cpy)，HC3 稳健标准误） ----------
    model_df = oa_ft[(oa_ft['oa_indexed'] == 1) & (oa_ft['year'] <= 2025)].copy()
    model_df = model_df[model_df['is_datapaper'] == 1].copy()
    model_df['has_labels_yes'] = model_df['has_labels_yes'].fillna(0)
    # 标准化连续变量
    cont = ['log_n_authors', 'log_n_references', 'log_full_text_chars', 'log_n_figures', 'log_n_tables', 'n_countries']
    for c in cont:
        model_df['z_' + c] = (model_df[c] - model_df[c].mean()) / (model_df[c].std() or 1)
    bin_feats = ['is_international_collab', 'has_labels_yes', 'is_integration', 'sec_validation', 'sec_usage_notes',
                 'sec_code_avail', 'has_data_repo_evidence', 'has_code_repo_evidence', 'repo_figshare', 'repo_zenodo',
                 'repo_ncbi', 'is_ai_ml', 'mentions_llm']
    for c in bin_feats:
        model_df[c] = pd.to_numeric(model_df[c], errors='coerce').fillna(0)
    formula = ('log_cpy ~ C(year) + C(domain) + C(primary_modality) + ' +
               ' + '.join(['z_' + c for c in cont] + bin_feats))
    try:
        m = smf.ols(formula, data=model_df).fit(cov_type='HC3')
        coefs = []
        for name in ['z_' + c for c in cont] + bin_feats:
            if name in m.params.index:
                b, se, p = m.params[name], m.bse[name], m.pvalues[name]
                lo, hi = b - 1.96 * se, b + 1.96 * se
                coefs.append({'feature': name, 'beta': f2(b, 4), 'se': f2(se, 4),
                              'p': f2(p, 8), 'ci_lo': f2(lo, 4), 'ci_hi': f2(hi, 4),
                              'pct_change': f2((math.exp(b) - 1) * 100, 1),
                              'pct_change_lo': f2((math.exp(lo) - 1) * 100, 1),
                              'pct_change_hi': f2((math.exp(hi) - 1) * 100, 1)})
        res['citation_model'] = {
            'n': int(m.nobs), 'r2': f2(m.rsquared, 4), 'adj_r2': f2(m.rsquared_adj, 4),
            'outcome': 'log1p(citations per year since publication)',
            'sample': 'Data papers, publication years 2014–2025, OpenAlex-indexed',
            'cov_type': 'HC3',
            'focal_effects': coefs,
        }
        # 提取领域/模态相对效应（相对于各自参照组，仅用于补充）
        dom_eff = []
        for name in m.params.index:
            if name.startswith('C(domain)[T.'):
                b, se, p = m.params[name], m.bse[name], m.pvalues[name]
                dom_eff.append({'domain': name.split('[T.')[1].rstrip(']'), 'beta': f2(b, 4), 'pct_change': f2((math.exp(b) - 1) * 100, 1), 'p': f2(p, 8)})
        res['citation_model']['domain_effects'] = dom_eff
    except Exception as e:
        res['citation_model'] = {'error': repr(e)}

    # ---------- 6.1 敏感性分析 ----------
    def fit_sens(data, outcome='log_cpy', formula_extra='', cont_override=None):
        d = data.copy()
        d['has_labels_yes'] = d['has_labels_yes'].fillna(0)
        for c in bin_feats:
            d[c] = pd.to_numeric(d[c], errors='coerce').fillna(0)
        cc = cont_override or cont
        for c in cc:
            d['z_' + c] = (d[c] - d[c].mean()) / (d[c].std() or 1)
        f = (outcome + ' ~ C(year) + C(domain) + C(primary_modality) + ' +
             ' + '.join(['z_' + c for c in cc] + bin_feats) + formula_extra)
        mm = smf.ols(f, data=d).fit(cov_type='HC3')
        out = {'n': int(mm.nobs), 'r2': f2(mm.rsquared, 4)}
        for name in ['z_' + c for c in cc] + bin_feats:
            if name in mm.params.index:
                out[name] = f2((math.exp(mm.params[name]) - 1) * 100, 1)
                out[name + '_p'] = f2(mm.pvalues[name], 8)
        return out

    sens = {}
    try:
        base = model_df.copy()
        sens['main'] = fit_sens(base)
        sens['include_2026'] = fit_sens(oa_ft[(oa_ft['oa_indexed'] == 1) & (oa_ft['is_datapaper'] == 1)].copy())
        cut = base['cites_per_year'].quantile(0.99)
        sens['exclude_top1pct_cpy'] = fit_sens(base[base['cites_per_year'] <= cut].copy())
        sens['cohorts_2014_2024'] = fit_sens(base[base['year'] <= 2024].copy())
        # 以总被引为结果 + 控制 log(年龄)
        b2 = base.copy()
        b2['log_cites'] = np.log1p(b2['cited_by_count'].clip(lower=0))
        b2['log_age'] = np.log(b2['cite_age_years'].astype(float))
        # 去掉 year 固定效应，加入 log_age
        for c in cont:
            b2['z_' + c] = (b2[c] - b2[c].mean()) / (b2[c].std() or 1)
        for c in bin_feats:
            b2[c] = pd.to_numeric(b2[c], errors='coerce').fillna(0)
        f = ('log_cites ~ log_age + C(domain) + C(primary_modality) + ' +
             ' + '.join(['z_' + c for c in cont] + bin_feats))
        mm = smf.ols(f, data=b2).fit(cov_type='HC3')
        s = {'n': int(mm.nobs), 'r2': f2(mm.rsquared, 4), 'log_age': f2((math.exp(mm.params['log_age']) - 1) * 100, 1)}
        for name in ['z_' + c for c in cont] + bin_feats:
            if name in mm.params.index:
                s[name] = f2((math.exp(mm.params[name]) - 1) * 100, 1)
                s[name + '_p'] = f2(mm.pvalues[name], 8)
        sens['total_citations_with_log_age'] = s
        # 加入数据规模（仅在有行数/特征数/体积的子集）
        sub = base[base['rows_estimate'].notna() & base['features_estimate'].notna()].copy()
        sub['rows_estimate'] = sub['rows_estimate'].clip(lower=0)
        sub['features_estimate'] = sub['features_estimate'].clip(lower=0)
        sub['size_mb'] = sub['size_mb'].clip(lower=0)
        sub['log_rows_estimate'] = np.log1p(sub['rows_estimate'])
        sub['log_features_estimate'] = np.log1p(sub['features_estimate'])
        sens['with_scale_subset'] = fit_sens(
            sub, cont_override=cont + ['log_rows_estimate', 'log_features_estimate'])
        res_models = sens
    except Exception as e:
        res_models = {'error': repr(e), 'partial': sens}
    res['sensitivity'] = res_models

    # ---------- 7. 主题模型（NMF，k=20）与关键词趋势 ----------
    docs = (all_df['title'].fillna('') + '. ' + all_df['abstract'].fillna('')).tolist()
    vec = TfidfVectorizer(stop_words='english', max_features=20000, min_df=5, max_df=0.35,
                          ngram_range=(1, 2), sublinear_tf=True)
    Xtf = vec.fit_transform(docs)
    terms = np.array(vec.get_feature_names_out())
    # 主题数稳健性：UMass coherence + 重构误差
    def umass_coherence(H, topn=10):
        tot = 0.0
        for i in range(H.shape[0]):
            top = np.argsort(-H[i])[:topn]
            for m in range(1, len(top)):
                for l in range(m):
                    d = np.sum((Xtf[:, top[m]].toarray() > 0) & (Xtf[:, top[l]].toarray() > 0))
                    tot += math.log((d + 1.0) / (np.sum(Xtf[:, top[l]].toarray() > 0) + 1.0))
        return tot / (H.shape[0] * topn * (topn - 1) / 2.0)
    k_eval = []
    best = None
    for k in [10, 15, 20, 25]:
        nmf_k = NMF(n_components=k, random_state=RNG, init='nndsvda', max_iter=300)
        Wk = nmf_k.fit_transform(Xtf)
        rec = nmf_k.reconstruction_err_
        coh = umass_coherence(nmf_k.components_)
        k_eval.append({'k': k, 'reconstruction_err': f2(rec, 2), 'coherence_umass': f2(coh, 4)})
        if best is None or coh > best[1]:
            best = (k, coh, nmf_k, Wk)
    K = 20
    # 最终使用 k=20（与前序报告可比，且便于解释）
    nmf = NMF(n_components=K, random_state=RNG, init='nndsvda', max_iter=350)
    W = nmf.fit_transform(Xtf)
    H = nmf.components_
    Wn = W / np.where(W.sum(axis=1, keepdims=True) == 0, 1, W.sum(axis=1, keepdims=True))
    topics = []
    for i in range(K):
        top_terms = terms[np.argsort(-H[i])[:12]].tolist()
        by_year = {str(y): float(Wn[(all_df['year'] == y).values, i].mean()) * 100 for y in YEARS}
        sl = sm.OLS([by_year[str(y)] for y in YEARS], sm.add_constant(np.array(YEARS) - 2014)).fit()
        topics.append({'topic_id': int(i), 'label': ' / '.join(top_terms[:3]), 'top_terms': top_terms,
                       'share_pct': f2(Wn[:, i].mean() * 100, 2),
                       'by_year': {k2: f2(v, 2) for k2, v in by_year.items()},
                       'slope_pp_per_year': f2(sl.params[1], 3), 'slope_p': f2(sl.pvalues[1], 10)})
    pvals = [t['slope_p'] for t in topics]
    qs = bh_adjust(pvals)
    for t, q in zip(topics, qs):
        t['slope_q_bh'] = f2(q, 10)
    topics.sort(key=lambda t: -t['share_pct'])
    for j, t in enumerate(topics):
        t['rank'] = j + 1
    assign = W.argmax(axis=1)
    for t in topics:
        idx = np.where(assign == t['topic_id'])[0]
        sub = all_df.iloc[idx]
        t['n_docs'] = int(len(idx))
        sub_oa = sub[sub['oa_indexed'] == 1].sort_values('cited_by_count', ascending=False)
        t['top_articles'] = [{'title': str(r['title'])[:120], 'year': int(r['year']),
                              'cited_by_count': int(r['cited_by_count']) if pd.notna(r['cited_by_count']) else None}
                             for _, r in sub_oa.head(2).iterrows()]
    res['topics'] = topics
    res['topic_k_eval'] = k_eval
    res['topic_method'] = {'k': K, 'vectorizer': 'TF-IDF (1-2 grams, min_df=5, max_df=0.35, max_features=20000)',
                           'model': 'NMF (nndsvda, max_iter=350)'}

    # 关键词趋势（扩展词典；Logit 趋势 + BH）
    text = (all_df['title'].fillna('') + ' ' + all_df['abstract'].fillna('')).str.lower()
    kw_def = {
        'Artificial intelligence / ML': r'\b(machine learning|artificial intelligence|deep learning|neural network)\b',
        'Large language models': r'\b(large language model|llm|foundation model|transformer)\b',
        'Benchmarking': r'\bbenchmark',
        'Remote sensing': r'\b(remote sensing|satellite|landsat|sentinel)\b',
        'Single-cell / multi-omics': r'\b(single[- ]cell|multi[- ]?omic|scrna)\b',
        'Climate change': r'\b(climate change|global warming)\b',
        'Explainable / interpretable AI': r'\b(explainab\w+|interpretab\w+|xai)\b',
        'Synthetic data': r'\b(synthetic data|data augmentation)\b',
        'Privacy / consent': r'\b(privacy|ethical|consent|anonymi[sz])\b',
        'Wearable sensing': r'\b(wearable|smartwatch|accelerometer)\b',
        'Multimodal': r'\b(multimodal|multi[- ]?modal)\b',
        'Open / FAIR data': r'\b(fair data|reusab\w+|open science|open data)\b',
        'Geospatial': r'\b(geospatial|gis)\b',
        'Genomics': r'\b(genom\w+|whole[- ]genome)\b',
        'Segmentation / detection': r'\b(segmentation|object detection)\b',
        'Electronic health records': r'\b(electronic health record|ehr)\b',
    }
    kw_rows = []
    for name, pat in kw_def.items():
        m = text.str.contains(pat, regex=True, na=False).astype(int)
        d = pd.DataFrame({'y': m.values, 'year': all_df['year'].values})
        mm = sm.Logit(d['y'], sm.add_constant(d['year'].astype(float) - 2014)).fit(disp=0, maxiter=100)
        by_year = {str(y): f2(100 * m[all_df['year'] == y].mean(), 1) for y in YEARS}
        kw_rows.append({'keyword': name, 'n': int(m.sum()), 'pct': f2(100 * m.mean(), 1),
                        'by_year': by_year, 'or_per_year': f2(math.exp(mm.params.iloc[1]), 3),
                        'p': f2(mm.pvalues.iloc[1], 10),
                        'early_pct': f2(100 * m[all_df['year'] <= 2018].mean(), 1),
                        'recent_pct': f2(100 * m[all_df['year'] >= 2024].mean(), 1)})
    kp = [k_['p'] for k_ in kw_rows]
    kq = bh_adjust(kp)
    for k_, q in zip(kw_rows, kq):
        k_['q_bh'] = f2(q, 10)
    res['keyword_trends'] = kw_rows

    # ---------- 8. 数据整合与 AI 就绪 ----------
    res['integration_trend'] = [{'year': y, 'pct': f2(100 * df.loc[df['year'] == y, 'is_integration'].mean(), 1),
                                 'n': int(df.loc[df['year'] == y, 'is_integration'].sum())} for y in YEARS]
    res['ai_ml_trend'] = [{'year': y, 'pct': f2(100 * all_df.loc[all_df['year'] == y, 'is_ai_ml'].mean(), 1),
                           'n': int(all_df.loc[all_df['year'] == y, 'is_ai_ml'].sum())} for y in YEARS]

    # ---------- 保存 ----------
    out_json = os.path.join(PROC, 'paper_analysis.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 干净分析主表（去除中国相关派生字段）
    drop_cols = [c for c in ['is_china_led', 'has_china', 'country_main_cn', 'country_cn', 'counts_by_year',
                             'country_list', 'corr_country_list'] if c in all_df.columns]
    clean = all_df.drop(columns=drop_cols).copy()
    # 仅保留分析需要的列（避免过大）
    keep = ['doi_suffix', 'doi', 'url', 'title', 'article_type', 'type_group', 'year', 'online_date', 'domain', 'fulltext_ok',
            'subjects', 'primary_modality', 'modalities', 'is_multimodal', 'rows_estimate', 'rows_unit',
            'features_estimate', 'size_mb', 'dataset_size', 'n_files', 'has_labels', 'label_types', 'ml_tasks',
            'ml_task_primary', 'is_integration', 'integration_archetype', 'integration_score', 'n_authors',
            'first_author', 'first_author_country', 'countries', 'n_countries', 'is_international_collab',
            'n_references', 'n_figures', 'n_tables', 'full_text_chars', 'repos', 'n_repo_hosts', 'has_data_repo_evidence',
            'has_code_repo_evidence', 'repo_figshare', 'repo_zenodo', 'repo_dryad', 'repo_ncbi', 'repo_ebi',
            'repo_osf', 'repo_github', 'oa_indexed', 'cited_by_count', 'cites_per_year', 'cite_age_years',
            'oa_primary_topic', 'oa_topic_field', 'oa_topic_domain', 'n_oa_institutions', 'n_oa_countries',
            'sec_background', 'sec_methods', 'sec_data_records', 'sec_validation', 'sec_usage_notes', 'sec_code_avail',
            'doc_score', 'doc_complete', 'reuse_score', 'has_labels_yes', 'has_labels_weak', 'is_ai_ml', 'mentions_llm',
            'share_first3', 'abstract']
    keep = [c for c in keep if c in clean.columns]
    clean[keep].to_csv(os.path.join(PROC, 'paper_clean.csv'), index=False, encoding='utf-8-sig')
    print('OK saved paper_analysis.json and paper_clean.csv')
    print('yearly n:', [(r['year'], r['n']) for r in yearly])
    print('trends:', [(t['label'], t.get('or_per_year'), t.get('q_bh')) for t in trends[:8]])
    print('model:', res.get('citation_model', {}).get('n'), res.get('citation_model', {}).get('r2'))
    for c in res.get('citation_model', {}).get('focal_effects', []):
        print('  ', c['feature'], c['pct_change'], c['p'], c['pct_change_lo'], c['pct_change_hi'])
    print('topics k-eval:', k_eval)
    print('topics:', [(t['rank'], t['label'], t['share_pct'], t['slope_pp_per_year'], t['slope_q_bh']) for t in topics[:8]])
    print('network:', res.get('collaboration_network', {}).get('n_nodes'), res.get('collaboration_network', {}).get('n_edges'))
    print('diversity trend:', res.get('diversity_trend'))


if __name__ == '__main__':
    main()
