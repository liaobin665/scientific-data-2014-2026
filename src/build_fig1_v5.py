# -*- coding: utf-8 -*-
"""生成论文图 1（v5）：年度产出与主分析数据论文的语料覆盖。
主分析为 8,992 篇模板型数据论文（全部 Data Descriptor + 2014–2019 年具数据论文模板的 Article）；
排除 117 篇 Analysis 与 289 篇非数据论文的常规 Article。
运行环境：Python 3.12
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'outputs', 'figures')
PROC = os.path.join(ROOT, 'data', 'processed')
C = {'Data paper – Article': '#A9BCCB', 'Data Descriptor': '#4C8C8A',
     'Article, other (excluded)': '#D6D6D6', 'Analysis (excluded)': '#E3B8A0'}


def main():
    df = pd.read_csv(os.path.join(PROC, 'history_features.csv'), low_memory=False)
    clean = pd.read_csv(os.path.join(PROC, 'paper_clean.csv'), usecols=['doi_suffix', 'fulltext_ok'])
    clean_doi = set(clean['doi_suffix'])
    df['included'] = df['doi_suffix'].isin(clean_doi)
    cat = []
    for _, r in df.iterrows():
        if r['article_type'] == 'Data Descriptor':
            cat.append('Data Descriptor')
        elif r['article_type'] == 'Analysis':
            cat.append('Analysis (excluded)')
        elif r['article_type'] == 'Article' and r['included']:
            cat.append('Data paper – Article')
        else:
            cat.append('Article, other (excluded)')
    df['cat'] = cat
    order = ['Data paper – Article', 'Data Descriptor', 'Article, other (excluded)', 'Analysis (excluded)']
    ct = pd.crosstab(df['year'], df['cat']).reindex(columns=order, fill_value=0)
    years = ct.index.astype(int).values

    dp = df[df['included']]
    n_dp = int(len(dp)); n_oa = int(dp['oa_indexed'].astype(float).fillna(0).sum())
    pdf_suffix = set()
    for cand in [os.path.join(PROC, 'pdf_fill_results.csv'),
                 os.path.join(PROC, 'provenance', 'pdf_fill_results.csv'),
                 os.path.join(ROOT, 'data', 'provenance', 'pdf_fill_results.csv')]:
        if os.path.exists(cand):
            pdf_suffix = set(pd.read_csv(cand)['doi_suffix'].astype(str))
            break
    if not pdf_suffix:
        bak = os.path.join(ROOT, 'data', 'raw', 'articles_json_before_pdf')
        pdf_suffix = {f[:-5] for f in os.listdir(bak) if f.endswith('.json')} if os.path.isdir(bak) else set()
    n_pdf = int(dp['doi_suffix'].isin(pdf_suffix).sum())
    n_ft = n_dp
    n_html = n_ft - n_pdf
    n_init = int(len(df)); n_an = int((df['article_type'] == 'Analysis').sum())
    n_other = int((df['cat'] == 'Article, other (excluded)').sum())

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.55), gridspec_kw={'width_ratios': [1.7, 1.05]})
    ax = axes[0]
    bottom = np.zeros(len(years))
    for t in order:
        v = ct[t].values.astype(float)
        kw = dict(width=0.72, color=C[t], edgecolor='white', linewidth=0.4)
        if t == 'Analysis (excluded)':
            kw['hatch'] = '////'
        elif t == 'Article, other (excluded)':
            kw['hatch'] = '....'
        ax.bar(years, v, bottom=bottom, label=t, **kw)
        bottom += v
    ax.set_xticks(years[::2]); ax.set_xticklabels([str(y) for y in years[::2]])
    ax.set_ylabel('Research articles per year'); ax.set_xlabel('Publication year')
    ax.set_title('a  Annual output of research articles', loc='left', fontweight='bold')
    ax.text(2014, ct.loc[2014].sum() + 70, f'{int(ct.loc[2014].sum())}', ha='center', fontsize=8, color='#333')
    ax.text(2026, ct.loc[2026].sum() + 70, f'{int(ct.loc[2026].sum()):,}', ha='center', fontsize=8, color='#333')
    ax.set_ylim(0, ct.sum(axis=1).max() * 1.16)
    ax.legend(frameon=False, fontsize=6.0, loc='upper left', handlelength=1.4, labelspacing=0.35)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)

    ax = axes[1]
    labels = ['Data papers\n(analytic sample)', 'Matched in\nOpenAlex', 'Full text:\nHTML', 'Full text:\nPDF (in press)']
    vals = [n_dp, n_oa, n_html, n_pdf]
    pcts = ['100%', f'{n_oa / n_dp * 100:.1f}%', f'{n_html / n_dp * 100:.1f}%', f'{n_pdf / n_dp * 100:.1f}%']
    cols = ['#9FB3C8', '#6C9A8B', '#3F6F6A', '#D98E3A']
    y = np.arange(4)[::-1]
    ax.barh(y, vals, color=cols, height=0.62)
    for yi, vi, pi in zip(y, vals, pcts):
        ax.text(vi + n_dp * 0.025, yi, f'{vi:,}  ({pi})', va='center', fontsize=7.4, color='#222')
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.4)
    ax.set_xlim(0, n_dp * 1.42)
    ax.set_xlabel('Number of data papers')
    ax.set_title('b  Analytic-sample coverage', loc='left', fontweight='bold')
    ax.tick_params(axis='x', labelsize=7)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    fig.text(0.02, -0.01,
             f'Initial retrieval: {n_init:,} research articles; excluded {n_an} Analysis and {n_other} non-data-paper Articles; '
             f'analytic sample: {n_dp:,} data papers; full text {n_ft:,}/{n_dp:,} (HTML {n_html:,} + publisher PDF {n_pdf:,}).',
             fontsize=5.8, color='#4b5563', ha='left', va='top')
    fig.tight_layout(w_pad=1.4)
    base = os.path.join(OUT, 'F01_corpus_overview_v5')
    fig.savefig(base + '.png', dpi=600, bbox_inches='tight')
    fig.savefig(base + '.pdf', bbox_inches='tight')
    plt.close(fig)
    print('saved', base, 'initial', n_init, 'analysis_excluded', n_an, 'other_article_excluded', n_other,
          'data_papers', n_dp, 'oa', n_oa, 'ft', n_ft, 'html', n_html, 'pdf', n_pdf)


if __name__ == '__main__':
    main()
