# -*- coding: utf-8 -*-
"""生成出版级图表（英文标注，适合后续英文论文直接使用）。
运行环境：Python 3.12（matplotlib/seaborn/networkx）
输出：outputs/figures/Fig1..Fig6 (.png 300dpi + .pdf)
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
import networkx as nx

warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, 'data', 'processed')
FIG = os.path.join(ROOT, 'outputs', 'figures')
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300, 'figure.dpi': 150,
    'axes.grid': False, 'grid.color': '#e8e8e8', 'grid.linewidth': 0.6,
})

C = {'navy': '#1f3864', 'blue': '#2e75b6', 'lightblue': '#9dc3e6', 'orange': '#e36c0a',
     'green': '#70ad47', 'red': '#c00000', 'purple': '#7030a0', 'teal': '#00b0f0',
     'gray': '#8c8c8c', 'lightgray': '#d9d9d9', 'gold': '#bf9000'}

DOM_EN = {
    '基因组学/分子生物学': 'Genomics & molecular biology', '地球/气候/遥感': 'Earth, climate & remote sensing',
    '生态/进化/生物多样性': 'Ecology, evolution & biodiversity', '工程/材料/能源': 'Engineering, materials & energy',
    '临床医学': 'Clinical medicine', '计算机/人工智能': 'Computer science & AI', '神经科学/脑科学': 'Neuroscience',
    '社会科学/经济': 'Social sciences & economics', '农业/食品/植物': 'Agriculture, food & plants',
    '公共卫生/流行病学': 'Public health & epidemiology', '医学影像': 'Medical imaging', '化学/化工': 'Chemistry',
    '物理/天文': 'Physics & astronomy', '其他/综合': 'Other / multidisciplinary', '未知': 'Other / multidisciplinary',
}
MOD_EN = {
    '地理空间/遥感': 'Geospatial / remote sensing', '基因组/组学': 'Genomics / omics', '多模态': 'Multimodal',
    '图像/影像': 'Image / imaging', '时间序列/传感器': 'Time series / sensor', '文本/自然语言': 'Text / NLP',
    '临床/电子病历': 'Clinical / EHR', '网络/图': 'Network / graph', '音频/语音': 'Audio / speech',
    '表格/结构化': 'Tabular / structured', '视频': 'Video', '仿真/合成': 'Simulation',
    '分子/化学结构': 'Molecular / chemical structure',
}
TOPIC_EN = {
    0: 'Chromosome-scale genome assembly', 1: 'Imaging, detection & deep learning',
    2: 'Land cover, crops & spatial mapping', 3: 'RNA-seq & gene expression',
    4: 'Urban & population systems', 5: 'Neuroimaging (MRI/fMRI)',
    6: 'Metagenomes & MAGs', 7: 'Clinical cohorts & cancer',
    8: 'Materials, chemistry & molecular ML', 9: 'COVID-19 & public health',
    10: 'Telomere-to-telomere assemblies', 11: 'Biodiversity & species traits',
    12: 'Language models & text corpora', 13: 'Energy, emissions & urban systems',
    14: 'Climate projections & precipitation', 15: 'Ocean, water & long-term observations',
    16: 'Motion capture, gait & wearables', 17: 'Single-cell biology',
    18: 'EEG, cognition & BCI', 19: 'Data sharing, FAIR & meta-research',
}
FEAT_EN = {
    'z_log_n_authors': 'Authors (per SD, log)', 'z_log_n_references': 'References (per SD, log)',
    'z_log_full_text_chars': 'Full-text length (per SD, log)', 'z_log_n_figures': 'Figures (per SD, log)',
    'z_log_n_tables': 'Tables (per SD, log)', 'z_n_countries': 'Countries (per SD)',
    'is_international_collab': 'International collaboration', 'has_labels_yes': 'Supervised labels',
    'is_integration': 'Integrated data paper', 'sec_validation': 'Technical Validation section',
    'sec_usage_notes': 'Usage Notes section', 'sec_code_avail': 'Code availability section',
    'has_data_repo_evidence': 'Data repository identified', 'has_code_repo_evidence': 'Code repository identified',
    'repo_figshare': 'Figshare', 'repo_zenodo': 'Zenodo', 'repo_ncbi': 'NCBI/SRA',
    'is_ai_ml': 'AI/ML mentioned', 'mentions_llm': 'LLM mentioned',
}


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, name + '.' + ext), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def panel_label(ax, s, x=-0.08, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', ha='left')


def load():
    res = json.load(open(os.path.join(PROC, 'paper_analysis.json'), encoding='utf-8'))
    df = pd.read_csv(os.path.join(PROC, 'paper_clean.csv'), low_memory=False)
    return res, df


# ---------------- Fig 1 ----------------
def fig1(res, df):
    fig = plt.figure(figsize=(7.2, 3.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    ct = pd.crosstab(df['year'], df['article_type'])
    years = sorted(df['year'].unique())
    ct = ct.reindex(years).fillna(0)
    order = [('Data Descriptor', C['blue'], 'Data Descriptor'),
             ('Article', C['lightblue'], 'Article*'),
             ('Analysis', C['orange'], 'Analysis')]
    bottom = np.zeros(len(years))
    for col, color, lb in order:
        vals = ct[col].values if col in ct.columns else np.zeros(len(years))
        ax.bar(years, vals, bottom=bottom, color=color, width=0.72, label=lb, edgecolor='white', linewidth=0.4)
        bottom += vals
    for x, y in zip(years, bottom):
        ax.text(x, y + 40, f'{int(y):,}', ha='center', va='bottom', fontsize=5.8, color='#333333')
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], rotation=45)
    ax.set_ylabel('Research articles per year')
    ax.set_ylim(0, max(bottom) * 1.18)
    ax.legend(frameon=False, loc='upper left', handlelength=1.0)
    ax.set_title('Annual output and article types', loc='left', pad=6)
    panel_label(ax, 'a')

    ax2 = fig.add_subplot(gs[1])
    acc = res['citation_accumulation']
    lag = [a['lag_years'] for a in acc]
    mean = [a['cum_share_pct'] for a in acc]
    med = [a['median_share_pct'] for a in acc]
    ax2.plot(lag, mean, '-o', color=C['navy'], markersize=3, linewidth=1.6, label='Mean cumulative share')
    ax2.plot(lag, med, '--s', color=C['blue'], markersize=2.5, linewidth=1.2, label='Median cumulative share')
    ax2.fill_between(lag, mean, color=C['blue'], alpha=0.08)
    ax2.set_xticks(lag)
    ax2.set_xlabel('Years since publication')
    ax2.set_ylabel('Cumulative share of citations (%)')
    ax2.set_ylim(0, 105)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.legend(frameon=False, loc='upper left')
    ax2.axhline(50, color='#bbbbbb', lw=0.6, ls=':')
    ax2.text(1.05, 52, '50% of citations reached by ~year 4–5', fontsize=6.3, color='#666666')
    ax2.set_title('Citation accumulation (2014–2021 cohorts)', loc='left', pad=6)
    panel_label(ax2, 'b')
    save(fig, 'Fig1_corpus_overview')


# ---------------- Fig 2 ----------------
def fig2(res, df):
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.48)
    # a heatmap domain share
    ax = fig.add_subplot(gs[0])
    db = res['domain_by_year']
    years = db['years']
    n_ft = [y['n_ft'] for y in res['yearly']]
    doms = db['domains']
    mat = np.array(db['values'], dtype=float)
    share = mat / np.array(n_ft)[None, :] * 100
    cmap = LinearSegmentedColormap.from_list('blues2', ['#f7fbff', '#c6dbef', '#6baed6', '#2171b5', '#08306b'])
    im = ax.imshow(share, aspect='auto', cmap=cmap, vmin=0, vmax=np.percentile(share, 98))
    ax.set_yticks(range(len(doms)))
    ax.set_yticklabels([DOM_EN.get(d, d) for d in doms], fontsize=7.2)
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([str(y) for y in years], rotation=45, fontsize=7.2)
    for i in range(len(doms)):
        for j in range(len(years)):
            v = share[i, j]
            if v >= 0.8:
                ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=5.4,
                        color='white' if v > np.percentile(share, 75) else '#1f3864')
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cb.set_label('Share of annual articles (%)', fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.set_title('Research domain composition over time (top 10 domains; annotations = annual share %)', loc='left', pad=6)
    panel_label(ax, 'a', y=1.02)
    # b modality share lines
    ax2 = fig.add_subplot(gs[1])
    mb = res['modality_by_year']
    years = mb['years']
    mods = mb['modalities']
    vals = np.array(mb['values'], dtype=float) / np.array(n_ft)[None, :] * 100
    top_idx = np.argsort(-vals.mean(axis=1))[:6]
    colors = [C['blue'], C['orange'], C['green'], C['purple'], C['red'], C['gold']]
    for k, idx in enumerate(top_idx):
        ax2.plot(years, vals[idx], '-o', markersize=2.3, linewidth=1.5, color=colors[k],
                 label=MOD_EN.get(mods[idx], mods[idx]))
    ax2.set_xticks(years)
    ax2.set_xticklabels([str(y) for y in years], rotation=45)
    ax2.set_ylabel('Share of annual articles (%)')
    ax2.set_ylim(0, max(vals[top_idx].max() * 1.12, 40))
    ax2.legend(frameon=False, ncol=3, loc='upper left', bbox_to_anchor=(0, 1.02), handlelength=1.2, columnspacing=1.2)
    ax2.set_title('Primary data modality composition', loc='left', pad=16)
    panel_label(ax2, 'b', y=1.06)
    save(fig, 'Fig2_research_landscape')


# ---------------- Fig 3 ----------------
def fig3(res, df):
    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.55, wspace=0.42)
    # a section coverage
    ax = fig.add_subplot(gs[0, 0])
    sec = {s['key']: s for s in res['section_coverage']}
    specs = [('sec_methods', 'Methods', C['gray']), ('sec_data_records', 'Data Records', C['blue']),
             ('sec_validation', 'Technical Validation', C['green']), ('sec_usage_notes', 'Usage Notes', C['orange']),
             ('sec_code_avail', 'Code availability', C['red'])]
    years = list(range(2014, 2027))
    for key, lb, color in specs:
        if key in sec:
            ys = [sec[key]['by_year'].get(str(y)) for y in years]
            ax.plot(years, ys, '-o', markersize=2.2, linewidth=1.4, color=color, label=lb)
    ax.set_ylim(0, 108)
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], rotation=45)
    ax.set_ylabel('Articles with section (%)')
    ax.legend(frameon=False, loc='lower left', fontsize=6.1, ncol=2, columnspacing=0.8, handlelength=1.1)
    ax.set_title('Template section coverage', loc='left', pad=6)
    panel_label(ax, 'a', x=-0.16)

    # b repositories
    ax2 = fig.add_subplot(gs[0, 1])
    repos = {r['key']: r for r in res['repositories']}
    rspec = [('repo_figshare', 'Figshare', C['blue']), ('repo_zenodo', 'Zenodo', C['green']),
             ('repo_ncbi', 'NCBI/SRA', C['orange']), ('repo_ebi', 'EBI/PRIDE', C['purple']),
             ('repo_dryad', 'Dryad', C['gold']), ('repo_github', 'GitHub/GitLab (code)', C['gray'])]
    for key, lb, color in rspec:
        if key in repos:
            ys = [repos[key]['by_year'].get(str(y)) for y in years]
            ax2.plot(years, ys, '-o', markersize=2.2, linewidth=1.4, color=color, label=lb)
    ax2.set_xticks(years)
    ax2.set_xticklabels([str(y) for y in years], rotation=45)
    ax2.set_ylabel('Articles mentioning platform (%)')
    ax2.legend(frameon=False, loc='upper left', fontsize=6.1, ncol=2, columnspacing=0.8, handlelength=1.1)
    ax2.set_title('Data and code repository usage', loc='left', pad=6)
    panel_label(ax2, 'b', x=-0.16)

    # c rows bins
    ax3 = fig.add_subplot(gs[1, 0])
    bins = res['scale']['rows_bins']
    labels = [b['bin'] for b in bins]
    vals = [b['n'] for b in bins]
    bars = ax3.barh(range(len(labels)), vals, color=C['blue'], height=0.66)
    ax3.set_yticks(range(len(labels)))
    ax3.set_yticklabels(labels)
    ax3.invert_yaxis()
    for i, v in enumerate(vals):
        ax3.text(v + max(vals) * 0.02, i, f'{v:,}', va='center', fontsize=6.5)
    ax3.set_xlabel('Number of articles')
    ax3.set_title('Rows / samples (n=%s)' % f"{sum(vals):,}", loc='left', pad=6)
    panel_label(ax3, 'c', x=-0.2)

    # d features bins / size
    ax4 = fig.add_subplot(gs[1, 1])
    fb = res['scale']['features_bins']
    labels = [b['bin'] for b in fb]
    vals = [b['n'] for b in fb]
    bars = ax4.barh(range(len(labels)), vals, color=C['green'], height=0.66)
    ax4.set_yticks(range(len(labels)))
    ax4.set_yticklabels(labels)
    ax4.invert_yaxis()
    for i, v in enumerate(vals):
        ax4.text(v + max(vals) * 0.02, i, f'{v:,}', va='center', fontsize=6.5)
    ax4.set_xlabel('Number of articles')
    n_feat_total = res.get('extraction_audit', {}).get('features_estimate', {}).get('n_extracted', sum(vals))
    n_over = max(0, n_feat_total - sum(vals))
    ttl = 'Features / variables (n=%s)' % f"{n_feat_total:,}"
    if n_over:
        ttl += '; %d ≥10k not shown' % n_over
    ax4.set_title(ttl, loc='left', pad=6)
    panel_label(ax4, 'd', x=-0.2)
    save(fig, 'Fig3_documentation_openness')


# ---------------- Fig 4 ----------------
def fig4(res, df):
    fig = plt.figure(figsize=(7.2, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.45, wspace=0.42)
    # a top first-author countries
    ax = fig.add_subplot(gs[0, 0])
    fc = res['first_country_top'][:15]
    names = [x['country'] for x in fc][::-1]
    vals = [x['n'] for x in fc][::-1]
    ax.barh(range(len(names)), vals, color=C['blue'], height=0.68)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.015, i, f'{v:,}', va='center', fontsize=6.3)
    ax.set_xlabel('Articles with first author in country')
    ax.set_title('First-author geography (top 15)', loc='left', pad=6)
    ax.set_xlim(0, max(vals) * 1.15)
    panel_label(ax, 'a', x=-0.34)

    # b collaboration metrics
    ax2 = fig.add_subplot(gs[0, 1])
    cb = res['collaboration_by_year']
    years = [c['year'] for c in cb]
    intl = [c['international_pct'] for c in cb]
    eff = [c['effective_first_countries'] for c in cb]
    l1 = ax2.plot(years, intl, '-o', color=C['blue'], markersize=2.5, lw=1.5, label='International collaboration (%)')
    ax2.set_xticks(years)
    ax2.set_xticklabels([str(y) for y in years], rotation=45)
    ax2.set_ylabel('International collaboration (%)', color=C['blue'])
    ax2.tick_params(axis='y', labelcolor=C['blue'])
    ax2.set_ylim(0, 70)
    ax2b = ax2.twinx()
    l2 = ax2b.plot(years, eff, '--s', color=C['orange'], markersize=2.5, lw=1.5, label='Effective number of first-author countries')
    ax2b.set_ylabel('Effective number of countries', color=C['orange'])
    ax2b.tick_params(axis='y', labelcolor=C['orange'])
    ax2b.spines['right'].set_visible(True)
    ax2b.spines['top'].set_visible(False)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], frameon=False, loc='lower left', fontsize=6.2)
    ax2.set_title('Collaboration & diversity', loc='left', pad=6)
    panel_label(ax2, 'b', x=-0.22)

    # c network: circular layout of top 25 countries (readable labels)
    ax3 = fig.add_subplot(gs[1, :])
    net = res['collaboration_network']
    G = nx.Graph()
    part = {x['country']: x['n'] for x in res['participating_country_top']}
    for e in net['edges']:
        G.add_edge(e['source'], e['target'], weight=e['weight'])
    topn = [c for c, _ in sorted(part.items(), key=lambda x: -x[1])[:15] if c in G.nodes()]
    G2 = G.subgraph(topn).copy()
    pos = nx.circular_layout(G2)
    comm = net.get('community_map', {})
    cmap = plt.get_cmap('tab20')
    node_colors = [cmap(comm.get(n, 0) % 20) for n in G2.nodes()]
    sizes = [45 + (part.get(n, 10) ** 0.5) * 22 for n in G2.nodes()]
    ews = [w for _, _, w in G2.edges(data='weight')]
    nx.draw_networkx_edges(G2, pos, ax=ax3, width=[0.2 + 0.04 * w for w in ews], alpha=0.28,
                           edge_color='#8a9bb5')
    nx.draw_networkx_nodes(G2, pos, ax=ax3, node_size=sizes, node_color=node_colors, alpha=0.92,
                           linewidths=0.6, edgecolors='white')
    for n, p in pos.items():
        ang = np.arctan2(p[1], p[0])
        r = 1.24
        x, y = r * np.cos(ang), r * np.sin(ang)
        deg = np.degrees(ang)
        rot = deg if -90 <= deg <= 90 else deg + 180
        ha = 'left' if -90 <= deg <= 90 else 'right'
        ax3.text(x, y, n, fontsize=6.2, ha=ha, va='center', rotation=rot,
                 rotation_mode='anchor', color='#1a1a1a')
    ax3.set_xlim(-2.25, 2.25)
    ax3.set_ylim(-2.05, 2.45)
    ax3.set_aspect('equal')
    ax3.set_axis_off()
    ax3.set_title('c   International co-authorship network (top 15 countries; full graph: %d countries, %d edges)' % (
        net['n_nodes'], net['n_edges']), loc='left', fontsize=8.2, pad=20)
    save(fig, 'Fig4_geography_collaboration')


# ---------------- Fig 5 ----------------
def fig5(res, df):
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.45, wspace=0.5)
    # a cohort citation trajectories: median cpy & IQR
    ax = fig.add_subplot(gs[0, 0])
    cy = [r for r in res['citation_by_year'] if r['year'] <= 2025]
    yrs = [r['year'] for r in cy]
    med = np.array([r['cpy_median'] for r in cy])
    # approximate IQR from by-year? compute from clean
    oa = df[(df['oa_indexed'] == 1) & (df['year'] <= 2025)]
    q25 = [oa.loc[oa['year'] == y, 'cites_per_year'].quantile(0.25) for y in yrs]
    q75 = [oa.loc[oa['year'] == y, 'cites_per_year'].quantile(0.75) for y in yrs]
    ax.fill_between(yrs, q25, q75, color=C['blue'], alpha=0.16, label='IQR')
    ax.plot(yrs, med, '-o', color=C['navy'], markersize=3, lw=1.6, label='Median')
    ax.axvline(2021.5, color='#aaaaaa', lw=0.7, ls=':')
    ax.text(2022, max(q75) * 0.92, 'growth\nexpansion', fontsize=6.2, color='#666666', ha='left', va='top')
    ax.set_xticks(yrs)
    ax.set_xticklabels([str(y) for y in yrs], rotation=45)
    ax.set_ylabel('Citations per year since publication')
    ax.legend(frameon=False, loc='upper left')
    ax.set_title('Citation rate by publication cohort', loc='left', pad=6)
    panel_label(ax, 'a', x=-0.18)

    # c Lorenz
    ax3 = fig.add_subplot(gs[0, 1])
    cites = np.sort(oa['cited_by_count'].dropna().values.astype(float))
    cum = np.cumsum(cites)
    x = np.arange(1, len(cites) + 1) / len(cites)
    y = cum / cum[-1]
    ax3.plot([0, 1], [0, 1], ls='--', color='#bbbbbb', lw=0.8)
    ax3.plot(np.r_[0, x], np.r_[0, y], color=C['orange'], lw=1.7)
    ax3.fill_between(np.r_[0, x], np.r_[0, y], np.r_[0, x], color=C['orange'], alpha=0.10)
    ax3.set_xlabel('Cumulative share of data papers')
    ax3.set_ylabel('Cumulative share of citations')
    ax3.set_title('Citation concentration', loc='left', pad=6)
    ax3.text(0.04, 0.92, 'Gini = %.3f\nTop 10%% papers = %.1f%% of citations\n%.1f%% of papers cited ≥1 time' % (
        res['citation_overall']['gini'], res['citation_overall']['top10_share_pct'], res['citation_overall']['pct_cited']),
        transform=ax3.transAxes, fontsize=6.5, va='top')
    panel_label(ax3, 'b', x=-0.18)

    # b forest plot
    ax2 = fig.add_subplot(gs[1, :])
    eff = res['citation_model']['focal_effects']
    order = ['z_log_n_references', 'z_log_n_authors', 'z_log_full_text_chars', 'z_log_n_tables',
             'is_international_collab', 'Challenge']
    # show all focal effects sorted by effect size
    eff_sorted = sorted(eff, key=lambda x: x['pct_change'])
    ylabels = [FEAT_EN.get(e['feature'], e['feature']) for e in eff_sorted]
    pctv = [e['pct_change'] for e in eff_sorted]
    lo = [e['pct_change_lo'] for e in eff_sorted]
    hi = [e['pct_change_hi'] for e in eff_sorted]
    sig = [e['p'] is not None and e['p'] < 0.05 for e in eff_sorted]
    ypos = np.arange(len(eff_sorted))
    for i, (p, l, h, s) in enumerate(zip(pctv, lo, hi, sig)):
        color = C['blue'] if p >= 0 else C['orange']
        ax2.plot([l, h], [i, i], color=color, lw=1.3, alpha=0.9 if s else 0.45)
        ax2.plot(p, i, 'o' if s else 'o', color=color if s else 'white', mec=color, markersize=4.2, mew=0.9)
    ax2.axvline(0, color='#555555', lw=0.8)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(ylabels, fontsize=7)
    ax2.set_xlabel('Difference in citations per year vs reference (%)')
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_title('Correlates of citation rate (multivariable OLS on log1p citations/year; n=%s; model R²=%.2f); '
                  'filled = p<0.05' % (f"{res['citation_model']['n']:,}", res['citation_model']['r2']), loc='left', pad=6)
    panel_label(ax2, 'c', x=-0.2)
    save(fig, 'Fig5_citation_impact')


# ---------------- Fig 6 ----------------
def fig6(res, df):
    fig = plt.figure(figsize=(7.2, 6.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.42)
    ax = fig.add_subplot(gs[0])
    topics = sorted(res['topics'], key=lambda t: -(t.get('slope_pp_per_year') or 0))
    years = list(range(2014, 2027))
    mat = np.array([[t['by_year'].get(str(y), 0) for y in years] for t in topics], dtype=float)
    # normalize each row to its max for visualization, annotate actual share? Show relative intensity (% of max)
    rel = mat / np.maximum(mat.max(axis=1, keepdims=True), 1e-6)
    cmap = LinearSegmentedColormap.from_list('teal2', ['#f7fbfd', '#d4ebf5', '#7fc3de', '#2e75b6', '#1f3864'])
    im = ax.imshow(rel, aspect='auto', cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks(range(len(topics)))
    ax.set_yticklabels([f"T{t['rank']:02d}  {TOPIC_EN.get(t['topic_id'], t['label'])}" for t in topics], fontsize=6.4)
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([str(y) for y in years], rotation=45)
    ax.set_xlim(-0.5, len(years) + 0.6)
    for i, t in enumerate(topics):
        s = t.get('slope_pp_per_year') or 0
        q = t.get('slope_q_bh')
        if q is not None and q < 0.05:
            ax.text(len(years) - 0.35, i, ('↑' if s > 0 else '↓') + ('*' if abs(s) >= 0.2 else ''),
                    ha='center', va='center', fontsize=6.8, color='#b00000' if s > 0 else '#1f3864')
    ax.set_title('Topic composition over time (NMF, k=20; row-normalised intensity; arrows mark BH q<0.05 trends)',
                 loc='left', pad=6, fontsize=8.2)
    panel_label(ax, 'a')

    # b keywords
    ax2 = fig.add_subplot(gs[1])
    kws = res['keyword_trends']
    wanted = ['Artificial intelligence / ML', 'Benchmarking', 'Large language models', 'Multimodal',
              'Segmentation / detection', 'Wearable sensing', 'Explainable / interpretable AI']
    cols = [C['blue'], C['green'], C['purple'], C['orange'], C['red'], C['gold'], C['teal']]
    for nm, col in zip(wanted, cols):
        rec = next((k for k in kws if k['keyword'] == nm), None)
        if rec:
            ys = [rec['by_year'].get(str(y), 0) for y in years]
            ax2.plot(years, ys, '-o', markersize=2.2, lw=1.4, color=col, label=nm)
    ax2.set_xticks(years)
    ax2.set_xticklabels([str(y) for y in years], rotation=45)
    ax2.set_ylabel('Articles mentioning term (%)')
    ax2.legend(frameon=False, ncol=2, fontsize=6.3, loc='upper left', handlelength=1.2)
    ax2.set_title('Emerging terms in titles and abstracts', loc='left', pad=6)
    panel_label(ax2, 'b', y=1.03)
    save(fig, 'Fig6_topics_keywords')


def main():
    res, df = load()
    fig1(res, df)
    fig2(res, df)
    fig3(res, df)
    fig4(res, df)
    fig5(res, df)
    fig6(res, df)
    print('Figures written to', FIG)
    for f in sorted(os.listdir(FIG)):
        print(' ', f, os.path.getsize(os.path.join(FIG, f)))


if __name__ == '__main__':
    main()
