# -*- coding: utf-8 -*-
"""v5 资产：按 Kimi v4 专家建议重绘的 Fig3（主题绝对+份额）、Fig7（仓库/代码绝对+份额）、
精简事实型 Graphical Abstract，以及 P1 补充分析工作簿。
运行环境：Python 3.12
"""
import os, json, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.lines import Line2D
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from build_report_deliverables import FONT_CN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, 'data', 'processed')
OUT = os.path.join(ROOT, 'outputs')
FIG = os.path.join(OUT, 'figures')
RES = json.load(open(os.path.join(PROC, 'eco_analysis.json'), encoding='utf-8'))
P1 = json.load(open(os.path.join(PROC, 'v5_p1.json'), encoding='utf-8'))
PA = json.load(open(os.path.join(PROC, 'paper_analysis.json'), encoding='utf-8'))

C = {'blue': '#0072B2', 'blue_d': '#0b3c5d', 'blue_l': '#9ecae1', 'teal': '#009E73',
     'orange': '#E69F00', 'orange_d': '#9a6b00', 'vermil': '#D55E00', 'purple': '#CC79A7',
     'sky': '#56B4E9', 'gray': '#6b7280', 'gray_l': '#d9dee6', 'ink': '#1f2937'}
MOD_COL = {'Genomics': '#009E73', 'Geospatial': '#56B4E9', 'Imaging': '#0072B2', 'Multimodal': '#CC79A7',
           'Tabular': '#E69F00', 'Molecular': '#8C510A', 'Time series': '#7f8c8d',
           'Clinical/EHR': '#D55E00', 'Text/NLP': '#6a51a3', 'Network': '#b15928', 'Video': '#c44e52'}
DOMAIN_EN = {'基因组学/分子生物学': 'Genomics & molecular biology', '地球/气候/遥感': 'Earth, climate & remote sensing',
             '生态/进化/生物多样性': 'Ecology, evolution & biodiversity', '工程/材料/能源': 'Engineering, materials & energy',
             '临床医学': 'Clinical medicine', '计算机/人工智能': 'Computer science & AI',
             '神经科学/脑科学': 'Neuroscience & brain', '社会科学/经济': 'Social & economic sciences',
             '农业/食品/植物': 'Agriculture, food & plants', '公共卫生/流行病学': 'Public health & epidemiology',
             '医学影像': 'Medical imaging', '化学/化工': 'Chemistry & chemical engineering',
             '物理/天文': 'Physics & astronomy', '其他/综合': 'Other / interdisciplinary'}
TOPIC_SHORT = {0: 'Chromosome assembly', 1: 'Imaging & deep learning', 2: 'Land cover',
               3: 'RNA-seq', 4: 'Urban systems', 5: 'Neuroimaging', 6: 'Metagenomes',
               7: 'Clinical cohorts', 8: 'Materials & molecular ML', 9: 'COVID-19',
               10: 'T2T assembly', 11: 'Biodiversity', 12: 'Language & text',
               13: 'Energy & urban', 14: 'Climate projections', 15: 'Ocean & water',
               16: 'Motion & wearables', 17: 'Single-cell', 18: 'EEG & BCI',
               19: 'FAIR & meta-research'}


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8.6,
                         'axes.labelsize': 7.5, 'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8,
                         'legend.fontsize': 6.4, 'axes.edgecolor': '#9aa4b2', 'axes.linewidth': 0.55,
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white',
                         'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, name, dpi=600):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, name + '.' + ext), dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('saved', name)


def fig_f03_topics_v5():
    ts = [t for t in RES['topics_enriched']
          if t['stability_cos_mean'] >= 0.85 and t['stability_cos_min'] >= 0.75]
    ts = sorted(ts, key=lambda x: -x['recent_annual_count_22_25'])
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 6.7), gridspec_kw={'width_ratios': [1.55, 1.0], 'wspace': 0.08})
    y = np.arange(len(ts))[::-1]
    ax = axes[0]
    for yi, t in zip(y, ts):
        col = MOD_COL.get(t['dominant_modality_en'], C['gray'])
        ax.barh(yi + 0.19, t['early_annual_count_14_18'], height=0.35, color='#d7dee7', edgecolor='none')
        ax.barh(yi - 0.19, t['recent_annual_count_22_25'], height=0.35, color=col, edgecolor='none')
        ax.text(t['recent_annual_count_22_25'] + 3.5, yi - 0.19, '%.0f' % t['recent_annual_count_22_25'],
                va='center', fontsize=5.8, color=C['ink'])
    ax.set_yticks(y)
    ax.set_yticklabels([TOPIC_SHORT.get(t['topic_id'], t['label_raw']) for t in ts], fontsize=6.5)
    ax.set_xlim(0, max(t['recent_annual_count_22_25'] for t in ts) * 1.13)
    ax.set_xlabel('Mean annual articles assigned to topic (dominant NMF topic)')
    ax.set_title('Absolute output', loc='left', pad=6)
    h = [Patch(color='#d7dee7', label='2014–2018'), Patch(color=C['blue'], label='2022–2025')]
    ax.legend(handles=h, frameon=False, loc='lower right', fontsize=5.8, handlelength=1.1)
    ax.text(-0.30, 1.035, 'a', transform=ax.transAxes, fontsize=11.5, fontweight='bold', va='bottom')
    # modality legend small row under x label? add color key
    mods = []
    for t in ts:
        m = t['dominant_modality_en']
        if m not in mods:
            mods.append(m)
    hh = [Patch(color=MOD_COL.get(m, C['gray']), label=m) for m in mods]
    ax.legend(handles=hh, frameon=False, loc='upper center', bbox_to_anchor=(0.48, -0.11), ncol=4, fontsize=5.3,
              handlelength=1.0, columnspacing=0.8, handletextpad=0.35)

    axb = axes[1]
    for yi, t in zip(y, ts):
        early = t['early_share_pct_14_18']; recent = t['recent_share_pct_22_25']
        delta = recent - early
        col = C['blue'] if delta >= 0 else C['vermil']
        axb.plot([early, recent], [yi, yi], color=col, lw=1.0, alpha=0.55, zorder=1)
        axb.scatter([early], [yi], s=13, color='white', edgecolor='#7b8794', lw=0.7, zorder=3)
        axb.scatter([recent], [yi], s=17, color=col, zorder=4)
        star = '*' if t['q_bh_14_25'] < 0.05 else ''
        axb.text(max(early, recent) + 0.28, yi, '%+.2f pp%s' % (delta, star), va='center', ha='left',
                 fontsize=5.3, color=col)
    axb.set_yticks(y); axb.set_yticklabels([])
    axb.set_xlabel('Weighted topic share of corpus (%)')
    axb.set_title('Topic share (2014–2018 → 2022–2025)', loc='left', pad=6)
    axb.set_xlim(0, 13.8)
    axb.set_xticks([0, 2, 4, 6, 8, 10, 12])
    axb.set_ylim(-0.7, len(ts) - 0.3)
    axb.text(-0.02, 1.035, 'b', transform=axb.transAxes, fontsize=11.5, fontweight='bold', va='bottom')
    h2 = [Line2D([0], [0], marker='o', color='w', markerfacecolor='white', markeredgecolor='#7b8794', markersize=4, label='2014–2018'),
          Line2D([0], [0], marker='o', color='w', markerfacecolor=C['blue'], markersize=4.5, label='2022–2025')]
    axb.legend(handles=h2, frameon=False, loc='lower right', fontsize=5.5, handletextpad=0.2)
    fig.suptitle('Topic growth and changing topic shares', x=0.02, y=1.015, ha='left', fontsize=10,
                 fontweight='bold', color=C['ink'])
    fig.text(0.02, 0.982, '%d of 20 NMF topics (stability: mean cosine ≥0.85, min ≥0.75; %d omitted); early = 2014–2018, recent = 2022–2025; * q < 0.05 (OLS slope, BH-FDR)' % (len(ts), 20 - len(ts)),
             fontsize=5.6, color='#4b5563', ha='left', va='top')
    fig.set_size_inches(7.35, 6.85)
    fig.subplots_adjust(top=0.905, bottom=0.16)
    save(fig, 'F03_topics_growth_and_shares_v5')


def fig_f07_repo_v5():
    inf = RES['infrastructure']
    heat = inf['repo_domain_heat'][:10]
    repo_cols = inf['repo_cols']
    reps = list(repo_cols.keys())
    fig = plt.figure(figsize=(7.35, 7.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], hspace=0.45, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    doms = [d['domain'] for d in heat]
    mat = np.array([[next(x for x in heat if x['domain'] == dom)[c + '_log2enr'] for c in reps] for dom in doms], dtype=float)
    im = ax.imshow(mat, aspect='auto', cmap='RdBu_r', vmin=-3.2, vmax=3.2)
    ax.set_yticks(range(len(doms)))
    ax.set_yticklabels([DOMAIN_EN.get(d, d) + '  (n=%s)' % f"{next(x['n'] for x in heat if x['domain']==d):,}" for d in doms], fontsize=6.2)
    ax.set_xticks(range(len(reps)))
    def sym(c):
        lb = repo_cols[c]
        if lb in ('Figshare', 'Zenodo', 'Dryad', 'OSF', 'Dataverse'):
            return lb + ' ◇'
        if lb in ('GitHub',):
            return lb + ' ◆code'
        return lb + ' ◆'
    ax.set_xticklabels([sym(c) for c in reps], rotation=35, ha='right', fontsize=6.1)
    for i in range(len(doms)):
        for j in range(len(reps)):
            v = mat[i, j]
            ax.text(j, i, '%+.1f' % v, ha='center', va='center', fontsize=5.1,
                    color='white' if abs(v) > 2.2 else '#1f2937')
    ax.set_title('Links to data platforms and code by research field (log2 enrichment)', loc='left', pad=27)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.012)
    cb.set_label('log2 enrichment', fontsize=6.2); cb.ax.tick_params(labelsize=5.8)
    ax.text(-0.05, 1.10, 'a', transform=ax.transAxes, fontsize=11.5, fontweight='bold')
    ax.text(0.99, 1.075, '◇ general-purpose repository   ◆ discipline-specific or code platform', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=5.7, color='#4b5563')

    # b stacked absolute annual counts
    py = pd.DataFrame(P1['platform_types_by_year'])
    axb = fig.add_subplot(gs[1, 0])
    x = py['year'].values
    axb.bar(x, py['generic_only_n'], color=C['sky'], width=0.72, label='General-purpose only')
    axb.bar(x, py['specialised_only_n'], bottom=py['generic_only_n'], color=C['blue'], width=0.72,
            label='Discipline-specific only')
    axb.bar(x, py['mixed_n'], bottom=py['generic_only_n'] + py['specialised_only_n'], color=C['purple'],
            width=0.72, label='Both types')
    tot = py['generic_only_n'] + py['specialised_only_n'] + py['mixed_n']
    axb.plot(x, tot, color='#1f2937', lw=1.0, marker='o', ms=2.3, label='Any data platform')
    axb.axvspan(2025.5, 2026.5, color='#eef1f5', zorder=0)
    for yr in (2014, 2025, 2026):
        row = py[py['year'] == yr].iloc[0]
        val = int(row['generic_only_n'] + row['specialised_only_n'] + row['mixed_n'])
        axb.text(yr, val + 55, f'{val:,}', ha='center', va='bottom', fontsize=5.4)
    axb.set_ylim(0, max(tot) * 1.22)
    axb.set_xlim(2013.3, 2026.7)
    axb.set_xticks([2014, 2017, 2020, 2023, 2026])
    axb.set_ylabel('Papers (absolute count)')
    axb.legend(frameon=False, loc='upper left', fontsize=5.3, handlelength=1.1)
    axb.set_title('Papers linking data platforms', loc='left', pad=6)
    axb.text(-0.17, 1.055, 'b', transform=axb.transAxes, fontsize=11.5, fontweight='bold')

    # c shares data/code
    axc = fig.add_subplot(gs[1, 1])
    axc.plot(py['year'], py['any_data_pct'], '-o', color=C['blue'], lw=1.5, ms=2.8, label='Any data platform')
    axc.plot(py['year'], py['code_pct'], '-s', color=C['orange'], lw=1.4, ms=2.6, label='Code platform (GitHub/GitLab)')
    axc.plot(py['year'], py['data_or_code_pct'], '--^', color=C['teal'], lw=1.2, ms=2.5, label='Data or code platform')
    axc.axvspan(2025.5, 2026.5, color='#eef1f5', zorder=0)
    axc.set_ylim(0, 82)
    axc.set_xlim(2013.5, 2026.5)
    axc.set_xticks([2014, 2017, 2020, 2023, 2026])
    axc.set_ylabel('Share of full-text data papers (%)')
    axc.legend(frameon=False, loc='upper left', fontsize=5.3, handlelength=1.2)
    axc.set_title('Shares linking data or code', loc='left', pad=6)
    axc.text(-0.17, 1.055, 'c', transform=axc.transAxes, fontsize=11.5, fontweight='bold')
    for yr in (2025, 2026):
        row = py[py['year'] == yr].iloc[0]
        axc.text(yr + 0.15, row['data_or_code_pct'] + 1.2, '%.1f' % row['data_or_code_pct'], fontsize=5.2, color=C['teal'])
    fig.suptitle('Links to data repositories and code platforms', x=0.02, y=1.015, ha='left', fontsize=10,
                 fontweight='bold', color=C['ink'])
    fig.subplots_adjust(top=0.92)
    save(fig, 'F07_repository_links_and_code_v5')


def fig_ga_v5():
    import textwrap
    fig, ax = plt.subplots(figsize=(7.35, 3.8))
    ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis('off')
    ax.text(3.5, 54.0, 'Data papers in Scientific Data, 2014–2026', fontsize=12.8, fontweight='bold', color='#17365d', va='top')
    ax.text(3.5, 48.5, '9,398 research articles  ·  8,855 parsed full texts  ·  bibliographic, full-text and citation data',
            fontsize=6.4, color='#4b5563', va='top')
    def box(x0, y0, x1, y1, fc, ec, lw=0.9, r=1.4):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=%.1f' % r,
                                    facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    cols = [
        (3.5, 32.0, '1  Research content', C['teal'], '#e9f6f2',
         ['Domains, data modalities and 20 NMF topics.',
          'AI-related papers: 16.5% (2.0% in 2014; 20.3% in 2025).',
          'Imaging, energy & urban, land cover and T2T grew in share; several established topics grew in absolute number.']),
        (35.0, 63.5, '2  Collaboration', C['blue'], '#e9f1fa',
         ['63-country core network; 3 broad groups.',
          'Groups differed in topic, modality and repository profiles.',
          'International co-authorship: 49.0% → 32.9%.',
          'Among international papers, ≥4 partners: 4.2% → 12.9%.']),
        (66.5, 95.0, '3  Documentation & links', C['orange'], '#fdf4e3',
         ['Methods / Validation / Data Records: ≥95%.',
          'Rows 80.8% · Features 35.3% · Volume 7.0%.',
          'Links to data platforms: 24.5% → 52.1%.',
          'Links to code platforms: 14.3% → 55.8% (2025).']),
    ]
    for x0, x1, title, col, fc, lines in cols:
        box(x0, 9.0, x1, 43.5, fc, col, lw=1.0, r=1.6)
        ax.plot([x0 + 1.8, x1 - 1.8], [36.2, 36.2], color=col, lw=1.0, alpha=0.8)
        ax.text(x0 + 1.8, 39.0, title, fontsize=7.6, fontweight='bold', color=col, va='center')
        wrapped = []
        for ln in lines:
            wrapped.extend(textwrap.wrap(ln, width=30))
        for i, ln in enumerate(wrapped[:9]):
            ax.text(x0 + 1.9, 32.8 - i * 2.55, ln, fontsize=5.15, color='#374151', va='top')
    ax.plot([3.5, 96.5], [4.8, 4.8], color='#d9dee6', lw=0.7)
    ax.text(3.5, 2.0, 'Full-text analysis complements bibliographic and citation-based descriptions of data publishing.',
            fontsize=6.0, color='#6b7280', va='bottom')
    save(fig, 'F12_graphical_abstract_v5')


def excel_v5():
    wb = Workbook(); wb.remove(wb.active)
    def add(name, df):
        ws = wb.create_sheet(name[:31]); df = df.copy(); df.columns = [str(c) for c in df.columns]
        thin = Side(style='thin', color='D9E2EF'); border = Border(left=thin, right=thin, top=thin, bottom=thin)
        for j, h in enumerate(df.columns, 1):
            c = ws.cell(row=1, column=j, value=h)
            c.font = Font(name=FONT_CN, bold=True, color='FFFFFF', size=10)
            c.fill = PatternFill('solid', fgColor='1F4E79')
            c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True); c.border = border
        for i, row in enumerate(df.itertuples(index=False), 2):
            for j, v in enumerate(row, 1):
                if isinstance(v, float) and pd.isna(v): v = ''
                c = ws.cell(row=i, column=j, value=v)
                c.font = Font(name=FONT_CN, size=9); c.border = border
                c.alignment = Alignment(vertical='top', wrap_text=isinstance(v, str) and len(v) > 30)
        ws.freeze_panes = 'A2'
        if len(df): ws.auto_filter.ref = 'A1:%s%d' % (get_column_letter(len(df.columns)), len(df) + 1)
        for j, h in enumerate(df.columns, 1):
            ws.column_dimensions[get_column_letter(j)].width = min(max(12, len(str(h)) * 1.5 + 4), 40)
    ws = wb.create_sheet('00_说明')
    ws.column_dimensions['A'].width = 26; ws.column_dimensions['B'].width = 110
    for i, (a, b) in enumerate([
        ('项目', 'v5 P1 补充分析：平台链接类型绝对数量；国际合著构成/组内分解（Kitagawa）'),
        ('平台分类', 'General-purpose：Figshare/Zenodo/Dryad/OSF/Mendeley Data/Dataverse/Kaggle；Discipline-specific：NCBI/EBI/NOAA-NASA/USGS/GBIF/DANDI/PhysioNet/OpenNeuro/PANGAEA；Both=两类均有；Code=GitHub/GitLab'),
        ('分解口径', '2014–2018 vs 2022–2025；对称 Kitagawa：composition=Σ(w1-w0)(p1+p0)/2；within=Σ(p1-p0)(w1+w0)/2；各因子单独分解，不可相加'),
        ('样本', '平台链接表：8,992 篇主分析数据论文；分解：全量数据论文 2014–2025（n=early 668, late 4,903）'),
        ('注意', '规则抽取的“链接”不等于真实存储位置或数据复用；2026 为快照'),
    ], 1):
        ws.cell(row=i, column=1, value=a).font = Font(name=FONT_CN, bold=True, size=10)
        c = ws.cell(row=i, column=2, value=b); c.font = Font(name=FONT_CN, size=10); c.alignment = Alignment(wrap_text=True, vertical='top')
    add('01_平台类型年度绝对量与份额', pd.DataFrame(P1['platform_types_by_year']))
    add('02_具名平台年度计数', pd.read_csv(os.path.join(PROC, 'v5_platform_named_by_year.csv')))
    add('03_国际合著分解_汇总', pd.read_csv(os.path.join(PROC, 'v5_collab_decomposition.csv')))
    add('04_国际合著分解_分组', pd.read_csv(os.path.join(PROC, 'v5_collab_decomposition_groups.csv')))
    out = os.path.join(OUT, 'ScientificData_2014-2026_v5_P1补充分析.xlsx')
    wb.save(out); print('saved excel', out, len(wb.sheetnames))


def main():
    style(); os.makedirs(FIG, exist_ok=True)
    fig_f03_topics_v5()
    fig_f07_repo_v5()
    # Graphical Abstract 已按作者决定弃用，不再生成
    excel_v5()


if __name__ == '__main__':
    main()
