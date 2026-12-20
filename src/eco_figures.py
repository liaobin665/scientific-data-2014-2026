# -*- coding: utf-8 -*-
"""v2 素材扩展：出版级候选图 F03–F12 与 Graphical Abstract（600 dpi PNG + PDF）。
运行环境：Python 3.12
"""
import os
import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator
import matplotlib.patheffects as pe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, 'data', 'processed')
OUT = os.path.join(ROOT, 'outputs')
FIG = os.path.join(OUT, 'figures')
GEO = os.path.join(ROOT, 'data', 'external', 'ne_110m_admin_0_countries.geojson')

C = {
    'blue': '#0072B2', 'blue_d': '#0b3c5d', 'blue_l': '#9ecae1',
    'teal': '#009E73', 'teal_d': '#0b6b52', 'teal_l': '#9dd9c5',
    'orange': '#E69F00', 'orange_d': '#9a6b00', 'orange_l': '#f6d58e',
    'vermil': '#D55E00', 'purple': '#CC79A7', 'purple_d': '#7a3b63',
    'sky': '#56B4E9', 'gray': '#6b7280', 'gray_l': '#d9dee6', 'ink': '#1f2937',
    'bg': '#f4f6f9',
}
MOD_COL = {
    'Genomics': '#009E73', 'Geospatial': '#56B4E9', 'Imaging': '#0072B2', 'Multimodal': '#CC79A7',
    'Tabular': '#E69F00', 'Molecular': '#8C510A', 'Time series': '#7f8c8d',
    'Clinical/EHR': '#D55E00', 'Text/NLP': '#6a51a3', 'Network': '#b15928', 'Video': '#c44e52',
}
DOMAIN_EN = {
    '基因组学/分子生物学': 'Genomics & molecular biology', '地球/气候/遥感': 'Earth, climate & remote sensing',
    '生态/进化/生物多样性': 'Ecology, evolution & biodiversity', '工程/材料/能源': 'Engineering, materials & energy',
    '临床医学': 'Clinical medicine', '计算机/人工智能': 'Computer science & AI',
    '神经科学/脑科学': 'Neuroscience & brain', '社会科学/经济': 'Social & economic sciences',
    '农业/食品/植物': 'Agriculture, food & plants', '公共卫生/流行病学': 'Public health & epidemiology',
    '医学影像': 'Medical imaging', '化学/化工': 'Chemistry & chemical engineering',
    '物理/天文': 'Physics & astronomy', '其他/综合': 'Other / interdisciplinary',
}
TOPIC_SHORT = {
    15: 'FAIR & meta-research', 7: 'Imaging & deep learning', 2: 'Ocean & water', 4: 'Biodiversity',
    0: 'Chromosome assembly', 13: 'Energy & urban', 12: 'Land cover', 8: 'Materials & molecular ML',
    3: 'RNA-seq', 16: 'Motion & wearables', 19: 'EEG & BCI', 14: 'Climate projections',
    10: 'Long-read seq.', 1: 'Clinical cohorts', 9: 'COVID-19', 18: 'Proteomics',
    17: 'Single-cell', 5: 'Neuroimaging', 11: 'T2T assembly', 6: 'Metagenomes',
}
COMM_COL = {1: C['blue'], 2: C['teal'], 3: C['orange']}


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8.4, 'axes.labelsize': 7.5,
        'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8, 'legend.fontsize': 6.5,
        'axes.edgecolor': '#9aa4b2', 'axes.linewidth': 0.55, 'axes.facecolor': 'white',
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5,
        'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False,
    })


def save(fig, name, dpi=600):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, name + '.' + ext), dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('saved', name)


def plabel(ax, s, x=-0.07, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left',
            color=C['ink'])


def load():
    res = json.load(open(os.path.join(PROC, 'eco_analysis.json'), encoding='utf-8'))
    return res


# ---------------- F03 Collaboration atlas ----------------
def load_world():
    gj = json.load(open(GEO, encoding='utf-8'))
    patches = []
    for f in gj['features']:
        g = f['geometry']
        if g['type'] == 'Polygon':
            polys = [g['coordinates']]
        elif g['type'] == 'MultiPolygon':
            polys = g['coordinates']
        else:
            continue
        for p in polys:
            ring = p[0]
            patches.append(MplPolygon(ring, closed=True))
    return patches


def great_circle(lon1, lat1, lon2, lat2, n=48):
    x1, y1, x2, y2 = map(math.radians, [lon1, lat1, lon2, lat2])
    v1 = np.array([math.cos(y1) * math.cos(x1), math.cos(y1) * math.sin(x1), math.sin(y1)])
    v2 = np.array([math.cos(y2) * math.cos(x2), math.cos(y2) * math.sin(x2), math.sin(y2)])
    dot = float(np.clip(np.dot(v1, v2), -1, 1))
    omega = math.acos(dot)
    if omega < 1e-6:
        return np.array([lon1, lon2]), np.array([lat1, lat2])
    t = np.linspace(0, 1, n)
    if abs(math.sin(omega)) < 1e-9:
        pts = np.outer(1 - t, v1) + np.outer(t, v2)
    else:
        pts = np.outer(np.sin((1 - t) * omega) / math.sin(omega), v1) + np.outer(np.sin(t * omega) / math.sin(omega), v2)
    lon = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    lat = np.degrees(np.arctan2(pts[:, 2], np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)))
    lon = np.unwrap(np.radians(lon))
    lon = np.degrees(lon)
    return lon, lat


def fig_f03(res):
    net = res['network']
    nd = {d['country']: d for d in net['node_metrics']}
    coords = net['coords']
    comm_map = net['community_map']
    fig = plt.figure(figsize=(7.35, 10.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[3.3, 3.55, 4.5], hspace=0.27)

    # panel a: geographic backbone
    ax = fig.add_subplot(gs[0])
    bg = load_world()
    pc = PatchCollection(bg, facecolor='#eef1f4', edgecolor='white', linewidths=0.3, zorder=0)
    ax.add_collection(pc)
    ax.set_xlim(-170, 180)
    ax.set_ylim(-58, 84)
    ax.set_facecolor('#fbfcfd')
    # edges top 110 by fractional weight
    edges = sorted(net['edges'], key=lambda e: -e['weight_frac'])[:110]
    maxw = max(e['weight_frac'] for e in edges)
    for e in edges:
        a, b = e['source'], e['target']
        if a not in coords or b not in coords:
            continue
        lo = great_circle(coords[a]['lon'], coords[a]['lat'], coords[b]['lon'], coords[b]['lat'])
        x, y = lo
        same = comm_map.get(a) == comm_map.get(b)
        col = COMM_COL.get(comm_map.get(a), C['gray']) if same else '#8d99a8'
        lw = 0.25 + 1.65 * math.sqrt(e['weight_frac'] / maxw)
        for sh in (-360, 0, 360):
            ax.plot(x + sh, y, color=col, lw=lw, alpha=0.34 if same else 0.20, zorder=1,
                    solid_capstyle='round', clip_on=True)
    # nodes
    maxfrac = max(d['frac_papers'] for d in net['node_metrics'])
    for d in net['node_metrics']:
        c = d['country']
        if c not in coords:
            continue
        lon, lat = coords[c]['lon'], coords[c]['lat']
        s = 10 + 135 * math.sqrt(d['frac_papers'] / maxfrac)
        ax.scatter(lon, lat, s=s, color=COMM_COL.get(d['community'], C['gray']), edgecolor='white',
                   linewidth=0.7, alpha=0.95, zorder=5)
    # labels
    offs = {
        'United States': (0, -11, 'center', 'top'), 'China': (4, -10, 'left', 'top'),
        'Germany': (5, 8, 'left', 'bottom'), 'United Kingdom': (-4, 10, 'right', 'bottom'),
        'France': (-9, -8, 'right', 'top'), 'Italy': (9, -7, 'left', 'top'),
        'Spain': (-9, -8, 'right', 'top'), 'Australia': (0, -10, 'center', 'top'),
        'Canada': (0, 9, 'center', 'bottom'), 'Japan': (8, 2, 'left', 'center'),
        'Brazil': (-7, -8, 'right', 'top'), 'India': (6, -4, 'left', 'top'),
    }
    for c, (dx, dy, ha, va) in offs.items():
        if c not in nd or c not in coords:
            continue
        lon, lat = coords[c]['lon'], coords[c]['lat']
        ax.annotate(c, xy=(lon, lat), xytext=(dx, dy), textcoords='offset points',
                    fontsize=6.3, ha=ha, va=va, color=C['ink'], zorder=8,
                    path_effects=[pe.withStroke(linewidth=2.1, foreground='white')])
    # legend inside lower-left
    ax.text(-0.055, 1.085, 'a', transform=ax.transAxes, fontsize=11.5, fontweight='bold', va='bottom')
    ax.set_title('Geographic backbone of co-authorship  ·  %d countries with ≥25 papers; 110 strongest fractional ties' % net['n_nodes'],
                 loc='left', pad=12, fontsize=8.2, fontweight='bold', color=C['ink'])
    ncom = int(net['n_communities'])
    handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=COMM_COL.get(i, C['gray']), markersize=7,
                      label='Community %d (n=%d)' % (i, net['communities'][i - 1]['size'])) for i in range(1, ncom + 1)]
    leg = ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.005, 0.005), frameon=True,
                    facecolor='white', edgecolor='#d5dbe3', framealpha=0.92, handletextpad=0.2, borderpad=0.45)
    leg.set_zorder(10)
    ax.text(0.992, 0.022, 'Node area ∝ fractional papers; thin grey ties = between-community links',
            transform=ax.transAxes, fontsize=5.5, color='#4b5563', ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.78))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # panel b: temporal small multiples
    sub = gs[1].subgridspec(2, 2, wspace=0.05, hspace=0.24)
    # rescale fixed layout to fill each small panel (independent x/y axes)
    xs_all = np.array([nd[c]['x'] for c in nd]); ys_all = np.array([nd[c]['y'] for c in nd])
    xr = max(xs_all.max() - xs_all.min(), 1e-9); yr = max(ys_all.max() - ys_all.min(), 1e-9)
    cx, cy = (xs_all.max() + xs_all.min()) / 2, (ys_all.max() + ys_all.min()) / 2
    plotpos = {c: ((nd[c]['x'] - cx) / xr * 1.78, (nd[c]['y'] - cy) / yr * 1.78) for c in nd}
    maxp = max(d['frac_papers'] for d in net['node_metrics']) / 2.2
    short_lbl = {'United States': 'US', 'China': 'CN', 'Australia': 'AU', 'Japan': 'JP',
                 'Canada': 'CA', 'Spain': 'ES'}
    sm_off = {'US': (-9, -11, 'right', 'top'), 'CN': (8, -8, 'left', 'top'), 'AU': (5, -7, 'left', 'top'),
              'JP': (5, 5, 'left', 'bottom'), 'CA': (0, 7, 'center', 'bottom'), 'ES': (-5, 6, 'right', 'bottom')}
    for k, p in enumerate(net['period_stats']):
        axp = fig.add_subplot(sub[k // 2, k % 2])
        # edges top 40 fractional for visual clarity
        pedges = sorted(p['edges'], key=lambda e: -e['weight_frac'])[:40]
        if pedges:
            mw = max(e['weight_frac'] for e in pedges)
            for e in pedges:
                a, b = e['source'], e['target']
                if a not in nd or b not in nd:
                    continue
                x = [plotpos[a][0], plotpos[b][0]]; y = [plotpos[a][1], plotpos[b][1]]
                axp.plot(x, y, color='#8b9bb0', lw=0.22 + 1.5 * math.sqrt(e['weight_frac'] / mw),
                         alpha=0.32, zorder=1)
        for c, d in nd.items():
            px, py = plotpos[c]
            if c in p['nodes']:
                frac = p['nodes'][c]
                s = 8 + 105 * math.sqrt(frac / maxp)
                axp.scatter(px, py, s=s, color=COMM_COL.get(d['community'], C['gray']),
                            edgecolor='white', linewidth=0.45, zorder=4, alpha=0.95)
            else:
                axp.scatter(px, py, s=3.5, color='#d5dbe3', zorder=2)
        # labels 9 key countries if active
        for c, lab in short_lbl.items():
            if c in p['nodes'] and c in nd:
                px, py = plotpos[c]
                dx, dy, ha, va = sm_off.get(lab, (3, 2, 'left', 'bottom'))
                axp.annotate(lab, (px, py), xytext=(dx, dy), textcoords='offset points',
                             fontsize=5.2, ha=ha, va=va, color='#1f2937', zorder=7,
                             path_effects=[pe.withStroke(linewidth=1.6, foreground='white')],
                             arrowprops=dict(arrowstyle='-', color='#9aa4b2', lw=0.45, shrinkA=0, shrinkB=2))
        axp.set_title('%s' % p['period'], loc='left', fontsize=7.3, fontweight='bold', pad=2, color=C['ink'])
        axp.text(0.02, 0.975, '%d papers · %d countries\nintl. %s%% · top 40 ties shown' % (
            p['n_papers'], p['n_active_nodes'], ('%.1f' % p['international_pct']) if p['international_pct'] else '–'),
            transform=axp.transAxes, va='top', ha='left', fontsize=5.3, color='#4b5563',
            path_effects=[pe.withStroke(linewidth=1.5, foreground='white')])
        axp.set_xlim(-1.0, 1.0); axp.set_ylim(-1.0, 1.0)
        axp.set_xticks([]); axp.set_yticks([])
        for sp in axp.spines.values():
            sp.set_visible(False)
        if k == 0:
            axp.text(-0.055, 1.26, 'b', transform=axp.transAxes, fontsize=11.5, fontweight='bold', va='bottom')
            axp.text(0.02, 1.26, 'Temporal small multiples (fixed layout; top 40 fractional ties per period; 2026 snapshot marked)',
                     transform=axp.transAxes, fontsize=7.5, fontweight='bold', va='bottom')
        if k == 3:
            axp.text(0.98, 0.02, 'snapshot', transform=axp.transAxes, fontsize=5.4, color=C['vermil'],
                     ha='right', va='bottom', style='italic')

    # panel c: community intellectual profiles
    axc = fig.add_subplot(gs[2])
    profs = res['community_profile']['communities']
    ncom = len(profs)
    # region descriptors derived from members (top fractional-paper countries)
    eu_set = {'Germany', 'Italy', 'Spain', 'France', 'Switzerland', 'Netherlands', 'Sweden', 'Norway',
              'Denmark', 'Finland', 'Belgium', 'Austria', 'Poland', 'Portugal', 'Ireland', 'Greece',
              'Czechia', 'Czech Republic', 'Hungary', 'Romania', 'Slovenia', 'Croatia', 'Estonia'}
    ap_set = {'China', 'United States', 'United Kingdom', 'Australia', 'Canada', 'Japan', 'South Korea',
              'Singapore', 'New Zealand', 'Taiwan'}
    members = {k: sorted([d for d in net['node_metrics'] if d['community'] == k], key=lambda x: -x['frac_papers'])
               for k in range(1, ncom + 1)}
    def _region(k):
        top = [d['country'] for d in members[k][:6]]
        if sum(c in eu_set for c in top) >= 4:
            return 'Europe-anchored'
        if sum(c in ap_set for c in top) >= 3:
            return 'Asia–Pacific & N. America'
        return 'Mixed'
    heads = ['C%d · %s\n(n=%d)' % (k, _region(k), len(members[k])) for k in range(1, ncom + 1)]
    # select discriminating features
    topics_all = profs[0]['topics']
    tsel = sorted(topics_all, key=lambda x: -max(abs(p['topics'][[q['topic_id'] for q in p['topics']].index(x['topic_id'])]['log2_enrichment']) for p in profs))[:11]
    mods_all = profs[0]['modalities']
    msel = sorted(mods_all, key=lambda x: -max(abs(p['modalities'][[q['modality'] for q in p['modalities']].index(x['modality'])]['log2_enrichment']) for p in profs))[:6]
    reps_all = profs[0]['repos']
    rsel = sorted(reps_all, key=lambda x: -max(abs(p['repos'][[q['repo'] for q in p['repos']].index(x['repo'])]['log2_enrichment']) for p in profs))[:6]
    rows = []
    for t in tsel:
        tid = t['topic_id']
        vals = [next(q['log2_enrichment'] for q in p['topics'] if q['topic_id'] == tid) for p in profs]
        rows.append(('T · ' + TOPIC_SHORT.get(tid, tid), vals, 'T'))
    for m in msel:
        mod = m['modality']
        vals = [next(q['log2_enrichment'] for q in p['modalities'] if q['modality'] == mod) for p in profs]
        rows.append(('M · ' + m['modality_en'], vals, 'M'))
    for rp in rsel:
        nm = rp['repo']
        vals = [next(q['log2_enrichment'] for q in p['repos'] if q['repo'] == nm) for p in profs]
        rows.append(('R · ' + nm, vals, 'R'))
    mat = np.array([r[1] for r in rows])
    cmap = plt.get_cmap('RdBu_r')
    im = axc.imshow(mat, aspect='auto', cmap=cmap, vmin=-2.2, vmax=2.2)
    axc.set_xticks(range(ncom))
    axc.set_xticklabels(heads, fontsize=6.3)
    axc.xaxis.tick_top()
    axc.set_yticks(range(len(rows)))
    axc.set_yticklabels([r[0] for r in rows], fontsize=6.1)
    for i in range(len(rows)):
        for j in range(ncom):
            v = mat[i, j]
            axc.text(j, i, '%+.1f' % v, ha='center', va='center', fontsize=5.6,
                     color='white' if abs(v) > 1.45 else '#1f2937')
    # group separators
    nt, nm, nr = len(tsel), len(msel), len(rsel)
    axc.axhline(nt - 0.5, color='white', lw=2.2)
    axc.axhline(nt + nm - 0.5, color='white', lw=2.2)
    # bracket annotations for groups
    xb = ncom - 0.38
    for y0, y1, lb, col in [(0, nt - 1, 'Content', C['teal']), (nt, nt + nm - 1, 'Modality', C['blue']),
                            (nt + nm, nt + nm + nr - 1, 'Linked repository', C['orange'])]:
        axc.plot([xb, xb + 0.10, xb + 0.10, xb], [y0 - 0.35, y0 - 0.35, y1 + 0.35, y1 + 0.35],
                 color=col, lw=1.0, clip_on=False)
        axc.text(xb + 0.17, (y0 + y1) / 2, lb, rotation=90, va='center', ha='left', fontsize=6.2,
                 color=col, fontweight='bold', clip_on=False)
    axc.set_xlim(-0.5, ncom - 0.5)
    cb = fig.colorbar(im, ax=axc, fraction=0.018, pad=0.13)
    cb.set_label('log2 enrichment vs corpus', fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8)
    axc.set_title('Community intellectual profiles', loc='left', fontsize=8.4, fontweight='bold', pad=38)
    axc.text(-0.265, 1.105, 'c', transform=axc.transAxes, fontsize=11.5, fontweight='bold', va='bottom')
    save(fig, 'F03_collaboration_atlas')


# ---------------- F05 Collaboration adjustment ----------------
def fig_f05(res):
    ca = res['collaboration_adjustment']
    std = pd.DataFrame(ca['observed_standardised'])
    models = ca['models']
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 6.3))
    ax = axes[0, 0]
    ax.plot(std['year'], std['observed_pct'], '-o', color=C['blue'], lw=1.7, ms=3.5, label='Observed (data papers)')
    ax.plot(std['year'], std['standardised_domain_pct'], '-s', color=C['teal'], lw=1.3, ms=2.8,
            label='Standardised (domain)')
    ax.plot(std['year'], std['standardised_domain_modality_pct'], '--^', color=C['orange'], lw=1.2, ms=2.8,
            label='Standardised (domain × modality)')
    ax.scatter([2026], [29.5], facecolor='white', edgecolor=C['blue'], s=24, lw=1.2, zorder=5)
    ax.axvline(2025.5, color='#9aa4b2', ls=':', lw=0.8)
    ax.text(2026.1, 29.5, '2026\nsnapshot\n29.5%', fontsize=5.9, color=C['blue'], va='center')
    ax.set_xlim(2013.5, 2026.8)
    ax.set_ylim(25, 58)
    ax.set_ylabel('International co-authorship (%)')
    ax.set_xticks([2014, 2016, 2018, 2020, 2022, 2024, 2026])
    ax.set_xticklabels(['2014', '2016', '2018', '2020', '2022', '2024', '2026'], rotation=0)
    ax.legend(frameon=False, loc='upper left', handlelength=1.6)
    ax.set_title('Observed vs composition-standardised rate', loc='left', pad=6)
    plabel(ax, 'a', x=-0.11)

    ax = axes[0, 1]
    order = ['M1_year_only', 'M2_domain_modality', 'M3_plus_team', 'M4_plus_first_country',
             'M1_with_2026', 'M3_with_2026']
    labels = {'M1_year_only': 'Year only (2014–25)', 'M2_domain_modality': '+ domain & modality',
              'M3_plus_team': '+ team size', 'M4_plus_first_country': '+ first-author country',
              'M1_with_2026': 'Year only (incl. 2026)', 'M3_with_2026': '+ domain, modality, team\n  (incl. 2026)'}
    mm = {m['model']: m for m in models if m.get('or_year')}
    ys = list(range(len(order)))[::-1]
    for y, key in zip(ys, order):
        m = mm.get(key)
        if not m:
            continue
        col = C['blue'] if '2026' not in key else C['gray']
        ax.errorbar(m['or_year'], y, xerr=[[m['or_year'] - m['ci_lo']], [m['ci_hi'] - m['or_year']]],
                    fmt='o', color=col, ecolor=col, elinewidth=1.1, capsize=2, ms=4.5)
        ax.text(m['ci_hi'] + 0.004, y, '%.3f' % m['or_year'], va='center', fontsize=6.1, color=C['ink'])
    ax.axvline(1.0, color='#6b7280', ls='--', lw=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([labels[k] for k in order], fontsize=6.4)
    ax.set_xlim(0.865, 1.02)
    ax.set_xlabel('Odds ratio per year (95% CI)')
    ax.set_title('Logit trend with composition controls', loc='left', pad=6)
    plabel(ax, 'b', x=-0.24)

    ax = axes[1, 0]
    loo = pd.DataFrame(ca['leave_one_out_first']).sort_values('or_year')
    y = np.arange(len(loo))
    cols = [C['blue']] * len(loo)
    ax.scatter(loo['or_year'], y, color=cols, s=14, zorder=4)
    m1 = mm['M1_year_only']['or_year']
    ax.axvline(m1, color=C['vermil'], ls='--', lw=0.9, zorder=1)
    ax.text(m1 + 0.002, len(loo) - 0.3, 'baseline OR = %.3f' % m1, color=C['vermil'], fontsize=5.9, va='top')
    ax.set_yticks(y)
    ax.set_yticklabels(loo['excluded_first_author_country'], fontsize=5.1)
    ax.set_xlabel('OR per year after excluding one first-author country')
    ax.set_xlim(0.875, 0.995)
    ax.set_title('Leave-one-country-out trend', loc='left', pad=6)
    ax.text(0.98, 0.06, '26 exclusions: OR %.3f–%.3f\nall p < 0.05' % (loo['or_year'].min(), loo['or_year'].max()),
            transform=ax.transAxes, ha='right', va='bottom', fontsize=5.8,
            bbox=dict(boxstyle='round,pad=0.3', fc='#f7f9fc', ec='#d5dbe3'))
    plabel(ax, 'c', x=-0.25)

    ax = axes[1, 1]
    pb = pd.DataFrame(ca['partner_by_year'])
    ax.bar(pb['year'], pb['mean_partners'], color=C['blue_l'], edgecolor=C['blue'], lw=0.5, width=0.68,
           label='Mean partner countries')
    ax.set_ylim(1.4, 2.75)
    ax.set_ylabel('Mean partner countries (bars)', color=C['blue_d'])
    ax2 = ax.twinx()
    ax2.plot(pb['year'], pb['pct_ge4_partners'], '-o', color=C['purple'], lw=1.4, ms=3,
             label='Papers with ≥4 partners (%)')
    ax2.set_ylim(0, 16)
    ax2.set_ylabel('International papers with ≥4 partners (%)', color=C['purple_d'])
    ax2.spines['right'].set_visible(True)
    ax.set_title('Within international papers: partner breadth', loc='left', pad=6)
    ax.text(0.03, 0.96, 'mean partners 1.83 → 2.39 (slope p = 0.56)\nshare with ≥4 partners 4.2% → 12.9%',
            transform=ax.transAxes, va='top', fontsize=5.9,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#d5dbe3', alpha=0.9))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc='upper left', bbox_to_anchor=(0.0, 0.78), fontsize=5.8,
              handlelength=1.2)
    ax.set_xticks(pb['year'])
    ax.set_xticklabels([str(x) for x in pb['year']], rotation=45)
    plabel(ax, 'd', x=-0.11)
    fig.tight_layout(w_pad=2.0, h_pad=1.8)
    save(fig, 'F05_collaboration_adjustment')


# ---------------- F06 Topic evolution & momentum ----------------
def fig_f06(res):
    topics = res['topics_enriched']
    years = list(range(2014, 2026))
    # share matrix
    rows = sorted(topics, key=lambda t: (t['dominant_modality_en'], -t['share_pct']))
    mat = np.array([[t['share_by_year_pct'][str(y)] for y in years] for t in rows], dtype=float)
    mat = mat / mat.sum(axis=0, keepdims=True) * 100.0
    fig = plt.figure(figsize=(7.35, 8.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.52)
    ax = fig.add_subplot(gs[0])
    xs = np.linspace(2014, 2025, 180)
    sm = np.vstack([PchipInterpolator(years, mat[i])(xs).clip(min=0) for i in range(len(rows))])
    bs = np.cumsum(sm, axis=0)
    base = -bs[-1] / 2
    for i, t in enumerate(rows):
        col = MOD_COL.get(t['dominant_modality_en'], C['gray'])
        ax.fill_between(xs, base if i == 0 else base + bs[i - 1], base + bs[i], color=col,
                        alpha=0.92, edgecolor='white', linewidth=0.35)
    # label selected big/stable topics inside bands
    label_ids = [15, 7, 2, 4, 0, 13, 12, 3, 14, 18]
    for tid in label_ids:
        i = next(k for k, t in enumerate(rows) if t['topic_id'] == tid)
        t = rows[i]
        y_lo = base if i == 0 else base + bs[i - 1]
        y_hi = base + bs[i]
        mid = (y_lo + y_hi) / 2
        xpos = 2020.5
        j = np.argmin(abs(xs - xpos))
        h = (y_hi[j] - y_lo[j]) / 2
        if h < 0.55:
            continue
        ax.text(xpos, mid[j], TOPIC_SHORT[tid], ha='center', va='center', fontsize=5.3,
                color='white' if t['dominant_modality_en'] not in ('Geospatial', 'Tabular') else '#1f2937',
                path_effects=[pe.withStroke(linewidth=1.4, foreground='white', alpha=0.65)],
                zorder=5)
    ax.set_xlim(2014, 2025)
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], rotation=45)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_ylabel('Share of topic weight (%)')
    ax.set_title('Topic composition over time (NMF, k=20; complete years 2014–2025; 2026 snapshot excluded)',
                 loc='left', pad=7)
    plabel(ax, 'a', x=-0.055)
    # modality legend
    present = []
    for t in rows:
        m = t['dominant_modality_en']
        if m not in present:
            present.append(m)
    h = [Patch(color=MOD_COL.get(m, C['gray'])) for m in present]
    ax.legend(h, present, frameon=False, ncol=6, fontsize=5.6, loc='upper center',
              bbox_to_anchor=(0.5, -0.18), handlelength=1.0, columnspacing=0.9, handletextpad=0.35)

    # panel b momentum-visibility bubble
    axb = fig.add_subplot(gs[1])
    xs_ = [t['slope_pp_per_year_14_25'] for t in topics]
    ys_ = [t['visibility_percentile'] for t in topics]
    ns_ = [t['recent_annual_count_22_25'] for t in topics]
    axb.axhline(50, color='#9aa4b2', ls='--', lw=0.8, zorder=0)
    axb.axvline(0, color='#9aa4b2', ls='--', lw=0.8, zorder=0)
    axb.axhspan(50, 66, color='#f5f8fc', zorder=0)
    axb.axhspan(34, 50, color='#fbfbfb', zorder=0)
    for t, x, y, n in zip(topics, xs_, ys_, ns_):
        col = MOD_COL.get(t['dominant_modality_en'], C['gray'])
        stable = t['stability_cos_mean'] >= 0.85
        axb.scatter(x, y, s=16 + 95 * math.sqrt(n / max(ns_)), color=col if stable else 'white',
                    edgecolor=col, linewidth=1.2 if not stable else 0.8, alpha=0.86 if stable else 0.95,
                    zorder=4)
    # labels selected topics (all with mean stability >=0.75 plus the two low-stability *not labelled*)
    offs = {
        0: (-7, 7, 'right', 'bottom'), 7: (7, 6, 'left', 'bottom'), 13: (7, 5, 'left', 'bottom'),
        12: (7, 4, 'left', 'bottom'), 19: (7, 4, 'left', 'bottom'), 11: (7, -8, 'left', 'top'),
        10: (-7, -7, 'right', 'top'), 9: (-7, -8, 'right', 'top'), 15: (-7, 9, 'right', 'bottom'),
        1: (-7, -8, 'right', 'top'), 6: (7, -7, 'left', 'top'), 14: (-7, 4, 'right', 'bottom'),
        2: (7, -7, 'left', 'top'), 8: (7, 5, 'left', 'bottom'), 17: (7, -8, 'left', 'top'),
        5: (-6, 6, 'right', 'bottom'), 4: (-7, 5, 'right', 'bottom'), 18: (-6, -8, 'right', 'top'),
        3: (7, 6, 'left', 'bottom'),
    }
    for t, x, y in zip(topics, xs_, ys_):
        tid = t['topic_id']
        if t['stability_cos_mean'] < 0.75:
            continue
        dx, dy, ha, va = offs.get(tid, (4, 3, 'left', 'bottom'))
        axb.annotate(TOPIC_SHORT.get(tid, str(tid)), (x, y), xytext=(dx, dy), textcoords='offset points',
                     fontsize=5.5, ha=ha, va=va, color='#1f2937',
                     path_effects=[pe.withStroke(linewidth=1.8, foreground='white')])
    axb.text(0.015, 0.965, 'Core / contracting share,\nhigher visibility', transform=axb.transAxes,
             fontsize=5.5, va='top', color='#7b8794', style='italic')
    axb.text(0.985, 0.965, 'Expanding share &\nhigher visibility', transform=axb.transAxes,
             fontsize=5.5, va='top', ha='right', color='#7b8794', style='italic')
    axb.set_xlabel('Topic momentum: share change (percentage points per year, 2014–2025)')
    axb.set_ylabel('Citation visibility\n(mean within-domain-year cpy percentile)')
    axb.set_xlim(-1.0, 0.95)
    axb.set_ylim(43.2, 60.2)
    axb.set_title('Topic momentum–visibility map', loc='left', pad=13)
    axb.text(0.5, 1.018, 'open circles = lower NMF stability (cosine < 0.85 across seeds); bubble area ∝ recent annual papers',
             transform=axb.transAxes, fontsize=5.5, ha='center', color='#6b7280')
    plabel(axb, 'b', x=-0.08, y=1.075)
    save(fig, 'F06_topic_evolution_momentum')


# ---------------- F08 AI profile ----------------
def fig_f08(res):
    ai = res['ai_profile']
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 6.9))
    ax = axes[0, 0]
    by = pd.DataFrame(ai['by_year'])
    ax.plot(by['year'], by['strict_pct'], '-o', color=C['blue'], lw=1.7, ms=3.4, label='Strict AI dictionary')
    ax.plot(by['year'], by['broad_pct'], '--s', color=C['teal'], lw=1.3, ms=3.0, label='Broad AI/ML dictionary')
    ax.axvspan(2025.5, 2026.5, color='#eef1f5', zorder=0)
    ax.text(2026.05, 25.5, 'snapshot', fontsize=5.5, color=C['gray'], ha='center')
    ax.set_ylim(0, 28)
    ax.set_xlim(2013.5, 2026.5)
    ax.set_xticks(years := list(range(2014, 2027, 2)))
    ax.set_ylabel('Articles mentioning AI/ML (%)')
    ax.legend(frameon=False, loc='upper left')
    ax.set_title('AI/ML mentions in titles and abstracts', loc='left', pad=6)
    ax.text(0.97, 0.06, 'strict: n=%s (%.1f%%)\nbroad: n=%s (%.1f%%)\noverlap: %s' % (
        f"{ai['strict_n']:,}", ai['strict_pct'], f"{ai['broad_n']:,}", ai['broad_pct'], f"{ai['overlap_n']:,}"),
        transform=ax.transAxes, ha='right', va='bottom', fontsize=5.8,
        bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#d5dbe3', alpha=0.9))
    plabel(ax, 'a', x=-0.11)

    ax = axes[0, 1]
    diffs = sorted(ai['binary_profile'], key=lambda x: x['diff_pp'])
    y = np.arange(len(diffs))
    vals = [d['diff_pp'] for d in diffs]
    xerr = [[d['diff_pp'] - d['ci_lo'] for d in diffs], [d['ci_hi'] - d['diff_pp'] for d in diffs]]
    cols = [C['teal'] if v >= 0 else C['vermil'] for v in vals]
    ax.errorbar(vals, y, xerr=xerr, fmt='none', ecolor='#7b8794', elinewidth=0.9, capsize=1.8, zorder=2)
    ax.scatter(vals, y, color=cols, s=22, zorder=3)
    ax.axvline(0, color='#6b7280', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([d['label'] for d in diffs], fontsize=6.3)
    for i, d in enumerate(diffs):
        off = 1.2 if d['diff_pp'] >= 0 else -1.2
        ax.text(d['diff_pp'] + off, i, '%+.1f' % d['diff_pp'], va='center',
                ha='left' if d['diff_pp'] >= 0 else 'right', fontsize=5.8, color=C['ink'])
    ax.set_xlim(-13, 29)
    ax.set_xlabel('AI minus non-AI papers (percentage points, 95% CI)')
    ax.set_title('Profile of strictly AI-related data papers', loc='left', pad=6)
    plabel(ax, 'b', x=-0.30)

    ax = axes[1, 0]
    # combine top enriched & depleted topics/modalities
    items = []
    for x in ai['topic_enrichment'][:4]:
        items.append((x['label_en'], x['log2_enrichment'], 'Topic'))
    for x in ai['modality_enrichment'][:3]:
        if x['modality_en'] not in ('Video',):
            items.append(('Modality: ' + x['modality_en'], x['log2_enrichment'], 'Modality'))
    for x in ai['topic_enrichment'][-2:]:
        items.append((x['label_en'], x['log2_enrichment'], 'Topic'))
    for x in ai['modality_enrichment'][-2:]:
        items.append(('Modality: ' + x['modality_en'], x['log2_enrichment'], 'Modality'))
    # dedupe and sort
    seen = set(); items2 = []
    for nm, v, kind in items:
        if nm in seen:
            continue
        seen.add(nm); items2.append((nm, v, kind))
    items2 = sorted(items2, key=lambda x: x[1])
    y = np.arange(len(items2))
    vals = [x[1] for x in items2]
    cols = [C['teal'] if x[2] == 'Topic' else C['orange'] for x in items2]
    ax.barh(y, vals, color=cols, height=0.66, alpha=0.9)
    ax.axvline(0, color='#6b7280', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in items2], fontsize=5.9)
    for i, v in enumerate(vals):
        ax.text(v + (0.12 if v >= 0 else -0.12), i, '%+.1f' % v, va='center',
                ha='left' if v >= 0 else 'right', fontsize=5.6)
    ax.set_xlim(-5.2, 3.6)
    ax.set_xlabel('log2 enrichment in AI-related papers')
    ax.set_title('What AI-related papers contain', loc='left', pad=6)
    handles = [Patch(color=C['teal'], label='NMF topic'), Patch(color=C['orange'], label='Data modality')]
    ax.legend(handles=handles, frameon=False, loc='lower right', fontsize=5.8)
    plabel(ax, 'c', x=-0.42)

    ax = axes[1, 1]
    mods = ai['ai_citation_models']
    labs = {'strict_AI': 'Strict AI only', 'broad_AI': 'Broad AI only',
            'both_strict_and_broad': 'Mutually adjusted'}
    ys = []
    xs = []
    lo = []
    hi = []
    names = []
    colors = []
    order_m = ['strict_AI', 'broad_AI', 'both_strict_and_broad', 'both_strict_and_broad']
    ord_terms = ['is_ai_strict', 'is_ai_ml', 'is_ai_strict', 'is_ai_ml']
    for m, term in zip(order_m, ord_terms):
        rec = next(x for x in mods if x['model'] == m and x['term'] == term)
        ys.append(len(ys))
        xs.append(rec['pct_change'])
        lo.append(rec['pct_change'] - rec['pct_lo'])
        hi.append(rec['pct_hi'] - rec['pct_change'])
        nm = {'strict_AI': 'Strict AI', 'broad_AI': 'Broad AI/ML'}.get(m, 'Strict AI' if term == 'is_ai_strict' else 'Broad AI/ML')
        names.append(nm + ('\n(adjusted for broad AI)' if m == 'both_strict_and_broad' and term == 'is_ai_strict' else
                           '\n(adjusted for strict AI)' if m == 'both_strict_and_broad' else ''))
        colors.append(C['blue'] if term == 'is_ai_strict' else C['teal'])
    y = np.arange(len(xs))[::-1]
    ax.errorbar(xs, y, xerr=[lo, hi], fmt='none', ecolor='#7b8794', elinewidth=1.0, capsize=2.2)
    ax.scatter(xs, y, s=38, color=colors, zorder=3)
    for xi, yi in zip(xs, y):
        ax.text(xi + 2.0, yi, '%+.1f%%' % xi, va='center', fontsize=6.2)
    ax.axvline(0, color='#6b7280', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=6.0)
    ax.set_ylim(-0.65, 3.55)
    ax.set_xlim(0, 66)
    _ncit = res['ai_profile']['ai_citation_models'][0]['n']
    ax.set_xlabel('Adjusted difference in 1+cpy (%%)\nOLS log1p(cpy), n=%s; full controls; 95%% CI (HC3)' % format(_ncit, ','),
                  fontsize=6.4)
    ax.set_title('Adjusted citation association', loc='left', pad=6)
    plabel(ax, 'd', x=-0.18)
    fig.tight_layout(w_pad=1.8, h_pad=2.0)
    save(fig, 'F08_ai_computational_profile')


# ---------------- F09 Repository ecology ----------------
def fig_f09(res):
    inf = res['infrastructure']
    repo_cols = inf['repo_cols']
    heat = [d for d in inf['repo_domain_heat']][:10]
    fig = plt.figure(figsize=(7.35, 7.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0], hspace=0.42, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    doms = [d['domain'] for d in heat]
    reps = list(repo_cols.keys())
    mat = np.array([[next(x for x in heat if x['domain'] == dom)[c + '_log2enr'] for c in reps] for dom in doms], dtype=float)
    im = ax.imshow(mat, aspect='auto', cmap='RdBu_r', vmin=-3.2, vmax=3.2)
    ax.set_yticks(range(len(doms)))
    ax.set_yticklabels([DOMAIN_EN.get(d, d) + '  (n=%s)' % f"{next(x['n'] for x in heat if x['domain']==d):,}" for d in doms],
                       fontsize=6.2)
    ax.set_xticks(range(len(reps)))
    ax.set_xticklabels([repo_cols[c] for c in reps], rotation=35, ha='right', fontsize=6.2)
    for i in range(len(doms)):
        for j in range(len(reps)):
            v = mat[i, j]
            ax.text(j, i, '%+.1f' % v, ha='center', va='center', fontsize=5.1,
                    color='white' if abs(v) > 2.2 else '#1f2937')
    ax.set_title('Linked-repository ecology: domain × platform enrichment', loc='left', pad=28)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.012)
    cb.set_label('log2 enrichment vs corpus', fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8)
    ax.text(-0.048, 1.105, 'a', transform=ax.transAxes, fontsize=11.5, fontweight='bold')
    # mark generic vs specialised in labels? append symbols in column labels
    generic_labels = {'Figshare', 'Zenodo', 'Dryad', 'OSF', 'Dataverse', 'Mendeley Data'}
    xt = [repo_cols[c] + (' ◇' if repo_cols[c] in generic_labels else ' ◆') for c in reps]
    ax.set_xticklabels(xt, rotation=35, ha='right', fontsize=6.2)
    ax.text(0.99, 1.08, '◇ generic repository   ◆ domain-specialised or code platform', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=5.7, color='#4b5563')

    ax = fig.add_subplot(gs[1, 0])
    tr = pd.DataFrame(inf['repo_transition'])
    ax.plot(tr['year'], tr['any_data_repo_pct'], '-o', color=C['blue'], lw=1.5, ms=2.8, label='Any data repository')
    ax.plot(tr['year'], tr['github_pct'], '-s', color=C['orange'], lw=1.4, ms=2.6, label='GitHub/GitLab (code)')
    ax.bar(tr['year'], tr['multi_host_pct'], color=C['teal_l'], edgecolor=C['teal'], lw=0.4, width=0.65,
           label='≥2 linked hosts')
    ax.axvspan(2025.5, 2026.5, color='#eef1f5', zorder=0)
    ax.set_ylim(0, 78)
    ax.set_xticks(tr['year'])
    ax.set_xticklabels([str(y) for y in tr['year']], rotation=45)
    ax.set_ylabel('Articles (%)')
    ax.legend(frameon=False, loc='upper left', fontsize=5.7, handlelength=1.3)
    ax.set_title('Linked data & code platforms over time', loc='left', pad=6)
    plabel(ax, 'b', x=-0.17)

    ax = fig.add_subplot(gs[1, 1])
    ax.stackplot(tr['year'], tr['generic_share_pct'], tr['specialised_share_pct'],
                 colors=[C['orange_l'], C['blue_l']], edgecolor='white', linewidth=0.4,
                 labels=['Generic repositories', 'Domain-specialised repositories'])
    ax.set_ylim(0, 100)
    ax.set_xlim(2014, 2026)
    ax.set_xticks([2014, 2017, 2020, 2023, 2026])
    ax.set_ylabel('Share of linked data-repository mentions (%)')
    ax.legend(frameon=False, loc='lower left', fontsize=5.8, handlelength=1.2)
    ax.text(2014.4, 88, 'specialised 83% (2014)', fontsize=5.5, color=C['blue_d'])
    ax.text(2025.8, 68, 'generic 76% (2026)', fontsize=5.5, color=C['orange_d'], ha='right')
    ax.set_title('Shift from specialised to generic hosts', loc='left', pad=6)
    plabel(ax, 'c', x=-0.27, y=1.075)
    fig.subplots_adjust(top=0.91)
    save(fig, 'F09_repository_ecology')


# ---------------- F10 Structured fields ----------------
def fig_f10(res):
    inf = res['infrastructure']
    fig = plt.figure(figsize=(7.35, 7.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], hspace=0.42, wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    cf = inf['contrast_sections_fields']
    ys = np.arange(len(cf))[::-1]
    cols = [C['blue_l'] if x['kind'] == 'Template section' else C['orange'] for x in cf]
    ax.barh(ys, [x['pct'] for x in cf], color=cols, height=0.68, edgecolor='white')
    for y, x in zip(ys, cf):
        ax.text(x['pct'] + 1.5, y, '%.1f%%' % x['pct'], va='center', fontsize=6.2)
    ax.set_yticks(ys)
    ax.set_yticklabels([x['item'] for x in cf], fontsize=6.4)
    ax.set_xlim(0, 114)
    ax.set_xlabel('Articles with section / field (%)')
    ax.set_title('Template completeness vs structured fields', loc='left', pad=6)
    ax.axhline(4.5, color='#cbd5e1', lw=0.7, ls=':')
    hleg = [Patch(color=C['blue_l'], label='Template section'), Patch(color=C['orange'], label='Structured field')]
    ax.legend(handles=hleg, frameon=False, loc='lower right', fontsize=5.9, handlelength=1.1)
    plabel(ax, 'a', x=-0.23)

    # panel b UpSet custom with subgrid
    sub = gs[0, 1].subgridspec(2, 1, height_ratios=[2.3, 1.35], hspace=0.06)
    axb = fig.add_subplot(sub[0])
    axm = fig.add_subplot(sub[1])
    combos = inf['upset_combos']
    combos = [c for c in combos if c['combo'] != 'none'] + [c for c in combos if c['combo'] == 'none']
    cols_ = ['rows_estimate', 'features_estimate', 'size_mb']
    labels_ = ['Rows', 'Features', 'Volume']
    x = np.arange(len(combos))
    vals = [c['n'] for c in combos]
    colors_ = [C['orange'] if c['combo'] != 'none' else '#b8c0cc' for c in combos]
    axb.bar(x, vals, color=colors_, width=0.68)
    axb.set_xticks([])
    axb.set_ylabel('Articles')
    axb.set_title('Scale-field reporting combinations (UpSet)', loc='left', pad=6)
    for xi, v, c in zip(x, vals, combos):
        axb.text(xi, v + max(vals) * 0.015, f"{v:,}" + (f"\n({c['pct']:.1f}%)" if v >= 200 else ''),
                 ha='center', va='bottom', fontsize=5.0 if v >= 200 else 4.8)
    axb.set_ylim(0, max(vals) * 1.20)
    axb.set_title('Scale-field reporting combinations (UpSet)', loc='left', pad=6)
    plabel(axb, 'b', x=-0.17)
    axm.set_xlim(-0.5, len(combos) - 0.5)
    axm.set_ylim(-0.6, 2.6)
    for i in range(3):
        axm.axhline(2 - i, color='#e2e8f0', lw=0.5, zorder=0)
    for xi, c in enumerate(combos):
        active = []
        for i, col in enumerate(cols_):
            yy = 2 - i
            if c[['rows', 'features', 'size'][i]] == 1 and c['combo'] != 'none':
                axm.scatter(xi, yy, s=18, color='#2b3a4a', zorder=3)
                active.append(yy)
            else:
                axm.scatter(xi, yy, s=16, facecolor='white', edgecolor='#b6c0cc', lw=0.7, zorder=2)
        if len(active) > 1:
            axm.plot([xi, xi], [min(active), max(active)], color='#2b3a4a', lw=1.0, zorder=2)
    axm.set_yticks([2, 1, 0])
    axm.set_yticklabels(labels_, fontsize=5.9)
    short_combo = {'rows_estimate': 'R', 'rows_estimate+features_estimate': 'R+F', 'features_estimate': 'F',
                   'rows_estimate+size_mb': 'R+V', 'rows_estimate+features_estimate+size_mb': 'R+F+V',
                   'size_mb': 'V', 'features_estimate+size_mb': 'F+V', 'none': 'None'}
    axm.set_xticks(x)
    axm.set_xticklabels([short_combo.get(c['combo'], c['combo']) for c in combos], fontsize=5.8)
    _nft = sum(c['n'] for c in combos)
    axm.text(0.99, -0.75, 'R = records/observations · F = features · V = volume (n=%s full-text data papers)' % format(_nft, ','),
             transform=axm.transAxes, ha='right', va='top', fontsize=5.2, color='#4b5563')
    for sp in ['top', 'right', 'left', 'bottom']:
        axm.spines[sp].set_visible(False)
    axm.tick_params(axis='y', length=0)

    ax = fig.add_subplot(gs[1, :])
    df_ = inf['domain_field']
    cols_ = [('rows_estimate_pct', 'Rows'), ('features_estimate_pct', 'Features'),
             ('size_mb_pct', 'Volume'), ('any_scale_pct', 'Any scale field')]
    mat = np.array([[d[c] for c, _ in cols_] for d in df_], dtype=float)
    im = ax.imshow(mat, aspect='auto', cmap='YlGnBu', vmin=0, vmax=100)
    ax.set_yticks(range(len(df_)))
    ax.set_yticklabels([DOMAIN_EN.get(d['domain'], d['domain']) + '  (n=%s)' % f"{d['n']:,}" for d in df_], fontsize=6.0)
    ax.set_xticks(range(len(cols_)))
    ax.set_xticklabels([n for _, n in cols_], fontsize=6.5)
    for i in range(len(df_)):
        for j in range(len(cols_)):
            v = mat[i, j]
            ax.text(j, i, '%.1f' % v, ha='center', va='center', fontsize=5.4,
                    color='white' if v > 62 else '#1f2937')
    ax.set_title('Reporting rate of structured scale fields by research domain (% of full-text papers)', loc='left', pad=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015)
    cb.set_label('% of papers', fontsize=6.0)
    cb.ax.tick_params(labelsize=5.6)
    ax.text(-0.05, 1.075, 'c', transform=ax.transAxes, fontsize=11.5, fontweight='bold')
    fig.subplots_adjust(top=0.92)
    save(fig, 'F10_structured_field_reporting')


# ---------------- F11 Citation accrual ----------------
def fig_f11(res):
    cit = res['citation_accrual']
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.1))
    ax = axes[0]
    cols = {2014: '#4a1486', 2016: '#6a3d9a', 2018: '#8c6bb1', 2020: '#9ebcda', 2022: '#41b6c4'}
    for c in cit['cohort_curves']:
        cur = c['curve']
        xs = [x['lag'] for x in cur]
        ys = [x['mean_cum'] for x in cur]
        ax.plot(xs, ys, '-o', lw=1.3, ms=2.8, color=cols.get(c['cohort'], C['gray']),
                label='%d (n=%s)' % (c['cohort'], f"{c['n']:,}"))
    ax.set_xlabel('Years since publication')
    ax.set_ylabel('Mean cumulative citations per paper')
    ax.set_xticks(range(1, 9))
    ax.set_ylim(0, 150)
    ax.legend(frameon=False, loc='upper left', title='Cohort', title_fontsize=5.8, fontsize=5.7, handlelength=1.2)
    ax.set_title('Citation accrual including zero-cited papers', loc='left', pad=6)
    plabel(ax, 'a', x=-0.13)

    ax = axes[1]
    un = pd.DataFrame(cit['unconditional_accumulation'])
    ax.plot(un['lag_years'], un['pct_with_any'], '-o', color=C['teal'], lw=1.5, ms=3.0,
            label='% of papers with ≥1 citation')
    ax.set_ylim(40, 105)
    ax.set_xlabel('Years since publication')
    ax.set_ylabel('Papers with ≥1 citation (%)', color=C['teal_d'])
    ax.set_xticks(range(1, 9))
    ax2 = ax.twinx()
    # conditional share from paper_analysis
    pa = json.load(open(os.path.join(PROC, 'paper_analysis.json'), encoding='utf-8'))
    acc = pd.DataFrame(pa['citation_accumulation'])
    ax2.plot(acc['lag_years'], acc['cum_share_pct'], '--s', color=C['purple'], lw=1.3, ms=2.8,
             label='Cited-only: share of all citations (%)')
    ax2.set_ylim(0, 105)
    ax2.set_ylabel('Share of total citations (%)', color=C['purple_d'])
    ax2.spines['right'].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc='lower right', fontsize=5.6, handlelength=1.3)
    ax.set_title('Unconditional vs cited-only view', loc='left', pad=6)
    plabel(ax, 'b', x=-0.13)
    fig.tight_layout(w_pad=2.0)
    save(fig, 'F11_citation_accrual')


# ---------------- GA ----------------
def fig_ga(res):
    fig, ax = plt.subplots(figsize=(7.35, 4.35))
    ax.set_xlim(0, 100); ax.set_ylim(0, 64)
    ax.axis('off')
    def box(x0, y0, x1, y1, fc, ec, lw=0.9, r=1.6, alpha=0.95, z=2):
        p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=%.1f' % r,
                           facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=z)
        ax.add_patch(p)
    def arrow(x0, y0, x1, y1, col, lw=1.2):
        arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=10, color=col, lw=lw,
                              zorder=1, shrinkA=0, shrinkB=0)
        ax.add_patch(arr)
    ax.text(50, 61.0, 'The evolving ecosystem of data papers', ha='center', va='center', fontsize=13.5,
            fontweight='bold', color='#17365d')
    ax.text(50, 56.2, 'content, collaboration and infrastructure co-evolve with citation-based visibility',
            ha='center', va='center', fontsize=6.8, color='#4b5563')
    # center
    box(39.5, 22.0, 60.5, 38.0, '#f8fafc', '#2c3e50', lw=1.1, r=2.0)
    ax.text(50, 33.3, 'Data paper', ha='center', va='center', fontsize=11.2, fontweight='bold', color='#1f2937')
    ax.text(50, 27.4, 'dataset + documentation\n+ validation + usage context', ha='center', va='center',
            fontsize=6.4, color='#4b5563', linespacing=1.45)
    # left three layers
    layers = [
        (43.0, '1  Knowledge', 'Topics · data modalities · AI terms', C['teal'], '#e7f6f1', 31.0),
        (26.0, '2  Collaboration', 'Countries · communities · teams', C['blue'], '#e8f1fa', 31.5),
        (9.0, '3  Infrastructure', 'Sections · repositories · code', C['orange'], '#fdf3df', 27.5),
    ]
    for y0, title, sub, col, fc, ty in layers:
        box(3, y0, 30.5, y0 + 11.0, fc, col, lw=1.0, r=1.7)
        ax.text(5.2, y0 + 7.6, title, fontsize=8.2, fontweight='bold', color=col, va='center')
        ax.text(5.2, y0 + 3.4, sub, fontsize=6.0, color='#374151', va='center')
        arrow(30.5, y0 + 5.5, 39.5, ty, col, lw=1.1)
    # right visibility
    box(69.5, 20.5, 96.5, 40.0, '#f6eef4', C['purple'], lw=1.1, r=1.9)
    ax.text(83, 36.4, '4  Citation-based\nvisibility', ha='center', va='center', fontsize=8.3, fontweight='bold',
            color=C['purple_d'], linespacing=1.2)
    xx = np.linspace(0, 1, 60)
    for k, (a, col) in enumerate([(0.5, '#b07aa1'), (0.85, C['purple']), (1.25, '#6a3d8f')]):
        ax.plot(72.5 + xx * 21, 24.8 + a * 7.8 * (1 - np.exp(-3.0 * xx)) / (1 - np.exp(-3.0)) * (1 - 0.35 * xx),
                color=col, lw=1.1, alpha=0.85, zorder=4)
    ax.text(83, 22.6, 'slow, concentrated, long-tailed', ha='center', va='center', fontsize=5.5, color='#5b4a63', style='italic')
    arrow(60.5, 30.0, 69.5, 30.0, C['purple'], lw=1.4)
    ax.text(50, 2.5, 'Scientific Data 2014–2026  ·  9,398 research articles  ·  descriptive framework, not causal claims',
            ha='center', va='center', fontsize=6.0, color='#6b7280')
    save(fig, 'F12_graphical_abstract')


def main():
    style()
    os.makedirs(FIG, exist_ok=True)
    res = load()
    fig_f03(res)
    fig_f05(res)
    fig_f06(res)
    fig_f08(res)
    fig_f09(res)
    fig_f10(res)
    fig_f11(res)
    fig_ga(res)


if __name__ == '__main__':
    main()
