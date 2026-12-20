# -*- coding: utf-8 -*-
"""论文素材扩展分析（v2）：合作网络增强、国际合作构成校正、主题稳定性与动量、
严格 AI 画像、仓库生态、结构化字段报告与含零引用轨迹。
运行环境：Python 3.12。输出：data/processed/eco_analysis.json 及多个 tidy CSV / GraphML。
"""
import os
import re
import json
import math
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import networkx as nx

from paper_analysis import load_data, bh_adjust, f2, SNAP_YEAR, YEARS, RNG, norm_suffix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, 'data', 'processed')
OUT = os.path.join(ROOT, 'outputs')
EXT = os.path.join(ROOT, 'data', 'external')

# 按最终数据论文语料（9,281 篇）的 NMF 主题 top terms 校准；语料或模型变化后需以 top terms 复核
CANON_LABELS = {
    0: 'Chromosome-scale genome assembly',
    1: 'Imaging, detection & deep learning',
    2: 'Land cover, crops & spatial mapping',
    3: 'RNA-seq & gene expression',
    4: 'Urban & population systems',
    5: 'Neuroimaging (MRI/fMRI)',
    6: 'Metagenomes & MAGs',
    7: 'Clinical cohorts & cancer',
    8: 'Materials, chemistry & molecular ML',
    9: 'COVID-19 & public health',
    10: 'Telomere-to-telomere assemblies',
    11: 'Biodiversity & species traits',
    12: 'Language models & text corpora',
    13: 'Energy, emissions & urban systems',
    14: 'Climate projections & precipitation',
    15: 'Ocean, water & long-term observations',
    16: 'Motion capture, gait & wearables',
    17: 'Single-cell biology',
    18: 'EEG, cognition & BCI',
    19: 'Data sharing, FAIR & meta-research',
}

MOD_SHORT = {
    '基因组/组学': 'Genomics', '地理空间/遥感': 'Geospatial', '多模态': 'Multimodal',
    '图像/影像': 'Imaging', '表格/结构化': 'Tabular', '时间序列/传感器': 'Time series',
    '文本/自然语言': 'Text/NLP', '临床/电子病历': 'Clinical/EHR', '分子/化学结构': 'Molecular',
    '网络/图': 'Network', '音频/语音': 'Audio', '视频': 'Video', '仿真/合成': 'Simulation',
}

REPO_COLS = {
    'repo_figshare': 'Figshare', 'repo_zenodo': 'Zenodo', 'repo_ncbi': 'NCBI/SRA',
    'repo_ebi': 'EBI/PRIDE', 'repo_dryad': 'Dryad', 'repo_dataverse': 'Dataverse',
    'repo_osf': 'OSF', 'repo_pangaea': 'PANGAEA', 'repo_mendeley_data': 'Mendeley Data',
    'repo_noaa_nasa': 'NOAA/NASA', 'repo_usgs': 'USGS', 'repo_gbif': 'GBIF',
    'repo_dandi': 'DANDI', 'repo_physionet': 'PhysioNet', 'repo_openneuro': 'OpenNeuro',
    'repo_github': 'GitHub', 'repo_gitlab': 'GitLab', 'repo_huggingface': 'HuggingFace',
    'repo_kaggle': 'Kaggle', 'repo_supplementary': 'Supplementary only',
}


def f3(x, nd=3):
    return f2(x, nd)


def jclean(o):
    if isinstance(o, dict):
        return {str(k): jclean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jclean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def strip_cn(s):
    return re.sub(r'[^a-z0-9]', '', str(s or '').lower())


# ---------------- 1. 合作网络 ----------------
def run_network(df, periods):
    part = Counter()
    country_list = df['country_list']
    for cl in country_list:
        for c in cl:
            part[c] += 1
    nodes = sorted([c for c, n in part.items() if n >= 25])
    node_set = set(nodes)
    full_cnt = Counter()
    frac_cnt = Counter()
    raw_edges = Counter()
    frac_edges = Counter()
    # paper-country association table
    assoc_rows = []
    for i, cl in enumerate(country_list):
        cl = [c for c in cl if c]
        if not cl:
            continue
        k = len(cl)
        row = df.iloc[i]
        for c in cl:
            if c in node_set:
                full_cnt[c] += 1
                frac_cnt[c] += 1.0 / k
        cl_sorted = sorted(set(cl))
        if len(cl_sorted) >= 2:
            w_pair = 1.0 / (len(cl_sorted) * (len(cl_sorted) - 1) / 2.0)
            for a, b in combinations(cl_sorted, 2):
                raw_edges[(a, b)] += 1
                frac_edges[(a, b)] += w_pair
        assoc_rows.append({'doi_suffix': row.get('doi_suffix', ''), 'year': int(row['year']),
                           'countries': '; '.join(cl_sorted), 'n_countries': k,
                           'first_author_country': row.get('first_country', ''),
                           'domain': row.get('domain', ''), 'primary_modality': row.get('primary_modality', ''),
                           'n_authors': int(row.get('n_authors') or 0),
                           'cited_by_count': row.get('cited_by_count', np.nan),
                           'cites_per_year': row.get('cites_per_year', np.nan)})
    pd.DataFrame(assoc_rows).to_csv(os.path.join(PROC, 'eco_country_paper_assoc.csv'), index=False, encoding='utf-8-sig')

    edge_rows = []
    for (a, b), w in raw_edges.items():
        if w >= 5 and a in node_set and b in node_set:
            wf = frac_edges[(a, b)]
            assoc = wf / max(frac_cnt[a] * frac_cnt[b], 1e-12)
            edge_rows.append({'source': a, 'target': b, 'weight_full': int(w), 'weight_frac': round(wf, 6),
                              'association': round(assoc, 8)})
    edf = pd.DataFrame(edge_rows).sort_values('weight_full', ascending=False)
    edf.to_csv(os.path.join(PROC, 'eco_country_edges.csv'), index=False, encoding='utf-8-sig')

    G = nx.Graph()
    for c in nodes:
        G.add_node(c, full=full_cnt[c], frac=frac_cnt[c])
    for r in edge_rows:
        G.add_edge(r['source'], r['target'], weight=r['weight_frac'], weight_full=r['weight_full'],
                   association=r['association'])

    # layout on full network (fixed for temporal small multiples)
    pos = nx.spring_layout(G, weight='weight', seed=7, k=1.35 / math.sqrt(len(nodes)), iterations=300)
    pos = {c: (float(x), float(y)) for c, (x, y) in pos.items()}

    # community detection: Leiden unavailable backend -> Louvain fixed seed + greedy comparison
    part_louvain = nx.community.louvain_communities(G, weight='weight', resolution=1.0, seed=RNG)
    communities = [sorted(list(c)) for c in part_louvain]
    communities.sort(key=lambda x: (-len(x), -sum(frac_cnt[c] for c in x)))
    comm_map = {c: i + 1 for i, cm in enumerate(communities) for c in cm}
    part_greedy = nx.community.greedy_modularity_communities(G, weight='weight')
    greedy_comm = [sorted(list(c)) for c in part_greedy]
    greedy_comm.sort(key=lambda x: -len(x))

    # sensitivity: seeds and resolutions
    seed_parts = []
    for seed in range(10):
        p = nx.community.louvain_communities(G, weight='weight', resolution=1.0, seed=seed)
        seed_parts.append({c: i for i, cm in enumerate(p) for c in cm})
    base_order = sorted(nodes)
    base_vec = [comm_map[c] for c in base_order]
    aris = [adjusted_rand_score(base_vec, [sp[c] for c in base_order]) for sp in seed_parts]
    nmis = [normalized_mutual_info_score(base_vec, [sp[c] for c in base_order]) for sp in seed_parts]
    res_sens = []
    for res in [0.6, 0.8, 1.0, 1.2, 1.5]:
        p = nx.community.louvain_communities(G, weight='weight', resolution=res, seed=RNG)
        res_sens.append({'resolution': res, 'n_communities': len(p),
                         'sizes': sorted([len(x) for x in p], reverse=True),
                         'modularity': round(nx.community.modularity(G, p, weight='weight'), 4)})
    mod_val = round(nx.community.modularity(G, part_louvain, weight='weight'), 4)

    # node metrics
    node_metrics = []
    for c in nodes:
        nbrs = list(G.neighbors(c))
        wlist = np.array([G[c][n]['weight'] for n in nbrs], dtype=float)
        wsum = wlist.sum()
        p = wlist / wsum if wsum > 0 else np.array([])
        eff = float(np.exp(-(p * np.log(p + 1e-15)).sum())) if len(p) else 0
        node_metrics.append({
            'country': c, 'community': comm_map[c],
            'full_papers': int(full_cnt[c]), 'frac_papers': round(frac_cnt[c], 3),
            'degree': len(nbrs), 'weighted_degree_frac': round(wsum, 3),
            'effective_partners': round(eff, 2),
            'betweenness': round(nx.betweenness_centrality(G, weight='weight', normalized=True).get(c, 0), 5),
            'k_core': nx.core_number(G).get(c, 0),
            'x': round(pos[c][0], 5), 'y': round(pos[c][1], 5),
        })
    ndf = pd.DataFrame(node_metrics).sort_values('frac_papers', ascending=False)
    ndf.to_csv(os.path.join(PROC, 'eco_country_network_metrics.csv'), index=False, encoding='utf-8-sig')

    # GraphML / GEXF
    Gout = G.copy()
    for c in Gout.nodes:
        Gout.nodes[c]['full_papers'] = int(full_cnt[c])
        Gout.nodes[c]['frac_papers'] = float(frac_cnt[c])
        Gout.nodes[c]['community'] = int(comm_map[c])
        Gout.nodes[c]['x'] = float(pos[c][0])
        Gout.nodes[c]['y'] = float(pos[c][1])
    nx.write_graphml(Gout, os.path.join(PROC, 'eco_country_network.graphml'))
    nx.write_gexf(Gout, os.path.join(PROC, 'eco_country_network.gexf'))

    # temporal slices
    period_stats = []
    period_edge_sets = {}
    for label, ys in periods:
        sub = df[df['year'].isin(ys)]
        p_full = Counter()
        p_frac = Counter()
        p_raw = Counter()
        p_frac_e = Counter()
        n_papers = 0
        intl = []
        nc = []
        for cl in sub['country_list']:
            cl = sorted(set([c for c in cl if c]))
            if not cl:
                continue
            n_papers += 1
            k = len(cl)
            nc.append(k)
            intl.append(1 if k >= 2 else 0)
            for c in cl:
                if c in node_set:
                    p_full[c] += 1
                    p_frac[c] += 1.0 / k
            if k >= 2:
                wpair = 1.0 / (k * (k - 1) / 2.0)
                for a, b in combinations(cl, 2):
                    p_raw[(a, b)] += 1
                    p_frac_e[(a, b)] += wpair
        thr = 3
        eset = {e for e, w in p_raw.items() if w >= thr and e[0] in node_set and e[1] in node_set}
        period_edge_sets[label] = eset
        active = [c for c in nodes if p_full[c] > 0]
        Gp = nx.Graph()
        for c in active:
            Gp.add_node(c, frac=p_frac[c], full=p_full[c])
        for (a, b) in eset:
            Gp.add_edge(a, b, weight=p_frac_e[(a, b)], weight_full=p_raw[(a, b)])
        dens = (len(eset) / (len(active) * (len(active) - 1) / 2.0)) if len(active) > 1 else None
        comm_p = None
        if Gp.number_of_edges() >= 3:
            try:
                p = nx.community.louvain_communities(Gp, weight='weight', resolution=1.0, seed=RNG)
                comm_p = {c: i for i, cm in enumerate(p) for c in cm}
            except Exception:
                comm_p = None
        ari_full = None
        if comm_p is not None:
            common = [c for c in active if c in comm_map and c in comm_p]
            if len(common) > 2:
                ari_full = round(adjusted_rand_score([comm_map[c] for c in common],
                                                    [comm_p[c] for c in common]), 3)
        # top period edges counted
        period_nodes = {c: round(p_frac[c], 3) for c in active}
        period_edges = [{'source': a, 'target': b, 'weight_full': int(p_raw[(a, b)]),
                         'weight_frac': round(p_frac_e[(a, b)], 5)} for (a, b) in eset]
        period_stats.append({
            'period': label, 'years': ys, 'n_papers': n_papers, 'n_active_nodes': len(active),
            'edge_threshold': thr, 'n_edges': len(eset), 'density': round(dens, 4) if dens else None,
            'mean_countries_per_paper': f2(np.mean(nc), 2) if nc else None,
            'international_pct': f2(100 * np.mean(intl), 1) if intl else None,
            'n_communities': len(set(comm_p.values())) if comm_p else None,
            'ari_vs_full_community': ari_full,
            'nodes': period_nodes, 'edges': period_edges,
        })
    # edge turnover
    order = [p[0] for p in periods]
    turnover = []
    for a, b in zip(order[:-1], order[1:]):
        A, B = period_edge_sets[a], period_edge_sets[b]
        inter = A & B
        turnover.append({'from': a, 'to': b, 'n_from': len(A), 'n_to': len(B),
                         'persistent': len(inter), 'new': len(B - A), 'disappeared': len(A - B),
                         'jaccard': round(len(inter) / max(len(A | B), 1), 3)})

    # centroids / map coords
    centroids = compute_centroids(nodes)
    pd.DataFrame([{'country': c, **centroids[c]} for c in nodes]).to_csv(
        os.path.join(PROC, 'eco_country_centroids.csv'), index=False, encoding='utf-8-sig')
    coords = {c: {'lon': centroids[c]['lon'], 'lat': centroids[c]['lat']} for c in nodes}

    res = {
        'n_nodes': len(nodes), 'n_edges': len(edf), 'density': round(nx.density(G), 4),
        'modularity': mod_val, 'n_communities': len(communities),
        'communities': [{'id': i + 1, 'size': len(cm), 'members': cm,
                         'frac_sum': round(sum(frac_cnt[c] for c in cm), 1)} for i, cm in enumerate(communities)],
        'community_map': comm_map, 'greedy_communities': greedy_comm,
        'seed_stability': {'n_seeds': 10, 'ari_mean': round(float(np.mean(aris)), 4),
                           'ari_min': round(float(np.min(aris)), 4), 'nmi_mean': round(float(np.mean(nmis)), 4)},
        'resolution_sensitivity': res_sens,
        'top_weighted_degree': ndf.sort_values('weighted_degree_frac', ascending=False).head(15)[
            ['country', 'community', 'frac_papers', 'weighted_degree_frac', 'effective_partners', 'k_core']].to_dict(orient='records'),
        'top_betweenness': ndf.sort_values('betweenness', ascending=False).head(15)[
            ['country', 'community', 'betweenness']].to_dict(orient='records'),
        'node_metrics': node_metrics,
        'period_stats': period_stats, 'edge_turnover': turnover,
        'coords': coords,
        'edges': edge_rows,
        'counts_note': 'full = integer paper count; frac = sum 1/k per paper; pair frac edge = sum 1/C(k,2) per paper',
    }
    return res, ndf, G


def compute_centroids(nodes):
    gj = json.load(open(os.path.join(EXT, 'ne_110m_admin_0_countries.geojson'), encoding='utf-8'))
    feats = gj['features']
    name_map = {}
    for f in feats:
        p = f['properties']
        name_map[p.get('NAME')] = f['geometry']
    manual_geo = {'United States': 'United States of America'}
    manual_pts = {'Singapore': {'lon': 103.82, 'lat': 1.35}}
    out = {}
    for c in nodes:
        if c in manual_pts:
            out[c] = manual_pts[c]
            continue
        geom = name_map.get(manual_geo.get(c, c))
        if geom is None:
            out[c] = {'lon': 0.0, 'lat': 0.0, 'missing': 1}
            continue
        try:
            from shapely.geometry import shape
            g = shape(geom)
            if g.geom_type == 'MultiPolygon':
                g = max(g.geoms, key=lambda x: x.area)
            pt = g.centroid
            out[c] = {'lon': round(float(pt.x), 3), 'lat': round(float(pt.y), 3)}
        except Exception:
            out[c] = {'lon': 0.0, 'lat': 0.0, 'missing': 1}
    return out


# ---------------- 2. 国际合作构成校正 ----------------
def run_collab_adjust(df):
    d = df[df['year'] <= 2025].copy()
    d['is_intl'] = pd.to_numeric(d['is_international_collab'], errors='coerce').fillna(0).astype(float)
    d['first_country'] = d['first_author_country'].fillna('').astype(str)
    d['log_authors'] = np.log1p(d['n_authors'].clip(lower=0))
    top15 = d['first_country'].value_counts().head(15).index.tolist()
    d['first_country_top'] = d['first_country'].where(d['first_country'].isin(top15), 'Other')
    d['domain'] = d['domain'].fillna('Unknown')
    d['primary_modality'] = d['primary_modality'].fillna('Unknown')
    d['year_c'] = d['year'].astype(float) - 2014.0

    specs = [
        ('M1_year_only', 'is_intl ~ year_c'),
        ('M2_domain_modality', 'is_intl ~ year_c + C(domain) + C(primary_modality)'),
        ('M3_plus_team', 'is_intl ~ year_c + C(domain) + C(primary_modality) + log_authors'),
        ('M4_plus_first_country', 'is_intl ~ year_c + C(domain) + C(primary_modality) + log_authors + C(first_country_top)'),
    ]
    models = []
    for name, formula in specs:
        try:
            m = smf.logit(formula, data=d).fit(disp=0, maxiter=200)
            coef = m.params.get('year_c')
            se = m.bse.get('year_c')
            p = m.pvalues.get('year_c')
            models.append({'model': name, 'formula': formula, 'n': int(m.nobs), 'or_year': round(float(math.exp(coef)), 3),
                           'ci_lo': round(float(math.exp(coef - 1.96 * se)), 3),
                           'ci_hi': round(float(math.exp(coef + 1.96 * se)), 3),
                           'p': float(p), 'pseudo_r2': round(float(m.prsquared), 4)})
        except Exception as e:
            models.append({'model': name, 'error': repr(e)[:100]})
    # 2026 sensitivity（年趋势仍用连续 year_c，样本含 2026 快照）
    d26 = df.copy()
    d26['is_intl'] = pd.to_numeric(d26['is_international_collab'], errors='coerce').fillna(0).astype(float)
    d26['log_authors'] = np.log1p(d26['n_authors'].clip(lower=0))
    d26['domain'] = d26['domain'].fillna('Unknown')
    d26['primary_modality'] = d26['primary_modality'].fillna('Unknown')
    d26['year_c'] = d26['year'].astype(float) - 2014.0
    for name, formula in [('M1_with_2026', 'is_intl ~ year_c'),
                          ('M3_with_2026', 'is_intl ~ year_c + C(domain) + C(primary_modality) + log_authors')]:
        try:
            m = smf.logit(formula, data=d26).fit(disp=0, maxiter=200)
            b, se = m.params['year_c'], m.bse['year_c']
            models.append({'model': name, 'formula': formula, 'n': int(m.nobs),
                           'or_year': round(float(math.exp(b)), 3),
                           'ci_lo': round(float(math.exp(b - 1.96 * se)), 3),
                           'ci_hi': round(float(math.exp(b + 1.96 * se)), 3),
                           'p': float(m.pvalues['year_c']), 'pseudo_r2': round(float(m.prsquared), 4)})
        except Exception as e:
            models.append({'model': name, 'error': repr(e)[:100]})

    # observed & direct standardised rates
    obs = d.groupby('year')['is_intl'].agg(['mean', 'sum', 'count']).reset_index()
    obs['pct'] = obs['mean'] * 100
    early = d[d['year'] <= 2018]
    w_dom = early['domain'].value_counts(normalize=True).to_dict()
    w_dm = (early.groupby(['domain', 'primary_modality']).size() / len(early)).to_dict()
    # standardise domain
    rates_dom = d.groupby(['year', 'domain'])['is_intl'].agg(['mean', 'count']).reset_index()
    sd_rows = []
    for y, g in d.groupby('year'):
        g = g.copy()
        # domain standardised
        rr = g.groupby('domain')['is_intl'].mean()
        ww = pd.Series({k: w_dom.get(k, 0) for k in rr.index}, dtype=float)
        adj_dom = float((rr * ww).sum() / ww.sum()) * 100 if ww.sum() > 0 else np.nan
        # domain x modality standardised (use strata with early weight; renormalise observed strata)
        gg = g.groupby(['domain', 'primary_modality'])['is_intl'].mean()
        ww2 = pd.Series({k: w_dm.get(k, 0) for k in gg.index}, dtype=float)
        adj_dm = float((gg * ww2).sum() / ww2.sum()) * 100 if ww2.sum() > 0 else np.nan
        sd_rows.append({'year': int(y), 'observed_pct': round(float(g['is_intl'].mean() * 100), 2),
                        'standardised_domain_pct': round(adj_dom, 2),
                        'standardised_domain_modality_pct': round(adj_dm, 2), 'n': int(len(g))})
    obs_std = pd.DataFrame(sd_rows)

    # leave-one-first-country-out
    loo = []
    for c, n_c in d['first_country'].value_counts().items():
        if c == '' or n_c < 30:
            continue
        sub = d[d['first_country'] != c]
        m = sm.Logit(sub['is_intl'].values, sm.add_constant(sub['year'].astype(float).values - 2014)).fit(disp=0, maxiter=100)
        loo.append({'excluded_first_author_country': c, 'n_excluded': int(n_c), 'n_remaining': int(len(sub)),
                    'or_year': round(float(math.exp(m.params[1])), 3),
                    'ci_lo': round(float(math.exp(m.params[1] - 1.96 * m.bse[1])), 3),
                    'ci_hi': round(float(math.exp(m.params[1] + 1.96 * m.bse[1])), 3),
                    'p': float(m.pvalues[1])})
    # leave-one-participating-country-out (top 20)
    part = Counter()
    for cl in d['country_list']:
        for c in set(cl):
            part[c] += 1
    for c, n_c in part.most_common(20):
        sub = d[~d['country_list'].map(lambda cl: c in cl)]
        m = sm.Logit(sub['is_intl'].values, sm.add_constant(sub['year'].astype(float).values - 2014)).fit(disp=0, maxiter=100)
        loo.append({'excluded_participating_country': c, 'n_excluded': int(n_c), 'n_remaining': int(len(sub)),
                    'or_year': round(float(math.exp(m.params[1])), 3),
                    'ci_lo': round(float(math.exp(m.params[1] - 1.96 * m.bse[1])), 3),
                    'ci_hi': round(float(math.exp(m.params[1] + 1.96 * m.bse[1])), 3),
                    'p': float(m.pvalues[1])})

    # conditional partner count among international papers
    intl = d[d['n_countries'] >= 2].copy()
    intl['partners'] = intl['n_countries'] - 1
    partner_rows = []
    for y, g in intl.groupby('year'):
        partner_rows.append({'year': int(y), 'n_intl': int(len(g)),
                             'mean_partners': round(float(g['partners'].mean()), 2),
                             'median_partners': float(g['partners'].median()),
                             'pct_ge3_partners': round(float((g['partners'] >= 3).mean() * 100), 1),
                             'pct_ge4_partners': round(float((g['partners'] >= 4).mean() * 100), 1),
                             'mean_countries': round(float(g['n_countries'].mean()), 2)})
    partner_df = pd.DataFrame(partner_rows)
    m_part = sm.OLS(intl['partners'].astype(float).values,
                    sm.add_constant(intl['year'].astype(float).values - 2014)).fit(cov_type='HC3')
    m_ge3 = sm.Logit((intl['partners'] >= 3).astype(float).values,
                     sm.add_constant(intl['year'].astype(float).values - 2014)).fit(disp=0, maxiter=100)
    return {
        'models': models,
        'observed_standardised': sd_rows,
        'leave_one_out_first': [x for x in loo if 'excluded_first_author_country' in x],
        'leave_one_out_participating': [x for x in loo if 'excluded_participating_country' in x],
        'partner_by_year': partner_rows,
        'partner_trend': {'slope_partners_per_year': round(float(m_part.params[1]), 4),
                          'slope_p': float(m_part.pvalues[1]),
                          'or_ge3_per_year': round(float(math.exp(m_ge3.params[1])), 3),
                          'p_ge3': float(m_ge3.pvalues[1]), 'n_intl': int(len(intl))},
        'standard_population': {'years': '2014-2018', 'domain_weights': {k: round(v, 4) for k, v in w_dom.items()}},
    }


# ---------------- 3. 主题、稳定性与动量 ----------------
def run_topics(all_df, oa_ft):
    docs = (all_df['title'].fillna('') + '. ' + all_df['abstract'].fillna('')).tolist()
    vec = TfidfVectorizer(stop_words='english', max_features=20000, min_df=5, max_df=0.35,
                          ngram_range=(1, 2), sublinear_tf=True)
    Xtf = vec.fit_transform(docs)
    terms = np.array(vec.get_feature_names_out())
    K = 20
    nmf = NMF(n_components=K, random_state=RNG, init='nndsvda', max_iter=350)
    W = nmf.fit_transform(Xtf)
    H = nmf.components_
    Wn = W / np.where(W.sum(axis=1, keepdims=True) == 0, 1, W.sum(axis=1, keepdims=True))
    np.save(os.path.join(PROC, 'nmf_doc_topic.npy'), Wn.astype(np.float32))
    assign = W.argmax(axis=1)

    # multi-seed stability
    ref_norm = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    sims = []
    for seed in [1, 2, 3, 4]:
        n2 = NMF(n_components=K, random_state=seed, init='nndsvda', max_iter=350)
        W2 = n2.fit_transform(Xtf)
        H2 = n2.components_
        h2n = H2 / np.maximum(np.linalg.norm(H2, axis=1, keepdims=True), 1e-12)
        S = ref_norm @ h2n.T
        r, c = linear_sum_assignment(-S)
        # best cosine per reference topic
        sim_seed = {int(ri): float(S[ri, ci]) for ri, ci in zip(r, c)}
        sims.append(sim_seed)
    stab = []
    for i in range(K):
        vals = [s[i] for s in sims]
        stab.append({'topic_id': i, 'cos_mean': round(float(np.mean(vals)), 4),
                     'cos_min': round(float(np.min(vals)), 4)})

    # canonical topic metadata from paper_analysis.json to keep shares/slope comparable
    pa = json.load(open(os.path.join(PROC, 'paper_analysis.json'), encoding='utf-8'))
    pa_tops = {t['topic_id']: t for t in pa['topics']}
    # citation visibility: within year x domain percentile of cpy, weighted by topic loading
    vis_df = oa_ft[oa_ft['year'] <= 2025].copy()
    vis_df['pct_rank'] = vis_df.groupby(['year', 'domain'])['cites_per_year'].rank(pct=True) * 100
    idx = vis_df.index.values
    # Wn rows correspond to all_df index? all_df read same order as history_features; vis_df is subset of all_df with same index
    vis_vals = vis_df['pct_rank'].values
    vis_vals = np.nan_to_num(vis_vals.astype(float), nan=50.0)
    modalities = all_df['primary_modality'].fillna('Unknown').values
    topic_rows = []
    for i in range(K):
        wref = Wn[:, i]
        wvis = Wn[idx, i]
        vis_t = float((wvis * vis_vals).sum() / max(wvis.sum(), 1e-12))
        # dominant modality among top-assigned docs
        sub_mask = assign == i
        mod_counts = Counter(modalities[sub_mask])
        dom_mod = mod_counts.most_common(1)[0][0] if mod_counts else 'Unknown'
        # absolute dominant assignment counts and shares by year
        abs_by_year = {}
        share_assign_by_year = {}
        for y in YEARS:
            m = (all_df['year'].values == y)
            n = int(m.sum())
            cnt = int(((assign == i) & m).sum())
            abs_by_year[str(y)] = cnt
            share_assign_by_year[str(y)] = round(100 * cnt / max(n, 1), 2)
        early_c = np.mean([abs_by_year[str(y)] for y in range(2014, 2019)])
        recent_c = np.mean([abs_by_year[str(y)] for y in range(2022, 2026)])
        growth_pct = round(float((recent_c - early_c) / early_c * 100), 1) if early_c >= 0.5 else None
        # slope from topic weight share (2014-2025, complete years)
        share_1425 = [float(wref[all_df['year'].values == y].mean() * 100) for y in range(2014, 2026)]
        sl = sm.OLS(share_1425, sm.add_constant(np.arange(2014, 2026) - 2014)).fit()
        t = pa_tops[i]
        topic_rows.append({
            'topic_id': int(i), 'rank': int(t['rank']), 'label_en': CANON_LABELS.get(i, t['label']),
            'label_raw': t['label'], 'top_terms': t['top_terms'],
            'share_pct': float(t['share_pct']),
            'slope_pp_per_year_14_26': t['slope_pp_per_year'], 'q_bh_14_26': t['slope_q_bh'],
            'slope_pp_per_year_14_25': round(float(sl.params[1]), 3), 'p_14_25': float(sl.pvalues[1]),
            'share_by_year_pct': {str(y): round(float(wref[all_df['year'].values == y].mean() * 100), 2) for y in YEARS},
            'assign_counts_by_year': abs_by_year, 'assign_share_by_year_pct': share_assign_by_year,
            'n_docs_assigned': int(sub_mask.sum()),
            'early_annual_count_14_18': round(float(early_c), 1), 'recent_annual_count_22_25': round(float(recent_c), 1),
            'abs_growth_pct_early_to_recent': growth_pct,
            'abs_growth_ratio_early_to_recent': round(float(recent_c / max(early_c, 1.0)), 1),
            'early_share_pct_14_18': round(float(np.mean(share_1425[:5])), 2),
            'recent_share_pct_22_25': round(float(np.mean(share_1425[8:12])), 2),
            'visibility_percentile': round(vis_t, 1),
            'dominant_modality': dom_mod, 'dominant_modality_en': MOD_SHORT.get(dom_mod, dom_mod),
            'stability_cos_mean': next(s['cos_mean'] for s in stab if s['topic_id'] == i),
            'stability_cos_min': next(s['cos_min'] for s in stab if s['topic_id'] == i),
        })
    # FDR on 2014-2025 slopes
    ps = [r['p_14_25'] for r in topic_rows]
    qs = bh_adjust(ps)
    for r, q in zip(topic_rows, qs):
        r['q_bh_14_25'] = float(q)
        r['momentum_class'] = ('Expanding' if (q < 0.05 and r['slope_pp_per_year_14_25'] > 0) else
                               'Relative contraction' if (q < 0.05 and r['slope_pp_per_year_14_25'] < 0) else
                               'Stable / mixed')
        r['trajectory_class'] = (
            'Expanding (share ↑, absolute ↑)' if (q < 0.05 and r['slope_pp_per_year_14_25'] > 0) else
            'Relative share ↓, absolute ↑' if (q < 0.05 and r['slope_pp_per_year_14_25'] < 0 and r['abs_growth_pct_early_to_recent'] > 0) else
            'Relative contraction (absolute ↓)' if (q < 0.05 and r['slope_pp_per_year_14_25'] < 0) else
            'Stable / mixed')
    topic_rows.sort(key=lambda x: x['rank'])
    # tidy long table
    long_rows = []
    for r in topic_rows:
        for y in YEARS:
            long_rows.append({'topic_id': r['topic_id'], 'rank': r['rank'], 'label_en': r['label_en'], 'year': y,
                              'weight_share_pct': r['share_by_year_pct'][str(y)],
                              'assigned_articles': r['assign_counts_by_year'][str(y)],
                              'assigned_share_pct': r['assign_share_by_year_pct'][str(y)]})
    pd.DataFrame(long_rows).to_csv(os.path.join(PROC, 'eco_topic_year_counts.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(topic_rows).to_csv(os.path.join(PROC, 'eco_topics_enriched.csv'), index=False, encoding='utf-8-sig')
    # topic assignments
    tass = pd.DataFrame({'doi_suffix': all_df['doi_suffix'].values, 'year': all_df['year'].values,
                         'domain': all_df['domain'].values, 'primary_modality': all_df['primary_modality'].values,
                         'topic_id': assign})
    for i in range(K):
        tass['w_%d' % i] = Wn[:, i]
    tass.to_csv(os.path.join(PROC, 'eco_topic_assignments.csv'), index=False, encoding='utf-8-sig')
    return topic_rows, stab, Wn, assign


# ---------------- 3b. 合作社区 × 知识/模态/仓库画像 ----------------
def run_community_profile(df, net, topic_rows, Wn):
    cmap = net['community_map']
    nodes = set(cmap.keys())
    cids = sorted(set(cmap.values()))
    n = len(df)
    Wcomm = np.zeros((n, len(cids)), dtype=float)
    for i, cl in enumerate(df['country_list']):
        cl = [c for c in cl if c in nodes]
        if not cl:
            continue
        k = len(cl)
        for c in cl:
            Wcomm[i, cmap[c] - 1] += 1.0 / k
    Wcomm_sum = Wcomm.sum(axis=1)
    # papers with no country in the 63-node core: exclude from weighted profile
    has = Wcomm_sum > 0
    topics_mat = []
    modalities = df['primary_modality'].fillna('Unknown').values
    mod_cats = sorted(pd.Series(modalities[has]).value_counts().head(10).index.tolist())
    repo_candidates = ['repo_figshare', 'repo_zenodo', 'repo_ncbi', 'repo_ebi', 'repo_osf', 'repo_dryad',
                       'repo_dataverse', 'repo_noaa_nasa', 'repo_gbif', 'repo_github']
    repo_candidates = [c for c in repo_candidates if c in df.columns]
    profiles = []
    overall_topic = Wn[has].mean(axis=0)
    for j, cid in enumerate(cids):
        w = Wcomm[has, j]
        if w.sum() <= 0:
            continue
        p_topic = (Wn[has] * w[:, None]).sum(axis=0) / w.sum()
        p_mod = {}
        for m in mod_cats:
            p_mod[m] = float(w[modalities[has] == m].sum() / w.sum())
        overall_mod = {m: float((modalities[has] == m).mean()) for m in mod_cats}
        p_repo = {}
        overall_repo = {}
        for c in repo_candidates:
            vals = pd.to_numeric(df.loc[has, c], errors='coerce').fillna(0).values.astype(float)
            p_repo[c] = float((vals * w).sum() / w.sum())
            overall_repo[c] = float(vals.mean())
        tprof = []
        for r in topic_rows:
            tid = r['topic_id']
            pa, pb = float(p_topic[tid]), float(overall_topic[tid])
            tprof.append({'topic_id': tid, 'rank': r['rank'], 'label_en': r['label_en'],
                          'share_pct': round(pa * 100, 2), 'overall_pct': round(pb * 100, 2),
                          'log2_enrichment': round(float(math.log2((pa + 1e-4) / (pb + 1e-4))), 2)})
        mprof = []
        for m in mod_cats:
            pa, pb = p_mod[m], overall_mod[m]
            mprof.append({'modality': m, 'modality_en': MOD_SHORT.get(m, m), 'share_pct': round(pa * 100, 2),
                          'overall_pct': round(pb * 100, 2),
                          'log2_enrichment': round(float(math.log2((pa + 1e-4) / (pb + 1e-4))), 2)})
        rprof = []
        for c in repo_candidates:
            pa, pb = p_repo[c], overall_repo[c]
            rprof.append({'repo': REPO_COLS.get(c, c), 'col': c, 'share_pct': round(pa * 100, 2),
                          'overall_pct': round(pb * 100, 2),
                          'log2_enrichment': round(float(math.log2((pa + 0.005) / (pb + 0.005))), 2)})
        profiles.append({'community': int(cid), 'n_countries': net['communities'][cid - 1]['size'],
                         'frac_weight_papers': round(float(w.sum()), 1),
                         'top_members': net['communities'][cid - 1]['members'][:8],
                         'topics': sorted(tprof, key=lambda x: -x['log2_enrichment']),
                         'modalities': sorted(mprof, key=lambda x: -x['log2_enrichment']),
                         'repos': sorted(rprof, key=lambda x: -x['log2_enrichment'])})
    return {'communities': profiles,
            'n_papers_weighted': int(has.sum()),
            'note': 'paper weight for community c = fraction of its countries belonging to c; enrichment = log2(share_c / share_overall) with small pseudocount'}


# ---------------- 4. 严格 AI 画像 ----------------
def run_ai_profile(df, Wn, topic_rows):
    text = (df['title'].fillna('') + ' ' + df['abstract'].fillna('')).str.lower()
    strict_pat = (r'\b(?:artificial intelligence|machine learning|deep learning|neural network|neural networks|'
                  r'computer vision|natural language processing|large language model|large language models|'
                  r'foundation model|foundation models|reinforcement learning|generative ai|explainable ai|'
                  r'convolutional neural network|convolutional neural networks|vision transformer|'
                  r'transformer model|transformers model|llm|llms)\b')
    df['is_ai_strict'] = text.str.contains(strict_pat, regex=True, na=False).astype(int)
    by_year = []
    for y in YEARS:
        g = df[df['year'] == y]
        by_year.append({'year': y, 'n': int(len(g)), 'n_strict': int(g['is_ai_strict'].sum()),
                        'strict_pct': round(100 * g['is_ai_strict'].mean(), 1),
                        'broad_pct': round(100 * g['is_ai_ml'].mean(), 1),
                        'n_broad': int(g['is_ai_ml'].sum())})
    ft = df[df['fulltext_ok'] == 1].copy()
    ai = ft[ft['is_ai_strict'] == 1]
    non = ft[ft['is_ai_strict'] == 0]
    # binary profile diffs with 95% CI of difference in proportions
    binary = [('has_labels_yes', 'Supervised labels'), ('is_integration', 'Integrated data paper'),
              ('sec_code_avail', 'Code availability section'), ('has_code_repo_evidence', 'Code repository identified'),
              ('repo_github', 'GitHub/GitLab linked'), ('has_data_repo_evidence', 'Data repository identified'),
              ('sec_usage_notes', 'Usage Notes section'), ('is_international_collab', 'International collaboration'),
              ('rows_estimate_avail', 'Rows reported'), ('features_estimate_avail', 'Features reported'),
              ('size_mb_avail', 'Size reported')]
    diffs = []
    for col, lb in binary:
        a = pd.to_numeric(ai[col], errors='coerce').fillna(0).astype(float)
        b = pd.to_numeric(non[col], errors='coerce').fillna(0).astype(float)
        pa, pb = a.mean(), b.mean()
        se = math.sqrt(pa * (1 - pa) / max(len(a), 1) + pb * (1 - pb) / max(len(b), 1))
        diff = (pa - pb) * 100
        diffs.append({'feature': col, 'label': lb, 'ai_pct': round(pa * 100, 1), 'non_ai_pct': round(pb * 100, 1),
                      'diff_pp': round(diff, 1), 'ci_lo': round(diff - 1.96 * se * 100, 1),
                      'ci_hi': round(diff + 1.96 * se * 100, 1),
                      'p': float(stats.norm.sf(abs(diff / 100 / max(se, 1e-9))) * 2)})
    # continuous
    cont = []
    for col, lb in [('n_authors', 'Authors per paper'), ('n_references', 'References per paper'),
                    ('rows_estimate', 'Rows (log1p)'), ('features_estimate', 'Features (log1p)')]:
        a = pd.to_numeric(ai[col], errors='coerce').dropna().astype(float)
        b = pd.to_numeric(non[col], errors='coerce').dropna().astype(float)
        if 'log' in lb.lower() or col in ('rows_estimate', 'features_estimate'):
            a, b = np.log1p(a.clip(lower=0)), np.log1p(b.clip(lower=0))
        pooled = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        d = (a.mean() - b.mean()) / max(pooled, 1e-9)
        cont.append({'feature': col, 'label': lb, 'ai_mean': round(float(a.mean()), 2),
                     'non_ai_mean': round(float(b.mean()), 2), 'std_diff': round(float(d), 2)})
    # modality composition & enrichment
    mod_rows = []
    all_counts = ft['primary_modality'].fillna('Unknown').value_counts()
    ai_counts = ai['primary_modality'].fillna('Unknown').value_counts()
    for m, nall in all_counts.items():
        nai = int(ai_counts.get(m, 0))
        pa, pb = nai / max(len(ai), 1), (nall - nai) / max(len(non), 1)
        enr = math.log2((pa + 1e-4) / (pb + 1e-4))
        mod_rows.append({'modality': str(m), 'modality_en': MOD_SHORT.get(m, m), 'ai_pct': round(100 * pa, 1),
                         'non_ai_pct': round(100 * pb, 1), 'log2_enrichment': round(enr, 2), 'ai_n': nai})
    mod_rows.sort(key=lambda x: -x['log2_enrichment'])
    # topic enrichment using Wn all docs (weighted mean)
    ai_mask = (df['is_ai_strict'].values == 1)
    non_mask = ~ai_mask
    topic_enr = []
    for r in topic_rows:
        i = r['topic_id']
        pa = Wn[ai_mask, i].mean()
        pb = Wn[non_mask, i].mean()
        topic_enr.append({'topic_id': i, 'rank': r['rank'], 'label_en': r['label_en'],
                          'ai_weight_pct': round(float(pa * 100), 2), 'other_weight_pct': round(float(pb * 100), 2),
                          'log2_enrichment': round(float(math.log2((pa + 1e-4) / (pb + 1e-4))), 2)})
    topic_enr.sort(key=lambda x: -x['log2_enrichment'])

    # adjusted citation association: strict AI vs broad AI models
    model_df = df[(df['oa_indexed'] == 1) & (df['year'] <= 2025) & (df['is_datapaper'] == 1) & (df['fulltext_ok'] == 1)].copy()
    model_df['has_labels_yes'] = model_df['has_labels_yes'].fillna(0)
    cont_vars = ['log_n_authors', 'log_n_references', 'log_full_text_chars', 'log_n_figures', 'log_n_tables', 'n_countries']
    for c in cont_vars:
        model_df['z_' + c] = (model_df[c] - model_df[c].mean()) / (model_df[c].std() or 1)
    base_bins = ['is_international_collab', 'has_labels_yes', 'is_integration', 'sec_validation', 'sec_usage_notes',
                 'sec_code_avail', 'has_data_repo_evidence', 'has_code_repo_evidence', 'repo_figshare', 'repo_zenodo',
                 'repo_ncbi', 'mentions_llm']
    for c in base_bins + ['is_ai_ml', 'is_ai_strict']:
        model_df[c] = pd.to_numeric(model_df[c], errors='coerce').fillna(0).astype(float)
    extra = ' + ' + ' + '.join(['z_' + c for c in cont_vars] + base_bins)
    ai_models = []
    for name, ai_terms in [('strict_AI', 'is_ai_strict'), ('broad_AI', 'is_ai_ml'),
                           ('both_strict_and_broad', 'is_ai_strict + is_ai_ml')]:
        f = 'log_cpy ~ C(year) + C(domain) + C(primary_modality) + ' + ai_terms + extra
        mm = smf.ols(f, data=model_df).fit(cov_type='HC3')
        for term in [t for t in ['is_ai_strict', 'is_ai_ml'] if t in ai_terms]:
            b, se, p = mm.params[term], mm.bse[term], mm.pvalues[term]
            ai_models.append({'model': name, 'term': term, 'n': int(mm.nobs), 'r2': round(float(mm.rsquared), 4),
                              'beta': round(float(b), 4),
                              'pct_change': round(float((math.exp(b) - 1) * 100), 1),
                              'pct_lo': round(float((math.exp(b - 1.96 * se) - 1) * 100), 1),
                              'pct_hi': round(float((math.exp(b + 1.96 * se) - 1) * 100), 1),
                              'p': float(p)})
    return {'strict_n': int(df['is_ai_strict'].sum()), 'strict_pct': round(float(df['is_ai_strict'].mean() * 100), 1),
            'broad_n': int(df['is_ai_ml'].sum()), 'broad_pct': round(float(df['is_ai_ml'].mean() * 100), 1),
            'overlap_n': int(((df['is_ai_strict'] == 1) & (df['is_ai_ml'] == 1)).sum()),
            'by_year': by_year, 'binary_profile': diffs, 'continuous_profile': cont,
            'modality_enrichment': mod_rows, 'topic_enrichment': topic_enr,
            'ai_citation_models': ai_models,
            'note': 'strict AI dictionary on title+abstract; descriptive profile uses fulltext_ok subset (n=%d); citation model uses Data papers 2014-2025' % len(ft)}


# ---------------- 5. 仓库生态与结构化字段 ----------------
def run_infra(df):
    ft = df[df['fulltext_ok'] == 1].copy()
    fcols = ['rows_estimate_avail', 'features_estimate_avail', 'size_mb_avail']
    # overall reporting rates
    fields_overall = [{'field': c.replace('_avail', ''), 'n': int(ft[c].sum()), 'pct': round(100 * ft[c].mean(), 1)} for c in fcols]
    # UpSet combos
    combos = Counter()
    for _, r in ft.iterrows():
        key = tuple(c.replace('_avail', '') for c in fcols if int(r[c]) == 1)
        combos[key] += 1
    combo_rows = []
    for key, n in combos.most_common():
        combo_rows.append({'combo': '+'.join(key) if key else 'none', 'n': int(n),
                           'pct': round(100 * n / len(ft), 1), 'rows': int('rows_estimate' in key),
                           'features': int('features_estimate' in key), 'size': int('size_mb' in key)})
    # domain x field report rate
    domain_field = []
    for dom, g in ft.groupby('domain'):
        if len(g) < 20:
            continue
        row = {'domain': str(dom), 'n': int(len(g))}
        for c in fcols:
            row[c.replace('_avail', '_pct')] = round(100 * g[c].mean(), 1)
        row['any_scale_pct'] = round(100 * (g[fcols].sum(axis=1) > 0).mean(), 1)
        domain_field.append(row)
    domain_field.sort(key=lambda x: -x['n'])
    # modality x field report rate
    modality_field = []
    for mod, g in ft.groupby('primary_modality'):
        if len(g) < 20:
            continue
        row = {'modality': str(mod), 'n': int(len(g))}
        for c in fcols:
            row[c.replace('_avail', '_pct')] = round(100 * g[c].mean(), 1)
        modality_field.append(row)
    modality_field.sort(key=lambda x: -x['n'])

    # repo ecology: choose data repos with total >= 25, plus GitHub
    repo_cols = {}
    for c, lb in REPO_COLS.items():
        if c in ft.columns:
            n = int(pd.to_numeric(ft[c], errors='coerce').fillna(0).sum())
            repo_cols[c] = n
    data_repo_cols = [c for c in repo_cols if c not in ('repo_github', 'repo_gitlab', 'repo_supplementary') and repo_cols[c] >= 25]
    data_repo_cols = sorted(data_repo_cols, key=lambda c: -repo_cols[c])
    # ensure core ones included; limit to top 12 data repos
    data_repo_cols = data_repo_cols[:12]
    repo_matrix = []
    total_n = len(ft)
    rows_for_heat = []
    for dom, g in ft.groupby('domain'):
        if len(g) < 20:
            continue
        row = {'domain': str(dom), 'n': int(len(g))}
        for c in data_repo_cols + ['repo_github']:
            n = int(pd.to_numeric(g[c], errors='coerce').fillna(0).sum())
            row[c + '_n'] = n
            row[c + '_pct'] = round(100 * n / len(g), 1)
            p_obs = n / len(g)
            p_all = max(pd.to_numeric(ft[c], errors='coerce').fillna(0).mean(), 1e-6)
            row[c + '_log2enr'] = round(float(math.log2((p_obs + 0.005) / (p_all + 0.005))), 2)
        rows_for_heat.append(row)
    rows_for_heat.sort(key=lambda x: -x['n'])
    repo_label_map = {c: REPO_COLS.get(c, c) for c in data_repo_cols + ['repo_github']}
    # repo diversity / era indicators
    generic = ['repo_figshare', 'repo_zenodo', 'repo_dryad', 'repo_osf', 'repo_dataverse', 'repo_mendeley_data']
    specialized = [c for c in data_repo_cols if c not in generic] + ['repo_noaa_nasa', 'repo_usgs', 'repo_gbif',
                                                                     'repo_dandi', 'repo_physionet', 'repo_openneuro']
    trans_rows = []
    for y, g in ft.groupby('year'):
        cols_present = list(dict.fromkeys([c for c in generic + specialized if c in g.columns]))
        mat = np.column_stack([pd.to_numeric(g[c], errors='coerce').fillna(0).values for c in cols_present])
        n_hosts = mat.sum(axis=1)
        has = n_hosts > 0
        p = mat[has].sum(axis=0) / max(mat[has].sum(), 1)
        p = p[p > 0]
        eff = float(np.exp(-(p * np.log(p)).sum())) if len(p) else 0
        gen_n = mat[:, [i for i, c in enumerate(cols_present) if c in generic]].sum(axis=1)
        spec_n = mat[:, [i for i, c in enumerate(cols_present) if c in specialized]].sum(axis=1)
        trans_rows.append({'year': int(y), 'n_ft': int(len(g)),
                           'any_data_repo_pct': round(100 * has.mean(), 1),
                           'multi_host_pct': round(100 * (n_hosts >= 2).mean(), 1),
                           'mean_hosts_among_linked': round(float(n_hosts[has].mean()), 2) if has.any() else None,
                           'effective_repo_types': round(eff, 2),
                           'generic_share_pct': round(100 * float(gen_n.sum() / max(mat.sum(), 1)), 1),
                           'specialised_share_pct': round(100 * float(spec_n.sum() / max(mat.sum(), 1)), 1),
                           'github_pct': round(100 * pd.to_numeric(g['repo_github'], errors='coerce').fillna(0).mean(), 1)})
    # section coverage vs structured fields comparison
    contrast = [
        {'kind': 'Template section', 'item': 'Methods', 'pct': round(100 * ft['sec_methods'].mean(), 1)},
        {'kind': 'Template section', 'item': 'Technical Validation', 'pct': round(100 * ft['sec_validation'].mean(), 1)},
        {'kind': 'Template section', 'item': 'Data Records', 'pct': round(100 * ft['sec_data_records'].mean(), 1)},
        {'kind': 'Template section', 'item': 'Usage Notes', 'pct': round(100 * ft['sec_usage_notes'].mean(), 1)},
        {'kind': 'Template section', 'item': 'Code availability', 'pct': round(100 * ft['sec_code_avail'].mean(), 1)},
        {'kind': 'Structured field', 'item': 'Rows', 'pct': fields_overall[0]['pct']},
        {'kind': 'Structured field', 'item': 'Features', 'pct': fields_overall[1]['pct']},
        {'kind': 'Structured field', 'item': 'Volume', 'pct': fields_overall[2]['pct']},
    ]
    return {'fields_overall': fields_overall, 'upset_combos': combo_rows,
            'domain_field': domain_field, 'modality_field': modality_field,
            'repo_cols': repo_label_map, 'repo_domain_heat': rows_for_heat,
            'repo_transition': trans_rows, 'contrast_sections_fields': contrast,
            'n_fulltext': int(len(ft))}


# ---------------- 6. 含零引用累积轨迹 ----------------
def run_citation_unconditional(all_df):
    oa = all_df[all_df['oa_indexed'] == 1].copy()
    # cumulative citations by age, include zero-cited papers
    uncond = []
    for k in range(1, 9):
        cohorts = [y for y in range(2014, 2026) if 2025 - y + 1 >= k]
        vals = []
        for _, r in oa[oa['year'].isin(cohorts)].iterrows():
            cb = r['counts_by_year']
            y0 = int(r['year'])
            if isinstance(cb, dict) and cb:
                v = sum(float(cb.get(str(yy), 0) or 0) for yy in range(y0, y0 + k))
            else:
                v = 0.0
            vals.append(v)
        vals = np.array(vals, dtype=float)
        uncond.append({'lag_years': k, 'cohort_years': '%d-%d' % (min(cohorts), max(cohorts)),
                       'n_papers': int(len(vals)), 'mean_cum_citations': round(float(vals.mean()), 2),
                       'median_cum_citations': float(np.median(vals)),
                       'pct_with_any': round(float((vals > 0).mean() * 100), 1),
                       'mean_per_cited': round(float(vals[vals > 0].mean()), 1) if (vals > 0).any() else 0})
    # cohort-specific curves
    cohort_curves = []
    for cy in [2014, 2016, 2018, 2020, 2022]:
        sub = oa[oa['year'] == cy]
        maxk = min(8, 2025 - cy + 1)
        curve = []
        for k in range(1, maxk + 1):
            vals = []
            for _, r in sub.iterrows():
                cb = r['counts_by_year']
                v = sum(float(cb.get(str(yy), 0) or 0) for yy in range(cy, cy + k)) if isinstance(cb, dict) else 0.0
                vals.append(v)
            curve.append({'lag': k, 'mean_cum': round(float(np.mean(vals)), 2),
                          'median_cum': float(np.median(vals))})
        cohort_curves.append({'cohort': cy, 'n': int(len(sub)), 'curve': curve})
    return {'unconditional_accumulation': uncond, 'cohort_curves': cohort_curves}


def main():
    all_df = load_data()
    # strict AI flag needed in infra too? set later but we need df copy passed
    periods = [('2014–2018', list(range(2014, 2019))), ('2019–2021', [2019, 2020, 2021]),
               ('2022–2025', [2022, 2023, 2024, 2025]), ('2026 (snapshot)', [2026])]
    print('network...')
    net, ndf, G = run_network(all_df, periods)
    print('collab adjustment...')
    collab = run_collab_adjust(all_df)
    print('topics...')
    oa_ft = all_df[(all_df['oa_indexed'] == 1) & (all_df['fulltext_ok'] == 1) & (all_df['is_datapaper'] == 1)].copy()
    topics, stab, Wn, assign = run_topics(all_df, oa_ft)
    print('community profiles...')
    comm_profile = run_community_profile(all_df, net, topics, Wn)
    print('AI profile...')
    ai = run_ai_profile(all_df, Wn, topics)
    print('infrastructure...')
    infra = run_infra(all_df)
    print('citation accrual...')
    cit = run_citation_unconditional(all_df)
    res = {'network': net, 'collaboration_adjustment': collab, 'community_profile': comm_profile,
           'topic_stability': stab, 'topics_enriched': topics, 'ai_profile': ai,
           'infrastructure': infra, 'citation_accrual': cit,
           'meta': {'n_total': int(len(all_df)), 'n_oa': int(all_df['oa_indexed'].sum()),
                    'n_fulltext': int(all_df['fulltext_ok'].sum()), 'ai_strict_n': ai['strict_n']}}
    with open(os.path.join(PROC, 'eco_analysis.json'), 'w', encoding='utf-8') as f:
        json.dump(jclean(res), f, ensure_ascii=False, indent=1)
    # summary prints
    print('network:', net['n_nodes'], net['n_edges'], net['n_communities'], net['modularity'], net['seed_stability'])
    print('periods:', [(p['period'], p['n_papers'], p['n_active_nodes'], p['n_edges'], p['density'], p['n_communities'], p['ari_vs_full_community']) for p in net['period_stats']])
    print('collab models:', [(m.get('model'), m.get('or_year'), m.get('p')) for m in collab['models']])
    print('std rates:', collab['observed_standardised'][0], collab['observed_standardised'][-2], collab['observed_standardised'][-1])
    print('LOO first OR range:', min(x['or_year'] for x in collab['leave_one_out_first']), max(x['or_year'] for x in collab['leave_one_out_first']))
    print('partner trend:', collab['partner_trend'], collab['partner_by_year'][0], collab['partner_by_year'][-1])
    print('topic stability mean/min:', np.mean([s['cos_mean'] for s in stab]), np.min([s['cos_min'] for s in stab]))
    print('AI strict:', ai['strict_n'], ai['strict_pct'], 'broad:', ai['broad_n'], ai['broad_pct'], 'overlap', ai['overlap_n'])
    print('AI citation models:', ai['ai_citation_models'])
    print('topic classes:', Counter(t['trajectory_class'] for t in topics))
    print('repo cols:', infra['repo_cols'])
    print('upset top:', infra['upset_combos'][:5])
    print('citation accrual:', cit['unconditional_accumulation'][0], cit['unconditional_accumulation'][-1])


if __name__ == '__main__':
    main()
