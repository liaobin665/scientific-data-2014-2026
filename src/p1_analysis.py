# -*- coding: utf-8 -*-
"""v5 P1 补充分析：平台链接类型的绝对年度数量；国际合作变化的构成/组内分解（Kitagawa）。
运行环境：Python 3.12。输出 data/processed/v5_p1.json + CSV。
"""
import os, json
import numpy as np
import pandas as pd
from paper_analysis import load_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, 'data', 'processed')
OUT = os.path.join(ROOT, 'outputs')

GENERIC = ['repo_figshare', 'repo_zenodo', 'repo_dryad', 'repo_osf', 'repo_mendeley_data', 'repo_dataverse', 'repo_kaggle']
SPECIAL = ['repo_ncbi', 'repo_ebi', 'repo_noaa_nasa', 'repo_usgs', 'repo_gbif', 'repo_dandi', 'repo_physionet',
           'repo_openneuro', 'repo_pangaea']
CODE = ['repo_github', 'repo_gitlab']
HF = ['repo_huggingface']


def to_num(s):
    if s.dtype == bool:
        return s.astype(int)
    return pd.to_numeric(s, errors='coerce').fillna(0).astype(int)


def platform_tables(df):
    ft = df[df['fulltext_ok'] == 1].copy()
    for c in set(GENERIC + SPECIAL + CODE + HF):
        if c in ft.columns:
            ft[c] = to_num(ft[c])
    G = ft[[c for c in GENERIC if c in ft.columns]].sum(axis=1) > 0
    S = ft[[c for c in SPECIAL if c in ft.columns]].sum(axis=1) > 0
    C = ft[[c for c in CODE if c in ft.columns]].sum(axis=1) > 0
    H = ft[[c for c in HF if c in ft.columns]].sum(axis=1) > 0
    ft['plat_generic'] = G.astype(int)
    ft['plat_special'] = S.astype(int)
    ft['plat_code'] = C.astype(int)
    ft['plat_hf'] = H.astype(int)
    rows = []
    for y, g in ft.groupby('year'):
        n = len(g); ng = int(g['plat_generic'].sum()); ns = int(g['plat_special'].sum())
        cg = int(((g['plat_generic'] == 1) & (g['plat_special'] == 0)).sum())
        cs = int(((g['plat_generic'] == 0) & (g['plat_special'] == 1)).sum())
        cb = int(((g['plat_generic'] == 1) & (g['plat_special'] == 1)).sum())
        cn = n - cg - cs - cb
        code = int(g['plat_code'].sum()); hf = int(g['plat_hf'].sum())
        d_or_c = int(((g['plat_generic'] == 1) | (g['plat_special'] == 1) | (g['plat_code'] == 1)).sum())
        rows.append({'year': int(y), 'n_ft': int(n), 'none_n': cn, 'generic_only_n': cg, 'specialised_only_n': cs,
                     'mixed_n': cb, 'any_data_n': int(ng if False else (cg + cs + cb)),
                     'code_n': code, 'huggingface_n': hf, 'data_or_code_n': d_or_c,
                     'none_pct': round(100 * cn / n, 1), 'generic_only_pct': round(100 * cg / n, 1),
                     'specialised_only_pct': round(100 * cs / n, 1), 'mixed_pct': round(100 * cb / n, 1),
                     'any_data_pct': round(100 * (cg + cs + cb) / n, 1), 'code_pct': round(100 * code / n, 1),
                     'data_or_code_pct': round(100 * d_or_c / n, 1)})
    yearly = pd.DataFrame(rows)
    # named platform absolute yearly counts (for supplement / Fig7)
    named = []
    for c in [x for x in GENERIC + SPECIAL + CODE + ['repo_huggingface', 'repo_supplementary', 'repo_other_repo'] if x in ft.columns]:
        for y, g in ft.groupby('year'):
            named.append({'platform_col': c, 'year': int(y), 'n': int(g[c].sum()), 'n_ft': int(len(g)),
                          'pct': round(100 * g[c].mean(), 1)})
    named = pd.DataFrame(named)
    # early/late averages
    e = yearly[yearly['year'] <= 2018]; l = yearly[(yearly['year'] >= 2022) & (yearly['year'] <= 2025)]
    summary = {}
    for col in ['none_n', 'generic_only_n', 'specialised_only_n', 'mixed_n', 'any_data_n', 'code_n', 'data_or_code_n']:
        summary[col] = {'early_annual_mean': round(float(e[col].mean()), 1), 'late_annual_mean': round(float(l[col].mean()), 1)}
    return yearly, named, summary


def kitagawa(df, factor_builder, early_years, late_years):
    d = df[df['year'].isin(early_years + late_years)].copy()
    d['is_intl'] = pd.to_numeric(d['is_international_collab'], errors='coerce').fillna(0).astype(float)
    d['grp'] = factor_builder(d)
    e = d[d['year'].isin(early_years)]; l = d[d['year'].isin(late_years)]
    def agg(x):
        g = x.groupby('grp')['is_intl'].agg(['mean', 'size'])
        g['w'] = g['size'] / len(x)
        return g
    ge, gl = agg(e), agg(l)
    idx = sorted(set(ge.index) | set(gl.index))
    pe = e['is_intl'].mean(); pl = l['is_intl'].mean()
    P0 = {}; P1 = {}; W0 = {}; W1 = {}
    for k in idx:
        P0[k] = float(ge.loc[k, 'mean']) if k in ge.index else 0.0
        P1[k] = float(gl.loc[k, 'mean']) if k in gl.index else 0.0
        W0[k] = float(ge.loc[k, 'w']) if k in ge.index else 0.0
        W1[k] = float(gl.loc[k, 'w']) if k in gl.index else 0.0
    rows = []
    comp = rate = 0.0
    for k in idx:
        c = (W1[k] - W0[k]) * (P1[k] + P0[k]) / 2.0
        r = (P1[k] - P0[k]) * (W1[k] + W0[k]) / 2.0
        comp += c; rate += r
        rows.append({'group': str(k), 'w_early': round(W0[k] * 100, 2), 'w_late': round(W1[k] * 100, 2),
                     'rate_early_pct': round(P0[k] * 100, 2), 'rate_late_pct': round(P1[k] * 100, 2),
                     'composition_contrib_pp': round(c * 100, 3), 'within_contrib_pp': round(r * 100, 3)})
    delta = (pl - pe) * 100
    return {
        'n_early': int(len(e)), 'n_late': int(len(l)),
        'rate_early_pct': round(pe * 100, 2), 'rate_late_pct': round(pl * 100, 2),
        'delta_pp': round(delta, 2),
        'composition_pp': round(comp * 100, 2), 'within_pp': round(rate * 100, 2),
        'composition_share_pct': round(100 * comp * 100 / delta, 1) if abs(delta) > 1e-9 else None,
        'within_share_pct': round(100 * rate * 100 / delta, 1) if abs(delta) > 1e-9 else None,
        'n_groups': len(idx), 'groups': sorted(rows, key=lambda x: x['composition_contrib_pp']),
    }


def main():
    df = load_data()
    yearly, named, summary = platform_tables(df)
    yearly.to_csv(os.path.join(PROC, 'v5_platform_types_by_year.csv'), index=False, encoding='utf-8-sig')
    named.to_csv(os.path.join(PROC, 'v5_platform_named_by_year.csv'), index=False, encoding='utf-8-sig')
    d = df[(df['year'] >= 2014) & (df['year'] <= 2025)].copy()
    early = list(range(2014, 2019)); late = list(range(2022, 2026))
    t = d.copy(); t['n_authors'] = pd.to_numeric(t['n_authors'], errors='coerce').fillna(1)
    top15 = t['first_country'].fillna('').value_counts().head(15).index.tolist()
    t['first_country_top'] = t['first_country'].fillna('').where(t['first_country'].fillna('').isin(top15), 'Other')
    t['team_bin'] = pd.cut(t['n_authors'], bins=[0, 1, 4, 9, 10 ** 6], labels=['1', '2-4', '5-9', '10+'])
    t['domain_modality'] = t['domain'].fillna('Unknown').astype(str) + ' | ' + t['primary_modality'].fillna('Unknown').astype(str)
    dec = {
        'domain': kitagawa(t, lambda x: x['domain'].fillna('Unknown').astype(str), early, late),
        'modality': kitagawa(t, lambda x: x['primary_modality'].fillna('Unknown').astype(str), early, late),
        'first_country': kitagawa(t, lambda x: x['first_country_top'], early, late),
        'team_size': kitagawa(t, lambda x: x['team_bin'].astype(str), early, late),
        'domain_modality': kitagawa(t, lambda x: x['domain_modality'], early, late),
    }
    rows = []
    for k, v in dec.items():
        rows.append({'factor': k, 'n_groups': v['n_groups'], 'rate_early_pct': v['rate_early_pct'],
                     'rate_late_pct': v['rate_late_pct'], 'delta_pp': v['delta_pp'],
                     'composition_pp': v['composition_pp'], 'within_pp': v['within_pp'],
                     'composition_share_pct': v['composition_share_pct'], 'within_share_pct': v['within_share_pct'],
                     'n_early': v['n_early'], 'n_late': v['n_late']})
    pd.DataFrame(rows).to_csv(os.path.join(PROC, 'v5_collab_decomposition.csv'), index=False, encoding='utf-8-sig')
    allgroups = []
    for k, v in dec.items():
        for g in v['groups']:
            allgroups.append({'factor': k, **g})
    pd.DataFrame(allgroups).to_csv(os.path.join(PROC, 'v5_collab_decomposition_groups.csv'), index=False, encoding='utf-8-sig')
    res = {'platform_types_by_year': yearly.to_dict(orient='records'), 'platform_type_summary': summary,
           'collab_decomposition': dec}
    with open(os.path.join(PROC, 'v5_p1.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print('platform types:')
    print(yearly[['year', 'n_ft', 'generic_only_n', 'specialised_only_n', 'mixed_n', 'none_n', 'any_data_pct', 'code_pct']].to_string(index=False))
    print('summary:', summary)
    print('\nKitagawa decomposition:')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
