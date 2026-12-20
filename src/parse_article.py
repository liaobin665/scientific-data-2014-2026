# -*- coding: utf-8 -*-
"""解析单篇 Nature Scientific Data 文章 HTML，抽取核心元数据、作者机构/国家、正文各章节、数据仓库链接等。"""
import re
from html import unescape
from bs4 import BeautifulSoup
from countries import infer_country, country_cn

KEEP_SECTIONS = [
    'Background & Summary', 'Background and Summary', 'Methods', 'Data Records',
    'Technical Validation', 'Usage Notes', 'Data availability', 'Data Availability',
    'Code availability', 'Code Availability', 'Research design', 'Statistical analysis',
    'Validation', 'Potential use', 'Limitations', 'Ethics',
]

REPO_RULES = [
    ('figshare', ['figshare.com', 'figshare.org', '10.6084/m9.figshare']),
    ('zenodo', ['zenodo.org', '10.5281/zenodo']),
    ('dryad', ['datadryad.org', '10.5061/dryad']),
    ('osf', ['osf.io']),
    ('mendeley_data', ['data.mendeley.com']),
    ('dataverse', ['dataverse']),
    ('pangaea', ['pangaea.de', 'doi.pangaea.de']),
    ('github', ['github.com']),
    ('gitlab', ['gitlab.com']),
    ('kaggle', ['kaggle.com']),
    ('huggingface', ['huggingface.co']),
    ('ncbi', ['ncbi.nlm.nih.gov', 'ncbi.nlm', 'sra', 'genbank', 'bioproject', 'pubmed']),
    ('ebi', ['ebi.ac.uk', 'pride.ebi', 'metabolights', 'arrayexpress', 'biostudies']),
    ('noaa_nasa', ['noaa.gov', 'nasa.gov', 'earthdata.nasa.gov', 'nsidc.org']),
    ('usgs', ['usgs.gov']),
    ('gbif', ['gbif.org']),
    ('dandi', ['dandiarchive.org']),
    ('physionet', ['physionet.org']),
    ('openneuro', ['openneuro.org']),
    ('software_heritage', ['archive.softwareheritage.org']),
    ('supplementary', ['static-content.springer.com', 'MOESM']),
    ('other_repo', ['doi.org/10.', 'data.bris', 'data.', 'datasets.', '.org/dataset', '.io/dataset']),
]


def _meta(soup, keys):
    """按 name/property 取 meta content，返回列表。"""
    vals = []
    for k in keys:
        for m in soup.find_all('meta', attrs={'name': k}):
            v = m.get('content')
            if v:
                vals.append(v.strip())
        if not vals:
            for m in soup.find_all('meta', attrs={'property': k}):
                v = m.get('content')
                if v:
                    vals.append(v.strip())
    return vals


def _clean(s):
    s = unescape(s or '')
    s = re.sub(r'\s+', ' ', s)
    return s.strip()


def parse_authors_and_affiliations(soup):
    """返回 authors 列表(dict: name, affiliations, countries), aff_list。"""
    raw_authors = _meta(soup, ['citation_author', 'dc.creator'])
    seen = set()
    names = []
    for a in raw_authors:
        # "Family, Given" -> "Given Family"
        if ',' in a:
            fam, giv = a.split(',', 1)
            nm = (giv.strip() + ' ' + fam.strip()).strip()
        else:
            nm = a.strip()
        if nm and nm not in seen:
            seen.add(nm)
            names.append(nm)

    aff_map = {}  # author name -> [affiliation strings]
    aff_list = []
    ol = soup.select_one('ol.c-article-author-affiliation__list')
    if ol:
        for li in ol.find_all('li', recursive=False):
            addr_el = li.select_one('.c-article-author-affiliation__address')
            addr = _clean(addr_el.get_text(' ', strip=True)) if addr_el else ''
            auth_el = li.select_one('.c-article-author-affiliation__authors-list')
            authors_txt = _clean(auth_el.get_text(' ', strip=True)) if auth_el else ''
            aff_list.append({'address': addr, 'authors': authors_txt})
            for an in re.split(r'\s*&\s*|\s*,\s*(?=[A-Z])', authors_txt):
                an = an.strip()
                if an:
                    aff_map.setdefault(an, []).append(addr)
    if not aff_list:
        insts = _meta(soup, ['citation_author_institution'])
        for i in insts:
            aff_list.append({'address': _clean(i), 'authors': ''})

    # 名称匹配（容忍缩写/变体）
    all_auth_lines = []
    for a in aff_list:
        for x in re.split(r'\s*&\s*|\s*,\s*(?=[A-Z])', a['authors']):
            x = x.strip()
            if x and x not in all_auth_lines:
                all_auth_lines.append(x)

    def find_affs(nm):
        out = list(aff_map.get(nm, []))
        if out:
            return out
        # 反向模糊匹配
        for line in all_auth_lines:
            if line == nm or line.endswith(nm) or nm.endswith(line):
                for a in aff_list:
                    if line in re.split(r'\s*&\s*|\s*,\s*(?=[A-Z])', a['authors']) and a['address'] not in out:
                        out.append(a['address'])
        return out

    authors = []
    for nm in names:
        affs = find_affs(nm)
        ctrys = []
        for ad in affs:
            c = infer_country(ad)
            if c and c not in ctrys:
                ctrys.append(c)
        authors.append({'name': nm, 'affiliations': affs, 'countries': ctrys})

    # 若都没解析到国家，用 meta institution 兜底
    if not any(a['countries'] for a in authors):
        insts = _meta(soup, ['citation_author_institution'])
        ctrys = []
        for i in insts:
            c = infer_country(i)
            if c and c not in ctrys:
                ctrys.append(c)
        if ctrys:
            for a in authors:
                a['countries'] = list(ctrys)

    # 通讯作者
    corr_names, corr_emails = [], []
    corr_p = soup.select_one('#corresponding-author-list')
    if corr_p:
        for a in corr_p.find_all('a', href=True):
            nm = _clean(a.get_text(' ', strip=True))
            if nm and nm not in corr_names:
                corr_names.append(nm)
            href = a['href']
            if href.startswith('mailto:'):
                em = href[7:].split('?')[0]
                if em not in corr_emails:
                    corr_emails.append(em)
    corr_countries = []
    for a in authors:
        for cn in corr_names:
            if cn == a['name'] or a['name'].endswith(cn) or cn.endswith(a['name']) or a['name'].split()[-1] == cn.split()[-1]:
                for c in a['countries']:
                    if c not in corr_countries:
                        corr_countries.append(c)
    return authors, aff_list, corr_names, corr_emails, corr_countries


def parse_sections(soup):
    """解析正文主章节 -> (dict(title -> text), 正文内链列表)。"""
    sections = {}
    links = []
    scope = soup.find('div', class_=re.compile('c-article-body')) or soup
    for sec in scope.find_all('section', attrs={'data-title': True}):
        title = _clean(sec.get('data-title'))
        txt = _clean(sec.get_text(' ', strip=True))
        if title in sections:
            continue
        if title in ('Abstract', 'Inline Recommendations', 'References', 'Acknowledgements',
                     'Author information', 'Ethics declarations', 'Additional information',
                     'Rights and permissions', 'About this article', 'Article PDF',
                     'Similar content being viewed by others', 'Explore related subjects',
                     'Cite this article', 'Share this article'):
            continue
        if len(txt) < 5:
            continue
        sections[title] = txt[:26000]
        for a in sec.find_all('a', href=True):
            href = a['href'].strip()
            if href.startswith('http') and href not in links:
                if 'nature.com' in href or 'doi.org/10.1038' in href:
                    continue
                links.append(href)
    return sections, links


def parse_links(sections, urls):
    """按正文内链与正文关键词识别数据/代码仓库类型。"""
    repos = {}
    for u in urls:
        low = u.lower()
        for name, pats in REPO_RULES:
            if any(p in low for p in pats):
                repos.setdefault(name, []).append(u)
                break
    # 正文里提到的仓库关键词（即使没给链接）
    blob = ' '.join(sections.values()).lower()
    repo_kw = []
    for name, pats in [('figshare', ['figshare']), ('zenodo', ['zenodo']), ('dryad', ['dryad']),
                       ('osf', ['osf.io', 'osf ']), ('mendeley_data', ['mendeley data']),
                       ('github', ['github']), ('ncbi', ['ncbi', 'sra', 'genbank', 'bioproject']),
                       ('ebi', ['ebi.ac.uk', 'metabolights', 'pride', 'arrayexpress']),
                       ('pangaea', ['pangaea']), ('kaggle', ['kaggle']),
                       ('huggingface', ['huggingface']), ('gbif', ['gbif']),
                       ('physionet', ['physionet']), ('openneuro', ['openneuro']),
                       ('dataverse', ['dataverse']), ('supplementary_only', ['supplementary information'])]:
        if any(k in blob for k in pats):
            repo_kw.append(name)
    return urls, {k: v for k, v in repos.items()}, repo_kw


def parse_article_html(html, suffix=''):
    soup = BeautifulSoup(html, 'html.parser')
    out = {'doi_suffix': suffix}

    title = (_meta(soup, ['citation_title', 'dc.title']) or [''])[0]
    out['title'] = _clean(title)
    doi = (_meta(soup, ['citation_doi', 'prism.doi']) or [''])[0].replace('doi:', '')
    out['doi'] = doi
    out['article_type'] = (_meta(soup, ['citation_article_type']) or [''])[0]
    out['journal'] = (_meta(soup, ['citation_journal_title', 'prism.publicationName']) or [''])[0]

    # 日期
    od = (_meta(soup, ['citation_online_date', 'prism.publicationDate', 'dc.date']) or [''])[0]
    od = od.replace('/', '-')
    out['online_date'] = od[:10]
    out['year'] = od[:4]
    out['volume'] = (_meta(soup, ['citation_volume', 'prism.volume']) or [''])[0]
    out['issue'] = (_meta(soup, ['citation_issue', 'prism.number']) or [''])[0]
    out['first_page'] = (_meta(soup, ['citation_firstpage', 'prism.startingPage']) or [''])[0]
    out['last_page'] = (_meta(soup, ['citation_lastpage', 'prism.endingPage']) or [''])[0]

    # 摘要
    abs_meta = (_meta(soup, ['dc.description', 'description']) or [''])[0]
    abs_el = soup.select_one('#Abs1-content')
    abstract = _clean(abs_el.get_text(' ', strip=True)) if abs_el else _clean(abs_meta)
    out['abstract'] = abstract

    # 学科主题
    subjects = [_clean(x.get_text(' ', strip=True)) for x in soup.select('li.c-article-subject-list__subject')]
    if not subjects:
        subjects = [_clean(x) for x in _meta(soup, ['dc.subject'])]
    seen, subs = set(), []
    for s in subjects:
        if s and s not in seen:
            seen.add(s)
            subs.append(s)
    out['subjects'] = subs

    authors, aff_list, corr_names, corr_emails, corr_countries = parse_authors_and_affiliations(soup)
    out['authors'] = authors
    out['affiliations'] = aff_list
    out['corresponding_authors'] = corr_names
    out['corresponding_emails'] = corr_emails
    out['corresponding_countries'] = corr_countries

    # 国家汇总
    countries = []
    for a in authors:
        for c in a['countries']:
            if c not in countries:
                countries.append(c)
    out['countries'] = countries
    out['country_cn'] = country_cn(countries[0]) if countries else ''

    # 章节
    sections, links = parse_sections(soup)
    out['sections'] = sections
    out['full_text_available'] = any(k in sections for k in ('Background & Summary', 'Methods', 'Data Records'))
    out['section_titles'] = list(sections.keys())

    # 链接与仓库
    urls, repos, repo_kw = parse_links(sections, links)
    out['external_links'] = urls[:120]
    out['repos'] = repos
    out['repo_keywords'] = repo_kw
    out['n_repo_hosts'] = len([k for k in repos if k not in ('supplementary', 'other_repo')])

    # 参考文献 / 图表
    out['n_references'] = len(re.findall(r'id="ref-CR', html))
    out['n_figures'] = len(soup.find_all('figure'))
    out['n_tables'] = len(soup.find_all('table'))
    out['is_open_access'] = 'creativecommons.org' in html

    # 全文总长度
    out['full_text_chars'] = sum(len(v) for k, v in sections.items() if k not in ('Code availability', 'Data availability'))
    return out
