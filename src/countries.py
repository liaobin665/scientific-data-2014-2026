# -*- coding: utf-8 -*-
"""机构地址 -> 国家识别（英文标准名 + 中文名）。"""
import re

# 别名(小写) -> 标准英文名
ALIASES = {
    # 常见多别名
    'uk': 'United Kingdom', 'u.k.': 'United Kingdom', 'united kingdom': 'United Kingdom',
    'england': 'United Kingdom', 'scotland': 'United Kingdom', 'wales': 'United Kingdom',
    'northern ireland': 'United Kingdom', 'great britain': 'United Kingdom', 'britain': 'United Kingdom',
    'usa': 'United States', 'u.s.a.': 'United States', 'us': 'United States', 'u.s.': 'United States',
    'united states': 'United States', 'united states of america': 'United States',
    'china': 'China', 'p.r. china': 'China', 'pr china': 'China', 'p.r.china': 'China',
    'peoples republic of china': 'China', "people's republic of china": 'China',
    'people’s republic of china': 'China', 'mainland china': 'China',
    'hong kong': 'China', 'hong kong sar': 'China', 'hong kong sar, china': 'China',
    'macau': 'China', 'macao': 'China', 'taiwan': 'China', 'taiwan, china': 'China',
    'republic of korea': 'South Korea', 'korea': 'South Korea', 'south korea': 'South Korea',
    'korea, republic of': 'South Korea', 'rok': 'South Korea',
    "korea (democratic people's republic of)": 'North Korea', 'north korea': 'North Korea',
    'russia': 'Russia', 'russian federation': 'Russia',
    'czech republic': 'Czechia', 'czechia': 'Czechia',
    'the netherlands': 'Netherlands', 'netherlands': 'Netherlands', 'holland': 'Netherlands',
    'vietnam': 'Vietnam', 'viet nam': 'Vietnam',
    'iran': 'Iran', 'islamic republic of iran': 'Iran',
    'turkey': 'Turkey', 'türkiye': 'Turkey', 'turkiye': 'Turkey',
    'uae': 'United Arab Emirates', 'united arab emirates': 'United Arab Emirates',
    'south africa': 'South Africa', 'republic of south africa': 'South Africa',
    'new zealand': 'New Zealand', 'saudi arabia': 'Saudi Arabia', 'kingdom of saudi arabia': 'Saudi Arabia',
    'switzerland': 'Switzerland', 'swiss confederation': 'Switzerland',
    'germany': 'Germany', 'deutschland': 'Germany', 'federal republic of germany': 'Germany',
    'france': 'France', 'french republic': 'France',
    'spain': 'Spain', 'kingdom of spain': 'Spain',
    'italy': 'Italy', 'italia': 'Italy',
    'japan': 'Japan', 'canada': 'Canada', 'australia': 'Australia', 'india': 'India',
    'brazil': 'Brazil', 'brasil': 'Brazil', 'mexico': 'Mexico', 'mexico city': 'Mexico',
    'singapore': 'Singapore', 'sweden': 'Sweden', 'norway': 'Norway', 'denmark': 'Denmark',
    'finland': 'Finland', 'belgium': 'Belgium', 'austria': 'Austria', 'poland': 'Poland',
    'portugal': 'Portugal', 'ireland': 'Ireland', 'greece': 'Greece', 'hungary': 'Hungary',
    'israel': 'Israel', 'egypt': 'Egypt', 'argentina': 'Argentina', 'chile': 'Chile',
    'colombia': 'Colombia', 'peru': 'Peru', 'pakistan': 'Pakistan', 'bangladesh': 'Bangladesh',
    'indonesia': 'Indonesia', 'malaysia': 'Malaysia', 'thailand': 'Thailand',
    'philippines': 'Philippines', 'sri lanka': 'Sri Lanka', 'nepal': 'Nepal',
    'ethiopia': 'Ethiopia', 'kenya': 'Kenya', 'nigeria': 'Nigeria', 'ghana': 'Ghana',
    'morocco': 'Morocco', 'tunisia': 'Tunisia', 'algeria': 'Algeria', 'uganda': 'Uganda',
    'tanzania': 'Tanzania', 'zimbabwe': 'Zimbabwe', 'cameroon': 'Cameroon', 'senegal': 'Senegal',
    'ukraine': 'Ukraine', 'romania': 'Romania', 'bulgaria': 'Bulgaria', 'croatia': 'Croatia',
    'serbia': 'Serbia', 'slovenia': 'Slovenia', 'slovakia': 'Slovakia', 'estonia': 'Estonia',
    'latvia': 'Latvia', 'lithuania': 'Lithuania', 'iceland': 'Iceland', 'luxembourg': 'Luxembourg',
    'malta': 'Malta', 'cyprus': 'Cyprus', 'qatar': 'Qatar', 'kuwait': 'Kuwait', 'oman': 'Oman',
    'jordan': 'Jordan', 'lebanon': 'Lebanon', 'iraq': 'Iraq', 'kazakhstan': 'Kazakhstan',
    'uzbekistan': 'Uzbekistan', 'azerbaijan': 'Azerbaijan', 'georgia': 'Georgia', 'armenia': 'Armenia',
    'belarus': 'Belarus', 'moldova': 'Moldova', 'albania': 'Albania', 'bosnia and herzegovina': 'Bosnia and Herzegovina',
    'north macedonia': 'North Macedonia', 'montenegro': 'Montenegro',
    'costa rica': 'Costa Rica', 'panama': 'Panama', 'cuba': 'Cuba', 'venezuela': 'Venezuela',
    'ecuador': 'Ecuador', 'bolivia': 'Bolivia', 'paraguay': 'Paraguay', 'uruguay': 'Uruguay',
    'guatemala': 'Guatemala', 'honduras': 'Honduras', 'nicaragua': 'Nicaragua',
    'cambodia': 'Cambodia', 'laos': 'Laos', 'myanmar': 'Myanmar', 'mongolia': 'Mongolia',
    'afghanistan': 'Afghanistan', 'fiji': 'Fiji', 'papua new guinea': 'Papua New Guinea',
    'madagascar': 'Madagascar', 'rwanda': 'Rwanda', 'mozambique': 'Mozambique',
    'botswana': 'Botswana', 'namibia': 'Namibia', 'zambia': 'Zambia', 'malawi': 'Malawi',
    'burkina faso': 'Burkina Faso', 'mali': 'Mali', 'niger': 'Niger', 'benin': 'Benin',
    'togo': 'Togo', 'guinea': 'Guinea', 'sierra leone': 'Sierra Leone', 'liberia': 'Liberia',
    'ivory coast': 'Ivory Coast', "côte d'ivoire": 'Ivory Coast', 'congo': 'Congo',
    'democratic republic of the congo': 'DR Congo', 'sudan': 'Sudan', 'south sudan': 'South Sudan',
    'somalia': 'Somalia', 'eritrea': 'Eritrea', 'libya': 'Libya', 'mauritania': 'Mauritania',
    'gabon': 'Gabon', 'angola': 'Angola', 'botswana': 'Botswana', 'lesotho': 'Lesotho',
    'eswatini': 'Eswatini', 'swaziland': 'Eswatini',
    'syria': 'Syria', 'yemen': 'Yemen', 'palestine': 'Palestine',
    'cayman islands': 'Cayman Islands', 'bermuda': 'Bermuda', 'puerto rico': 'Puerto Rico',
}

CN_NAMES = {
    'China': '中国', 'United States': '美国', 'United Kingdom': '英国', 'Germany': '德国',
    'France': '法国', 'Japan': '日本', 'Canada': '加拿大', 'Australia': '澳大利亚',
    'Italy': '意大利', 'Spain': '西班牙', 'Netherlands': '荷兰', 'Switzerland': '瑞士',
    'Sweden': '瑞典', 'Norway': '挪威', 'Denmark': '丹麦', 'Finland': '芬兰', 'Belgium': '比利时',
    'Austria': '奥地利', 'Poland': '波兰', 'Portugal': '葡萄牙', 'Ireland': '爱尔兰',
    'Greece': '希腊', 'Hungary': '匈牙利', 'Czechia': '捷克', 'South Korea': '韩国',
    'Singapore': '新加坡', 'India': '印度', 'Brazil': '巴西', 'Mexico': '墨西哥',
    'Russia': '俄罗斯', 'Ukraine': '乌克兰', 'Turkey': '土耳其', 'Israel': '以色列',
    'Saudi Arabia': '沙特阿拉伯', 'United Arab Emirates': '阿联酋', 'South Africa': '南非',
    'Egypt': '埃及', 'Kenya': '肯尼亚', 'Nigeria': '尼日利亚', 'Ethiopia': '埃塞俄比亚',
    'Iran': '伊朗', 'Pakistan': '巴基斯坦', 'Bangladesh': '孟加拉国', 'Indonesia': '印度尼西亚',
    'Malaysia': '马来西亚', 'Thailand': '泰国', 'Vietnam': '越南', 'Philippines': '菲律宾',
    'New Zealand': '新西兰', 'Argentina': '阿根廷', 'Chile': '智利', 'Colombia': '哥伦比亚',
    'Peru': '秘鲁', 'Taiwan': '中国台湾', 'Hong Kong': '中国香港', 'Romania': '罗马尼亚',
    'Bulgaria': '保加利亚', 'Croatia': '克罗地亚', 'Serbia': '塞尔维亚', 'Slovenia': '斯洛文尼亚',
    'Slovakia': '斯洛伐克', 'Estonia': '爱沙尼亚', 'Latvia': '拉脱维亚', 'Lithuania': '立陶宛',
    'Iceland': '冰岛', 'Luxembourg': '卢森堡', 'Malta': '马耳他', 'Cyprus': '塞浦路斯',
    'Qatar': '卡塔尔', 'Kuwait': '科威特', 'Jordan': '约旦', 'Lebanon': '黎巴嫩', 'Iraq': '伊拉克',
    'Kazakhstan': '哈萨克斯坦', 'Nepal': '尼泊尔', 'Sri Lanka': '斯里兰卡', 'Morocco': '摩洛哥',
    'Tunisia': '突尼斯', 'Algeria': '阿尔及利亚', 'Ghana': '加纳', 'Uganda': '乌干达',
    'Tanzania': '坦桑尼亚', 'Zimbabwe': '津巴布韦', 'Senegal': '塞内加尔', 'Cameroon': '喀麦隆',
}

_NON_COUNTRY_SUFFIX = {
    'usa', 'uk', 'us', 'u.s.a.', 'u.s.', 'u.k.', 'china', 'cn',
}


def _norm_token(t):
    t = t.strip().strip('.;:').lower()
    t = t.replace('\xa0', ' ')
    t = re.sub(r'\s+\d[\d\-\s]*$', '', t)  # 去邮编（如 "Beijing 100084"）
    t = re.sub(r'^\d[\d\-\s]*', '', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t


def infer_country(address):
    """从机构地址字符串推断国家，失败返回 ''。"""
    if not address:
        return ''
    parts = [p for p in re.split(r'[,;]', address) if p.strip()]
    # 从右往左扫描最多4个片段
    for p in reversed(parts[-4:]):
        t = _norm_token(p)
        if not t:
            continue
        if t in ALIASES:
            return ALIASES[t]
        # 处理 "China 100084" 之类
        t2 = re.sub(r'\s*\d{3,}.*$', '', t).strip()
        if t2 in ALIASES:
            return ALIASES[t2]
        # 包含关系：如 "hong kong sar, china"
        for alias in ('united kingdom', 'united states', 'south korea', 'saudi arabia', 'south africa',
                      'new zealand', 'united arab emirates', 'china', 'taiwan', 'hong kong'):
            if alias in t:
                return ALIASES[alias]
    return ''


def country_cn(c):
    if not c:
        return ''
    return CN_NAMES.get(c, c)
