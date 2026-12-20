# -*- coding: utf-8 -*-
"""从解析后的文章记录中规则抽取：领域、行数/样本量、特征数、数据集大小、模态、标签、ML任务、数据整合类型等。
（所有正则预编译；仅扫描标题/摘要/关键章节前若干字符，兼顾速度与召回。）"""
import re

NUM = r'(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)'
UNIT_ROW = (r'\b(samples?|records?|participants?|patients?|subjects?|individuals?|observations?|entries?|rows?|'
            r'data points?|datapoints?|images?|image slices?|videos?|video clips?|audio (?:clips?|recordings?|files?)|'
            r'clips?|scans?|sequences?|genomes?|genome assemblies?|species?|cells?|events?|instances?|documents?|'
            r'sentences?|tweets?|posts?|files?|time points?|timepoints?|measurements?|trials?|sites?|locations?|'
            r'patients?-?days?|person-?days?|households?|firms?|countries?|cities?|stations?|transcripts?|'
            r'variants?|strains?|isolates?|specimens?|occurrences?|satellite images?|tiles?|frames?|epochs?|'
            r'windows?|segments?|questions?|reviews?|abstracts?|articles?|papers?|users?|nodes?|edges?|pairs?)\b')

FEAT_UNITS = (r'(features?|variables?|attributes?|columns?|fields?|predictors?|covariates?|parameters?|'
              r'indicators?|channels?|sensors?|bands?|measurements?|descriptors?|metrics?|dimensions?|'
              r'feature variables?|clinical variables?|demographic variables?|environmental variables?|'
              r'input variables?|independent variables?)')

_MODALITY_RAW = {
    '表格/结构化': [r'\btabular\b', r'\bcsv\b', r'\bspreadsheet', r'\bxlsx?\b', r'\bexcel\b',
                r'\brows? and columns?\b', r'\brelational database\b', r'\bsurvey\b', r'\bquestionnaire\b',
                r'\bstructured data\b', r'\btables?\b', r'\bmetadata\b'],
    '时间序列/传感器': [r'time[- ]series', r'time-series', r'\bhourly\b', r'\bminute[- ]level\b',
                  r'wearable', r'acceleromet', r'gyroscope', r'\bsensor', r'\biots?\b', r'\btrajector',
                  r'\belectrocardiog', r'\becg\b', r'\beeg\b', r'\bemg\b', r'\bactigraphy\b',
                  r'\bphotoplethysmog', r'\bppg\b', r'\btime[- ]stamped\b', r'\bheart rate\b',
                  r'\btime[- ]aligned\b', r'\bcontinuous (?:recordings?|measurements?)\b',
                  r'\blongitudinal (?:data|records?|measurements?)\b'],
    '图像/影像': [r'\bimages?\b', r'\bimaging\b', r'\bmri\b', r'\bct scan', r'\bx-?ray', r'radiograph',
               r'\bmammogra', r'\bmicroscop', r'\bhistopatholog', r'\bphotograph', r'\bsatellite (?:imagery|images?)',
               r'\bremote sensing\b', r'\bcameras?\b', r'\bvideo frames?\b', r'\bscans?\b',
               r'\bfundus\b', r'\botoscopy\b', r'\bultrasound\b', r'\bpathology\b'],
    '视频': [r'\bvideos?\b', r'\bvideo clips?\b', r'\bfootage\b'],
    '音频/语音': [r'\baudio\b', r'\bspeech\b', r'\bacoustic\b', r'\bsounds?\b', r'\bvoice\b', r'\bmusic\b'],
    '文本/自然语言': [r'\btext\b', r'\bcorpus\b', r'\bnlp\b', r'natural language', r'\btweets?\b',
                 r'\bsentences?\b', r'\bdocuments?\b', r'\babstracts?\b', r'\bliterature\b', r'\blegal\b',
                 r'\bclinical notes?\b', r'\btranscripts?\b', r'\bdialogue\b', r'\bchat\b', r'\bnews\b'],
    '基因组/组学': [r'\bgenome', r'\bgenomic', r'\bdna\b', r'\brna\b', r'\bsequenc(?:e|ing)',
                r'transcriptom', r'metagenom', r'\bproteom', r'metabolom', r'single[- ]cell', r'\bscrna',
                r'\bvariant', r'\bexom', r'\bassembly\b', r'\bannotation\b', r'\bgene expression',
                r'\b16s\b', r'\bmicrobiom', r'\bchip[- ]seq', r'\brna[- ]seq', r'\bgwas\b', r'\bsnp',
                r'\bprotein', r'\bmetabolite', r'\bamplicon', r'\bkmer', r'\bcontigs?\b'],
    '地理空间/遥感': [r'geospatial', r'georeferenc', r'\bgis\b', r'remote sensing',
                 r'\blandsat\b', r'\bmodis\b', r'\bsentinel\b', r'\belevation\b',
                 r'\braster\b', r'\bgridded\b', r'\breanalysis\b', r'\bclimatolog',
                 r'\bweather stations?\b', r'\bmeteorolog', r'\bprecipitation (?:data|dataset|records|product)',
                 r'\bland cover\b', r'\bgeolocation\b', r'\bcatchment\b', r'\bwatershed\b',
                 r'\bgeo-?referenced', r'\b(?:spatial|geospatial) (?:data|database|dataset|distribution|patterns?|grids?|layers?)\b',
                 r'\blat(?:itude)?[- /]lon(?:gitude)?\b', r'\bcoordinates?\s+(?:system|grid|data)\b',
                 r'\b(?:global|climate|land|soil|risk|habitat|flood|drought|fire|population)\s+maps?\b'],
    '分子/化学结构': [r'\bquantum chemistry\b', r'\bquantum-chemical\b', r'\bconformers?\b', r'\bmolecul',
                 r'\bcrystal structure', r'\bcrystallograph', r'\bchemical (?:structure|properties|database|space)',
                 r'\bprotein structure', r'\bdensity functional', r'\bforce field', r'\bphotovoltaic\b',
                 r'\bcompounds?\b', r'\bhamiltonian\b', r'\bpotential energy surface\b', r'\bpeptides?\b',
                 r'\bmaterials? (?:properties|database|project)\b'],
    '网络/图': [r'\bgraph\b', r'\bnetwork\b', r'\bnodes?\b', r'\bedges?\b', r'knowledge graph',
             r'\binteraction network\b', r'\bconnectom', r'\btraffic network\b', r'\bsocial network\b'],
    '临床/电子病历': [r'electronic health record', r'\behr\b', r'\belectronic medical record', r'\bclinical\b',
                 r'\bpatients?\b', r'\bhospital', r'\bicu\b', r'\bintensive care\b', r'\bcohort\b',
                 r'\bregistry\b', r'\bdiagnos', r'\bprescription', r'\badmission', r'\bmedical record'],
    '仿真/合成': [r'\bsynthetic\b', r'\bsimulated\b', r'\bsimulation\b', r'\bdigital twin\b',
             r'\bbenchmark\b', r'\bground truth\b'],
}
MODALITY_RULES = {k: [re.compile(p) for p in v] for k, v in _MODALITY_RAW.items()}

_DOMAIN_RAW = [
    ('医学影像', [r'radiolog', r'medical imaging', r'\bmri\b', r'\bct\b', r'\bhistopatholog', r'\bx-?ray',
              r'\bultrasound\b', r'\bfundus\b', r'\bretinal\b', r'\bmammogra', r'\bpet\b', r'\bpathology image',
              r'image dataset', r'\bsegmentation\b']),
    ('临床医学', [r'\bclinical\b', r'\bpatients?\b', r'\bdisease', r'\bdiagnos', r'\bcancer\b', r'\btumor',
              r'\bmortality\b', r'\bhospital\b', r'\bicu\b', r'\behr\b', r'\bmedicine\b', r'\bsurgery\b',
              r'\btherapy\b', r'\bcohort\b', r'\bhealth record', r'\bcardiac\b', r'\bcardio', r'\bdiabet',
              r'\bsepsis\b', r'\bstroke\b', r'\bpharmac', r'\bdrug\b', r'\bemergency\b', r'\bnursing\b']),
    ('神经科学/脑科学', [r'\bneuro', r'\bbrain\b', r'\bparkinson', r'\balzheimer', r'\bepilep', r'\beeg\b',
                  r'\bfmri\b', r'\bcognit', r'\bmental\b', r'\bpsychiatr', r'\bdepress', r'\baneurysm',
                  r'\bconnectom', r'\bspinal\b', r'\bsleep\b']),
    ('公共卫生/流行病学', [r'\bpublic health\b', r'\bepidemiolog', r'\bsurveillance\b', r'\bpandemic\b',
                   r'\bcovid', r'\bmortality\b', r'\bscreening\b', r'\bhealth\b', r'\bglobal burden\b',
                   r'\bnutrition\b', r'\bobesity\b', r'\bsmoking\b', r'\bvaccin', r'\bpopulation health\b']),
    ('基因组学/分子生物学', [r'\bgenom', r'\bdna\b', r'\brna\b', r'\bsequenc', r'\btranscriptom', r'\bproteom',
                    r'\bmetabolom', r'\bsingle[- ]cell', r'\bgene\b', r'\bprotein', r'\bmolecular\b',
                    r'\bmicrobiom', r'\bmetagenom', r'\bgwas\b', r'\bvariant', r'\bcell\b', r'\bchromosom']),
    ('生态/进化/生物多样性', [r'\bspecies\b', r'\bbiodiversity\b', r'\becolog', r'\bevolution', r'\bplant',
                    r'\banimal\b', r'\bfish', r'\bbird', r'\binsect', r'\bforest\b', r'\bvegetation\b',
                    r'\bwildlife\b', r'\bhabitat\b', r'\btaxonom', r'\bfauna\b', r'\bflora\b', r'\bphenolog',
                    r'\bgrassland\b', r'\bocean\b', r'\bmarine\b', r'\bmicrobe\b', r'\bfungi']),
    ('地球/气候/遥感', [r'\bclimate\b', r'\bweather\b', r'\bremote sensing\b', r'\bsatellite\b', r'\bgeolog',
                  r'\bearthquake\b', r'\bseismic\b', r'\bprecipitation\b', r'\btemperature\b', r'\bhydrolog',
                  r'\bglacier\b', r'\bice\b', r'\batmosphere', r'\bocean\b', r'\bsoil\b', r'\blandsat\b',
                  r'\bmodis\b', r'\bsentinel\b', r'\bgeograph', r'\bgeospatial\b', r'\bterrain\b']),
    ('农业/食品/植物', [r'\bagricultur', r'\bcrop', r'\bfarm', r'\bfood\b', r'\bsoil\b', r'\byield\b',
                  r'\blivestock\b', r'\bcattle\b', r'\bplant\b', r'\bseed\b', r'\bforest\b', r'\bfruit\b',
                  r'\bwheat\b', r'\brice\b', r'\bmaize\b', r'\baquacultur', r'\bfishery\b', r'\bmushroom']),
    ('工程/材料/能源', [r'\bmaterial', r'\bengineering\b', r'\benergy\b', r'\bbattery\b', r'\bsolar\b',
                  r'\bwind\b', r'\bpower\b', r'\belectric', r'\bmechanical\b', r'\bmanufactur', r'\bmachine\b',
                  r'\bmetal\b', r'\balloy\b', r'\bnanomaterial', r'\bsemiconductor\b', r'\bthermal\b',
                  r'\btraffic\b', r'\btransport', r'\bvehicle\b', r'\bbuilding', r'\bstructural\b']),
    ('计算机/人工智能', [r'\bmachine learning\b', r'\bdeep learning\b', r'\bneural network', r'\bcomputer vision\b',
                 r'\bbenchmark\b', r'\bnlp\b', r'\bdataset for\b', r'\bsegmentation\b', r'\bdetection\b',
                 r'\blanguage model\b', r'\bsoftware\b', r'\bsource code\b', r'\bdatabase\b']),
    ('社会科学/经济', [r'\bsocial\b', r'\beconomic', r'\bgender\b', r'\blabou?r\b', r'\bemployment\b',
                 r'\beducation\b', r'\bpolitical\b', r'\bpolicy\b', r'\bhousehold\b', r'\bfinanc',
                 r'\btrade\b', r'\bcrime\b', r'\blegal\b', r'\bpopulation\b', r'\bsurvey\b',
                 r'\bpandemic\b', r'\bwork and family\b', r'\bdemograph']),
    ('物理/天文', [r'\bastronom', r'\bgalax', r'\bstar\b', r'\bplanetary\b', r'\bcosmolog', r'\bparticle\b',
               r'\bphysics\b', r'\bquantum\b', r'\bplasma\b', r'\boptic', r'\bspectroscop', r'\bsolar\b']),
    ('化学/化工', [r'\bchemistr', r'\bchemical\b', r'\bmolecule', r'\bcatalyst', r'\bcompound', r'\bmetabolite\b',
               r'\breaction\b', r'\bpolymer\b', r'\bcrystal\b']),
]
DOMAIN_RULES = [(d, [re.compile(p) for p in pats]) for d, pats in _DOMAIN_RAW]
DOMAIN_CN = {d: d for d, _ in _DOMAIN_RAW}
DOMAIN_CN['其他/综合'] = '其他/综合'

_TASK_RAW = [
    ('分类', [r'classif', r'\bdiagnos', r'\bpredict(?:ing|s|ed)? (?:the )?(?:presence|risk|occurrence|category|class|type|label|severity|status|outcome|disease|survival)', r'\bbinary\b', r'multi-?class', r'\bphenotype prediction', r'\bdetection of\b']),
    ('回归', [r'regress', r'\bpredict(?:ing|s|ed)? (?:the )?(?:value|concentration|level|yield|speed|duration|temperature|biomass|age|height|weight|price|score|flux|emission|amount|rate)', r'\bestimat(?:e|ing) (?:the )?(?:value|concentration|level|yield|speed|duration|biomass|flux|emission|amount|rate|age|height|weight)', r'\bquantif', r'\bcontinuous (?:target|outcome|variable)']),
    ('时间序列预测', [r'forecast', r'\bfuture\b', r'\bprojection', r'\bprojected\b', r'time series prediction', r'\bpredict(?:ing|s)? (?:future|next)', r'\btemporal prediction', r'\btrend prediction']),
    ('分割', [r'segmentation', r'\bsegment(?:ing|ed)?\b']),
    ('检测', [r'\bdetect(?:ion|ing|ed)?\b', r'\banomaly detection\b', r'\bobject detection\b', r'\boutlier']),
    ('聚类/无监督', [r'\bcluster', r'\bunsupervised\b', r'\bembedding', r'dimensionality reduction', r'\brepresentation learning\b']),
    ('生成/合成/仿真', [r'\bgenerat(?:e|ive|ion)\b', r'\bsynthetic\b', r'\bsimulat', r'\baugment', r'\bimput']),
    ('因果推断', [r'\bcausal\b', r'\btreatment effect', r'\bcounterfactual', r'\binstrumental variable', r'\bdifference-in-differences']),
    ('生存分析', [r'\bsurvival\b', r'\bhazard\b', r'time-to-event']),
    ('NLP任务', [r'named entity', r'\bsentiment\b', r'\bquestion answering\b', r'\bsummari[sz]', r'\btranslation\b', r'\blanguage model\b', r'\btext classif', r'\btopic model']),
    ('推荐/排序/检索', [r'\brecommend', r'\branking\b', r'\bretrieval\b']),
]
TASK_RULES = [(t, [re.compile(p) for p in pats]) for t, pats in _TASK_RAW]

_INTEG_RAW = [
    (r'data integration|integrated\s+(?:dataset|data|database)|integrat\w+\s+(?:\d+\s+|multiple\s+|several\s+|various\s+|heterogeneous\s+|existing\s+|public\s+|multi(?:-|\s)?)+(?:datasets?|cohorts?|studies|sources?|databases?|repositories|registries|platforms)', 2.5, 'A_多源同构合并'),
    (r'integrat\w*\s+(?:data|datasets?|cohorts?|sources?|databases?|repositories|existing\s+data|public\s+data|heterogeneous\s+data)', 2.0, 'A_多源同构合并'),
    (r'harmoni[sz]\w+', 2.0, 'A_多源同构合并'),
    (r'(?:pool(?:ed|ing)|combin(?:ed|ing|e)|merg(?:ed|ing|e)|fusing|fused|aggregat(?:ed|ing))\s+(?:data\s+|datasets?\s+|cohorts?\s+|studies\s+|samples\s+)?(?:from|across|of)\s+(?:\d+|multiple|several|various|different|two or more|existing|public)', 2.0, 'A_多源同构合并'),
    (r'(?:pooled|combined|merged|integrated)\s+(?:multi-?\w+\s+)?(?:cohorts?|datasets?|studies|analys[ie]s)', 2.0, 'A_多源同构合并'),
    (r'multi-?(?:center|centre|site)-?\s*(?:study|dataset|data|cohort|trial|cohorts?|datasets?)', 1.0, 'A_多源同构合并'),
    (r'multi-?(?:source|cohort)', 2.0, 'A_多源同构合并'),
    (r'federated\s+(?:learning|data|database|dataset)', 1.5, 'A_多源同构合并'),
    (r'(?:several|multiple|various|different|heterogeneous)\s+(?:public\s+|open\s+|existing\s+)?(?:datasets|data sources|cohorts|databases|repositories)', 1.0, 'A_多源同构合并'),
    (r'(?:record|data)\s+linkage|linked\s+(?:dataset|data|records)|(?:merge\w*|join\w*|link\w*)\s+[^.]{0,60}\b(?:by|using|on|via)\s+(?:a\s+)?(?:common\s+)?(?:key|identifier|id|geocod|postcode|zip|time|date|coordinates?|species|name)', 2.5, 'B_关联键连接'),
    (r'cross-?walk|geocod\w+\s+(?:to|with|address)|spatial(?:ly)?\s+join\w*|link\w*\s+(?:to|with)\s+(?:external|environmental|climate|socioeconomic|meteorological|geospatial)\s+(?:data|covariates|variables|datasets|information)', 2.0, 'B_关联键连接'),
    (r'(?:link(?:ed|ing)?|match(?:ed|ing)?|join(?:ed|ing)?|merg(?:ed|ing)?|combin(?:ed|ing)?|augment(?:ed|ing)?)\s+[^.]{0,80}\bwith\s+(?:external\s+|multiple\s+|other\s+|existing\s+)?(?:environmental|climate|geospatial|spatial|meteorological|socioeconomic|socio-economic|remote[- ]sensing|ancillary|contextual|covariate|administrative|registry|survey)\s+', 1.5, 'B_关联键连接'),
    (r'linked\s+(?:administrative|health|registry|survey|census|environmental|climate)\s+(?:data|records|datasets?)|administrative\s+data\s+linkage', 2.0, 'B_关联键连接'),
    (r'(?:georeferenc\w*|geocod\w*)[^.]{0,50}(?:environmental|climate|socioeconomic|covariate|external|linked|joined|matched)', 1.5, 'B_关联键连接'),
    (r'pair(?:ed|ing)\s+(?:data|dataset|samples?|measurements?|images?|modalities|recordings?)|cross-?modal|align\w*\s+(?:modalities|across modalities)', 2.0, 'C_跨模态配对'),
    (r're-?annotat\w+|reproces\w+|re-?analy[sz]\w+\s+(?:of\s+)?(?:existing|public|open)|re-?curat\w+|(?:curated|compiled|aggregated|assembled|collated|harvested|synthesi[sz]ed)\s+(?:from|across)\s+(?:\d+|multiple|several|various|different|existing|public|over\s+\d+)', 1.5, 'D_再加工重标注'),
    (r'(?:standardiz|harmoni[sz])\w*\s+(?:across|multiple|several|existing|different)\s+(?:studies|cohorts|datasets|sources|platforms)', 1.5, 'D_再加工重标注'),
    (r'(?:spatio-?temporal|spatiotemporal)\s+(?:mosaic|coverage|integration|fusion|alignment)|mosaic\w*\s+(?:of|from)|seamless\s+(?:dataset|data)|synthesi[sz]ed\s+(?:dataset|product)|data\s+assimilation|stitch\w*\s+(?:together|into)', 2.0, 'E_时空拼接'),
    (r'time-?align\w*|temporal(?:ly)?\s+(?:align|harmoniz|synchroniz)\w*', 1.5, 'E_时空拼接'),
    (r'knowledge\s+graph|database\s+integration|schema\s+mapping|relational\s+schema', 2.0, 'F_知识库图谱'),
    (r'knowledge\s+base', 1.0, 'F_知识库图谱'),
    (r'synthetic\s+(?:data|dataset|cohort|generation)|simulated\s+(?:data|dataset)|data\s+augmentation|digital\s+twin', 1.5, 'G_合成仿真'),
]
INTEGRATION_SIGNALS = [(re.compile(r, re.I), w, a) for r, w, a in _INTEG_RAW]

RE_ROW1 = re.compile(
    r'(?:over|approximately|approx\.?|about|around|more than|nearly|~|includes?|contains?|comprises?|consists? of|totalling|totaling|covering|comprising)?\s*'
    + NUM + r'\s*(?:\w+\s+){0,2}?' + UNIT_ROW, re.I)
RE_N_EQ = re.compile(r'\b[Nn]\s*=\s*' + NUM)
RE_FEAT = re.compile(
    r'(?:over|approximately|about|around|includes?|contains?|comprises?|consists? of|with|of)?\s*'
    + NUM + r'\s*(?:[\w-]+\s+){0,2}?' + FEAT_UNITS, re.I)
RE_SIZE = re.compile(r'(\d+(?:\.\d+)?)\s*(KB|kB|MB|GB|TB|PB|mb|gb|tb|kb)\b')
RE_FILES = re.compile(r'(\d+)\s+(?:separate\s+|individual\s+)?(?:files?|tables?|folders?|directories|spreadsheets?|csv files?)', re.I)
RE_LABEL1 = re.compile(r'[^.]{0,140}\b(?:labels?|labelled|labeled|annotations?|annotated|ground[- ]truth)\b[^.]{0,140}\.', re.I)
RE_LABEL2 = re.compile(r'[^.]{0,140}\b(?:target|outcome|response variable|dependent variable|diagnosis|severity score)\b[^.]{0,140}\.', re.I)
RE_LABEL3 = re.compile(r'[^.]{0,120}\b(?:classification|prediction|prediction task|supervised)\b[^.]{0,120}\.', re.I)


def get_text_parts(rec):
    secs = rec.get('sections') or {}
    def find_sec(*names):
        for n in names:
            for k, v in secs.items():
                if k.lower() == n.lower():
                    return v
        return ''
    parts = {
        'title': rec.get('title') or '',
        'abstract': rec.get('abstract') or '',
        'bg': find_sec('Background & Summary', 'Background and Summary'),
        'methods': find_sec('Methods', 'Research design'),
        'data_records': find_sec('Data Records'),
        'technical_validation': find_sec('Technical Validation', 'Validation'),
        'usage': find_sec('Usage Notes', 'Potential use'),
        'data_availability': find_sec('Data availability', 'Data Availability'),
        'code_availability': find_sec('Code availability', 'Code Availability'),
    }
    parts['all'] = ' '.join([parts['title'], parts['abstract'], parts['bg'][:9000], parts['methods'][:6000],
                             parts['data_records'][:5000], parts['technical_validation'][:4000], parts['usage'][:3000]])
    return parts


def extract_domain(rec, parts):
    subjects = rec.get('subjects') or []
    subj_txt = ' ; '.join(subjects).lower()
    title_abs = (parts['title'] + ' ' + parts['abstract']).lower()
    bg = parts['bg'][:3500].lower() + ' ' + parts['data_records'][:1500].lower()
    scores = {}
    for d, pats in DOMAIN_RULES:
        s = 0
        for p in pats:
            c1 = len(p.findall(subj_txt))
            if c1:
                s += 3.0 * c1
            c2 = len(p.findall(title_abs))
            if c2:
                s += 2.0 * c2
            c3 = len(p.findall(bg))
            if c3:
                s += 0.15 * min(c3, 20)
        scores[d] = s
    if 'imaging' in subj_txt or 'radiology' in subj_txt:
        scores['医学影像'] = scores.get('医学影像', 0) + 3
    best = max(scores.items(), key=lambda kv: kv[1])
    if best[1] < 1.0:
        return '其他/综合', scores
    return best[0], scores


def extract_modalities(parts):
    ta = (parts['title'] + ' . ' + parts['abstract']).lower()
    body = (parts['bg'][:3500] + ' . ' + parts['data_records'][:2500] + ' . ' + parts['methods'][:2500]).lower()
    core = ta + ' . ' + body
    detail = {}
    for tag, pats in MODALITY_RULES.items():
        hits = 0
        for p in pats:
            c_ta = len(p.findall(ta))
            c_body = len(p.findall(body))
            if c_ta or c_body:
                if tag in ('表格/结构化', '仿真/合成'):
                    hits += 3 * min(c_ta, 4) + (1 if c_body > 0 else 0)
                else:
                    hits += 3 * min(c_ta, 4) + min(c_body, 5)
        if hits > 0:
            detail[tag] = hits
    explicit_mm = bool(re.search(
        r'multi-?modal|multimodality|cross-?modal|paired\s+(?:data|images|modalities|samples|recordings?)',
        parts['title'] + ' ' + parts['abstract'], re.I))
    # 有意义的候选（≥3 分），按得分排序；无则回退到表格/结构化或最高弱信号
    strong = sorted([(t, h) for t, h in detail.items() if h >= 3], key=lambda x: -x[1])
    if not strong:
        if detail.get('表格/结构化', 0) >= 2 or not detail:
            return ['表格/结构化'], detail
        top_tag = max(detail.items(), key=lambda x: x[1])[0]
        if top_tag in ('仿真/合成',):
            return ['表格/结构化'], detail
        return [top_tag], detail
    hmax = strong[0][1]
    cands = [t for t, h in strong if h >= max(3, 0.5 * hmax)]
    media = {'图像/影像', '视频', '音频/语音'}
    other = {'文本/自然语言', '时间序列/传感器', '临床/电子病历', '基因组/组学', '分子/化学结构'}
    if any(t in media for t in cands) and any(t in other for t in cands):
        return ['多模态'] + cands[:3], detail
    if explicit_mm and len(set(cands)) >= 2:
        return ['多模态'] + cands[:3], detail
    # 遥感影像/时序栅格统一归为地理空间/遥感（若其得分在最高档内）
    if '地理空间/遥感' in cands:
        return ['地理空间/遥感'], detail
    top_tag = strong[0][0]
    if top_tag == '仿真/合成':
        rest = [(t, h) for t, h in strong if t != '仿真/合成']
        top_tag = rest[0][0] if rest else '表格/结构化'
    return [top_tag], detail


def extract_rows(parts):
    text_priority = [('abstract', parts['abstract']), ('data_records', parts['data_records'][:5000]),
                     ('bg', parts['bg'][:6000]), ('technical_validation', parts['technical_validation'][:3000]),
                     ('methods', parts['methods'][:3000])]
    unit_rank = {
        'samples': 5, 'sample': 5, 'records': 5, 'record': 5, 'participants': 5, 'participant': 5,
        'patients': 5, 'patient': 5, 'subjects': 5, 'subject': 5, 'individuals': 5, 'observations': 5,
        'rows': 5, 'row': 5, 'entries': 5, 'entry': 5, 'images': 4, 'image': 4, 'videos': 4, 'video': 4,
        'genomes': 4, 'genome': 4, 'species': 4, 'cells': 4, 'cell': 4, 'documents': 4, 'sentences': 4,
        'households': 4, 'firms': 4, 'locations': 4, 'stations': 4, 'trials': 3, 'events': 3,
        'scans': 4, 'clips': 3, 'files': 2, 'measurements': 3, 'time points': 3, 'transcripts': 3,
        'variants': 3, 'occurrences': 4, 'tiles': 3, 'frames': 3, 'nodes': 3, 'edges': 3,
    }
    cands = []
    for src, txt in text_priority:
        if not txt:
            continue
        for m in RE_ROW1.finditer(txt):
            try:
                num = float(m.group(1).replace(',', ''))
            except Exception:
                continue
            if num < 8 or num > 5e8:
                continue
            unit_full = (m.group(2) or '').lower()
            ur = unit_rank.get(unit_full, unit_rank.get(unit_full.rstrip('s'), 2))
            src_rank = {'abstract': 4, 'data_records': 4, 'bg': 3, 'technical_validation': 2, 'methods': 1}.get(src, 1)
            score = ur * 2 + src_rank
            around = txt[max(0, m.start() - 60):m.end() + 30].lower()
            if any(k in around for k in ['dataset', 'data records', 'contains', 'comprises', 'consists', 'collected', 'total of', 'over', 'includes']):
                score += 2
            if 'features' in around or 'variables' in around or 'columns' in around:
                continue
            cands.append((score, src, int(num), unit_full, around.strip()))
    for src, txt in text_priority:
        if not txt:
            continue
        for m in RE_N_EQ.finditer(txt):
            try:
                num = float(m.group(1).replace(',', ''))
            except Exception:
                continue
            if 8 <= num <= 5e8:
                around = txt[max(0, m.start() - 80):m.end() + 60].strip()
                src_rank = {'abstract': 4, 'data_records': 4, 'bg': 3, 'technical_validation': 2, 'methods': 1}.get(src, 1)
                cands.append((src_rank * 2 + 4, src, int(num), 'N=', around))
    if not cands:
        return '', '', '', ''
    cands.sort(key=lambda x: (-x[0], -x[2]))
    best = cands[0]
    return best[2], best[3], best[4][:220], best[1]


def extract_features(parts):
    text_priority = [('data_records', parts['data_records'][:5000]), ('abstract', parts['abstract']),
                     ('methods', parts['methods'][:4000]), ('bg', parts['bg'][:4000]),
                     ('technical_validation', parts['technical_validation'][:2500])]
    cands = []
    for src, txt in text_priority:
        if not txt:
            continue
        for m in RE_FEAT.finditer(txt):
            try:
                num = float(m.group(1).replace(',', ''))
            except Exception:
                continue
            if num < 2 or num > 100000:
                continue
            unit = m.group(2).lower()
            around = txt[max(0, m.start() - 70):m.end() + 40].strip()
            src_rank = {'data_records': 4, 'abstract': 3, 'methods': 2, 'bg': 2, 'technical_validation': 1}.get(src, 1)
            score = src_rank * 2
            al = around.lower()
            if 'feature' in al or 'variable' in al or 'column' in al:
                score += 2
            if 'number of' in al or 'total of' in al:
                score += 1
            cands.append((score, src, int(num), unit, around[:220]))
    if not cands:
        return '', '', ''
    cands.sort(key=lambda x: (-x[0], -x[2]))
    best = cands[0]
    return best[2], best[4], best[1]


def extract_size(parts):
    text_priority = [('data_records', parts['data_records'][:5000]), ('abstract', parts['abstract']),
                     ('methods', parts['methods'][:3000]), ('bg', parts['bg'][:3000])]
    best = None
    unit_mult = {'b': 1e-6, 'kb': 1e-3, 'mb': 1.0, 'gb': 1e3, 'tb': 1e6, 'pb': 1e9}
    for src, txt in text_priority:
        if not txt:
            continue
        for m in RE_SIZE.finditer(txt):
            val = float(m.group(1))
            unit = m.group(2).lower()
            around = txt[max(0, m.start() - 90):m.end() + 70].strip()
            al = around.lower()
            # 剔除基因组/序列长度等非数据集体积的数值
            if any(k in al for k in ['genome', 'sequence', 'contig', 'scaffold', 'assembly', 'insert', 'read length',
                                     'amplicon', 'fragment', 'pcr', 'primer']):
                continue
            if not any(k in al for k in ['dataset', 'data', 'total', 'available', 'size', 'file', 'records', 'repository', 'download']):
                continue
            mb = val * unit_mult.get(unit, 1.0)
            src_rank = {'data_records': 4, 'abstract': 3, 'methods': 2, 'bg': 1}.get(src, 1)
            score = src_rank * 2 + (2 if any(k in around.lower() for k in ('dataset', 'total', 'available')) else 0)
            if best is None or score > best[0]:
                best = (score, val, unit.upper(), mb, around[:220], src)
    n_files, ev_files = '', ''
    for src, txt in [('data_records', parts['data_records'][:5000]), ('abstract', parts['abstract']), ('methods', parts['methods'][:3000])]:
        if not txt:
            continue
        m = RE_FILES.search(txt)
        if m:
            n_files = m.group(1)
            ev_files = txt[max(0, m.start() - 60):m.end() + 60].strip()[:200]
            break
    if not best:
        return '', '', '', n_files, ev_files
    return (round(best[3], 3), '%s %s' % (('%g' % best[1]), best[2]), best[4], n_files, ev_files)


def extract_labels(parts):
    text = ' '.join([parts['abstract'], parts['bg'][:4000], parts['data_records'][:3000],
                     parts['technical_validation'][:2500]])
    low = text.lower()
    has, ev = 'unknown', ''
    for rx in (RE_LABEL1, RE_LABEL2):
        m = rx.search(text)
        if m:
            has = 'yes'
            ev = re.sub(r'\s+', ' ', m.group(0)).strip()[:240]
            break
    if has == 'unknown':
        m = RE_LABEL3.search(text)
        if m:
            has = 'weak'
            ev = re.sub(r'\s+', ' ', m.group(0)).strip()[:240]
    label_types = []
    if re.search(r'binary|two classes|two-class|0/1|yes/no|positive/negative|case/control', low):
        label_types.append('二分类')
    if re.search(r'multi-?class|multiple classes|categor(?:y|ical) (?:label|class)|class labels?', low):
        label_types.append('多分类')
    if re.search(r'continuous (?:target|outcome|label|variable)|regression|numeric (?:label|target|value)', low):
        label_types.append('连续值')
    if re.search(r'segmentation mask|pixel-?wise|bounding box|object detection|annotation', low) and 'image' in low:
        label_types.append('图像标注/分割')
    if re.search(r'survival|time-to-event', low):
        label_types.append('生存时间')
    return has, ev, '/'.join(label_types)


def extract_tasks(parts):
    text = ' '.join([parts['title'], parts['abstract'], parts['bg'][:4000], parts['usage'][:2000]]).lower()
    tasks = []
    for task, pats in TASK_RULES:
        for p in pats:
            if p.search(text):
                tasks.append(task)
                break
    return tasks


def extract_dataset_name(rec, parts):
    t = rec.get('title') or ''
    m = re.search(r'[:“"\']([A-Z][A-Za-z0-9\-+/]{2,}(?: [A-Z][A-Za-z0-9\-+/]{1,})?)["”]', parts['abstract'] + ' ' + t)
    if m:
        return m.group(1)
    m = re.search(r'\b([A-Z][A-Za-z0-9\-]{2,}(?:[- ][A-Z][A-Za-z0-9\-]{1,}){0,2})\s+(?:dataset|data set|database)\b', t)
    if m:
        return m.group(1)
    m = re.search(r'(?:dataset|data set|database)\s+(?:called|named|termed)\s+([A-Za-z0-9\-]+)', parts['abstract'] + ' ' + t)
    if m:
        return m.group(1)
    return ''


def extract_integration(rec, parts):
    text = ' '.join([parts['title'], parts['abstract'], parts['bg'][:4000], parts['data_records'][:2500]])
    low = text.lower()
    hits = []
    arche = {}
    for rx, w, arch in INTEGRATION_SIGNALS:
        m = rx.search(low)
        if m:
            hits.append((m.group(0), w, arch))
            arche[arch] = arche.get(arch, 0) + w
    score = min(sum(h[1] for h in hits), 10.0)
    n_sources = ''
    m = re.search(r'(\d+)\s+(?:public\s+|open\s+|existing\s+)?(datasets?|cohorts?|studies|sources?|databases?|registries|repositories|surveys|trials|platforms|sites|cameras?|sensors?)',
                  parts['abstract'] + ' ' + parts['bg'][:3000], re.I)
    if m:
        n_sources = m.group(1)
    is_multi = score >= 1.5
    if not is_multi:
        arche_type = 'H_单源整理'
        arche = {}
    else:
        # 具体类型优先（B/C/E/F/G/D 优先于泛化的 A），同级按权重
        prio = {'B_关联键连接': 5, 'C_跨模态配对': 4.5, 'E_时空拼接': 4.2, 'F_知识库图谱': 4.0,
                'G_合成仿真': 3.8, 'D_再加工重标注': 3.5, 'A_多源同构合并': 3.0}
        arche_type = sorted(arche.items(), key=lambda kv: (-(kv[1] + prio.get(kv[0], 0)), -kv[1]))[0][0]
    ev = '; '.join(list(dict.fromkeys([h[0] for h in hits]))[:6])[:220] if hits else ''
    return {
        'integration_score': round(score, 2),
        'is_integration': bool(is_multi),
        'integration_archetype': arche_type,
        'integration_archetypes_all': '; '.join([k for k, _ in sorted(arche.items(), key=lambda kv: -kv[1])]),
        'integration_evidence': ev,
        'n_sources_mentioned': n_sources,
    }


def extract_all(rec):
    parts = get_text_parts(rec)
    domain, _ = extract_domain(rec, parts)
    modal_tags, modal_detail = extract_modalities(parts)
    rows, rows_unit, rows_ev, rows_src = extract_rows(parts)
    feats, feats_ev, feats_src = extract_features(parts)
    size_mb, size_str, size_ev, n_files, n_files_ev = extract_size(parts)
    labels, label_ev, label_types = extract_labels(parts)
    tasks = extract_tasks(parts)
    dname = extract_dataset_name(rec, parts)
    integ = extract_integration(rec, parts)

    primary_modal = modal_tags[0] if modal_tags else '表格/结构化'
    if '多模态' in modal_tags and len(modal_tags) > 1:
        primary_modal = '多模态'

    authors = rec.get('authors') or []
    countries = rec.get('countries') or []
    corr_regions = rec.get('corresponding_countries') or []
    first_author = authors[0]['name'] if authors else ''
    first_country = (authors[0].get('countries') or [''])[0] if authors else ''
    repos = rec.get('repos') or {}
    repo_names = [k for k in repos if k not in ('supplementary', 'other_repo')]
    repo_kw = rec.get('repo_keywords') or []
    all_repo = list(dict.fromkeys(repo_names + [k for k in repo_kw if k != 'supplementary_only']))
    data_repo_links = []
    for k in ('figshare', 'zenodo', 'dryad', 'osf', 'mendeley_data', 'dataverse', 'pangaea', 'kaggle', 'huggingface', 'gbif', 'physionet', 'openneuro', 'ncbi', 'ebi'):
        for u in repos.get(k, [])[:2]:
            data_repo_links.append(u)
    code_links = (repos.get('github', []) + repos.get('gitlab', []))[:3]
    other_links = repos.get('other_repo', [])[:3]

    return {
        'doi_suffix': rec.get('doi_suffix', ''),
        'doi': rec.get('doi', ''),
        'url': rec.get('url', ''),
        'title': rec.get('title', ''),
        'article_type': rec.get('article_type', ''),
        'year': int(rec['year']) if str(rec.get('year', '')).isdigit() else '',
        'online_date': rec.get('online_date', ''),
        'volume': rec.get('volume', ''),
        'subjects': '; '.join(rec.get('subjects') or []),
        'domain': domain,
        'dataset_name': dname,
        'abstract': rec.get('abstract', ''),
        'n_authors': len(authors),
        'first_author': first_author,
        'first_author_country': first_country,
        'corresponding_authors': '; '.join(rec.get('corresponding_authors') or []),
        'corresponding_countries': '; '.join(corr_regions),
        'corresponding_emails': '; '.join((rec.get('corresponding_emails') or [])[:3]),
        'countries': '; '.join(countries),
        'country_main': countries[0] if countries else '',
        'country_main_cn': rec.get('country_cn') or '',
        'n_countries': len(countries),
        'is_china_led': bool('China' in corr_regions or first_country == 'China'),
        'has_china': 'China' in countries,
        'is_international_collab': len(countries) > 1,
        'authors_all': '; '.join(a['name'] for a in authors),
        'has_full_text': bool(rec.get('full_text_available')),
        'full_text_chars': rec.get('full_text_chars') or 0,
        'n_references': rec.get('n_references') or 0,
        'n_figures': rec.get('n_figures') or 0,
        'n_tables': rec.get('n_tables') or 0,
        'is_open_access': bool(rec.get('is_open_access')),
        'repos': '; '.join(all_repo),
        'n_repo_hosts': rec.get('n_repo_hosts') or 0,
        'data_repo_links': ' | '.join(data_repo_links[:6]),
        'code_repo_links': ' | '.join(code_links),
        'other_repo_links': ' | '.join(other_links),
        'modalities': '; '.join(modal_tags),
        'primary_modality': primary_modal,
        'is_multimodal': '多模态' in modal_tags,
        'rows_estimate': rows,
        'rows_unit': rows_unit,
        'rows_evidence': rows_ev,
        'rows_source': rows_src,
        'features_estimate': feats,
        'features_evidence': feats_ev,
        'features_source': feats_src,
        'size_mb': size_mb,
        'dataset_size': size_str,
        'size_evidence': size_ev,
        'n_files': n_files,
        'n_files_evidence': n_files_ev,
        'has_labels': labels,
        'label_evidence': label_ev,
        'label_types': label_types,
        'ml_tasks': '; '.join(tasks),
        'ml_task_primary': tasks[0] if tasks else '',
        'integration_score': integ['integration_score'],
        'is_integration': integ['is_integration'],
        'integration_archetype': integ['integration_archetype'],
        'integration_archetypes_all': integ['integration_archetypes_all'],
        'integration_evidence': integ['integration_evidence'],
        'n_sources_mentioned': integ['n_sources_mentioned'],
    }
