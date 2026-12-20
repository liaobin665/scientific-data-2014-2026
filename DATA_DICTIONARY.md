# Data dictionary

This file describes the derived data files archived with the manuscript. The raw
full texts of *Scientific Data* articles are not included; all variables below are
derived from bibliographic metadata, OpenAlex records, and rule-based full-text
features.

## 1. `data/processed/paper_clean.csv`

Final paper-level analysis table: **8,992 rows × 72 columns**, one row per included
data paper (2014–2026). It includes bibliographic metadata and derived features;
`abstract` is publisher-provided metadata and is included for reference. No full
text is included.

| Group | Columns | Meaning |
|---|---|---|
| Identifiers and metadata | `doi_suffix`, `doi`, `url`, `title`, `abstract`, `article_type`, `type_group`, `year`, `online_date`, `subjects` | Article identifiers, publication metadata, and article-type assignment. `type_group` distinguishes data papers from excluded article types in the broader corpus. |
| Domain and modality | `domain`, `primary_modality`, `modalities`, `is_multimodal` | Research domain; primary data modality and all detected modalities. `primary_modality` is assigned by the priority rule described in the manuscript Methods. |
| Dataset scale | `rows_estimate`, `rows_unit`, `features_estimate`, `size_mb`, `dataset_size`, `n_files` | Rule-extracted dataset scale fields. Values are estimates or standardized conversions; missing values indicate that a field was not recognized by the rule. |
| Labels, ML tasks, and integration | `has_labels`, `has_labels_yes`, `has_labels_weak`, `label_types`, `ml_tasks`, `ml_task_primary`, `is_integration`, `integration_archetype`, `integration_score` | Rule-derived indicators for label/supervision information, ML tasks, and whether the dataset integrates multiple sources. |
| Authors and collaboration | `n_authors`, `first_author`, `first_author_country`, `countries`, `n_countries`, `is_international_collab` | Author count, first-author country, all participating countries, and international co-authorship indicator (at least two countries). |
| Document structure | `full_text_chars`, `n_references`, `n_figures`, `n_tables`, `sec_background`, `sec_methods`, `sec_data_records`, `sec_validation`, `sec_usage_notes`, `sec_code_avail`, `doc_score`, `doc_complete`, `reuse_score` | Full-text length, reference/figure/table counts, section indicators (1 = heading detected), and derived documentation/reuse scores. |
| Data and code links/platforms | `repos`, `n_repo_hosts`, `has_data_repo_evidence`, `has_code_repo_evidence`, `repo_figshare`, `repo_zenodo`, `repo_dryad`, `repo_ncbi`, `repo_ebi`, `repo_osf`, `repo_github` | Platform indicators and repository-link evidence based on URLs/domains in article text. Platform names without a URL are not counted. |
| Citations (OpenAlex) | `oa_indexed`, `cited_by_count`, `cites_per_year`, `cite_age_years`, `oa_primary_topic`, `oa_topic_field`, `oa_topic_domain`, `n_oa_institutions`, `n_oa_countries` | OpenAlex match flag, citation metrics, topic fields, and institutional/country metadata. `cites_per_year` is `cited_by_count / cite_age_years` (age at the 2026 snapshot). |
| AI-related indicators | `is_ai_ml`, `mentions_llm`, `has_labels_yes`, `has_labels_weak` | Broad AI/ML dictionary flag (`is_ai_ml`), LLM mention flag, and label flags used in the AI profile. The strict AI flag used in models is defined in `eco_analysis.json`/manuscript Methods. |
| Other | `share_first3` | Share of references/citations concentrated in the first three positions, where available from extraction. |

Categorical coding: binary indicators use 1/0; `has_labels` and `has_labels_weak` are
indicators; `doc_score`, `reuse_score`, and `integration_score` are derived integer
scores used for description only.

## 2. `data/processed/history_features.csv`

Public-use feature table for all **9,398** *Scientific Data* research articles
(covers the 8,992 included data papers plus 117 Analysis articles and 289 excluded
regular Articles). It is the input used to build `paper_clean.csv` and to draw
Figure 1. The version here removes corresponding-author e-mail addresses and
early-stage exploratory screening scores. Main columns include:

- identifiers and article type: `doi_suffix`, `doi`, `url`, `title`, `article_type`, `type_group`, `year`, `online_date`, `volume`;
- bibliographic/domain fields: `subjects`, `domain`, `subjects_list`;
- authors/collaboration: `n_authors`, `first_author`, `first_author_country`, `countries`, `country_main`, `country_main_cn`, `n_countries`, `is_china_led`, `has_china`, `is_international_collab` (legacy fields used by the analysis pipeline);
- document structure and extracted features: `sec_*`, `n_references`, `n_figures`, `n_tables`, `full_text_chars`, `rows_estimate`, `features_estimate`, `size_mb`, `repos`, `repo_*`, `has_labels`, `ml_tasks`, `is_integration`, `integration_archetype`;
- `is_ai_ml`, `mentions_llm` (AI dictionary flags);
- citation/OpenAlex fields: `oa_indexed`, `cited_by_count`, `cites_per_year`, `cite_age_years`, `oa_primary_topic`, `oa_topic_field`, `oa_topic_domain`, `fwci`, `oa_status_`, `n_oa_institutions`, `n_oa_countries`.

## 3. `data/processed/openalex_works.jsonl`

Line-delimited OpenAlex work records matched to the corpus (8,983 matched works at
the 2026-12 snapshot). Used for DOI/title matching and citation metrics. Only
public OpenAlex metadata are included.

## 4. Model and aggregate JSON files

### `paper_analysis.json`
Outputs for production, research landscape, AI/documentation/link reporting, and
citation models. Key top-level sections include corpus/type counts, yearly series,
domain/modality summaries, section and scale reporting, platform links, AI group
comparisons, and regression results. Exact field names follow the Python output
dictionary in `src/paper_analysis.py`.

### `eco_analysis.json`
Extended analyses: `network` (country network nodes/edges, modularity, communities,
resolution sensitivity, seed stability, node metrics, period statistics),
`collaboration_adjustment` (M1–M4 logistic models, standardization, leave-one-out,
Kitagawa decomposition), `community_profile`, `topic_stability`, `topics_enriched`,
`ai_profile`, `infrastructure`, `citation_accrual`, and `meta`.

### `v5_p1.json`
Platform-type summaries by year, named-platform counts, and collaboration
decomposition summaries used for Figure 6 and Figure 8.

## 5. Topic and network files

| File | Description |
|---|---|
| `eco_topic_assignments.csv` | Paper-level topic assignments and weights for the 20 NMF topics. |
| `nmf_doc_topic.npy` | NumPy array: NMF document-topic matrix (papers × topics). |
| `eco_topic_year_counts.csv` | Topic counts/shares by publication year. |
| `eco_topics_enriched.csv` | Topic labels, top terms, and enrichment summaries. |
| `eco_country_paper_assoc.csv` | Paper–country associations with contribution weights. |
| `eco_country_edges.csv` | Country co-occurrence edge list with weights. |
| `eco_country_network_metrics.csv` | Node-level network metrics. |
| `eco_country_centroids.csv` | Country centroids used for map plotting. |
| `eco_country_network.gexf`, `.graphml` | Country collaboration network in GEXF and GraphML formats. |

## 6. Platform and decomposition tables

| File | Description |
|---|---|
| `v5_platform_types_by_year.csv` | Annual shares of data/code platform link types. |
| `v5_platform_named_by_year.csv` | Annual counts for named platforms. |
| `v5_collab_decomposition.csv` | Summary of collaboration decomposition. |
| `v5_collab_decomposition_groups.csv` | Group-level contributions for single-factor Kitagawa decompositions. |

## 7. Provenance and external files

- `data/provenance/pdf_fill_results.csv` — log of publisher PDF retrieval for the 538 articles whose journal pages did not contain full HTML text.
- `data/provenance/pdf_fill_repair_results.csv` — log of PDF repair/re-download attempts.
- `data/external/ne_110m_admin_0_countries.geojson` — Natural Earth 1:110m country boundaries (public domain) used for Figure 5.

## 8. Figures and tables

- `figures/` — final manuscript Figures 1–9 in PNG and PDF.
- `tables/ScientificData_2014-2026_v5_P1补充分析.xlsx` — supplementary analysis workbook.
- `tables/ScientificData_2014-2026_统计分析附表.xlsx` — statistical summary tables.
