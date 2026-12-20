# Scientific Data 2014–2026 data-paper full-text analysis

This repository contains the core analysis code, final manuscript figures, supplementary tables, and documentation for the study:

> **Research content, collaboration patterns, and documentation practices of data papers in *Scientific Data*, 2014–2026**

The study analyzes all research articles published by *Scientific Data* from 2014 through 2026, excluding 117 Analysis articles and 289 non-data-paper regular Articles, leaving **8,992 template-based data papers** with full text (8,454 HTML + 538 publisher PDF). It combines rule-based full-text extraction, NMF topic modeling, country collaboration networks, fixed-cohort citation analysis, and regression models.

## Repository contents

```text
src/                  Core corpus, feature-extraction, analysis, and figure scripts
outputs/figures/      Final figures used in the manuscript (PNG + PDF)
outputs/tables/       Supplementary tables (XLSX)
data/                 Placeholder folder; archived derived data are downloaded separately
LICENSE               MIT License for code
DATA_LICENSE.md       CC BY 4.0 for derived data and figures
DATA_DICTIONARY.md    Description of derived tables and key variables
SUPPLEMENTARY_NOTES.md  Article-type exclusion check and supplementary display-item list (moved from main manuscript)
requirements.txt      Python dependencies
```

Final figures:

| Figure | File | Topic |
|---|---|---|
| 1 | `outputs/figures/F01_corpus_overview_v5.*` | Annual output and corpus coverage |
| 2 | `outputs/figures/Fig2_research_landscape.*` | Domains and data modalities |
| 3 | `outputs/figures/F03_topics_growth_and_shares_v5.*` | Topic growth and shares |
| 4 | `outputs/figures/F08_ai_computational_profile.*` | AI-related data papers |
| 5 | `outputs/figures/F03_collaboration_atlas.*` | International collaboration network |
| 6 | `outputs/figures/F05_collaboration_adjustment.*` | International co-authorship trends and adjustment |
| 7 | `outputs/figures/F10_structured_field_reporting.*` | Sections and dataset-scale reporting |
| 8 | `outputs/figures/F07_repository_links_and_code_v5.*` | Data and code platform links |
| 9 | `outputs/figures/F11_citation_accrual.*` | Citation accrual with zero-citation papers |

## Data availability

Derived data are archived on **Zenodo**: [10.5281/zenodo.25446796](https://doi.org/10.5281/zenodo.25446796).

The Zenodo file `ScientificData_2014-2026_derived_data_core_v1.zip` contains the core derived data: paper-level derived features, topic assignments, network files, model outputs, figure source data, provenance logs, README, data dictionary, and checksums. The complete package, including `history_features.csv`, `openalex_works.jsonl`, final figures (PNG + PDF) and supplementary tables (XLSX), is attached to the GitHub release [v1.0](https://github.com/liaobin665/scientific-data-2014-2026/releases/tag/v1.0) as `ScientificData_2014-2026_derived_data_v1.zip`. **Publisher full texts are not redistributed** because of copyright restrictions. Neither archive includes raw HTML/PDF files.

To run the analysis locally, download the Zenodo archive and place its contents as follows:

```text
data/processed/   <- paper_clean.csv, history_features.csv, openalex_works.jsonl,
                     paper_analysis.json, eco_analysis.json, v5_p1.json, topic/NMF files,
                     network files, platform/collaboration CSVs, ...
data/external/    <- ne_110m_admin_0_countries.geojson
```

`history_features.csv` is a public-use version of the 9,398-article feature table; corresponding-author e-mail fields and exploratory screening scores were removed. `paper_clean.csv` is the 8,992-paper analysis table used in the manuscript.

## Reproducing the analysis and figures

### 1. Environment

Tested with Python 3.12. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### 2. Run from archived derived data

From the repository root, with derived data placed under `data/processed/`:

```bash
python src/paper_analysis.py
python src/eco_analysis.py
python src/p1_analysis.py
python src/paper_figures.py
python src/eco_figures.py
python src/build_fig1_v5.py
python src/build_v5_assets.py
```

`src/paper_figures.py` and `src/eco_figures.py` may also generate older exploratory figure files; the nine final manuscript figures are the files listed above. Random seeds are fixed in the scripts. The scripts write outputs to `outputs/` and `outputs/figures/`.

### 3. Rebuilding the corpus from publisher pages (optional)

The scripts `crawl_list.py`, `fetch.py`, `parse_article.py`, `extract.py`, `pdf_fill.py`, `pdf_fill_repair.py`, `build_history_features.py`, and `oa_enrich.py` document corpus construction and OpenAlex enrichment. They require network access and compliance with the publisher's terms of use. Raw full-text files are not part of this repository or the data archive.

## Data notes

- Corpus snapshot: 2026-12-17 (partial year; annual comparisons focus on 2014–2025).
- Analysis sample: 8,992 data papers; full-text coverage 100% (8,454 HTML + 538 PDF); OpenAlex match 8,983 (99.9%).
- Platform links are identified from URLs/domains in article full text; platform names without a URL are not counted.
- The citation regression is a conditional-association model, not a causal model.
- See `DATA_DICTIONARY.md` for definitions and the manuscript Methods for full details.

## License

- Code: MIT License (`LICENSE`).
- Derived data and figures: Creative Commons Attribution 4.0 International (`DATA_LICENSE.md`), except the Natural Earth boundary file (`data/external/ne_110m_admin_0_countries.geojson`), which is public domain.

## Citation and contact

If you use the derived data or figures, please cite the Zenodo archive: Liao, B. (2026). *Derived dataset for: Research content, collaboration patterns, and documentation practices of data papers in Scientific Data, 2014–2026* (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25446796. Please also cite the corresponding manuscript once published.
