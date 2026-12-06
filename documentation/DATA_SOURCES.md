# NAUTILUS LLM — DATA_SOURCES.md

Registry of every dataset that entered the pipeline in this build, with
license and provenance. The pipeline records per-document provenance in
`data/deduplicated/manifest.json` (doc_id, source, license, language, domain).

## Datasets used in this build

| # | Source | File | License | Domain | Size | Notes |
|---|---|---|---|---|---|---|
| 1 | TinyStories — Eldan & Li 2023 (https://arxiv.org/abs/2305.07759), HuggingFace `roneneldan/TinyStories` | `data/raw/tiny_en_stories.txt` | CDLA-Sharing-1.0 | stories | 5,000 stories (~4.4 MB) | English children's stories; permissive license suitable for training |
| 2 | TinyStories demo records (project-built) | `data/raw/demo_en.jsonl` | CDLA-Sharing-1.0 | stories | 6 records | subset of #1 in JSONL to exercise the JSONL reader |
| 3 | NAUTILUS Persian seed (hand-written for this project) | `data/raw/nautilus_persian_seed.txt` | CC0-1.0 | language_fa | 12 paragraphs | Persian demo text written for the project; no third-party content |

No personal, confidential, or scraped-without-license data was used.
Nothing was downloaded at training time; all raw files are committed and auditable.

## Pipeline result (logs/data_pipeline_stats.json)

- ingested: 5,019 documents
- after quality filter: 5,019
- exact duplicates removed: 1 · near duplicates (5-gram Jaccard ≥ 0.8): 0
- after dedup: 5,018 → train 4,875 / validation 98 / test 45
- languages: en 5,005 · fa 13
- train domains: stories 4,862 · language_fa 13
- splits are document-hash based (`split_docs`) — no document appears in two splits

## Required corpora for the real 14.8B training (NOT yet added — funding/hardware stage)

The 14.8B spec needs multi-domain data with art as a major domain and serious
Persian coverage. Candidate permissive sources to be ingested by the same
pipeline (`read_any` supports TXT/JSONL/MD/CSV/HTML; PDF is an explicit stub):

| Domain | Source | License |
|---|---|---|
| English general | C4-en / FineWeb-Edu subsets | ODC-BY / permissive |
| **Persian** | OSCAR-2301 fa subset, TaFaTihI-e filtered fa, MirasText | CC0 / open per project |
| Persian poetry/literature | Ganjoor (public-domain classical texts) | public domain / CC |
| Mathematics | OpenWebMath, MathPile subsets | open |
| Science | WikiText / Wikipedia en+fa (CC BY-SA 3.0 — note share-alike implications for released weights) | CC BY-SA |
| Code | The Stack v2 permissive subset (licenses allowlist) | permissive only |
| **Art history / visual arts** | Wikipedia art articles (en+fa), Met Museum Open Access texts (CC0), Smarthistory texts (CC BY-NC-SA — check before commercial use) | mixed, per-item |
| Music theory | Wikipedia music theory, Mutopia public-domain treatises | mixed |
| Literature | Project Gutenberg (public domain), fa: public-domain classical literature | public domain |
| Cinema | Wikipedia film articles (CC BY-SA) | CC BY-SA |
| Architecture | Wikipedia architecture (CC BY-SA) | CC BY-SA |

Every one of these must pass the pipeline's license field registration,
quality filter, dedup, and language/domain stats before entering
`data/train/`. The manifest keeps per-document provenance for audit.
