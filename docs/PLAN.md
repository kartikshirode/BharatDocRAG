# IndicRAG Bench - Build Plan (v2, checked against the mid-2026 landscape)

## Project thesis

IndicRAG Bench is a reproducible benchmark for comparing retrieval-augmented generation pipelines across Indian languages. It answers one practical question: if a team wants to deploy RAG over Hindi, Marathi, Tamil, and Gujarati documents, which OCR, chunking, embedding, retrieval, reranking, and answer-generation choices actually work, and where do the pipelines break?

The goal is not another chatbot. The goal is an evaluation system that exposes tradeoffs in retrieval quality, grounding, hallucination, latency, and cost, measured end to end from a scanned page to a cited answer.

## Where this sits in the current landscape

Prior art exists and the project must position against it, not pretend the space is empty. Known related work as of mid-2026:

- IndicRAGSuite / IndicMSMarco (June 2025, arXiv 2506.01615): retrieval and generation benchmark built from 1,000 manually translated MS MARCO queries across 13 Indian languages, plus ~26M synthetic training instances. Strong retrieval resource. Evaluates retrieval and generation on translated web-style text only.
- Indic QA Benchmark (arXiv 2407.13522): context-grounded QA for Indic languages.
- IndicSQuAD (L3Cube, May 2025, arXiv 2505.03688): extractive SQuAD-style QA with train/val/test splits per language. Useful to bootstrap QA pairs.
- IndicGenBench (Google, arXiv 2404.16816): generation capability benchmark, includes cross-lingual QA.
- MIRAGE-Bench (arXiv 2410.13716): multilingual RAG arena over 18 languages, judge-based.
- NoMIRACL (arXiv 2312.11361): tests whether models abstain when retrieval returns irrelevant passages. Directly relevant to the hallucination track.

The gap none of them fill: no benchmark evaluates the full document pipeline (OCR quality -> chunking -> retrieval -> reranking -> grounded generation) on native Indian-language documents, with systems metrics (latency, cost) and component ablations. IndicMSMarco queries are translations, so they carry translationese; this project sources native documents instead. That is the niche, and the README must state it with a comparison table in the first screen. This is also what makes the project portfolio-grade rather than a re-run of existing work.

## Target company relevance

This maps to Sarvam AI-style work because it focuses on production Indian-language systems:

- Indic support across scripts and resource levels.
- RAG evaluation rather than toy prompting.
- OCR-aware document understanding for real Indian documents. Sarvam ships a document-intelligence model (Sarvam Vision), so evaluating OCR-to-answer pipelines speaks directly to their product line.
- Sarvam's current chat models are Sarvam-30B and Sarvam-105B (Sarvam-M is legacy now). Benchmarking their models against open alternatives like Gemma 3, even on a small free-credit sample, is a concrete interview talking point.
- Research discipline: baselines, metrics, ablations, failure analysis, written report.
- Engineering discipline: config-driven runs, cached artifacts, CI smoke tests, clean repo.

The project should make an interviewer think: this person can evaluate multilingual LLM systems in messy real-world conditions and knows the prior art.

## Zero-budget ground rules

There is no money in this project. No paid APIs, no cloud GPU rental, no paid tools. Everything must be open weights or inside a genuinely free tier. The staged experiment design keeps total compute small enough for this to work, but it changes some defaults:

- Compute: local machine for BM25, indexing, and small embedding models. Kaggle free GPU quota (roughly 30 hours/week on T4) or Colab free tier for embedding sweeps, reranking, and generation. Batch GPU work to fit the weekly quota.
- Generation: quantized Gemma 3 4B via Ollama locally, or 12B on Kaggle. Hosted comparisons only through free tiers: Groq (Llama 3.3 70B, about 1,000 requests/day free), OpenRouter free models, Gemini API free tier. Limits change without notice, so check them before each run.
- Sarvam: signup gives about Rs 100 in free credits. That covers a small-sample comparison of a few hundred queries, not a full run. Report it as a small-sample result and label it as such. Sarvam-1 (2B, open weights) runs locally as the open Sarvam representative.
- LLM judge: free-tier Gemini Flash or Groq as the judge, with every judge call cached to disk keyed by (model, prompt hash) so re-runs never re-spend quota. Fallback: local quantized Gemma 3 12B as judge on Kaggle. The week 6 calibration set is what makes whichever judge gets used trustworthy.
- Hosting: public GitHub repo (free Actions minutes), Hugging Face for the dataset and leaderboard Space, Streamlit Community Cloud for the dashboard. All free.
- Cost metric stays. Report projected cost per 1,000 queries from published API prices even though the runs themselves cost nothing. Zero spend does not mean cost is unmeasurable, and reporting it anyway reads well.

## MVP scope

Four languages: Hindi, Marathi, Tamil, Gujarati. Two scripts covered poorly by most tooling (Tamil, Gujarati) and two Devanagari languages at different resource levels. Keep this.

### Pipeline components (2026-current choices)

- Source types: clean text, and OCR text from synthetic scans of the same documents.
- Chunking: 2 strategies in MVP. Fixed token chunks and structure-aware chunks (sentence/paragraph boundaries using Indic sentence splitting). Semantic chunking moves to the ablation week; published results show it is expensive and usually marginal, so it is a finding to verify, not a default.
- Embeddings: 3 families.
  - multilingual-e5-base as the established baseline.
  - BGE-M3, still the self-hosted multilingual workhorse in 2026, and it gives dense plus sparse signals from one model.
  - Qwen3-Embedding-0.6B, the 2025-generation open model family that now leads multilingual MTEB (arXiv 2506.05176).
  - Optional cost ablation: EmbeddingGemma-308M (arXiv 2509.20354), the strongest sub-500M model, to answer "what do you lose on Indic scripts by going small/on-device".
- Retrieval: dense-only and hybrid (BM25 + dense with reciprocal rank fusion). Use bm25s instead of rank-bm25 (much faster). Important detail: whitespace tokenization is a poor fit for Tamil and sandhi-heavy text, so run BM25 with Indic tokenization (indic-nlp-library) and note the choice in the report. This one detail signals real multilingual depth.
- Reranking: BGE-reranker-v2-m3 vs no reranker. Stretch options: Qwen3-Reranker-0.6B or jina-reranker-v3 (arXiv 2509.25085).
- Generation: one local open model (Gemma 3 4B or 12B, strong Indic coverage for its size) as the primary generator, plus one free-tier hosted comparison (Groq Llama 3.3 70B or Gemini Flash) and a small-sample Sarvam run on signup credits. Prompt requires citations to chunk ids.
- Unanswerable queries: include a small set (10-15% of queries) in the MVP, not the stretch phase. NoMIRACL showed multilingual models hallucinate heavily on irrelevant contexts; abstention numbers are cheap to add early and are a differentiator.

### Experiment design (this is the efficiency fix)

A full factorial over the original plan was roughly 3 chunkers x 3 embeddings x 2 retrieval modes x 2 rerankers x 2 source types x 2 generators = 144 end-to-end configs per language, near 600 total. Most of those runs answer nothing.

Instead, fix a default config and vary one axis at a time:

- Default: structure-aware chunking + BGE-M3 + hybrid retrieval + no reranker + local generator, clean text.
- Vary each axis against the default: +1 chunker, +2 embeddings, +1 retrieval mode, +1 reranker, +1 source type, +1 generator = about 8 extra runs.
- Add one small factorial only where interaction is plausible: chunking x embeddings (2x3 = 6 runs), because chunk length interacts with model context handling.

That is under 20 retrieval runs per language instead of ~150, with almost no loss of insight. Cache embeddings keyed by (model, chunker, corpus hash) so re-runs cost nothing. If a one-factor result looks surprising, expand that axis into a mini-factorial; expansion is a decision, not a default.

### MVP deliverables

- A benchmark dataset (native documents, queries, reference answers, language tags, unanswerable subset) published on Hugging Face with a datasheet.
- A config-driven CLI experiment runner with cached artifacts.
- A metrics table comparing pipeline variants per language.
- A Streamlit dashboard reading the results files.
- A final report with per-language recommendations and failure cases.

### Out of scope for MVP

- Training or fine-tuning any model.
- A full enterprise RAG platform.
- All 22 scheduled languages.
- Large-scale human evaluation (a small calibration set is in scope, see metrics).

## Full-scope vision

- Expand to 8-12 languages.
- More document types: government PDFs, education notes, legal snippets, healthcare leaflets, receipts, forms.
- Harder OCR scenarios: rotated, low-resolution, mixed-script, photographed pages.
- Cross-lingual query modes: English query over Indic documents and the reverse. IndicGenBench covers cross-lingual generation but not document-grounded cross-lingual RAG, so this stays a differentiator.
- A VLM-OCR hallucination study: modern VLM parsers (dots.ocr, DeepSeek-OCR 2) produce fluent wrong text instead of visible garbage when they fail. Downstream of RAG that failure mode is invisible and dangerous, and nobody has quantified it for Indic scripts. Likely the single most publishable finding in the project.
- LLM-judge calibration per language against human labels.
- A public leaderboard as a Hugging Face Space with fixed datasets, configs, and result artifacts.

## Datasets and tools

Data sources, native-first:

- Press Information Bureau releases (pib.gov.in), officially published in 10+ Indian languages by human translators. Comparable content across languages without MT translationese.
- Native Wikipedia articles per language (not translations of English pages where avoidable).
- Government PDFs and public notices for the OCR track.
- IndicSQuAD and Indic QA Benchmark to bootstrap or validate QA pairs: https://arxiv.org/abs/2505.03688, https://arxiv.org/abs/2407.13522
- IndicMSMarco as an external comparison set for retrieval only: https://arxiv.org/abs/2506.01615
- AI4Bharat resources: https://huggingface.co/ai4bharat
- Record source URL and license per document from day one. A benchmark with unclear licensing cannot be published, and publishing is the point.

Pipeline tools:

- Document parsing: PyMuPDF, pdfplumber.
- OCR: Tesseract (classic baseline), Surya (modern open OCR with strong Indic coverage), and one VLM parser (dots.ocr or DeepSeek-OCR 2, both open weights, run on Kaggle GPU) to represent the 2026 generation. Optional: Sarvam Vision on a small sample if signup credits stretch that far. No paid cloud OCR.
- Normalization: Indic NLP Library, Unicode NFC, script-aware punctuation cleanup.
- Retrieval: FAISS for dense, bm25s for sparse, reciprocal rank fusion for hybrid.
- Metrics plumbing, do not hand-roll: pytrec_eval or ranx for Recall/MRR/nDCG, jiwer for CER/WER, RAGAS-style judge metrics for faithfulness with a local calibration check. Hand-rolled nDCG is a classic source of silently wrong benchmarks.
- Environment: uv for dependency management, YAML configs hashed into every artifact path, GitHub Actions running a miniature end-to-end benchmark (tiny corpus, CPU-only embedding model) on every push. That CI badge is a reproducibility signal interviewers actually notice.
- Dashboard: Streamlit reading Parquet results. FastAPI + React only if the benchmark stabilizes and there is time left.

Data schema for MVP:

- `doc_id`: stable document id.
- `language`: ISO code (`hi`, `mr`, `ta`, `gu`).
- `source_type`: clean text, OCR text, scanned PDF, synthetic scan.
- `source_url` and `license`: provenance, required.
- `passage`: source text span.
- `query`: user question.
- `query_language`: for future cross-lingual modes; equals `language` in MVP.
- `answerable`: boolean; false for the abstention subset.
- `reference_answer`: gold answer, empty when unanswerable.
- `supporting_doc_ids`: relevant document ids.
- `supporting_spans`: character offsets for evidence, optional.
- `difficulty`: easy, medium, hard.
- `split`: dev or test.
- `notes`: data-quality notes.

## Architecture

Seven modules, same shape as before, with caching made first-class:

1. Data builder: ingest, normalize, validate schema, save versioned JSONL/Parquet splits.
2. OCR evaluator: render clean documents to synthetic scans (with noise/skew presets), run each OCR engine, score CER/WER against clean text, store OCR text as an alternate document version.
3. Index builder: chunk, embed, build dense and hybrid indexes. Every artifact path includes the config hash; identical configs never recompute.
4. Retrieval runner: run queries against indexes, optional rerank, save full retrieval traces.
5. Answer runner: build prompts with retrieved context, require chunk-id citations, record latency, token counts, refusals, failures.
6. Evaluation runner: score OCR, retrieval, answers, grounding, abstention, latency; aggregate by language, source type, and config.
7. Dashboard and report: leaderboard tables, per-query failure browsing, retrieval traces, markdown report export.

## Evaluation metrics

OCR:

- CER and WER (via jiwer).
- Script-specific failure categories: missing matras, broken conjuncts/ligatures, punctuation loss, line-order errors.
- For VLM parsers additionally: hallucinated-text rate, meaning fluent output with no support in the image. Sample and hand-check; this is the metric traditional CER hides.

Retrieval:

- Recall@1/5/10, MRR@10, nDCG@10 via pytrec_eval or ranx.
- Per-language and per-source-type breakdowns.

Answers:

- Exact match and token F1 where extractive.
- Semantic similarity via a multilingual embedding (report as secondary, it is gameable).
- Faithfulness: answer claims supported by retrieved context.
- Citation precision: cited chunks actually contain the support.
- Abstention accuracy on the unanswerable subset.
- Judge calibration: label ~100 answers per language by hand (or with one native-speaker helper per language), report judge-human agreement per language before trusting any judge score. Multilingual judge bias is documented; measuring it locally instead of assuming it away is a portfolio-grade move on its own.

Systems:

- Index build time, embedding throughput.
- Query latency p50/p95, reranking latency, generation latency.
- Projected cost per 1,000 queries from published API prices, plus measured GPU-hours. Actual runs stay on free tiers and local hardware.

## Milestones

Week 1: Definition, data skeleton, prior art

- Freeze languages, sources, schema, and experiment config format.
- Write the related-work comparison table into the README. Position against IndicRAGSuite explicitly.
- Build a hand-checked starter set of 20-30 examples including a few unanswerable ones.

Week 2: Clean-text baseline

- Ingestion, both chunkers, BGE-M3 dense index, first Recall/MRR numbers via pytrec_eval.
- Set up uv, config hashing, artifact caching, and the CI smoke benchmark now, while the codebase is small.

Week 3: Retrieval comparison

- Add the other two embedding models and hybrid retrieval with Indic-aware BM25 tokenization.
- Run the one-factor-at-a-time matrix plus the chunking x embedding factorial.
- Write the first failure analysis.

Week 4: OCR track

- Synthetic scan generation with noise presets.
- Run Tesseract, Surya, and one VLM parser. Score CER/WER and hallucinated-text rate.
- Measure downstream retrieval impact of OCR noise per language.

Week 5: Reranking and generation

- Add BGE-reranker-v2-m3 runs.
- Add answer generation with required citations: local model first, then the free-tier hosted comparison, then the small Sarvam credit-funded sample.
- Score faithfulness, citation precision, abstention.

Week 6: Judge calibration and human mini-eval

- Hand-label the calibration set per language.
- Report judge-human agreement; adjust or caveat judge metrics accordingly.
- This week replaces a dashboard-only week; the calibration work is worth more.

Week 7: Ablations and dashboard

- Semantic chunking ablation, chunk-size sweep on one language, clean vs OCR comparison, reranker on/off.
- Build the Streamlit dashboard off the accumulated Parquet results. It is a reader over existing files, not a new system, so it shares a week comfortably.

Week 8: Report and release

- Final report: per-language recommendations, best configs by quality and by latency/cost, failure galleries.
- Publish dataset to Hugging Face with datasheet and license notes.
- Reproducibility instructions, screenshots, resume bullets, GitHub summary.

Weeks 9-10, optional:

- Fifth language, cross-lingual query mode, or the VLM-OCR hallucination deep dive (highest upside of the three).
- Hugging Face Space leaderboard.
- Docker image.

## Risks and mitigations

- Risk: IndicRAGSuite or similar work makes the project look redundant.
  - Mitigation: differentiation table in the README, native documents instead of translated queries, OCR and systems axes they do not cover. Cite them; do not compete on their axis.
- Risk: uneven data across the four languages.
  - Mitigation: PIB gives comparable native content across languages; report per-language sizes honestly.
- Risk: OCR quality dominates downstream results.
  - Mitigation: report OCR metrics separately and always show the clean-text pipeline beside the OCR pipeline.
- Risk: VLM parsers hallucinate fluent text that inflates apparent quality.
  - Mitigation: hallucinated-text rate metric plus hand-checked samples.
- Risk: LLM-judge bias across languages.
  - Mitigation: deterministic retrieval metrics first; judge metrics only after per-language calibration against human labels.
- Risk: compute cost growth.
  - Mitigation: staged experiment design (~20 runs per language, not ~150), aggressive artifact caching, small models by default, API models optional.
- Risk: free-tier rate limits or quota changes stall judge and generation runs.
  - Mitigation: cache every API response keyed by (model, prompt hash), keep the benchmark small enough to re-run on local hardware, keep a local quantized judge as fallback, and never build a weekly milestone around an uncached API dependency.
- Risk: licensing blocks dataset publication.
  - Mitigation: record source and license per document from day one; prefer government and CC sources.
- Risk: the benchmark reads as a demo.
  - Mitigation: the report, the calibration study, and the failure analysis are first-class deliverables, not afterthoughts.

## Resume/GitHub positioning

Suggested resume bullet:

- Built IndicRAG Bench, a reproducible end-to-end benchmark for Indian-language RAG covering Hindi, Marathi, Tamil, and Gujarati: OCR (Tesseract/Surya/VLM parsers), chunking, embeddings (BGE-M3, Qwen3-Embedding, E5), hybrid retrieval, reranking, and grounded generation, scored on Recall/MRR/nDCG, faithfulness, abstention, latency, and cost, with per-language LLM-judge calibration against human labels.

GitHub positioning:

- Title: IndicRAG Bench - end-to-end evaluation for Indian-language document RAG.
- One-line hook: what actually breaks when you run RAG on scanned Hindi, Marathi, Tamil, and Gujarati documents, measured component by component.
- First screen of the README: the comparison table against IndicRAGSuite, IndicGenBench, IndicSQuAD, and MIRAGE-Bench.
- Screenshots of dashboard tables and a failure gallery.
- Report with clear recommendations: best retrieval-only config, best OCR-aware config, best latency-quality tradeoff, per language.
- Dataset on Hugging Face; CI badge showing the smoke benchmark passing.

## First 7 days of work

Day 1:

- Repo structure (src, configs, data, reports, notebooks), uv setup, README with thesis, success criteria, and the related-work table skeleton.

Day 2:

- Collect 5-10 PIB or similar native documents per language.
- Draft the first 20 query-answer pairs, including 3-4 unanswerable ones. Bootstrap from IndicSQuAD where it fits, hand-check everything.

Day 3:

- Normalization, language-tag validation, schema checks, dataset stats script.
- Record license and source URL for every document.

Day 4:

- Fixed-token chunking, BGE-M3 embeddings, first FAISS index, config hashing in place.

Day 5:

- Retrieval for the first 20 queries; Recall@5 and MRR@10 via pytrec_eval; save traces.

Day 6:

- Structure-aware chunking, compare against fixed. Short failure write-up.

Day 7:

- Results table, CI smoke test running the tiny corpus end to end, README updated with the first reproducible command.

## Definition of done for this plan

This plan is done when implementation can start without re-deciding project direction, model choices, experiment design, or positioning. The related-work table and the staged experiment matrix are the two things that must not be skipped.
