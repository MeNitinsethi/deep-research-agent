# Deep Research Agent — Plan, Search, Synthesise, Refine

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/deep-research-agent/blob/main/notebook.ipynb)

## The layman story
Asking one search box one question gives shallow answers. A human researcher instead breaks a big question into sub-questions, reads sources for each, notices gaps, searches again with better terms, and only then writes a report where every claim points to a source. This agent does that loop over a local document corpus: a planner decomposes the question, a TF-IDF searcher gathers evidence per sub-question, a coverage check triggers an iterative refinement round with expanded terms when evidence is thin, and a synthesiser writes a structured, cited report.

## Why is this used?
Complex questions ('Should we adopt X, considering cost, risk and alternatives?') cannot be answered from a single retrieval. Planning plus iterative refinement improves coverage, and citations keep the final synthesis honest — the pattern behind modern deep-research products, reproduced here transparently and offline.

## Where else can this be used?
- Market / competitor research briefs from internal documents.
- Literature and policy reviews with traceable sources.
- Due-diligence question packs over a data room.
- Study aids that show how a conclusion was reached, step by step.

## How Nitin can explain he worked on it
"I built a deep-research agent with an explicit loop: planner decomposes the question into sub-questions, local corpus search gathers cited evidence for each, a coverage check decides whether to refine with expanded terms, and synthesis produces a structured report. I kept every stage inspectable — you can see the plan, the evidence and the refinement — because in research tooling, auditability is the feature."

## Architecture
```
Question -> Planner (facets: what / benefits / risks / cost / alternatives)
         -> Per sub-question: TF-IDF corpus search -> evidence + citations
         -> Coverage check -- thin? -> expand terms (synonyms/entities) -> search again
         -> Synthesis: structured report, every section cited
```
Key files: `src/deep_research/agent.py` (planner, search, refinement, synthesis), `src/deep_research/__main__.py` (demo).

## Run it (offline, no paid APIs)
```bash
pip install -r requirements.txt
PYTHONPATH=src python -m deep_research
PYTHONPATH=src python -m unittest discover -s tests -v
```
Open `notebook.ipynb` for the guided, explained walkthrough (summary and roadmap at the top, snippets importing `src/`, visualisation and numbers).

## Design choices and limits
- Original code written for this project; standard library + NumPy only, fully offline.
- Deterministic rule/template logic instead of a paid LLM, so every result is reproducible and testable. The interfaces are shaped so a real LLM or embedding model could be plugged in later behind the same functions.
- Sample data is small and synthetic on purpose: the point is the mechanism, proved by tests, not a claim about production scale.

## Inspiration credit
Inspired by the topic list in Instagram @jaggs.hq '30 AI Projects' (reference only). No third-party code was copied; all implementation here is original.
