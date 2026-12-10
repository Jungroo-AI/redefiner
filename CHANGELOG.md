# Changelog

Changes to the `redefiner` package and its documentation. The model weights are the same in every release
(1.0, October 2026).

## 1.0.12 (2026-12-10)

Same weights, and the same outputs as 1.0.11 for every valid input.

- Works with transformers 5.19 to 5.27 (1.0.11 needed 5.19 to 5.24). transformers 5.25 asks the cache how many
  per-token recurrent states to keep; the model keeps none, which is the single pass used before 5.25. Outputs are
  identical to 1.0.11 on 5.19, 5.24, 5.25, 5.26 and 5.27.
- The README, model card, CITATION.cff and package metadata cite the technical report,
  [arXiv:2612.14592](https://arxiv.org/abs/2612.14592), and give the first author's full name.
- Docs: an Integrations section in the README and model card lists the spaCy, Presidio, LangChain, LlamaIndex,
  NeMo Guardrails and Label Studio packages, with links to LangChain's middleware docs and Presidio's sample.

## 1.0.11 (2026-11-24)

Same weights, and the same outputs as 1.0.10 for every valid input.

- Works with transformers 5.19 to 5.24 (1.0.10 needed 5.19 to 5.22). transformers 5.24 passes extra arguments to the
  attention cache and renames the decoder layers' cache argument from `past_key_values` to `cache`. Outputs are
  identical to 1.0.10 on each version.
- The hosted demo is switched off. Its Hugging Face Spaces now show how to run ReDefiNER on your own machine,
  and the README, model card, llms.txt and package links no longer point to a demo. The demo app in `space/` still
  runs locally.

## 1.0.10 (2026-11-20)

Same weights, and the same outputs as 1.0.9 for every valid input.

- `redefiner serve`: POST /extract and /label can leave out `"rulebook"` when the served model has a default rulebook
  (a pointer such as `jungroo-ai/redefiner-pii`); the model's default rulebook is used. Without a default rulebook, a
  missing rulebook is still a 400 error.

## 1.0.9 (2026-11-19)

Same weights. With default settings, the same outputs as 1.0.8 for every valid input.

- `max_span_tokens`: let extract() and label() return spans longer than the trained 16 tokens, such as spaced card
  numbers and IBANs (`Tagger.from_pretrained(..., max_span_tokens=64)` or `tagger.set_max_span_tokens(64)`). Longer
  spans reuse the trained width-16 setting; no weights change. On the release's reproduce sets, limits of 32, 48 and 64
  gave the same predictions as 16.
- Pointer folders and repos: a config.json with `"format": "pointer"` names the release to load the weights from,
  plus a default rulebook and its settings (span limit, `none_bias`, `threshold`). `jungroo-ai/redefiner-pii` is one.
- `extract()` and `label()` take no rulebook when the Tagger has a default one (from a pointer).
- `redefiner redact FILE`: masks what a rulebook defines in text files and writes an audit file of what was masked.
  `--rules`, `--none-bias`, `--min-confidence` and `--max-span-tokens` change the rulebook and settings.
- Docs: `benchmarks/pii/` (PII Masking Benchmark and RedactionBench results, both PII rulebooks, a rerun script)
  and a PII section in the README and model card.
- Docs: the README says what the name means (ReDefine + NER) and that the model is non-generative, and the span
  limit is described as 16 tokens by default, longer with `max_span_tokens`.

## 1.0.8 (2026-11-05)

Docs and package metadata only. Same weights, and the same outputs as 1.0.7 for every valid input.

- A one-sentence description on PyPI, GitHub and the model card.
- Links to jungroo.com/redefiner, for help with your own data, in the README, the model card and the demo.
- A training-data section in the README and the model card.
- PyPI's project links include the company page.
- The citation names the authors.

## 1.0.7 (2026-11-02)

Same weights, and the same outputs as 1.0.6 for every valid input.

- Works with transformers 5.19 to 5.22 (1.0.6 needed 5.19). transformers 5.20 changed how the rotary embedding is
  created and 5.21 how the Gated DeltaNet layers read their cache. Outputs are identical to 1.0.6 on each version.
- Wrong input types raise a `TypeError` that says what was expected: texts that aren't a string or a list of strings,
  a rulebook that is neither text nor a dict, and `label` spans that aren't lists. Before, `extract(None, rulebook)`
  and `extract(text, None)` failed with Python's own errors from inside the package.
- An empty rulebook is reported as empty, not as "no types found".
- `python -m redefiner` runs the command line, like `redefiner`.
- The Quickstart explains `threshold` and `confidence` up front, outside the collapsed section, and suggests choosing
  a confidence cutoff on 20 to 50 labelled texts of your own.
- The weekly model tests run with the lowest and the highest transformers the package allows, and with the newest
  release.
- The Development section's download command works. In 1.0.6 it gave two patterns to one `--exclude`, and
  `hf download` read the second one as a filename.

## 1.0.6 (2026-11-02)

- `label(..., snap=True)` trims spaces from both ends of a span before widening it to whole tokens. Before, a span
  with a trailing space was widened into the next token: "Ada Lovelace " became "Ada Lovelace correspond". A span of
  only whitespace now comes back unsupported.
- Label mode docs say what snapping does: it widens a span to whole tokens, not words, so a snapped span can still end
  inside a word, and part of a word that starts and ends on token boundaries is labeled as given, with no flag.
- The PyPI page shows its images, and its links work.
- The headline gives each gap: about 5 F1 behind Claude Haiku 5.5 and 4.3 behind Gemini 3.1 Pro on CrossNER AI.
- Limits say what long texts mean: each part is read on its own, so labels can differ across a document.
- Python 3.14 is tested in CI. The weekly model tests also run with the newest transformers, to show early when the
  pinned version range needs testing.
- The Development section downloads the model files without the benchmark outputs and images.
- This changelog.

## 1.0.5 (2026-11-01)

Docs and package metadata only.

- A frontier comparison (`benchmarks/frontier/`): ReDefiNER against Claude Opus 5.5, Claude Opus 4.8, GPT-5.4,
  Claude Haiku 5.5 and Gemini 3.1 Pro, given the same rulebooks, with the time and cost of each request.
- New headline and description; a shorter "At a glance" and Quickstart; benchmark notes that say what each number
  covers; 2-vCPU server timings.
- PyPI summary, authors and keywords.

## 1.0.4 (2026-11-01)

Every rulebook with one section per type gives the same output as 1.0.3.

- A type defined twice is a `ValueError`. Before, it was accepted, and with another type between the two sections
  their labels were swapped.
- A dict's `"closing"` rules are written under a second `[RULES]` line, as the docs and the demo already did.
- `tagger.device` says where the model runs. A `RuntimeWarning` when the model falls back to CPU on a machine with an
  NVIDIA driver. `redefiner serve` prints the device at startup, and `GET /info` includes it.
- Docs: a "Rule lines" section, and `llms.txt` for AI assistants and coding agents.

## 1.0.3 (2026-10-30)

Every well-formed rulebook gives the same output as 1.0.2.

- A malformed type header, such as `[TYPE] DATE-OF-BIRTH`, is an error that quotes the line. Before, the type was
  dropped silently.
- Windows line endings and a byte-order mark are removed before a rulebook is read.
- A rulebook that mixes the two layouts, a dict without `"classes"` and a class without `"name"` each get a clear
  error.
- A malformed span is a `ValueError`, so the server answers 400 instead of 500. `allow_none` and `snap` must be JSON
  booleans; `threshold` and `none_bias` must be numbers.
- A local path that doesn't exist raises `FileNotFoundError` instead of being tried as a Hugging Face repo.
- `extract` never returns a whitespace-only span.
- The source package leaves out tests that can't run outside the repository. Python 3.13 is tested in CI.

## 1.0.2 (2026-10-29)

Docs only: how `confidence` relates to `threshold`, the device default, limits and results up front, install
requirements, and Jev 1.13.0 and Fastino GLiDE in the S1MB comparison.

## 1.0.1 (2026-10-29)

- `Tagger.from_pretrained` downloads only the 9 files it needs from the Hub.
- No "much slower" warning from transformers on CPU.
- README: an HTTP server section.

## 1.0.0 (2026-10-28)

First release.
