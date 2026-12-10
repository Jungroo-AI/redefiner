---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
language:
- en
pipeline_tag: token-classification
library_name: redefiner
tags:
- named-entity-recognition
- ner
- information-extraction
- span-labeling
- rule-following
- pii
- pii-detection
- redaction
- privacy
---

<div align="center">

# ReDefiNER

**Pull out the entities you define, using a plain-English rulebook, on your own CPU.**

An open-source 0.8B model that pulls entities and details out of text by following written guidelines (a plain-English rulebook), and runs on your own servers or a laptop CPU with no GPU. It is non-generative: it marks spans in your text and never writes new text. The name is ReDefine + NER: you redefine what counts as an entity by editing a rulebook, not by retraining. Created by [Jungroo AI Labs](https://jungroo.com).

<sub>On CrossNER AI it scores 68.1 F1 on a CPU server, about 5 F1 behind Claude Haiku 5.5 (73.1) and 4.3 behind Gemini 3.1 Pro (72.4), given the same rulebook. [How it compares, including where it loses](#against-frontier-models)</sub>

[Quickstart](#quickstart) · [Label mode](https://github.com/jungroo-ai/redefiner#label-mode) · [See a rule at work](#see-a-rule-at-work) · [Benchmarks](#benchmarks) · [Code](https://github.com/jungroo-ai/redefiner) · [Paper](https://arxiv.org/abs/2612.14592)

</div>

<p align="center"><video src="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/video/redefiner-promo.mp4" poster="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/video/redefiner-promo-poster.png" controls width="780"></video></p>
<p align="center"><sub>45 seconds: one support ticket, three rulebook edits, a long rulebook, then the benchmarks. Every span in it is real output from this model. The <a href="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/video/redefiner-promo-long.mp4">98-second version</a> adds label mode.</sub></p>

<p align="center"><img src="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/rules/two-teams.png" width="780" alt="One support ticket read with a privacy rulebook (person, account, email, phone) and a product rulebook (product, version, device, error code)"></p>

<details>
<summary>Same model, same ticket, two different jobs: the rulebooks and output as text</summary>

**Privacy team**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] PERSON
[DESCRIPTION] A person's name.

[TYPE] ACCOUNT_ID
[DESCRIPTION] An account or customer number.

[TYPE] EMAIL
[DESCRIPTION] An email address.

[TYPE] PHONE
[DESCRIPTION] A phone number.
```

Output: Priya Raman `PERSON` · 88-41207 `ACCOUNT_ID` · priya.raman@outlook.com `EMAIL` · 617-555-0148 `PHONE`

**Product team**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] PRODUCT
[DESCRIPTION] A named software product or app.

[TYPE] VERSION
[DESCRIPTION] A version number.

[TYPE] DEVICE
[DESCRIPTION] A named hardware model.

[TYPE] ERROR_CODE
[DESCRIPTION] An error code.
```

Output: Zoom `PRODUCT` · 6.2.5 `VERSION` · MacBook Air `DEVICE` · 1132 `ERROR_CODE`

</details>

Each rulebook lists the entity types you want, with a one-line description and any rules about what counts. The model
finds and labels those spans in your text (extract mode), or types spans you already have (label mode). To change what
it finds, you edit the rulebook; nothing is retrained. It runs on an ordinary CPU, with no GPU and no per-use fees, and
once downloaded it works offline, so your text stays on your own servers: a fit for teams that can't send data outside,
such as banks, hospitals and government. Free for commercial use under Apache 2.0.

Need it on your own data? We write and test rulebooks with you and run ReDefiNER on your own servers: [jungroo.com/redefiner](https://jungroo.com/redefiner/) or hello@jungroo.com.

## At a glance

| Property | Details |
|---|---|
| Does | Extract mode finds and labels spans; label mode types spans you supply. English text |
| Controlled by | A plain-English rulebook of types, one-line descriptions and rules; no retraining |
| Returns | Exact character spans, each with a type and a confidence; non-generative |
| Size | 0.8B parameters; one 0.77 GB int8 file |
| Hardware | CPU, with about 2–2.6 GB of memory at peak, or an NVIDIA GPU; works offline once downloaded |
| Speed | With the rulebook loaded: 0.4–0.7 s per sentence on a 4-core CPU or an Apple M2 (extract mode), 0.05 s per text on an NVIDIA A10 or RTX A5000 ([details](https://github.com/jungroo-ai/redefiner#speed)) |
| Limits | English only; spans up to 16 tokens by default, more with `max_span_tokens` (64 for PII); rulebooks tested up to about 10,000 tokens; in long texts, each part is read on its own, so labels can differ across a document |
| Interfaces | Python (`Tagger.extract`, `Tagger.label`) and a local HTTP server (`redefiner serve`) |
| Benchmarks | Against five frontier models and against published research models: [results](#benchmarks) |
| Licence | Apache-2.0: free to use, change and share, including in commercial products |
| Release | Weights 1.0 (October 2026), package 1.0.12 ([changes](https://github.com/jungroo-ai/redefiner/blob/main/CHANGELOG.md)) |
| Made by | [Jungroo AI Labs](https://jungroo.com); authors Cibe Hariharan Kumaresan and Sethuraman T A; [paper](https://arxiv.org/abs/2612.14592) |

## Quickstart

The model has its own span and label heads, so it loads through the `redefiner` package rather than `transformers`
alone.


```bash
pip install redefiner
```

```python
from redefiner import Tagger

tagger = Tagger.from_pretrained("jungroo-ai/redefiner-0.8b")   # GPU if available, else CPU

rulebook = """[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] PERSON
[DESCRIPTION] A person's name.
PE1 Label the full name; leave out titles such as "Dr" or "Prof".

[TYPE] ORGANIZATION
[DESCRIPTION] A company, university or other institution.
"""

tagger.extract("Prof Ada Lovelace corresponded with the Royal Society.", rulebook)
# [{'start': 5, 'end': 17, 'text': 'Ada Lovelace', 'label': 'PERSON', 'confidence': 0.977},
#  {'start': 40, 'end': 53, 'text': 'Royal Society', 'label': 'ORGANIZATION', 'confidence': 0.489}]
```

**Label mode**, when you already have the spans (character offsets, end exclusive):

```python
tagger.label("Ada Lovelace corresponded with the Royal Society.", [(0, 12), (35, 48)], rulebook)
# [{'start': 0, 'end': 12, 'text': 'Ada Lovelace', 'label': 'PERSON', 'confidence': 1.0,
#    'alternatives': [('ORGANIZATION', 0.0)]},
#  {'start': 35, 'end': 48, 'text': 'Royal Society', 'label': 'ORGANIZATION', 'confidence': 0.997,
#    'alternatives': [('PERSON', 0.003)]}]
```

Both calls also take a list of texts (and, for `label`, one list of spans per text) and return one result list per
text. More in [Label mode](https://github.com/jungroo-ai/redefiner#label-mode).

**Threshold and confidence.** `threshold` (default 0.5) decides whether a piece of text counts as an entity at all. A
span's `confidence` is that probability times the probability of its type, so spans below 0.5 confidence still come
back, like "Royal Society" (0.489) above. The defaults are the setting every benchmark here uses, not one tuned to
your data: label 20 to 50 of your own texts, run them, and choose the cutoff that scores best on them:
`[s for s in spans if s["confidence"] >= cutoff]`. A higher cutoff or `threshold` gives fewer, surer spans; a higher
`none_bias` (default 2) keeps more borderline ones.

<details>
<summary>Installing: Python version, NVIDIA GPUs, Linux without a GPU</summary>

Python 3.10 or newer. Runs on CPU, or on an NVIDIA GPU if your PyTorch build has CUDA
([PyTorch's install selector](https://pytorch.org/get-started/locally/) gives the command for your system). On Linux
with a GPU, install `"redefiner[gpu]"` instead: it adds flash-linear-attention's kernels, without which the GPU path is
much slower. On Linux without a GPU, add `--extra-index-url https://download.pytorch.org/whl/cpu` to skip PyTorch's
CUDA build, a download of several GB.

`Tagger.from_pretrained(..., device="cpu")` forces CPU. `print(tagger.device)` shows where the model runs (`cpu` or
`cuda:0`); a warning says so when an NVIDIA GPU is present but PyTorch can't use it.

</details>

<details>
<summary>What rule PE1 does: without it, the same call keeps the title</summary>

```python
without_pe1 = rulebook.replace('PE1 Label the full name; leave out titles such as "Dr" or "Prof".\n', "")
tagger.extract("Prof Ada Lovelace corresponded with the Royal Society.", without_pe1)
# [{'start': 0, 'end': 17, 'text': 'Prof Ada Lovelace', 'label': 'PERSON', 'confidence': 0.606},
#  {'start': 40, 'end': 53, 'text': 'Royal Society', 'label': 'ORGANIZATION', 'confidence': 0.424}]
```

</details>

<details>
<summary>How confidence works, and why "Royal Society" scores 0.489</summary>

In extract mode, each span's `confidence` is its span probability times its type probability. Two settings decide
which spans come back: `threshold` (default 0.5) is the minimum span probability, and `none_bias` (default 2) is
subtracted from the score of "none of these types" before the type is picked, so borderline spans get a type instead
of being dropped. The confidence is computed without that bias, so a returned span can score below 0.5. Above, "Royal
Society" is almost certainly a span (0.997), but the model weighs ORGANIZATION (0.491) and none of the types (0.508)
about equally: 0.997 × 0.491 = 0.489. Filter on `confidence` if you only want the spans the model is sure of. In label
mode, `confidence` is the probability of the chosen type among the rulebook's types.

</details>

**Writing your own rulebook:** start from a [template](https://github.com/jungroo-ai/redefiner/tree/main/docs/templates) (a blank layout; PII, news, product reviews and scientific text; and a skeleton for types that depend on context), and see [How to write rules that work](https://github.com/jungroo-ai/redefiner/blob/main/docs/writing-rules.md).

## See a rule at work

Every card on this page is real output: the released int8 model on a laptop CPU, with nothing retrained between runs.
Only the rulebook changes. Green lines were added to the rulebook; spans outlined in red disappear, spans outlined
in green are new or changed.

<p align="center"><img src="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/rules/price-limit.png" width="780" alt="Adding one rule makes the price span 'under $120' instead of '$120'"></p>

<details>
<summary>Keep "under" with the price: the rulebook and output as text</summary>

**Before**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] BRAND
[DESCRIPTION] A brand name.

[TYPE] PRODUCT
[DESCRIPTION] A product line or model name.

[TYPE] COLOR
[DESCRIPTION] A colour.

[TYPE] SIZE
[DESCRIPTION] A size.

[TYPE] PRICE
[DESCRIPTION] A price or a price limit.
```

Output: red `COLOR` · nike `BRAND` · air max `PRODUCT` · 10 `SIZE` · $120 `PRICE`

**After**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] BRAND
[DESCRIPTION] A brand name.

[TYPE] PRODUCT
[DESCRIPTION] A product line or model name.

[TYPE] COLOR
[DESCRIPTION] A colour.

[TYPE] SIZE
[DESCRIPTION] A size.

[TYPE] PRICE
[DESCRIPTION] A price or a price limit.
PR1 A price limit keeps its limit word in the span: "under $50", "below 30 dollars", "less than $200".
```

Output: red `COLOR` · nike `BRAND` · air max `PRODUCT` · 10 `SIZE` · under $120 `PRICE`

</details>

<p align="center"><img src="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/rules/own-brand.png" width="780" alt="A NOT_AN_ENTITY rule removes the company's own name and product from the output"></p>

<details>
<summary>Ignore your own company and products: the rulebook and output as text</summary>

**Before**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] COMPANY
[DESCRIPTION] A company name.

[TYPE] PRODUCT
[DESCRIPTION] A named product or device.
```

Output: Acme `COMPANY` · Sonos Arc `PRODUCT` · Acme Home `PRODUCT` · Sonos `COMPANY` · Acme `COMPANY`

**After**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] COMPANY
[DESCRIPTION] A company name.

[TYPE] PRODUCT
[DESCRIPTION] A named product or device.

[TYPE] NOT_AN_ENTITY
NE1 Our own company and products: "Acme", "Acme Home". Never label them.
```

Output: Sonos Arc `PRODUCT` · Sonos `COMPANY`

</details>

The next card uses an example rulebook for a travel desk, with 11 types, written the way the model reads best:
general rules, precedence rules that settle conflicts, numbered type rules with `"query" -> span` examples, and what
never to extract. "Before" is the same rulebook with only its types and descriptions.

<p align="center"><img src="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/rules/who-flies.png" width="780" alt="With the full rulebook, Hannah is BOOKER and her parents Omar and Leila are TRAVELLER; with descriptions only all three are BOOKER"></p>

On 21 test queries the full rulebook got 19 exactly right, against 11 with types and descriptions only and 9 with type
names only. Both misses came from one rule: a single code with the wrong name ("my ticket number is ZK48TQ") keeps the
type of its name; the format rule works when both kinds of code appear together.
The layout is explained in [Structure for hard rules](https://github.com/jungroo-ai/redefiner/blob/main/docs/writing-rules.md#7-structure-for-hard-rules), and [`docs/templates/hard-rules.txt`](https://github.com/jungroo-ai/redefiner/blob/main/docs/templates/hard-rules.txt) is a blank copy to fill in.

<details>
<summary>The travel-desk rulebook (<a href="https://github.com/jungroo-ai/redefiner/blob/main/docs/examples/travel-desk-rulebook.txt">docs/examples/travel-desk-rulebook.txt</a>)</summary>

```text
[RULES] Travel desk rulebook. Label each entity in the traveller's message with one of the types below.
G1 Label all entities in the message, not only the first one.
G2 Keep each span as short as the entity itself ("a flight to Oslo" -> "Oslo").
G3 When two types fit, the precedence rules below decide.
[PRECEDENCE]
P1 An airport name or a three-letter airport code is AIRPORT, never ORIGIN or DESTINATION, even after "from" or "to".
P2 Direction decides between ORIGIN and DESTINATION: a place after "from", "out of" or "leaving" is ORIGIN; after "to", "into", "arriving in" or "back to" is DESTINATION.
P3 The person who will fly is TRAVELLER; the person who arranges or pays is BOOKER.
P4 A date after "leave", "depart" or "out on" is DEPARTURE_DATE; after "return", "back on" or "fly home" is RETURN_DATE.
P5 An airline name followed by a programme word ("Miles", "Club", "Rewards") is LOYALTY_PROGRAM; any other airline name is AIRLINE.
P6 The reference format decides, whatever the traveller calls it: a code that mixes letters and digits is BOOKING_REF, even when called a ticket number; a long code of digits only is TICKET_NUMBER, even when called a booking reference.
[TYPE] TRAVELLER
[DESCRIPTION] A person who will take the trip.
TR1 "Book Wanda on the morning flight" -> "Wanda"; "seats for Ilse and Gus" -> "Ilse", "Gus".
[TYPE] BOOKER
[DESCRIPTION] A person who arranges or pays for someone else's trip.
BK1 "Petra is booking for her son Leon" -> "Petra" is BOOKER, "Leon" is TRAVELLER.
BK2 "charge it to Viktor's card" -> "Viktor".
[TYPE] ORIGIN
[DESCRIPTION] The city or country the trip starts from.
OR1 "from Porto" -> "Porto"; "leaving Seoul" -> "Seoul".
[TYPE] DESTINATION
[DESCRIPTION] The city or country the trip goes to.
DS1 "to Nairobi" -> "Nairobi"; "back to Quito" -> "Quito".
[TYPE] AIRPORT
[DESCRIPTION] A named airport or a three-letter airport code.
AI1 "from YYZ" -> "YYZ"; "into Changi" -> "Changi".
[TYPE] DEPARTURE_DATE
[DESCRIPTION] The date the outbound trip starts.
DD1 "leave on 4 June" -> "4 June"; "I went out on 2 May" -> "2 May".
[TYPE] RETURN_DATE
[DESCRIPTION] The date of the return trip.
RD1 "back on 11 June" -> "11 June".
[TYPE] AIRLINE
[DESCRIPTION] An airline the traveller flies with.
AL1 "on Skyvane" -> "Skyvane".
[TYPE] LOYALTY_PROGRAM
[DESCRIPTION] An airline's points or membership programme.
LY1 The span keeps the programme word ("my Skyvane Club number" -> "Skyvane Club").
[TYPE] BOOKING_REF
[DESCRIPTION] A booking reference: a short code of letters and digits.
BR1 "reference QX7PLM" -> "QX7PLM"; "my ticket number is HB2RWA" -> "HB2RWA" is BOOKING_REF.
[TYPE] TICKET_NUMBER
[DESCRIPTION] An e-ticket number: a long code of digits only.
TN1 "ticket 2201234567890" -> "2201234567890"; "booking ref 1259876543210" -> "1259876543210" is TICKET_NUMBER.
[NOT_AN_ENTITY]
NE1 Places the traveller wants to avoid ("not via Doha", "no stop in Frankfurt").
NE2 Request phrases ("can you", "please") and generic words ("flight", "seat", "trip").
```

</details>

<details>
<summary><b>Six more examples</b>: a rule that overrules the words in the text, pronouns, a split type, a new type, and two more travel-desk cards</summary>

**Hard rules.** Rules that overrule the words in the text, or ask for something the model leaves out by default.

<p align="center"><img src="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/rules/format-decides.png" width="780" alt="A rule makes the reference format decide the type: INV-7731 becomes INVOICE_ID and #D-55102 becomes ORDER_ID, against the words around them"></p>

<details>
<summary>The reference format decides, not what the customer calls it: the rulebook and output as text</summary>

**Before**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] ORDER_ID
[DESCRIPTION] An order number.

[TYPE] INVOICE_ID
[DESCRIPTION] An invoice number.
```

Output: INV-7731 `ORDER_ID` · #D-55102 `INVOICE_ID`

**After**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] ORDER_ID
[DESCRIPTION] An order number.

[TYPE] INVOICE_ID
[DESCRIPTION] An invoice number.
[RULES]
The format decides, whatever the customer calls it: a reference starting with # is ORDER_ID ("#B-11872"), even when the customer calls it an invoice; a reference starting with INV- is INVOICE_ID ("INV-2025-0099"), even when the customer calls it an order. This overrides everything above.
```

Output: INV-7731 `INVOICE_ID` · #D-55102 `ORDER_ID`

</details>

<p align="center"><img src="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/rules/pronouns.png" width="780" alt="A rule makes the model label She and her as PERSON"></p>

<details>
<summary>Count pronouns as people: the rulebook and output as text</summary>

**Before**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] PERSON
[DESCRIPTION] A person's name.
```

Output: Maria `PERSON`

**After**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] PERSON
[DESCRIPTION] A person's name.
PE1 Also label the pronouns that refer to a person: "she", "he", "they", "her", "him", "them".
```

Output: Maria `PERSON` · She `PERSON` · her `PERSON` · her `PERSON`

</details>

**More everyday edits**

<p align="center"><img src="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/rules/split-type.png" width="780" alt="Adding a LANGUAGE type moves Python and Go out of SKILL"></p>

<details>
<summary>Separate programming languages from other skills: the rulebook and output as text</summary>

**Before**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] SKILL
[DESCRIPTION] A technical skill: a programming language, framework, platform or tool.
```

Output: Python `SKILL` · Go `SKILL` · AWS `SKILL` · Kubernetes `SKILL` · PostgreSQL `SKILL` · React `SKILL`

**After**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] SKILL
[DESCRIPTION] A technical skill: a programming language, framework, platform or tool.

[TYPE] LANGUAGE
[DESCRIPTION] A programming language, such as "Java" or "Rust".
LA1 Programming languages are LANGUAGE, never SKILL.
```

Output: Python `LANGUAGE` · Go `LANGUAGE` · AWS `SKILL` · Kubernetes `SKILL` · PostgreSQL `SKILL` · React `SKILL`

</details>

<p align="center"><img src="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/rules/new-type.png" width="780" alt="Adding a TICKER type finds AAPL"></p>

<details>
<summary>Add a type in two lines: the rulebook and output as text</summary>

**Before**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] COMPANY
[DESCRIPTION] A company name.

[TYPE] PERSON
[DESCRIPTION] A person's name.

[TYPE] PRODUCT
[DESCRIPTION] A product name.

[TYPE] DATE
[DESCRIPTION] A date or day.
```

Output: Apple `COMPANY` · Tim Cook `PERSON` · iPhone `PRODUCT` · Tuesday `DATE`

**After**

```text
[RULES]
Extract every entity of the supplied types. Return exact spans from the text.

[TYPE] COMPANY
[DESCRIPTION] A company name.

[TYPE] PERSON
[DESCRIPTION] A person's name.

[TYPE] PRODUCT
[DESCRIPTION] A product name.

[TYPE] DATE
[DESCRIPTION] A date or day.

[TYPE] TICKER
[DESCRIPTION] A stock ticker symbol, such as "TSLA" or "MSFT".
```

Output: Apple `COMPANY` · AAPL `TICKER` · Tim Cook `PERSON` · iPhone `PRODUCT` · Tuesday `DATE`

</details>

**More from the travel-desk rulebook** (the same rulebook as above)

<p align="center"><img src="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/rules/avoid-stopover.png" width="780" alt="With the full rulebook, Dubai in 'not via Dubai' is no longer labelled as a destination"></p>

<p align="center"><img src="https://huggingface.co/jungroo-ai/redefiner-0.8b/resolve/main/docs/assets/rules/out-and-back.png" width="780" alt="With the full rulebook, the date after 'fly home' becomes RETURN_DATE"></p>

</details>

The quoted examples inside the rules ("under $50", "Java", "TSLA", "#B-11872") are not in the texts: the model
applies the rule, it doesn't copy it. Hard rules work when they are concrete, as here; a rule that asks the model
to judge what didn't happen ("only cities the writer actually visited, not ones they plan to") is not followed
yet. See [Limitations](#limitations).

## Benchmarks

### Against frontier models

Five frontier models got the same rulebooks as ReDefiNER, on two of our test sets. ReDefiNER is 4 to 11 F1 behind on
extraction and 10 to 15 points behind on labeling. It costs far less to run: with the rulebook cached, about 85 times
less than Claude Haiku 5.5 on an RTX A5000 GPU, and about 9 times less on a 2-vCPU server with no GPU.

| Model | CrossNER AI extract, F1 | S1MB Few-NERD label, accuracy | Cost per 1,000 requests, rulebook cached | Cost per 1,000 requests, new rulebook | Seconds per request |
|---|---:|---:|---:|---:|---:|
| Claude Opus 5.5 | **79.4** | **87.2** | $2.42 | $10.02 | 2.2 |
| Claude Opus 4.8 | 77.1 | 84.4 | $2.92 | $10.65 | 4.2 |
| GPT-5.4 | 73.5 | 81.3 | $5.32 | $9.41 | 8.6 |
| Claude Haiku 5.5 | 73.1 | 81.8 | $0.19 | $0.37 | 2.3 |
| Gemini 3.1 Pro | 72.4 | 81.6 | $17.27 | $20.90 | 16.8 |
| ReDefiNER 0.8B, RTX A5000 GPU | 68.1 | 71.8 | **$0.0022** | **$0.017** | **0.05** cached, **0.39** new |
| ReDefiNER 0.8B, 2-vCPU server, no GPU | 68.1 | 71.8 | $0.022 | $0.27 | 1.3 cached, 16.3 new |

- **Tasks.** Extraction: the 431 CrossNER AI test sentences, micro-F1 on exact spans and types. One request is
  GoLLIE's CrossNER AI guidelines as a rulebook, instructions and one sentence, about 2,000 tokens. Labeling: the 358
  S1MB Few-NERD spans, accuracy.
- **68.1 here, 66.7 below.** Every model here got the rulebook with its types in seed-0 order (the one in
  [`benchmarks/reproduce/`](https://github.com/jungroo-ai/redefiner/tree/main/benchmarks/reproduce)), on which
  ReDefiNER scores 68.1. The GoLLIE table below reports 66.7, the mean over three type orders. Likewise, 71.8 here is
  Few-NERD alone; the S1MB row below, 72.0, is the mean of Few-NERD and Gretel PII.
- **Seconds per request.** Frontier models: API wall time per extraction request. ReDefiNER on GPU: one text per
  request with a 2,000-token rulebook, measured on an NVIDIA A10 and on an RTX A5000 with the same result. On CPU: one
  extraction request at a time on a 2-vCPU cloud server, with the CrossNER AI rulebook. "Cached" means the rulebook
  was already loaded; "new" includes reading it first.
- **Cost per 1,000 requests.** Frontier models: 2,000 input tokens plus the model's measured output tokens, at its
  per-token prices; in the cached column the input is billed at the cache-read price (10% of the input price where
  none is listed). ReDefiNER: seconds per request times the hourly rental price, with the machine kept busy: $0.16 an
  hour for the RTX A5000, $0.0586 for the 2-vCPU server.

Method and limits: [the frontier comparison](https://github.com/jungroo-ai/redefiner/blob/main/benchmarks/frontier/README.md).

### Against research models

Entity-level F1 (exact boundary and type) unless marked; S1MB is accuracy. Full tables, protocols and caveats are on
the [benchmark page](https://huggingface.co/jungroo-ai/redefiner-0.8b/blob/main/benchmarks/README.md), with every
rulebook it reports in
[`benchmarks/rulebooks/`](https://huggingface.co/jungroo-ai/redefiner-0.8b/tree/main/benchmarks/rulebooks).

| Benchmark | Metric | ReDefiNER 0.8B | Comparison |
|---|---|---:|---|
| 13 GoLLIE NER sets, GoLLIE's own guidelines | F1 | **59.8** | GoLLIE 34B 58.1 |
| 7 CrossNER and MIT sets, other instruction-following NER models | F1 | 69.9 | B2NER 20B **72.1**, B2NER 7B 69.8 |
| 13 GoLLIE sets, our rules tuned on dev (not equal-information) | F1 | **67.9** | GoLLIE 34B 58.1 |
| BUSTER, SLIMER's type wording | micro-F1 | 22.1 | SLIMER 7B **45.3**; Liquid AI Policy-Linter 0.2 (our run) |
| BUSTER, our rules tuned on dev | micro-F1 | 35.8 | SLIMER 7B **45.3**; Liquid AI Policy-Linter 2.2 (our run) |
| Open NER, 7 CrossNER and MIT sets, one-line type descriptions | F1 | **63.1** | GLiNER large 61.7, 62.2 with a dev-tuned threshold (our run) |
| Open NER, same sets, type names only | F1 | 56.2 | GNER-T5-large **63.5**; GLiNER large 61.6, 63.1 tuned, and NuNER Zero-span 62.6 (our runs) |
| S1MB span labeling, 2 of its 137 tasks (Few-NERD, Gretel PII) | accuracy | 72.0 | best entry at 1B or less **92.3**; on these two tasks ReDefiNER ranks 87 of 208, 3 of 60 at 1B or less; Liquid AI's d1-2B 74.3 (our run) |

All numbers use one fixed setting (int8, span threshold 0.5, NONE bias 2, 256-token query cap). Baseline numbers are
published results unless marked as our run.

### The 13 GoLLIE zero-shot NER sets, with GoLLIE's own guidelines

GoLLIE's guideline text and five examples per type, converted into a rulebook with nothing added; scored with GoLLIE's
code. ReDefiNER scores are the mean over 3 orders of the types in the rulebook (for CrossNER AI, the seed-0 order
alone gives 68.1, the score in the frontier comparison above); GoLLIE scores are from its paper.

| Dataset | ReDefiNER 0.8B | GoLLIE 7B | GoLLIE 13B | GoLLIE 34B |
|---|---:|---:|---:|---:|
| FabNER | **32.7** | 24.8 | 25.4 | 26.3 |
| MultiNERD | **82.0** | 76.0 | 77.5 | 77.2 |
| BroadTwitter | 45.5 | 49.5 | **51.4** | 50.3 |
| HarveyNER | 33.5 | 37.3 | **41.3** | 38.9 |
| E3C | 47.7 | 59.0 | 59.0 | **60.0** |
| WikiEvents | 46.4 | 80.7 | 80.2 | **81.3** |
| CrossNER AI | **66.7** | 59.1 | 56.7 | 61.6 |
| CrossNER Literature | **70.1** | 62.7 | 59.7 | 59.1 |
| CrossNER Music | **73.7** | 67.8 | 65.5 | 68.4 |
| CrossNER Politics | **78.0** | 57.2 | 54.4 | 60.2 |
| CrossNER Science | **66.0** | 55.5 | 56.2 | 56.3 |
| MIT Movie | **71.3** | 63.0 | 62.5 | 62.4 |
| MIT Restaurant | **63.8** | 43.4 | 49.8 | 52.7 |
| **Mean, all 13** | **59.8** | 56.6 | 56.9 | 58.1 |

ReDefiNER leads GoLLIE 34B on 9 of the 13 sets with about 1/40 of its parameters. The largest loss is WikiEvents, which
labels pronouns and common nouns under the ACE05 scheme GoLLIE was trained on.

### Open NER: the same 7 CrossNER and MIT test sets

Mean F1 over 6,470 sentences, with each type given as a one-line description or by its name only. For our runs of
other models, the first number uses the model's default threshold and the second a threshold chosen on the dev sets;
ReDefiNER uses its one fixed release setting.

| Model | With descriptions | Names only |
|---|---:|---:|
| ReDefiNER 0.8B | **63.1** | 56.2 |
| GLiNER large v2.5, our run | 61.7 / 62.2 | 61.6 / 63.1 |
| NuNER Zero-span 0.4B, our run | 26.5 / 55.5 | 62.6 / 62.6 |
| NuNER Zero 0.4B, our run | 25.8 / 46.6 | 56.8 / 56.9 |
| Liquid AI Policy-Linter 350M, our run | 47.5 / 48.5 | – |
| GNER-T5-large 0.78B, reported | – | **63.5** |

ReDefiNER leads when types are described, also against the tuned baselines. With names only it trails GLiNER large,
NuNER Zero-span and GNER. Descriptions hurt both NuNER models, which were trained on short type names; their labels are
lower-cased as NuNER's card requires. NuNER Zero's own reported 68.0 on these sets is token-level F1, which gives
credit for partly right spans; scored that way, our run gives 67.9. The Policy-Linter takes free-text rules at
inference, like ReDefiNER, but scores each word on its own, so multi-word names often break apart.

### S1MB span labeling: Few-NERD and Gretel PII

| Model | Params | Few-NERD | Gretel PII | Mean |
|---|---:|---:|---:|---:|
| bekko-system-one-v0-400m, best entry at 1B or less | 0.39B | **89.4** | **95.2** | **92.3** |
| Jev 1.13.0 | not reported | 80.2 | 88.1 | 84.1 |
| Fastino GLiDE (hosted API) | not reported | 83.2 | 74.2 | 78.7 |
| Liquid AI d1-2B, our run | 1.92B | 70.1 | 78.5 | 74.3 |
| ReDefiNER | 0.8B | 71.8 | 72.2 | 72.0 |
| Liquid AI d1-omni-600M, our run | 0.6B | 31.8 | 30.6 | 31.2 |

Accuracy on the benchmark's own cases. Rows not marked "our run" are from the S1MB leaderboard. The d1 decision models got S1MB's records as they are, through their
`system_one` interface. Settings, prompts and every other caveat are on the [benchmark page](https://huggingface.co/jungroo-ai/redefiner-0.8b/blob/main/benchmarks/README.md).

### Masking personal data: PIIMB and RedactionBench

With a PII rulebook and no training on any personal-data dataset, character-level masking F2 on the four English
tasks of the PII Masking Benchmark (full test splits):

| Setup | Privy | Gretel | AI4Privacy EN | Nemotron-PII | Mean | Place among 37 |
|---|---:|---:|---:|---:|---:|---:|
| ReDefiNER, `redefiner-pii` default rulebook | 73.4 | 94.1 | 96.4 | 84.8 | **87.2** | 8th |
| ReDefiNER, a rulebook written for each dataset | 80.5 | 94.5 | 97.1 | 86.0 | 89.5 | 6th |
| Fastino gliner2-privacy-filter-PII-multi | 64.6 | 93.6 | 91.4 | 85.4 | 83.7 | |
| OpenAI Privacy Filter | 53.6 | 86.9 | 84.3 | 60.7 | 71.4 | |

"Place among 37" orders the 36 models with published PIIMB results, plus the row, by the mean of these four tasks
(PIIMB's leaderboard averages six; we ran the English four). Five of the seven models above the default row declare
training on PIIMB source datasets. On RedactionBench, which counts dates, places and organisations mostly as
over-masking, the narrower `identifiers.txt` rulebook scores 0.520 (11th of 45) and the default 0.393. Both
rulebooks, the method and a rerun script: [benchmarks/pii](https://github.com/jungroo-ai/redefiner/tree/main/benchmarks/pii).

To mask by a written policy rather than fixed categories (for example "keep our support agents' names, mask
customers'"), see [PolicyMask](https://huggingface.co/datasets/jungroo-ai/PolicyMask), our open benchmark of 10 plain-English redaction policies on synthetic texts. Of the
six systems tested, ReDefiNER scored highest on every policy that depends on whose data it is.

Results, both PII rulebooks, redaction by a written policy and the limits, on one page: [PII redaction with
ReDefiNER](https://jungroo.com/redefiner/pii-redaction).

See it work: a [30-second video](https://huggingface.co/jungroo-ai/redefiner-pii/resolve/main/docs/assets/video/redefiner-pii.mp4)
masks a clinic note by the clinic's own policy.

Choosing an open model? See the comparison pages [ReDefiNER vs GLiNER](https://jungroo.com/redefiner/vs-gliner),
[GLiNER alternatives](https://jungroo.com/redefiner/gliner-alternatives) and [guideline-following NER: ReDefiNER vs GoLLIE](https://jungroo.com/redefiner/guideline-following-ner).

## Integrations

ReDefiNER also runs inside these tools. Each is a separate package by Jungroo AI Labs.

| Tool | Package | Install | What it does |
|---|---|---|---|
| spaCy | [spacy-redefiner](https://github.com/Jungroo-AI/spacy-redefiner) | `pip install spacy-redefiner` | A pipeline component. Entities go to `doc.ents` or a span group, with a confidence per span. |
| Presidio | [presidio-redefiner](https://github.com/Jungroo-AI/presidio-redefiner) | `pip install presidio-redefiner` | A recognizer for Presidio's analyzer, so its anonymizer can mask what your rulebook defines. Presidio's docs include a [sample](https://github.com/data-privacy-stack/presidio/blob/main/docs/samples/python/redefiner.md). |
| LangChain | [langchain-redefiner](https://github.com/Jungroo-AI/langchain-redefiner) | `pip install langchain-redefiner` | Agent middleware that redacts, masks, hashes or blocks personal data, plus document transformers. Listed in [LangChain's middleware docs](https://docs.langchain.com/oss/python/integrations/middleware). |
| LlamaIndex | [llama-index-redefiner](https://github.com/Jungroo-AI/llama-index-redefiner) | `pip install llama-index-redefiner` | A node postprocessor and an ingestion step that mask personal data, plus an entity extractor. |
| NeMo Guardrails | [nemoguardrails-redefiner](https://github.com/Jungroo-AI/nemoguardrails-redefiner) | `pip install nemoguardrails-redefiner` | Input, output and retrieval rails that detect or mask personal data before it reaches the LLM. |
| Label Studio | [label-studio-redefiner](https://github.com/Jungroo-AI/label-studio-redefiner) | Docker (`docker compose up`) | An ML backend that pre-annotates NER tasks, using the project's labels and their hints as the rulebook. |

## Limitations

- **Rules against a strong prior are mostly ignored.** Relabelling a person's name as something other than a person,
  asking for common nouns as entities, or "only revenue amounts, not every money amount" mostly has no effect.
  Pronouns do work when they are quoted in a short list under the type.
- **Types that depend on context need structure.** Precedence rules and numbered rules with worked examples help (see [Structure for hard rules](https://github.com/jungroo-ai/redefiner/blob/main/docs/writing-rules.md#7-structure-for-hard-rules)); rules that need counting or judging what didn't happen are still mostly ignored.
- **Names-only rulebooks are weaker** than descriptive ones; always write a one-line description per type.
- **Abstaining is weak.** When a type's condition isn't clearly met, the model tends to label anyway.
- **Spans up to 16 tokens by default.** The model was trained on spans of up to 16 tokens. Longer limits (`max_span_tokens`,
  from package 1.0.9) reuse that training; very long strings such as full URLs with query strings can still be missed.
  Long texts are split into parts that are each read on their own, so the same name can get different labels in
  different parts of a document.
- English only; tested on English benchmarks only.

## Training data

ReDefiNER was trained on synthetic rule-following data across many domains: each example pairs a text with a
rulebook and the spans that rulebook implies, and many examples come in pairs that differ in only one rule. Labels
come from existing annotations, some of them written by language models; a larger teacher model wrote parts of the
rulebook text and audited the labels before training. The data is not released. No benchmark test set was used in
training. Benchmark dev splits were used only to write and select the rulebooks of the rows marked "tuned on dev";
CrossNER, MIT and S1MB test scores were tracked during development and informed the choice of the released checkpoint (see [Disclosures](https://huggingface.co/jungroo-ai/redefiner-0.8b/blob/main/benchmarks/README.md#disclosures) on the benchmark page).

## Intended use

ReDefiNER is meant for extracting entities from English text when you need control over what counts: your own entity
types, document fields, search-query slots, and research on rule-following extraction.

- **Check outputs before acting on them** in legal, medical, financial or other high-stakes work. The model can miss or
  mislabel spans, and its confidences are model scores, not guarantees.
- **Don't rely on it as the only safeguard** when finding personal data for redaction or compliance; it will miss some.
- **Don't use it to profile or track people** without a legal basis and their consent.

<details>
<summary><strong>Architecture</strong></summary>

| Component | Description |
|---|---|
| Backbone | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B): 24 layers (18 linear-attention, 6 full-attention), hidden size 1,024. LoRA of rank 32 on the attention and MLP projections, merged into the weights |
| Rulebook encoding | The rulebook runs once through the backbone, with a marker after each type's section. Its states are cached, so each new text costs only the text |
| Span head | Scores every span of up to 16 tokens by default (longer with `max_span_tokens`) from its start and end states and a width embedding |
| Label head | Matches each span against the marker vectors of the rulebook's types, plus a learned "none" |
| Weights | int8 weight-only, with one fp32 scale per output channel; fp32 compute |
| Rulebook length | Works with rulebooks of up to about 10,000 tokens, the longest in our internal tests; the public benchmark rulebooks go up to about 2,000. Longer rulebooks fit in Qwen3.5's 262,144-token context but are untested. The rulebook is encoded in 1,024-token chunks, so memory does not grow with the square of its length; a long one takes longer to encode the first time and uses more memory |
| Text window | Texts are read 256 tokens per pass, the length the model was trained and tested on; longer texts are split into overlapping windows automatically. The pass length can be raised (`max_query_tokens`), but that is untested |

</details>

## Files

- `model.safetensors`: the merged int8 weights (decoder linear layers and token embedding in int8 with fp32 scales;
  span and label heads).
- `config.json`: model and decoding settings.
- Tokenizer files from Qwen3.5-0.8B.
- `LICENSE` and `NOTICE`: Apache-2.0, and the modifications made to Qwen3.5-0.8B.
- `benchmarks/`: the full benchmark page, every rulebook it reports, and two reproduce spot checks.
- `docs/`: the rule-writing guide, rulebook templates, the example travel-desk rulebook, and the images in "See a rule at work".

## Licence

Apache-2.0. The weights are a modified version of
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (Apache-2.0); `NOTICE` lists the modifications. The GoLLIE
guideline text in `benchmarks/` comes from [GoLLIE](https://github.com/hitz-zentroa/GoLLIE) (Apache-2.0). The benchmark
datasets keep their own licences: test sentences and quoted examples from them (in `benchmarks/` and the demo) are
covered by those licences, not by Apache-2.0; see
[Datasets and licences](https://github.com/jungroo-ai/redefiner/blob/main/benchmarks/README.md#datasets-and-licences).

## Citation

The technical report is [arXiv:2612.14592](https://arxiv.org/abs/2612.14592) (DOI [10.48550/arXiv.2612.14592](https://doi.org/10.48550/arXiv.2612.14592)).

```bibtex
@misc{redefiner2026,
  title         = {ReDefiNER: Rule-Defined Named Entity Recognition},
  author        = {Cibe Hariharan Kumaresan and {Sethuraman T A}},
  year          = {2026},
  eprint        = {2612.14592},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2612.14592},
  url           = {https://arxiv.org/abs/2612.14592}
}
```

## Credits

Created by [Jungroo AI Labs](https://jungroo.com). For help putting it to work on your own data, see [jungroo.com/redefiner](https://jungroo.com/redefiner/) or write to hello@jungroo.com.
