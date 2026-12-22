# construction-safety-rag

A question-answering assistant over the US construction safety rules (OSHA, 29 CFR Part 1926), built as a learning project. It will answer only from the regulations, cite the exact section (for example 1926.501(b)(1)), and say "not covered" when the rules do not answer a question.

**Educational only. This is not legal or safety advice.** The rules come from the eCFR, which is an unofficial, continuously updated compilation of the Code of Federal Regulations. Always check the official text and your local requirements.

This is a learning project, built with guidance from Claude Code. The assistant sets up the boilerplate, explains each concept and reviews my work. I write the core pieces myself. It costs nothing to run: answers come from Groq's free tier and the embeddings are computed on my own computer.

## Status

Stages 0 to 5 of the plan are measured, and Stage 6 (the agent) is started: its tools, memory and guardrails exist and are measured on the `dev` cases and, once, on the `test` cases. Stage 7 is done in a small version: 78 articles of Japan's 労働安全衛生規則, searched and answered in Japanese with the plain pipeline; questions in Spanish about the US rules are answered in Spanish. This list shows only what is actually done.

- [x] Stage 0: the project skeleton: Python 3.13 with `uv`, `ruff`, `mypy` and `pytest`, a PostgreSQL with pgvector in Docker Compose, CI, and a `csrag --version` command with tests
- [x] Stage 1: the text of four subparts of the rules (M fall protection, L scaffolds, P excavations, X stairways and ladders) is saved in this repository, and `csrag sections` reads it into sections and paragraphs, each with its path such as `1926.501(b)(1)`
- [x] Stage 2: first answers with citations: the sections are cut into chunks, found with BM25 keyword search (written by me), and sent to a model on Groq, which answers in JSON. Every citation is checked against the chunks that were sent. `csrag ask` runs all of it

Stage 3 (local embeddings, pgvector, hybrid search, first evaluation questions):

- [x] the embedding model runs on my computer behind an interface, and `csrag index` stores the chunks and their vectors in PostgreSQL with pgvector
- [x] vector search in pgvector, hybrid search (BM25 and vectors combined with reciprocal rank fusion, written by me), and `csrag ask --retrieval {bm25,vector,hybrid}`. The searches can be limited to one jurisdiction, but only `US` exists so far
- [x] the first 15 questions of the evaluation set, written by me from the text of the rules, and `csrag eval-check`, which checks the file. Nothing is measured with them yet

Stage 4 (LangChain and LlamaIndex, optional group `frameworks`):

- [x] the same retrieval rebuilt with LangChain and with LlamaIndex, each with its own pgvector store, our embedding model and our BM25, and `csrag compare-index --framework {langchain,llamaindex}`. Compared with my own code on the 8 answerable `dev` questions (see "LangChain and LlamaIndex"). The comparison looks at retrieval only, not at the quality of the answers

Stage 5 (the full evaluation):

- [x] the evaluation set grew to 41 questions (see "The evaluation questions") and has a new kind, `ambiguous`
- [x] `csrag eval-retrieval`: where the right section ranks for each way of searching (words, meaning, both, and both plus a re-ranking model), with confidence intervals, and what the "not covered" check does. It uses no language model, so it costs nothing ("Measuring the retrieval")
- [x] `csrag eval-answers` and `csrag eval-report`: the answers measured on Groq (key facts, citations, refusals), with a cache, a trace file for each run and a budget of tokens ("Measuring the answers")
- [x] a re-ranking model as a fourth way of searching, a second embedding model tried and dropped, and two models of Groq compared
- [x] a check of the yes or no for 3 questions with a wrong premise (`verdict` in the questions file; the answer must start with that word). The other yes or no questions are still read by hand
- [x] a second "not covered" check for the `rerank` search, on the best re-ranking score (see the tuning table)
- [x] two explanation levels (`plain` and `standard`) measured on the dev questions. The first wording of `plain` and `expert` changed the decisions; `plain` passes with the new wording, and `expert` was removed (see "Explanation levels")
- [x] the 14 `test` questions read once, with the numbers in "The test questions, read once"

Stage 6 (the agent, in progress):

- [x] `csrag agent`: the model searches the rules with tools (`search_rules`, `open_section`) and finishes by calling `answer`; it remembers the last turns of the conversation. Every citation must come from a section a tool showed (see "The agent")
- [x] 19 cases (13 `dev`, 6 `test`, six of them with a second turn that needs the first), `csrag eval-agent` to run them with a budget, a cache and a trace, `csrag eval-agent-report` to print a run again for free, and `--compare` to ask the same turns with the plain pipeline
- [x] measured on the `dev` cases with two models, and compared with the plain pipeline

Stage 7 (Japanese rules, small version):

- [x] 労働安全衛生規則 from e-Gov 法令検索 (2026-12-01), 78 articles of 第二編, with paths as Japanese texts cite them (第563条第1項第2号イ)
- [x] search in Japanese: BM25 on pairs of characters, and kanji numbers read as digits (二メートル = 2メートル); the same multilingual embedding model; no reranker (it reads English only)
- [x] answers in Japanese with the same rules and checks; 21 questions (12 `dev`, 9 `test`), `test` read once (see "Japanese rules")
- [x] questions in Spanish about the US rules (`--language es`): a smaller model translates the question for the search, and the answer is in Spanish; 20 questions (12 `dev`, 8 `test`), `test` read once (see "Spanish questions")

Not done yet:

- [ ] Stage 6, the rest: the model did not use `ask_user` on the `dev` cases, and it asked once on a `test` case where the scoring wanted every case (see "Asking the user"); listing the cases is measured on 4 turns only; checklists are measured on 4 turns (see "Checklists")
- [ ] An LLM judge and a readability score of the answers (listed in the plan, not done)
- [x] a small web API over all of this, `csrag serve` (see "Web API"), so that a chat page can use the assistant; the page itself is a separate project
- [ ] Stage 7, the rest: the agent on the Japanese rules and in Spanish; a native speaker's review of the Japanese questions; more of the Japanese rulebook

## The data

The text is the eCFR as it was on **2026-12-01**, saved in `data/ecfr/2026-12-01/` (one XML file per subpart). It is a work of the US government, and keeping it in the repository means the evaluation later runs on a text that does not change. `uv run csrag fetch` downloads it again.

For Stage 7 the Japanese rules are saved in `data/elaws/2026-12-01/347M50002000032.json`: 労働安全衛生規則 (昭和四十七年労働省令第三十二号) as it was on 2026-12-01, the answer of the e-Gov 法令検索 API (version 2), 5.8 MB because it holds the whole rulebook. Only 78 articles of 第二編 are read: 明り掘削 (excavation), 墜落等 (falls), 通路等 (passages, stairs and ladders) and 足場 (scaffolds). `uv run csrag fetch --jurisdiction jp` downloads it again, and `uv run csrag sections --jurisdiction jp` lists the articles.

Source of the Japanese text: e-Gov法令検索 (https://laws.e-gov.go.jp/), デジタル庁. The e-Gov sites ask for the source to be credited when their content is used.

`uv run csrag sections` lists the 33 sections and appendices that have text, and `uv run csrag sections 1926.501` prints one with the path of each paragraph:

```
1926.501(b)(1)  (b)(1) Unprotected sides and edges. Each employee on a walking/working surface ...
1926.501(b)(2)(i)  (2) Leading edges. (i) Each employee who is constructing a leading edge 6 feet ...
```

How the XML is read, and what is not read:

- A paragraph's path comes from its labels. Telling a letter `(i)` from a Roman `(i)` uses what comes before and after it. On the four subparts, all 910 labels fall in the right order.
- A label that follows a short title inside a paragraph, as in `(2) Leading edges. (i) ...`, counts too. The 60-character limit for a title was chosen by checking it against this text, so it may need changing for other parts of the rules.
- Notes, definitions and table rows have no label and take the path of the paragraph above them. A table becomes one text per row.
- Appendices are kept whole, but their paragraphs are not given labels: they all have the appendix as their path.
- Images (47 in the appendices) are not read: each becomes `[image omitted]`.

## Asking a question

You need a free Groq account and a key. Copy `.env.example` to `.env`, and put the key after `GROQ_API_KEY=` (`.env` is never committed). The default way of finding the sections (`hybrid`) needs the database and the index of the next section; `--retrieval bm25` needs neither. Then:

```sh
uv run csrag ask "How high must the top rail of a guardrail be?"
```

```
The top edge of the top rail (or equivalent guardrail member) must be 42 inches above the
walking/working level, with an allowable variance of plus or minus 3 inches. ...

Sources:
  1926.502(b)(1)

Educational only: not legal or safety advice.
```

What happens, in order:

1. The paragraphs are grouped into chunks: all the paragraphs under the first two levels of a path, such as `1926.502(b)(2)`. A group longer than 1,200 characters is cut at a paragraph boundary into `(part 1)`, `(part 2)` and so on.
2. BM25 scores every chunk against the question, on its section heading and its text. Numbers such as `1926.501` or `6.5` stay whole words.
3. If no chunk matches, or the best BM25 score is under 7.0, the answer is "not covered" and **the model is not called**. This check is always on BM25, whichever way of searching is chosen, because a BM25 score means something on its own and a combined score only says how the chunks rank.
4. The chunks to send are found with `--retrieval`: `bm25` (the words only), `vector` (the meaning only), `hybrid` (the default: the best 20 of each, combined, then the best 4) or `rerank` (the best 20 of `hybrid`, put in order again by a small model; it needs `uv sync --group embeddings`). The 4 best chunks go to the model (default `openai/gpt-oss-120b`, set with `GROQ_MODEL`) with a prompt that tells it to answer only from them. The answer must be JSON in a fixed shape: whether it answered, the text, and the sections it cites.
5. Each cited section must be one of the chunks that were sent. If an answer has no citation, or cites something that was not sent, the answer is still printed, a `warning:` goes to stderr and the exit code is 2. Errors, such as a missing or expired key, exit with 1.

Only the question and the four chunks of regulation text are sent to Groq. The free tier of my account allows about 8,000 tokens a minute, so a question costs about half of a minute's allowance; the client waits and retries when Groq says to. Check your own limits in the Groq console.

What this stage does not do:

- Some examples of what the three ways of searching return (my reading of a few questions, not a measurement: the evaluation has not been run yet):

  | Question | `bm25` | `vector` | `hybrid` |
  |---|---|---|---|
  | How high must the top rail of a guardrail be? | `(b)(2)`, `(j)(4)`, **`(b)(1)`** | **`(b)(1)`** first | **`(b)(1)`** first |
  | How wide must a scaffold platform be? | `451(b)(2)`, `450(b)`, **`451(b)(1)`** | `452(p)(1)`, `451(b)(7)`, `452(s)(1)`, **`451(b)(1)`** | **`451(b)(1)`** first |

  (In bold, the section that answers the question.) Hybrid put the answering section first in these two, and in two other questions I tried, but six questions say little. Vector search alone also returned sections about other things whose words are close in meaning, such as `452(p)(1)` for the scaffold question.
- The 7.0 limit is a cheap filter, not a detector. On my samples, questions about other topics scored up to 8.7 on common words such as "how" and "what", and real questions started at 8.4. A question about a topic near the text (for example cranes) still reaches the model, which should then refuse. Whether it does is for the evaluation (Stage 5) to measure.
- A checked citation shows that the section was sent, not that the answer is right. A model can leave out a part of a rule or add a word: the answer shown above does not mention the note on stilts that is in `1926.502(b)(1)`. The evaluation (Stage 5) has not been run, so I cannot say how often this happens.
- No conversation: each question stands alone. The assistant never asks for more details: an ambiguous question, such as "at what height do I need fall protection?" (6 feet at an edge, 10 feet on a scaffold, 24 feet on a fixed ladder), gets one answer. Listing the cases is planned for after the evaluation, and asking back for Stage 6. The answer can be written at two levels (`--level plain|standard`, see "Explanation levels").

## Indexing the chunks

Vector search needs each chunk turned into a vector (384 numbers) by an embedding model. The model is [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (MIT licence, about 470 MB), which runs on the computer, with no account and no cost. It needs PyTorch, so it is an optional group of dependencies:

```sh
uv sync --group embeddings     # about 1 GB: PyTorch, the model library and the model (downloaded on first use)
docker compose up -d --wait    # the database
uv run csrag index             # about 25 seconds: 722 chunks embedded and stored
```

- Chunks are at most 1,200 characters because the model reads at most 512 tokens: with 2,000 characters, 17 of 621 chunks were longer and their ends would not have been embedded. With 1,200, one chunk of 722 is still over (a single paragraph, which is never cut in the middle).
- The table `chunks` has one row per chunk, with the text, the section, a `jurisdiction` (`US`) and the vector. `csrag index` replaces all the rows of that jurisdiction in one transaction, so a failure leaves the old ones.
- There is no vector index (HNSW) on purpose: with a few hundred rows PostgreSQL compares the question with every row in milliseconds, and the result is exact. An index is for tables a thousand times larger.
- `EMBEDDING_MODEL` in `.env` can name another model, but the table needs vectors of 384 numbers.

## The evaluation questions

`eval/questions.toml` has 41 questions, written by me from the text of the rules, not from what the search returns, so they are not biased to what already works. There are three kinds:

- `answerable` (26): the text answers it. It lists the sections that answer it and some words or numbers that a correct answer must contain (`6 feet`).
- `ambiguous` (2): the answer depends on the case, such as "at what height does fall protection start?" (6 feet at an edge, 10 on a scaffold, 24 on a fixed ladder). It lists one section and one key fact for each case, at least two.
- `not_covered` (13): the text does not answer it. Some are about other subparts (lasers, cranes, fire extinguishers), others are near misses: a question that sounds covered but is not (the text mentions corrosive substances only to protect scaffold ropes, and says nothing about a job hazard analysis, or about how many days a shored trench may stay open).

Twenty-seven questions are `dev`, to tune the system on, and 14 are `test`, which will be read once, at the end of Stage 5. The first 36 were split by taking every third question for `test`; the five added later were placed by hand, so that near misses are on both sides.

```sh
uv run csrag eval-check     # 41 questions are fine: dev 27, test 14; answerable 26, ambiguous 2, not covered 13
```

`eval-check` finds repeated ids, answerable and ambiguous questions without sections or facts, ambiguous ones with only one case, sections that do not exist in the text, and unknown fields. A test also checks the real file, so CI fails on a bad question. It cannot tell whether a question is labelled right: I labelled two of them wrongly from memory (a ladder rule put in the wrong paragraph, and a question about safety nets marked as "not covered" when the text does answer it) and only found out when the model's answers disagreed with me. Every near miss has to be checked against the text.

What this is not: 41 questions are still few for percentages, so the results below come as counts with intervals, and a difference of one or two questions is noise.

## Measuring the retrieval

```sh
uv run csrag eval-retrieval                      # the dev questions, the three ways of searching
uv run csrag eval-retrieval --modes bm25         # no database needed
uv run csrag eval-retrieval --split test --final # only once, at the very end
```

It prints, for each answerable or ambiguous question, the rank of the section that answers it (`>20` if it is not in the first 20), and for each way of searching: how many questions have the right section first (`hit@1`), among the 4 chunks that go to the model (`hit@4`) and among the first 20, as a count with its 95% Wilson interval, and the mean reciprocal rank (MRR). For an ambiguous question the rank is that of the first case found. It uses no language model, so it is free and gives the same numbers every time. The test questions are protected: they need `--final`.

The results on the 20 answerable and ambiguous `dev` questions, with the four ways of searching (`rerank` takes the best 20 of `hybrid` and puts them in order again with a small model that reads the question and each chunk together, `cross-encoder/ms-marco-MiniLM-L-6-v2`, Apache-2.0, 87 MB):

```
    bm25  hit@1 4/20 (8%-42%)  hit@4 7/20 (18%-57%)  hit@8 9/20 (26%-66%)  hit@20 12/20 (39%-78%)  MRR 0.29
  vector  hit@1 4/20 (8%-42%)  hit@4 12/20 (39%-78%)  hit@8 13/20 (43%-82%)  hit@20 17/20 (64%-95%)  MRR 0.39
  hybrid  hit@1 6/20 (15%-52%)  hit@4 10/20 (30%-70%)  hit@8 12/20 (39%-78%)  hit@20 16/20 (58%-92%)  MRR 0.42
  rerank  hit@1 9/20 (26%-66%)  hit@4 13/20 (43%-82%)  hit@8 14/20 (48%-85%)  hit@20 16/20 (58%-92%)  MRR 0.53
```

What this says, and what it does not:

- The re-ranking puts the right section first more often (9 of 20 against 6) and has the best MRR, but the intervals overlap a lot: with 20 questions, none of these can be called better than another with confidence. The numbers before the set grew (18 questions) were the same in direction.
- A second embedding model (`multilingual-e5-base`, more than twice as large) was tried on the same questions and was not better, so I deleted it (1.1 GB) and kept the small one. The code keeps one table of vectors per model, so another can be tried; I did not keep the numbers of that run.
- Some questions never reach the first 20 for any way of searching (`stair-rails`, `scaffold-max-weight`, `thin-planks`, `access-not-a-stairway`): their words are far from the rule (the rule says "capable of supporting 4 times the maximum intended load", the question says "thin planks"). Retrieval is the main limit of the answers below, and a larger pool or rewriting the question are ideas I have not tried.
- **The "not covered" check does not work on this set.** The best BM25 score of the 7 not-covered `dev` questions goes from 9.7 to 21.2, and of the answerable ones from 8.6 to 27.2: the scores overlap, no limit separates them, and the current limit (7.0) stops 0 of the 7. The score of the re-ranking model does better (5 of the 6 first not-covered questions score below -4, and 15 of 18 answerable ones at -1 or above) but it cannot stop a question about a topic the text covers, which is the dangerous kind. It is not used yet.

## Measuring the answers

```sh
uv run csrag eval-answers --retrieval rerank                    # the dev questions, one call to Groq each
uv run csrag eval-answers --retrieval rerank --only scaffold-required-height
uv run csrag eval-answers --level plain                         # plain or standard (default)
uv run csrag eval-report eval/runs/<a trace>.jsonl              # the report again, free
uv run csrag eval-report <trace> --against <another trace>      # how many decisions are the same
```

It asks each question the way `csrag ask` does and writes a trace (one line of JSON for each question: what was sent, what came back, tokens, seconds) in `eval/runs/`. An answer is cached on disk by the model, the prompt, the question and the chunks, so repeating a run costs nothing and a run that stops (the budget of `--max-tokens`, or Groq's daily limit) continues where it stopped. Both folders are ignored by git. The test questions need `--final`.

What is measured, with a 95% Wilson interval for each count:

- **answered when it should / refused when it should**: a covered question must be answered and a not-covered one refused. The answer does not have to be right for this one.
- **key facts**: how many of the words or numbers of the question appear in the answer (ignoring case, spaces, hyphens and look-alike characters, because the model writes non-breaking hyphens and spaces).
- **expected sections cited**: the answer cites a section that answers the question (a section cut in parts counts as itself).
- **answers without problems**: an answer with no citation, or one that cites a section that was not sent, has a problem.

The results on the 27 `dev` questions (20 covered, 7 not covered), `rerank` retrieval, `openai/gpt-oss-120b` and `standard` level, with the temperature at 0:

```
  answered when it should: 16/20 (58%-92%)
  refused when it should: 7/7 (65%-100%)
  every key fact found: 11/20 (34%-74%)
  every expected section cited: 11/20 (34%-74%)
  answers without problems: 16/16 (81%-100%)
```

What this says, and what it does not:

- **The system fails safe.** When retrieval misses the section, the model mostly says that the excerpts do not cover the question, instead of inventing an answer. Refusing all 7 not-covered questions is a good sign, but 7 is a small number, and the check that stops a question without calling the model stops none of them: everything depends on the model refusing.
- **Retrieval, not the model, is the main limit.** `openai/gpt-oss-20b` on the same questions answered 15 of 20, refused 7 of 7, found every key fact in 9 and cited the right section in 10, with one answer citing a section that was not sent. That is not different from the 120b model with this many questions. The 120b model is the default because of that one unsupported citation. A third model (`qwen`) was left out on purpose.
- **Key facts cannot see a wrong premise.** "Do I have to use a safety net at an unprotected edge?" is answered "no" by the text (any one of three systems is allowed), but an answer that says "yes, use a net, a guardrail or a personal fall arrest system" has the same words. In an earlier run that scored 2 of 2. For the 3 questions with a wrong premise the file now has a `verdict` ("no"), and the report shows whether the answer starts with it. It is a first-word check: "The answer is no" counts as wrong, so it is strict. On the saved standard run, both dev questions start with "No" (2 of 2, a wide interval). It does not cover the other questions that can be answered yes or no.

### What was changed after looking at the dev results

Every change below was made after seeing results on the `dev` questions, so those numbers are tuned and optimistic. The `test` questions were read once, after all of them (see "The test questions, read once").

| Change | Why | Effect |
|---|---|---|
| Key facts of two questions changed (`balance`, `four or more risers`) | The answers were right and the words I had chosen were too narrow | Two answers that were right stopped counting as wrong. This is a choice made after seeing the answers |
| The comparison of key facts ignores case, spaces, hyphens and look-alike characters | The model writes narrow no-break spaces and non-breaking hyphens, so correct answers scored 0 | Correct answers stopped counting as wrong |
| A citation of a section is accepted when a part of it was sent, and the text after the brackets is ignored | Without this, citing `1926.450(b)` when `(b) (part 2)` was sent was a false alarm | Fewer false problems |
| The re-ranking model as a fourth way of searching | The right section ranked low | Better ranking, but it made one near miss worse (below) |
| A rule in the prompt: answer only the question that was asked | With re-ranking, "At what height is a scaffold required?" was answered 3 times of 3 with the rules for designing tall scaffolds. With plain `hybrid` it was refused 3 of 3 | On 24 `dev` questions: not-covered refused 6 of 6 (before 5 of 6), answers with problems 0 of 14 (before 2 of 17), covered answered 14 of 18 (before 16 of 18). One of the two losses is a retrieval miss turned into an honest refusal, the other a hedge on a two-case question. I kept the rule and did not reword it for one question |
| A second "not covered" check for the `rerank` search: the model is not asked when the best re-ranking score is under -2.0 (`RERANK_MIN_SCORE`) | The BM25 check stops 0 of 7 not-covered questions, and each one the model refuses still costs a call of a free allowance | On the 27 `dev` questions it stopped 8: 6 of the 7 not-covered ones (the model had refused all 7 anyway, so refusals did not improve; 6 calls were saved) and 2 covered ones that retrieval had already missed. One of them (`utility-lines-near-dig`) had been answered, without its key fact, and is now refused. The limit was chosen on these same questions, so it is optimistic; on the `test` split it stopped 4 of 14, see below. It does not stop the near miss about scaffold heights (score 7.3) |
| The `expert` level | Its decisions differed from `standard` with both wordings | Removed; see "Explanation levels" |

Known limits that I have not fixed: the retrieval misses above; the near miss of a topic the text covers is the dangerous kind and I have only 2 clean examples on `dev` (both refused with the rule); the `thin-planks` question is doubtful (the section I expect does not mention planks).

### Explanation levels

`--level plain|standard` changes only how the answer is written: the same excerpts, the same refusals and the same citations. The first wording of the levels (including an `expert` one for a safety manager) was measured on the 27 `dev` questions (gpt-oss-120b, `rerank`):

| | standard | plain | expert |
|---|---|---|---|
| answered when it should (20) | 16 | 17 | 14 |
| refused when it should (7) | 7 | **6** | 7 |
| every key fact found (20) | 11 | 10 | 11 |
| same answered or refused decision as standard (27) | 27 | **25** | **23** |
| mean words in an answer | 38 | 36 | 76 |

The first four rows are inside the intervals, so they are noise. The last row is not: the style text also moved how strict the model was. `plain` answered the near miss about scaffold heights, and lost the condition "4 feet or deeper" in the trench question. `expert` refused four questions that `standard` answered correctly (for example because the answer did not say "roof"), and its answers are twice as long. `plain` is not shorter, only simpler in its words.

So the style text of `plain` now starts with "if the excerpts answer the question" and ends with "if they do not, follow the rules above", and `eval-report --against` shows how many decisions are the same as another run. The rule I set before running it again: both levels must agree with `standard` on at least 26 of 27 decisions, and `plain` must keep the "4 feet" of the trench question. The result (same 27 questions, gpt-oss-120b, `rerank`):

- **`plain`: passes.** It made the same decision as `standard` on 26 of 27 questions and kept "4 feet". The one difference is a refusal of `scaffold-blocks-only-access`, a question the text answers (and `standard` answered it with 0 of 2 key facts, so it is not a clean loss).
- **`expert`: removed.** With the new wording, a first run reached only 9 of 27 questions because the free daily allowance ran out; I ran it again the next evening on all 27. It made the same decision as `standard` on 22 of 27 (the rule needs 26), answered 13 of the 20 covered questions, and gave an answer to the near miss `scaffold-required-height`, which the text does not cover. It refused `hard-hat`, `scaffold-blocks-only-access` and `safety-net-new-or-used`, which the text answers; its one difference in the other direction was answering `scaffold-max-weight`, which `standard` refused. Its decisions changed in both directions with both wordings, so I took the level out instead of keeping one I cannot trust. The next thing to try, if a safety-manager style is wanted, is to decide first whether the excerpts answer the question and only then write the answer (two calls for each question); I have not done it.

### The test questions, read once

After the changes above were fixed, the 14 `test` questions were asked once (`--final`; gpt-oss-120b, `rerank`, `standard` level). Nothing was changed after seeing them, and the answers were not used to tune anything.

| | test (14 questions: 8 covered, 6 not covered) | dev (for comparison) |
|---|---|---|
| answered when it should | 6/8 (41%-93%) | 16/20 (58%-92%) |
| refused when it should | 6/6 (61%-100%) | 7/7 (65%-100%) |
| every key fact found | 3/8 (14%-69%) | 11/20 (34%-74%) |
| every expected section cited | 5/8 (31%-86%) | 11/20 (34%-74%) |
| starts with the right yes or no | 1/1 | 2/2 |
| answers without problems | 6/6 (61%-100%) | 16/16 (81%-100%) |

- The test numbers are inside the dev intervals, but the intervals are wide, so this shows no collapse and does not show that the dev numbers were fair. The dev numbers were tuned; I read the test ones as the more honest of the two.
- Two covered questions were not answered: `narrow-scaffold-platform` (the model refused) and `training-sticker` (the re-ranking gate stopped it, so the model was never asked).
- The re-ranking gate stopped 4 of the 14: 3 not-covered questions (right) and `training-sticker` (wrong). On `dev` it stopped 6 of 7 not-covered and 2 covered ones, so this matches the warning that it was tuned on the same questions.
- Key facts found, one by one: 4 of 10. This is low, and I have not looked into why: changing the key facts of the `test` questions after seeing the answers would be tuning on them.

## The agent

```sh
uv run csrag agent "How high must the top rail of a guardrail be?"   # one question
uv run csrag agent --verbose                                         # type questions; it remembers the last 4 turns
uv run csrag eval-agent --compare            # the dev cases, then the same turns with the plain pipeline
uv run csrag eval-agent-report eval/runs/<a trace>.jsonl             # the report again, free
```

The model gets two tools to read the rules, `search_rules` (the same search as `csrag ask`) and `open_section`, and must finish by calling `answer` with its answer and citations. My own loop runs it with Groq's tool calling, for at most 4 model calls for a question. Guardrails in code, not in the prompt: a citation counts only if a tool showed that section during that turn; a reply in plain text, or an empty one, gets one nudge to call `answer`; a tool call that Groq cannot read is tried once more (with a message that says what was wrong); and on the last step only `answer` is offered. The memory is the last 4 turns, the questions and the final answers (never the tool results), kept for the session.

A case is one or two turns in `eval/agent_cases.toml`. Each turn is judged without a model on: answered or refused as it should be, the tools it had to use, citations that tools showed, key facts and expected sections. `--compare` asks the same turns with the plain pipeline (one search, one answer, no memory) and prints both side by side.

Results on the 8 `dev` cases (10 turns), `rerank` search, with the temperature at 0:

| | agent, 120b | agent, 20b | plain `ask`, 120b |
|---|---|---|---|
| turns without behaviour problems | 9/10 (60%-98%) | 6/10 (31%-83%) | not measured |
| answered or refused as it should | 9/10 (60%-98%) | 9/10 (60%-98%) | 6/10 (31%-83%) |
| every key fact found (8 covered turns) | 7/8 (53%-98%) | 5/8 (31%-86%) | 3/8 (14%-69%) |
| every expected section cited | 7/8 (53%-98%) | 5/8 (31%-86%) | 3/8 (14%-69%) |

On the 20b run the agent used 35,307 tokens in 29 calls, and the plain pipeline used 5,867 tokens for the same 10 turns: about 6 times more. Read the table with care:

- **It is 10 turns on `dev`, so the intervals overlap.** The `test` cases are below, and they are 5 turns.
- **Part of the lead is the gate.** The plain pipeline never asked the model on 3 of the 4 turns it got wrong, because its "not covered" checks stopped them (`utility-lines`, `other-way-up` and the second turn of `hole-then-oxygen`); the model refused the fourth (`guardrail-rails`). The agent's search has no such check. So the table does not show that tools are better than a gate that was tuned on other questions.
- **The agent answers a near miss that the plain pipeline refuses.** "From what building height is a scaffold required?" is not answered by the text. On both models the agent answered "6 feet or more" and cited `1926.501(b)(9)`, a section it had really been shown, but which does not say that. The check on citations cannot see this kind of mistake. It is the dangerous kind (an answer that looks supported), and I did not tune anything to fix it on one case.
- **Key facts for these cases were widened after seeing answers:** the agent wrote "6 ft" where the key fact was "6 feet", so a key fact may list alternatives (`"6 feet|6 ft"`) and I added the abbreviations of units, only. One miss that is a different wording of content (`exact location`, answered as "the location") was left as it was. This changed 120b from 5/8 to 7/8.

The 4 `test` cases (5 turns) were read once, on 120b, after all the changes above were fixed:

| | agent, 120b | plain `ask`, 120b |
|---|---|---|
| answered or refused as it should | 4/5 (38%-96%) | 4/5 (38%-96%) |
| every key fact found (3 covered turns) | 2/3 (21%-94%) | 2/3 (21%-94%) |
| every expected section cited | 2/3 (21%-94%) | 3/3 (44%-100%) |

The agent used 13 model calls and 11,841 tokens; the plain pipeline 4 calls and 4,741 tokens. With 5 turns, these numbers do not say that the agent is better or worse: on `test` it did not beat the plain pipeline. What happened:

- **The near miss again.** Asked for the maximum trench depth for a shield, the agent answered "2 feet below the bottom of the shield", from `1926.652(g)(2)`, a rule about something else; the text gives no maximum depth. The plain pipeline made the same mistake. This is the second near miss answered by the agent, so it is a pattern with this kind of question, and the guardrails here do not catch it.
- **A wrong follow-up.** To "And how far from the edge must stored materials be kept?" it answered "the depth of the trench", citing Appendix C, instead of 2 feet from `1926.651(j)(2)`. The plain pipeline got it right. The citation was real, so the check on citations passed.
- **Refused correctly:** the fire extinguishers question (the plain pipeline's gate stopped it before the model).

What was changed after looking at the `dev` results of the agent:

| Change | Why | Effect |
|---|---|---|
| A sentence in the prompt, and one nudge when the model answers in plain text | The second turn of both two-turn cases was answered in plain text, copying the memory, with no `answer` call (20b) | Those turns now answer: 5/10 to 6/10 turns clean |
| Only `answer` on the last step | 3 turns searched 4 times in a row and ended as a refusal of a question the text covers (20b) | They now end with an answer or a refusal, but 3 of them were weak answers (one with no citations, two citing sections that no tool showed), and one is the near miss above |
| A message with the retry of a tool call Groq cannot read | The same request gave the same broken call twice (at temperature 0), so a plain retry cannot work | One case that failed on 20b did not fail again on 120b; that is one case, not proof |
| An empty reply counts as a text reply | 120b once returned nothing, which stopped the whole run | The run goes on, after the nudge |

### Asking the user

The agent has a tool `ask_user`: it ends the turn with one question, and the user's reply is the next turn. The prompt says to use it only when the excerpts give different answers for different cases and the question does not say which one; asking about a question the text does not cover would be a failure (the agent would be asking instead of refusing), so a turn that asks when it should not is a problem in the report.

I wrote 3 cases for it (2 `dev`, 1 `test`), each checked against the text, and ran the `dev` ones once on 120b (14 turns in 10 cases, with the 8 older cases):

- **The agent never asked.** On the 2 turns that were written as "it must ask" (the height of the top rail; how often to inspect fall protection) it answered at once, citing the sections. It never asked on the other 12 turns either (0/14 asks in the whole run, 0%-22%), so it did not over-ask, but it did not use the tool where it was meant to.
- **It listed some of the cases, not all.** For the top rail it gave 2 of the 3 heights (guardrail 42 in, scaffold 38-45 in; it left out stairs, 36 in). For the inspection it gave all 3 systems (before each use, and once a week for safety nets); after the reply "I don't know" it gave only "before each use" and dropped the nets.
- **I changed the scoring after seeing this.** The cases were first written as "the agent must ask". Because it never asked, I re-scored the 2 `dev` cases (and the `test` one, which nobody has read) as "the agent must give every case" (key facts and sections of every case), from the same trace, with no new calls. That is a choice made after seeing the result, so read it as a description of what happened, not as a test: 2 turns, and they were looked at. The `ask = true` field of the cases and the `asked` lines of the report still exist, and no case uses them now. With that scoring, the `dev` run is 12/14 turns without behaviour problems (60%-96%), every key fact found on 7/12 covered turns (32%-81%) and every expected section cited on 7/12 (32%-81%).
- **Then the `test` case, read once** (`load-ask`, "how many times the intended load does it have to hold?"): this time the agent did ask ("are you asking about scaffolds, fall protection, excavations or ladders?"). It is the only ask in all the runs. The scoring had been fixed as "give both cases" before the case was read, so it counts as a problem ("asked instead of answering"), and I left it so. After the reply "I mean the rope of a suspension scaffold" it answered 6 times, citing `1926.451(a)(4)`; the case expected `1926.451(a)(3)`, and the text has the same rule in both, so that miss comes from how I wrote the case.
- **Not measured:** a prompt that makes the model ask, or one that asks it to list every case, has not been tried, because each try costs about 40 calls of the daily allowance; and the plain pipeline was not compared on these turns.

### Checklists

The tool `build_checklist` ends a turn with a title and at most 8 items, each one a line of the text and the label of the section it comes from. The code checks every item: an item with no citation, or one that cites a section no tool showed, stays in the list and is marked, and the report counts them. It is judged by the same checks as an answer (key facts, expected sections), and a checklist for a topic the text does not cover must be a refusal, like any answer.

Run once on 120b: 3 `dev` turns, and 1 `test` turn read once (the same run as `load-ask`).

| | `dev` (3 turns) | `test` (1 turn) |
|---|---|---|
| built a checklist when asked | 2/2 | 1/1 |
| built a checklist when not asked | 0/1 | 0/2 |
| items with a problem | 4/16 (10%-49%) | 0/8 (0%-32%) |
| every key fact found | 1/2 | 0/1 |
| every expected section cited | 0/2 | 0/1 (2 of 4 sections) |

With so few turns these numbers show behaviour, not a rate. What happened:

- **A topic the text does not cover was refused.** For "a checklist for entering a confined space" the agent searched twice and said the text has no such rules, although subpart P has rules about hazardous atmospheres in excavations. That was the case written to see whether a new tool would make the agent stop refusing.
- **The flagged items were not wrong content.** The 4 flagged `dev` items cite `1926.652(e)(2)(i)`, `(e)(2)(ii)`, `(a)(1)(i)` and `(a)(1)(ii)`, which are real paragraphs inside sections the tool showed as `1926.652(e)(2)` and `1926.652(a)(1)`. The check calls a citation longer than the shown label "not found" (the same rule as for answers), so they count as problems. I kept the rule: accepting longer labels would also accept an invented one.
- **The checklists were shallow and sometimes off the topic.** The agent searched once and built the list from what that search showed. The trench list missed the 25-foot way out, the 2 feet for stored materials and the daily inspection (1 of 4 expected sections cited). The portable ladder list started right (3 feet above the landing) and then cited the scaffold ladder section for 4 items ("so it does not tip the scaffold"); every citation was a shown section, so the check could not see it. The scaffold list (`test`) was mostly about guardrails and did not give the 10 feet or the 2 feet (2 of 4 sections, 0 of 2 key facts).
- **What is not done:** nothing makes the agent search once for each topic of a checklist; I did not try it, to keep the daily allowance.

## Japanese rules

```sh
uv run csrag index --jurisdiction jp                       # once: embed the 124 Japanese chunks
uv run csrag ask --jurisdiction jp "足場の作業床の幅は何センチメートル以上必要ですか？"
uv run csrag eval-retrieval --jurisdiction jp              # free
uv run csrag eval-answers --jurisdiction jp                # the 12 dev questions, on Groq
```

The same pipeline reads 78 articles of 労働安全衛生規則 (see "The data"), and three things change for Japanese:

- **Search.** Japanese has no spaces, so the English tokenizer would take a whole sentence as one word. BM25 cuts Japanese into overlapping pairs of characters (足場の作業床 gives 足場, 場の, の作, 作業, 業床), which needs no dictionary and no download. The rules write numbers in kanji (二メートル, 一、三二〇), so both the text and the question are compared with kanji numbers turned into digits. The embedding model (`multilingual-e5-small`) was already multilingual. The reranker is not used: it was trained on English only. A Japanese chunk is at most 600 characters, measured so that none passes the embedding model's 512 tokens.
- **Answers.** The prompt has the same rules as the English one and asks for the answer in Japanese; a refusal by the checks is in Japanese too. Key facts are matched after the same normalization, so 七日 matches the key fact 7日.
- **The gate.** Scores of pairs of characters are higher than scores of words, so the "not covered" check has its own limit: 15.0, between the two off-topic `dev` questions (5.2 and 10.1) and the lowest answerable one (20.3). The two near misses score like real questions (21.8 and 24.7), so only the model can refuse them.

The 21 questions (`eval/questions_ja.toml`): 14 answerable, each about one number in the text (2 m, 40 cm, 30 degrees, 7 days...); 5 about things outside the 78 articles (health checks, forklifts, noise, cranes, training hours); and 2 near misses, where numbers are close but the text does not answer (the maximum height of a steel pipe scaffold: there is a 31-metre and a 20-metre rule, but no maximum; the kilograms of a suspended scaffold's maximum load: the text says the employer sets it). **They were written by Claude Code from the text, not by a native speaker, and no native speaker has reviewed their wording.** A test checks that every expected article exists and that every key fact is in its text.

Retrieval on the 12 `dev` questions (free):

| | hit@1 | hit@4 | MRR |
|---|---|---|---|
| BM25 (pairs of characters) | 8/8 (68%-100%) | 8/8 | 1.00 |
| vector | 7/8 (53%-98%) | 8/8 | 0.94 |
| hybrid | 8/8 (68%-100%) | 8/8 | 1.00 |

Answers, `hybrid` search, gpt-oss-120b; `dev` once, then `test` once with `--final`:

| | `dev` (12) | `test` (9) |
|---|---|---|
| answered when it should | 8/8 (68%-100%) | 6/6 (61%-100%) |
| refused when it should | 4/4 (51%-100%) | 3/3 (44%-100%) |
| every key fact found | 8/8 (68%-100%) | 6/6 (61%-100%) |
| every expected section cited | 7/8 (53%-98%) | 6/6 (61%-100%) |
| answers without problems | 8/8 | 6/6 |
| model calls (the gate stopped 2) | 10, 15,828 tokens | 7, 12,051 tokens |

The model refused both near misses itself ("the excerpts contain no rule on the maximum height a steel pipe scaffold may be built to"; "no number of kilograms is given"). The one miss: to "from what height must a work floor be set up?" it gave the right number (2 metres) but cited the scaffold article 第563条 instead of the general rule 第518条.

Read these numbers as easier than the English ones:

- **The questions are easy for this system.** Each asks for one number, uses the words of the article it comes from (架設通路, 勾配), and there are no ambiguous questions, false premises or follow-ups, unlike the English set. A worker would say things the text does not (仮設の通路 instead of 架設通路).
- **Few questions.** With 6 to 8 per row the intervals are wide; 6/6 means at least 61%, not 100%.
- **I saw part of the test data before setting the gate.** While checking the question file I printed the BM25 scores of the three `test` questions the text does not cover (9.8, 5.6, 45.1). The limit was set from the `dev` scores, but the two `test` questions the gate stopped both scored under the highest `dev` off-topic score, so the gate's result on `test` may be flattered.
- **Not done:** the agent on the Japanese rules, and a native speaker's review.

## Spanish questions

```sh
uv run csrag ask --language es "¿A qué altura debe estar la baranda superior de una barandilla?"
uv run csrag eval-answers --language es --retrieval rerank   # the 12 dev questions, on Groq
```

Questions in Spanish are about the same US rules (OSHA 1926), not about Mexican or Spanish rules. The search and the "not covered" checks were built on English: before this change, all 4 Spanish questions I tried were stopped by the BM25 gate (scores 0 to 1), as a Spanish question shares no words with the English text. So `--language es` does this:

1. `openai/gpt-oss-20b` translates the question into English (strict JSON). It is a smaller model with its own free allowance, so the answer model's allowance is not used.
2. The English translation goes to the gates and the search, unchanged (`rerank` here).
3. gpt-oss-120b reads the **original Spanish question** with the English excerpts and answers in Spanish, with the same rules and citation checks. A refusal by the checks is in Spanish too.

The cost is one more model call for each question, on the small model. The Spanish answer keeps the units of the rule (pies, pulgadas).

The 20 questions (`eval/questions_es.toml`) translate 20 of the 41 English ones, with the same kind, split and expected sections, so the two languages can be compared question by question. Most have a number as key fact, as a number does not depend on how a word is translated; a key fact accepts the Spanish and the English unit ("6 pies|6 feet"), so some English questions have more key facts than their Spanish version. **Claude Code translated them; the author, a native speaker, reviewed the wording before any run and changed nothing.**

Answers, `rerank` search, gpt-oss-120b, `standard` level; `dev` once, then `test` once with `--final`. The English column is the same questions from the English runs above (not run again):

| | `dev` Spanish (12) | `dev` English | `test` Spanish (8) | `test` English |
|---|---|---|---|---|
| answered when it should | 7/8 (53%-98%) | 7/8 | 4/4 (51%-100%) | 3/4 |
| refused when it should | 4/4 (51%-100%) | 4/4 | 4/4 (51%-100%) | 4/4 |
| every key fact found | 5/8 (31%-86%) | 5/8 | 2/4 (15%-85%) | 1/4 |
| every expected section cited | 4/8 (22%-78%) | 5/8 | 2/4 (15%-85%) | 2/4 |
| answers without problems | 7/7 | 7/7 | 4/4 | 3/3 |
| answer calls (stopped by the gates) | 8 (4) | 8 (4) | 7 (1) | 6 (2) |

What changed between the two languages:

- **One miss comes from the translation.** "protección contra **derrumbes**" (cave-ins) was translated as "**fall** protection", so the search found the wrong rule and the answer gave 2 feet (the depth below a shield) instead of 5 feet. I did not change the translation prompt for this one case.
- **The other misses are the same as in English.** The access question is stopped by the gate in both languages, and the thin-planks answer cites the non-mandatory appendix in both.
- **On `test`, Spanish did a little better than English,** which is noise at this size. "Can I make the scaffold platform narrower?" was refused in English and answered in Spanish, but the Spanish answer talks about the gaps between planks, not the 18-inch minimum width. The ambiguous question gave only the 6-foot rule in both languages. The `rerank` gate stopped the "personal fine" question in English but not in Spanish (the model refused it).

Read these numbers with care: 4 to 8 questions per cell give wide intervals; the English column is part of runs made before, with the same settings; and the Spanish checks look for numbers, not for how natural the Spanish is.

## Web API

```sh
docker compose up -d --wait
uv sync --group embeddings
uv run csrag serve        # http://127.0.0.1:8000 (docs at /api/docs); needs the key in .env and `csrag index` for both rule sets
```

`csrag serve` starts a small FastAPI app (`src/construction_safety_rag/api.py`) for a chat page: the chat lives in its own repository, [construction-safety-web](https://github.com/santinocc/construction-safety-web), which is just started. The app has one real endpoint, `POST /api/ask`, and `GET /api/health`.

```json
{"question": "How high must the top rail be?", "language": "en", "history": []}
```

The reply has `outcome`, `language`, `text`, `citations`, `problems`, `checklist`, `retry_after_s` and `history`. The `outcome` is what a page needs to decide what to show, and it comes from what the pipeline already reports, with no extra model call:

| `outcome` | When |
|---|---|
| `answered` | the model answered; `problems` is not empty when a citation could not be checked, and a page should say so |
| `not_covered` | the checks or the model refused: the rules I have do not cover the question |
| `ask_user` | the agent asks a question (`text`); send `history` back with the reply |
| `checklist` | the agent built a checklist (`checklist` has its items, each with its section) |
| `rate_limited` | Groq's limit was reached; `retry_after_s` says how long to wait |
| `error` | the agent gave up, the model's answer could not be read, or the search is not available |

Every outcome is an HTTP 200, so a page reads one shape; only an invalid request (an empty or too long question, an unknown language) is a 422. The language chooses the pipeline, as on the command line:

- `en`: the agent on the US rules, so `ask_user` and `checklist` only happen here. `history` carries the last 4 turns (the page sends back what it got).
- `es`: the plain pipeline on the US rules, with the translation and the answer in Spanish (see "Spanish questions").
- `ja`: the plain pipeline on Japan's rules (see "Japanese rules").

Limits, on purpose: it is for running on your own computer, not for the internet. It listens on 127.0.0.1, only the Vite dev server (`http://localhost:5173`) may call it from a browser (change it with `CSRAG_CORS_ORIGINS`), it has no login and no limit of its own, and it answers one request at a time because the search models and the database connection are shared. The Groq key stays on the server and is never sent to the page. Both the agent and the plain pipeline check citations, not numbers: in a hand run, an English answer said a top rail must be "between 38 and 45 inches" (42 plus or minus 3 is 39 to 45) and cited the right section.

Tests (34 for the API and its command, 2 for the rate-limit error, all with fake models) cover each outcome, the invalid requests, the rate limit, the browser origins and the command. By hand I asked five questions in the three languages (about a dozen Groq calls): English, Spanish and Japanese answers came back with their citations checked, and an off-topic question was refused. That is a check that it works, not a measurement. The agent asked a question back in none of them; in all the evaluation runs it asked once (see "Asking the user"), so `ask_user` is rare.

## Requirements

- [uv](https://docs.astral.sh/uv/) 0.13.10 (it installs Python 3.13 by itself)
- Docker, for the database

## Run

```sh
uv sync                  # creates .venv and installs the exact versions in uv.lock
uv run csrag --version
uv run csrag sections 1926.501
uv run csrag ask "How high must the top rail of a guardrail be?"   # needs the key in .env
docker compose up -d --wait   # PostgreSQL with pgvector on port 5436
uv sync --group embeddings && uv run csrag index   # see "Indexing the chunks"
```

## Test and check

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

CI runs the same four commands. Tests never call Groq or the network: the language model and the embedding model are fakes, and no key is needed. The tests that use the database run in their own temporary schema (they need `docker compose up -d --wait`, or they are skipped on your computer; CI starts a PostgreSQL service for them). One test loads the real embedding model and is skipped when the `embeddings` group is not installed, as in CI. The tests of the Stage 4 comparison are skipped in the same way when the `frameworks` group is not installed.

## License

MIT, see [LICENSE](LICENSE). The rules in `data/` are not covered by it: the US text is a work of the US government, and the Japanese text comes from e-Gov法令検索 (デジタル庁), credited above.
