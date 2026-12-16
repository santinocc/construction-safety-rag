# construction-safety-rag

A question-answering assistant over the US construction safety rules (OSHA, 29 CFR Part 1926), built as a learning project. It will answer only from the regulations, cite the exact section (for example 1926.501(b)(1)), and say "not covered" when the rules do not answer a question.

**Educational only. This is not legal or safety advice.** The rules come from the eCFR, which is an unofficial, continuously updated compilation of the Code of Federal Regulations. Always check the official text and your local requirements.

This is a learning project, built with guidance from Claude Code. The assistant sets up the boilerplate, explains each concept and reviews my work. I write the core pieces myself. It costs nothing to run: answers come from Groq's free tier and the embeddings are computed on my own computer.

## Status

Stages 0 to 4 of the plan are done and Stage 5 has started. This list shows only what is actually done.

- [x] Stage 0: the project skeleton: Python 3.13 with `uv`, `ruff`, `mypy` and `pytest`, a PostgreSQL with pgvector in Docker Compose, CI, and a `csrag --version` command with tests
- [x] Stage 1: the text of four subparts of the rules (M fall protection, L scaffolds, P excavations, X stairways and ladders) is saved in this repository, and `csrag sections` reads it into sections and paragraphs, each with its path such as `1926.501(b)(1)`
- [x] Stage 2: first answers with citations: the sections are cut into chunks, found with BM25 keyword search (written by me), and sent to a model on Groq, which answers in JSON. Every citation is checked against the chunks that were sent. `csrag ask` runs all of it

Stage 3 (local embeddings, pgvector, hybrid search, first evaluation questions):

- [x] the embedding model runs on my computer behind an interface, and `csrag index` stores the chunks and their vectors in PostgreSQL with pgvector
- [x] vector search in pgvector, hybrid search (BM25 and vectors combined with reciprocal rank fusion, written by me), and `csrag ask --retrieval {bm25,vector,hybrid}`. The searches can be limited to one jurisdiction, but only `US` exists so far
- [x] the first 15 questions of the evaluation set, written by me from the text of the rules, and `csrag eval-check`, which checks the file. Nothing is measured with them yet

Stage 4 (LangChain and LlamaIndex, optional group `frameworks`):

- [x] the same retrieval rebuilt with LangChain and with LlamaIndex, each with its own pgvector store, our embedding model and our BM25, and `csrag compare-index --framework {langchain,llamaindex}`. Compared with my own code on the 8 answerable `dev` questions (see "LangChain and LlamaIndex"). The comparison looks at retrieval only, not at the quality of the answers

Stage 5 (the full evaluation, in progress):

- [x] the evaluation set grew to 36 questions (see "The evaluation questions") and has a new kind, `ambiguous`
- [x] `csrag eval-retrieval`: where the right section ranks for each way of searching, with confidence intervals, and what the "not covered" check does. It uses no language model, so it costs nothing. The first results are in "Measuring the retrieval"

Not done yet:

- [ ] Stage 5, the rest: the answers (key facts, citations, refusals) measured with Groq, comparing embedding models and Groq models, explanation levels, tracing, and reading the test questions once
- [ ] Stage 6: an agent with tools, memory and guardrails
- [ ] Stage 7: Spanish answers, then a Japanese jurisdiction

## The data

The text is the eCFR as it was on **2026-12-01**, saved in `data/ecfr/2026-12-01/` (one XML file per subpart). It is a work of the US government, and keeping it in the repository means the evaluation later runs on a text that does not change. `uv run csrag fetch` downloads it again.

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
4. The chunks to send are found with `--retrieval`: `bm25` (the words only), `vector` (the meaning only) or `hybrid` (the default: the best 20 of each, combined, then the best 4). The 4 best chunks go to the model (default `openai/gpt-oss-120b`, set with `GROQ_MODEL`) with a prompt that tells it to answer only from them. The answer must be JSON in a fixed shape: whether it answered, the text, and the sections it cites.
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
- One explanation level, no conversation: each question stands alone. The assistant never asks for more details: an ambiguous question, such as "at what height do I need fall protection?" (6 feet at an edge, 10 feet on a scaffold, 24 feet on a fixed ladder), gets one answer. Listing the cases is planned for after the evaluation, and asking back for Stage 6.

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

`eval/questions.toml` has 36 questions, written by me from the text of the rules, not from what the search returns, so they are not biased to what already works. There are three kinds:

- `answerable` (24): the text answers it. It lists the sections that answer it and some words or numbers that a correct answer must contain (`6 feet`).
- `ambiguous` (2): the answer depends on the case, such as "at what height does fall protection start?" (6 feet at an edge, 10 on a scaffold, 24 on a fixed ladder). It lists one section and one key fact for each case, at least two.
- `not_covered` (10): the text does not answer it. Some are about other subparts (lasers, cranes, fire extinguishers), others are near misses: a question that sounds covered but is not (the text mentions corrosive substances only to protect scaffold ropes, and says nothing about a job hazard analysis).

Twenty-four questions are `dev`, to tune the system on, and 12 are `test` (every third question in the file), which will be read once, at the end of Stage 5.

```sh
uv run csrag eval-check     # 36 questions are fine: dev 24, test 12; answerable 24, ambiguous 2, not covered 10
```

`eval-check` finds repeated ids, answerable and ambiguous questions without sections or facts, ambiguous ones with only one case, sections that do not exist in the text, and unknown fields. A test also checks the real file, so CI fails on a bad question.

What this is not: 36 questions are still few for percentages, so the results below come as counts with intervals. Stage 5 grows the set towards 40 and measures the answers too.

## Measuring the retrieval

```sh
uv run csrag eval-retrieval                      # the dev questions, the three ways of searching
uv run csrag eval-retrieval --modes bm25         # no database needed
uv run csrag eval-retrieval --split test --final # only once, at the very end
```

It prints, for each answerable or ambiguous question, the rank of the section that answers it (`>20` if it is not in the first 20), and for each way of searching: how many questions have the right section first (`hit@1`), among the 4 chunks that go to the model (`hit@4`) and among the first 20, as a count with its 95% Wilson interval, and the mean reciprocal rank (MRR). For an ambiguous question the rank is that of the first case found. It uses no language model, so it is free and gives the same numbers every time. The test questions are protected: they need `--final`.

The first results, on the 18 answerable and ambiguous `dev` questions (before any tuning):

```
    bm25  hit@1 3/18 (6%-39%)  hit@4 6/18 (16%-56%)  hit@20 11/18 (39%-80%)  MRR 0.27
  vector  hit@1 2/18 (3%-33%)  hit@4 10/18 (34%-75%)  hit@20 15/18 (61%-94%)  MRR 0.32
  hybrid  hit@1 5/18 (12%-51%)  hit@4 9/18 (29%-71%)  hit@20 14/18 (55%-91%)  MRR 0.41
```

What this says, and what it does not:

- Hybrid puts the right section first more often and has the best MRR, but the intervals of the three overlap a lot: with 18 questions, no way of searching can be called better than another. Among the 4 chunks that reach the model, vector (10 of 18) and hybrid (9 of 18) are the same.
- Seven questions have the right section outside the first 4 for all three ways of searching (`utility-lines-near-dig`, `stair-rails`, `scaffold-max-weight`, `scaffold-blocks-only-access`, `excavation-guardrails`, `thin-planks`, `access-not-a-stairway`), and `thin-planks` is outside the first 20 for all three. These are questions whose words are far from the rule (the rule says "capable of supporting 4 times the maximum intended load", the question says "thin planks"). It is the list to look at before anything is tuned.
- **The "not covered" check does not work on this set.** The best BM25 score of the 6 not-covered `dev` questions goes from 9.7 to 21.2, and of the answerable ones from 8.6 to 27.2: the scores overlap, no limit separates them, and the current limit (7.0) stops 0 of the 6. Words like "fire", "welding" and "protection" are in the text, so questions about other subjects share them. This was suspected in Stage 2 and is now measured. It means that the only protection against answering a question the text does not cover is the model refusing and the check of its citations, and the answers (next step of Stage 5) are where that will be measured.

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

MIT, see [LICENSE](LICENSE).
