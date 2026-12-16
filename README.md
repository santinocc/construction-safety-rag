# construction-safety-rag

A question-answering assistant over the US construction safety rules (OSHA, 29 CFR Part 1926), built as a learning project. It will answer only from the regulations, cite the exact section (for example 1926.501(b)(1)), and say "not covered" when the rules do not answer a question.

**Educational only. This is not legal or safety advice.** The rules come from the eCFR, which is an unofficial, continuously updated compilation of the Code of Federal Regulations. Always check the official text and your local requirements.

This is a learning project, built with guidance from Claude Code. The assistant sets up the boilerplate, explains each concept and reviews my work. I write the core pieces myself. It costs nothing to run: answers come from Groq's free tier and the embeddings are computed on my own computer.

## Status

Stages 0 to 4 of the plan are done. This list shows only what is actually done.

- [x] Stage 0: the project skeleton: Python 3.13 with `uv`, `ruff`, `mypy` and `pytest`, a PostgreSQL with pgvector in Docker Compose, CI, and a `csrag --version` command with tests
- [x] Stage 1: the text of four subparts of the rules (M fall protection, L scaffolds, P excavations, X stairways and ladders) is saved in this repository, and `csrag sections` reads it into sections and paragraphs, each with its path such as `1926.501(b)(1)`
- [x] Stage 2: first answers with citations: the sections are cut into chunks, found with BM25 keyword search (written by me), and sent to a model on Groq, which answers in JSON. Every citation is checked against the chunks that were sent. `csrag ask` runs all of it

Stage 3 (local embeddings, pgvector, hybrid search, first evaluation questions):

- [x] the embedding model runs on my computer behind an interface, and `csrag index` stores the chunks and their vectors in PostgreSQL with pgvector
- [x] vector search in pgvector, hybrid search (BM25 and vectors combined with reciprocal rank fusion, written by me), and `csrag ask --retrieval {bm25,vector,hybrid}`. The searches can be limited to one jurisdiction, but only `US` exists so far
- [x] the first 15 questions of the evaluation set, written by me from the text of the rules, and `csrag eval-check`, which checks the file. Nothing is measured with them yet

Stage 4 (LangChain and LlamaIndex, optional group `frameworks`):

- [x] the same retrieval rebuilt with LangChain and with LlamaIndex, each with its own pgvector store, our embedding model and our BM25, and `csrag compare-index --framework {langchain,llamaindex}`. Compared with my own code on the 8 answerable `dev` questions (see "LangChain and LlamaIndex"). The comparison looks at retrieval only, not at the quality of the answers

Not done yet:

- [ ] Stage 5: the full evaluation: more questions, metrics for each way of searching, and tracing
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

`eval/questions.toml` has 15 questions, 11 that the text answers and 4 that it does not (`not_covered`: a topic of another subpart, a legal question, two near misses such as the maximum height of a portable ladder). I wrote them from the text of the rules, not from what the search returns, so they are not biased to what already works. Each answerable question lists the sections that answer it and some words or numbers that a correct answer must contain (`6 feet`). Ten questions are `dev`, to tune the system on, and five are `test` (every third question in the file), which will be read once, at the end of Stage 5.

```sh
uv run csrag eval-check     # 15 questions are fine: dev 10, test 5; answerable 11, not covered 4
```

`eval-check` finds repeated ids, answerable questions without sections or facts, sections that do not exist in the text, and unknown fields. A test also checks the real file, so CI fails on a bad question.

What this is not: 15 questions are too few for percentages, and nothing has been run against them yet. They are a start; Stage 5 grows the set to about 40 and measures where the right section ranks for each way of searching, whether the citations are right, whether the key facts appear, and whether the assistant refuses when it should.

## LangChain and LlamaIndex

Stage 4 rebuilds the retrieval (not the whole assistant) with the two best-known libraries, to see what they give and what they decide for me. Both are an optional group of dependencies that CI does not install (their tests are skipped without it):

```sh
uv sync --group embeddings --group frameworks   # the frameworks add about 100 MB
uv run csrag compare-index --framework langchain     # 722 chunks into LangChain's own tables
uv run csrag compare-index --framework llamaindex    # 722 chunks into the table data_osha_1926
```

The code is in `src/construction_safety_rag/compare/`, imported only by that command and its tests. Pinned versions: `langchain-core` 1.8.5, `langchain-postgres` 0.0.19, `langchain-classic` 1.1.0, `llama-index-core` 0.14.26, `llama-index-vector-stores-postgres` 0.10.0.

How each one is used:

- **Vector search:** each library uses its own pgvector store. Neither can read my `chunks` table, so the same 722 chunks are loaded again into its own tables, with the same model (my embedder is wrapped inside each library, so the e5 `query: ` and `passage: ` prefixes are kept). `chunks` is not touched.
- **Keyword search:** my own BM25, wrapped as a retriever of each library. Their BM25 packages are not used (`rank-bm25` has had no release since 2022; LlamaIndex's needs `bm25s`).
- **Hybrid search:** LangChain's `EnsembleRetriever` and LlamaIndex's `QueryFusionRetriever`, both with reciprocal rank fusion.
- **Written by me, the rest by Claude Code:** the glue that turns a chunk into the library's document and back (`to_document`, `hit_from_document`, `to_node`, `hit_from_node`) and the two functions that build the hybrid retrievers.

### What I measured

The rank of the section that answers the question, among the best 20 (`>20` means it was not there). Only the 8 answerable `dev` questions, so this is an observation, not a statistic. It was measured with a script that is not in the repository: Stage 5 brings the measurement into the code.

| question | my bm25 | my vector | my hybrid | LangChain vector | LangChain hybrid | LlamaIndex vector | LlamaIndex hybrid |
|---|---|---|---|---|---|---|---|
| fall-protection-height | 1 | 2 | 1 | 2 | 1 | 2 | 1 |
| excavation-no-protection-depth | 2 | 4 | 1 | 4 | 2 | 4 | 2 |
| trench-exit | 13 | 2 | 2 | 2 | 2 | 2 | 2 |
| hard-hat | 1 | 2 | 1 | 2 | 1 | 2 | 1 |
| utility-lines-near-dig | >20 | 10 | 18 | 10 | 18 | 10 | 18 |
| stair-rails | >20 | 14 | >20 | 14 | >20 | 14 | >20 |
| guardrail-rails | 3 | 2 | 1 | 2 | 1 | 2 | 1 |
| carry-load-on-ladder | 5 | 2 | 2 | 2 | 1 | 2 | 1 |

- The vector search gives the same ranks in all three, in every row: same chunks, same model, same prefixes. That is the check that the wrappers change nothing.
- The two hybrids agree with each other in every row, and differ from mine in two rows. Both are exact ties of the fusion score: I put the chunk with the better BM25 rank first, the libraries put the one from the retriever listed first. Neither choice is wrong, but the library made it for me without saying so.
- All three hybrids miss the same two questions (ranks 18 and past 20). That is about the words of the question and of the text, not about the fusion: it is for Stage 5.
- Size: my own vector and hybrid search is 21 lines of code (without blanks, comments and docstrings). The LangChain module is 87 (28 for the glue and the hybrid retriever) and the LlamaIndex one is 113 (39). The libraries added 24 and 39 packages to the environment (44 and 66 in all). They needed more code than mine, not less, because the pieces already existed and had to be wrapped, and then checked to see that the library had not changed them. This would be different in a project that started with one of them.

### What the libraries decided without telling me

Each of these was found because a test failed or a number looked wrong, and each now has a test.

- **`pgvector` version.** `langchain-postgres` 0.0.19 asks for `pgvector` below 0.4, but my code needs 0.5.1 (it imports `Vector`, which 0.3.6 does not have). `[tool.uv] override-dependencies` forces 0.5.1. It works in the tests and in the real run, but it is me overruling their limit, not something they support.
- **LangChain keeps one row id for the whole table.** With the chunk path as the id, a second collection with the same chunks found the ids taken and its rows stayed in the first collection, with no error. The id is now `<collection>/<path>`.
- **LangChain raises a bare `Exception` when the database is down**, so my wrapper has to catch `Exception` for that one case.
- **LangChain's ensemble tells two results apart by their text**, unless `id_key` is set. With the default, the same chunk found by both searches could be counted twice, with no error. I set `id_key="path"`.
- **LlamaIndex embeds a node's metadata together with its text** (`path: ...` in front). The vectors would not be mine, and nothing would show it. The keys are excluded from the embedded text, and a test checks that what is embedded is exactly my `passage_text`.
- **LlamaIndex's fusion needs a language model object to be built**, even when it never calls one: without it, it raises an `ImportError` about OpenAI's package. I give it a mock and ask for one query (`num_queries=1`).
- **LlamaIndex's fusion returns only 2 results by default** (`similarity_top_k`), with no warning.
- **In reciprocal rank fusion mode LlamaIndex ignores the weights**: the constant is fixed at 60 and both sides count the same. It tells two results apart by a hash of text and metadata.
- **LlamaIndex does not fail when the database is down at the time the index is made.** It logs `PG Setup: Error creating tables` and goes on; the error comes at the first search.
- **LlamaIndex adds rows even when the node id is already there**, so storing twice makes two copies. My code deletes the rows of those ids first.

What this does not do: it does not compare the answers (the model, the prompt and the citation check are the same code in all three, and answer quality is Stage 5), and it does not use the parts of the libraries that are not retrieval (LangGraph, which is for the agent of Stage 6, or tracing with LangSmith).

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
