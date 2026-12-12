# construction-safety-rag

A question-answering assistant over the US construction safety rules (OSHA, 29 CFR Part 1926), built as a learning project. It will answer only from the regulations, cite the exact section (for example 1926.501(b)(1)), and say "not covered" when the rules do not answer a question.

**Educational only. This is not legal or safety advice.** The rules come from the eCFR, which is an unofficial, continuously updated compilation of the Code of Federal Regulations. Always check the official text and your local requirements.

This is a learning project, built with guidance from Claude Code. The assistant sets up the boilerplate, explains each concept and reviews my work. I write the core pieces myself. It costs nothing to run: answers come from Groq's free tier and the embeddings are computed on my own computer.

## Status

Stages 0 and 1 of the plan are done. This list shows only what is actually done.

- [x] Stage 0: the project skeleton: Python 3.13 with `uv`, `ruff`, `mypy` and `pytest`, a PostgreSQL with pgvector in Docker Compose, CI, and a `csrag --version` command with tests
- [x] Stage 1: the text of four subparts of the rules (M fall protection, L scaffolds, P excavations, X stairways and ladders) is saved in this repository, and `csrag sections` reads it into sections and paragraphs, each with its path such as `1926.501(b)(1)`

Not done yet:

- [ ] Stage 2: first answers with citations, using the Groq API
- [ ] Stage 3: local embeddings, pgvector and hybrid (keyword and vector) search
- [ ] Stage 4: the same retrieval with LangChain and with LlamaIndex, compared with my own code
- [ ] Stage 5: an evaluation set, with metrics and tracing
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

## Requirements

- [uv](https://docs.astral.sh/uv/) 0.13.10 (it installs Python 3.13 by itself)
- Docker, for the database

## Run

```sh
uv sync                  # creates .venv and installs the exact versions in uv.lock
uv run csrag --version
uv run csrag sections 1926.501
docker compose up -d --wait   # PostgreSQL with pgvector on port 5436 (used from Stage 3)
```

## Test and check

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

CI runs the same four commands. Tests never call a model: the model calls are mocked.

## License

MIT, see [LICENSE](LICENSE).
