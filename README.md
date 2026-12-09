# construction-safety-rag

A question-answering assistant over the US construction safety rules (OSHA, 29 CFR Part 1926), built as a learning project. It will answer only from the regulations, cite the exact section (for example 1926.501(b)(1)), and say "not covered" when the rules do not answer a question.

**Educational only. This is not legal or safety advice.** The rules come from the eCFR, which is an unofficial, continuously updated compilation of the Code of Federal Regulations. Always check the official text and your local requirements.

This is a learning project, built with guidance from Claude Code. The assistant sets up the boilerplate, explains each concept and reviews my work. I write the core pieces myself. It costs nothing to run: answers come from Groq's free tier and the embeddings are computed on my own computer.

## Status

Stage 0 of the plan is done. This list shows only what is actually done.

- [x] Stage 0: the project skeleton: Python 3.13 with `uv`, `ruff`, `mypy` and `pytest`, a PostgreSQL with pgvector in Docker Compose, CI, and a `csrag --version` command with tests

Not done yet:

- [ ] Stage 1: fetch four subparts of the rules from the eCFR (M fall protection, L scaffolds, P excavations, X stairways and ladders) and parse them into sections
- [ ] Stage 2: first answers with citations, using the Groq API
- [ ] Stage 3: local embeddings, pgvector and hybrid (keyword and vector) search
- [ ] Stage 4: the same retrieval with LangChain and with LlamaIndex, compared with my own code
- [ ] Stage 5: an evaluation set, with metrics and tracing
- [ ] Stage 6: an agent with tools, memory and guardrails
- [ ] Stage 7: Spanish answers, then a Japanese jurisdiction

## Requirements

- [uv](https://docs.astral.sh/uv/) 0.13.10 (it installs Python 3.13 by itself)
- Docker, for the database

## Run

```sh
uv sync                  # creates .venv and installs the exact versions in uv.lock
uv run csrag --version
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
