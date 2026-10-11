# Contributing to local-llm-lora

Thanks for your interest. `local-llm-lora` is a small project with a tight
scope — fine-tune, evaluate, export, serve — and we want every PR to keep
the codebase boring, fast and easy to reason about.

## Ground rules

- Be respectful. See [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
- One change per PR. If you find two unrelated bugs, open two PRs.
- Code must be typed, formatted with `black`, linted with `ruff`, and pass
  `mypy --strict`.
- Public functions and classes need a docstring. Internal helpers do not.
- No new top-level dependencies without a written justification in the PR
  description (one paragraph: why nothing in stdlib or already-pinned
  packages works).

## Development setup

```bash
git clone https://github.com/tai-nguyen/local-llm-lora.git
cd local-llm-lora
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
pre-commit install
```

## Workflow

1. Branch off `main`: `git switch -c feat/<short-slug>`.
2. Write code + tests in the same change. Tests live under `tests/` and
   mirror the `src/local_llm_lora/` layout.
3. Run the local checks:

   ```bash
   make lint
   make typecheck
   make test
   ```

4. Push and open the PR against `main`. The CI matrix will run on Linux
   and macOS for Python 3.10 and 3.11.
5. A maintainer reviews within ~3 working days. Be ready to push follow-up
   commits — review comments are not personal.

## Commit messages

We use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(data): add ShareGPT multi-turn template
fix(export): correct GGUF tensor name for rotary embeddings
docs: clarify vLLM fallback behaviour in README
test(metrics): cover BLEU-4 with smoothing
```

## Release process

Releases are cut by maintainers from `main`. The version in
`pyproject.toml` is the source of truth; `CHANGELOG.md` is regenerated from
commit messages with `git-cliff` and tagged with `git tag -s vX.Y.Z`.

## Questions?

Open a [discussion](https://github.com/tai-nguyen/local-llm-lora/discussions)
before opening an issue if you're not sure your idea fits the project.