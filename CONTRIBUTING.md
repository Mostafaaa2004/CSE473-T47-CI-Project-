# Contributing

`madgan` is a course project, but changes go through the same review process as a normal Python library. The goal is to keep experiments reproducible and the public API stable.

## Before opening a pull request

- Search existing issues and pull requests.
- Open an issue for changes to the evaluation protocol, config schema, public API, or checkpoint format.
- Keep each pull request focused on one change.

## Development setup

This setup is for backend contributors. Notebook users can follow the Colab/Kaggle setup in the [README](README.md).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m madgan.data.preprocessing --smoke-test
pytest -q
```

## Branches and commits

Create a branch from `main`:

```bash
git switch -c feat/short-description
```

Use a prefix that describes the change: `feat/`, `fix/`, `docs/`, `refactor/`, or `test/`.

Write commit messages in the imperative mood and, where useful, use Conventional Commits:

```text
feat(data): add stratified split validation
fix(trainer): restore scheduler state on resume
docs(readme): clarify dataset setup
```

## Tests

- Add or update tests for behavior changes.
- Run the full suite before opening a pull request: `pytest -q`.
- For data or training changes, include the command and the relevant metric or artifact in the pull request.
- Do not use the TEST split for model selection. Report VAL metrics unless the change is a final evaluation.

## Pull requests

A good pull request contains:

- A short title and a description of the problem.
- The approach and any trade-offs.
- The commands used to verify the change and their results.
- Links to the related issue.
- Notes on config, data, or checkpoint compatibility.

Keep pull requests small enough to review. Avoid unrelated formatting or refactoring changes.

## Review and merge

- At least one teammate should review the change.
- Address review comments with new commits; do not force-push over an active review unless asked.
- The pull request can be merged after tests pass and the review is approved. Prefer squash merging to keep `main` readable.

## Artifacts

Do not commit:

- `data/` contents such as `.npz`, `.npy`, or raw images.
- `results/` outputs, checkpoints, or TensorBoard logs.
- `.venv/`, caches, or editor-specific files.

Share large artifacts through the project Drive folder and document how to reproduce them.
