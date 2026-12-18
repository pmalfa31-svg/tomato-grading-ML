# Contributing to Tomato Grading ML

Thank you for your interest in contributing to **Tomato Grading ML**.

## Development Setup

```bash
git clone https://github.com/pmalfa31-svg/Tomato-Grading-ML.git
cd Tomato-Grading-ML
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Quality Gates

All pull requests must pass every automated check in `.github/workflows/tests.yml`:

```bash
ruff check src tests
mypy src
tomato-grading validate-schema
tomato-grading train
tomato-grading export-plc --verify-compile
pytest -v
```

If you have PlatformIO installed locally, also verify the embedded firmware target:

```bash
pio run -d firmware/esp32_plc_demo
```

## Regenerating Tracked Artifacts

When modifying feature extraction, model hyperparameters, or evaluation logic, regenerate all tracked manifests and stakeholder reports before opening a pull request:

```bash
tomato-grading build-dataset
tomato-grading train
tomato-grading benchmark
tomato-grading export-plc --verify-compile
tomato-grading report
```

## Pull Request Conventions

- Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).
- Keep all code, comments, schemas, tests, and documentation in English.
- Avoid introducing heap allocation (`malloc`/`free`), exceptions, or RTTI into `plc/`.
- Verify relative documentation links and test coverage before submitting.
