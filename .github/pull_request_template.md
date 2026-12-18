## Summary
Describe the changes made in this pull request.

## Verification Checklist
- [ ] `ruff check src tests` passes with zero warnings
- [ ] `mypy src` passes with zero issues
- [ ] `tomato-grading validate-schema` passes
- [ ] `tomato-grading export-plc --verify-compile` passes cleanly
- [ ] `pytest -v` passes completely
- [ ] Regenerated tracked artifacts (`models/`, `data/processed/`, `docs/reports/`) if applicable
