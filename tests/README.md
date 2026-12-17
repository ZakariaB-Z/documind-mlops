# Tests

```
tests/
  conftest.py       shared fixtures (no pretrained OCR download, a throw-away PostgreSQL for the tests that need one)
  data/             sample pictures used by the tests
  unit/             pure functions: no database, no model, no browser. Fast (seconds).
  integration/      several parts together: PostgreSQL accounts / history, the API, the Streamlit pages (AppTest), the OCR training
```

Run them from the project folder (that contains `src/documind/`), in the `documind` environment where the project is installed:

```
pip install -e ".[dev]"                 # installs pytest, httpx, nbformat, coverage, ruff, black
python -m pytest -q tests/unit           # the unit tests only (includes SOLID & input-validation suites)
python -m pytest -q -m "not slow" tests  # fast unit + integration suite (skips live model quality/robustness runs)
python -m pytest -q tests/integration    # needs PostgreSQL: set DOCUMIND_TEST_DATABASE_URL, or `pip install pgserver`
python -m pytest -q tests                # everything (including slow model quality gate & robustness tests)
python -m pytest -q tests/unit/test_table_columns.py -k headerless    # one file, one test
```

## Performance & Load Testing (`k6`)

With the FastAPI backend running locally:

```bash
uvicorn documind.api.main:app --host 127.0.0.1 --port 8000
k6 run scripts/load_test.js
```

Override defaults with `DOCUMIND_API_URL` and `SAMPLE_IMAGE` (defaults to `http://127.0.0.1:8000` and `tests/data/british_cheque.png`). The script enforces `p(95) < 200ms` on `/health`, `p(95) < 8000ms` on `/extract`, `p(95) < 15000ms` on `/extract/batch`, and `< 1%` HTTP/check error rates.

| unit test file | what it protects |
|---|---|
| `test_table_columns.py` | line items read column by column: wrapped / centred descriptions, a header that cannot be read, columns named from the numbers, repairs by arithmetic |
| `test_small_text.py` | the small-text reader (RapidOCR, optional), fusing readings, dates written with spaces, a year with one wrong digit |
| `test_upscale.py` | small text is enlarged before the OCR, boxes come back in the original pixels |
| `test_calc_verify.py` | the calculation check (rows, totals, no false alarm when the tax is added under the rows) |
| `test_pdf_export.py` | the PDF report (one section per document, accents, Arabic, long tables, HTML escaped) |
| `test_postprocess.py`, `test_invoice_fields_checks.py`, `test_dates.py`, ... | the rules that turn OCR words into fields and checks |
| `test_ui_theme.py`, `test_ui_charts.py` | the HTML / CSS the Streamlit pages draw |

The optional dependency of a test is skipped, not failed, when it is missing (Tesseract, PyMuPDF, a font, PostgreSQL).
