# DocuMind — Apache JMeter Load Tests

Reproducible multipart upload load tests targeting DocuMind's FastAPI backend (`GET /health` pre-flight check + `POST /extract` `multipart/form-data` upload).

## Files

- `documind_extract.jmx`: Parameterized Apache JMeter 5.5 test plan (`-Jhost`, `-Jport`, `-Jthreads`, `-Jloops`, `-Jrampup`, `-Jdoc_type`, `-Jsample_file`, `-Jsample_mime`, `-Jresponse_timeout`).
- `documind_gui.jmx`: JMeter 5.6.3 GUI plan (Thread Group, HTTP Header Manager, HTTP Request, Response Assertion, Summary Report, Aggregate Report). Defaults to 20 users × 10 loops = 200 `POST /extract`, ramp-up 5 s. On CPU this takes about 50 minutes; lower it with `-Jthreads` and `-Jloops`. The header is `Accept`, not `Content-Type`, because JMeter must set the multipart boundary itself.
- `check_results.py`: Parses JMeter CSV (`.jtl`) output, prints latency/throughput statistics, and exits `0` (`PASS`) or `1` (`FAIL`) against configurable OCR SLA thresholds.
- Default fixture: `tests/fixtures/sample_receipt.png` (lightweight synthetic French receipt).

## Default OCR SLA Thresholds

| Metric | Default Threshold | Rationale |
| --- | --- | --- |
| Error rate | `<= 5.0%` | Allows occasional transient rejections under burst while catching outages/regressions |
| p95 latency | `<= 5000 ms` | Realistic upper bound for OCR field extraction |
| Sample count | `>= 20` | Ensures statistically meaningful percentile estimates (`5 VU × 6 loops = 30` extracts) |
| Response timeout | `180000 ms` (`-Jresponse_timeout`) | Prevents false socket timeouts under single-worker CPU OCR queueing |

## Run With Local Apache JMeter

```powershell
New-Item -ItemType Directory -Force -Path C:\documind_screenshots\jmeter_load\html_report | Out-Null
jmeter -n `
  -t load_tests\documind_extract.jmx `
  "-Jhost=localhost" "-Jport=8000" `
  "-Jthreads=5" "-Jloops=6" "-Jrampup=10" `
  "-Jsample_file=tests\fixtures\sample_receipt.png" `
  "-Jresponse_timeout=180000" `
  -l C:\documind_screenshots\jmeter_load\results.jtl `
  -e -o C:\documind_screenshots\jmeter_load\html_report

python load_tests\check_results.py C:\documind_screenshots\jmeter_load\results.jtl `
  --label "POST /extract" --max-p95-ms 5000 --max-error-rate 5.0
```

## Run With Docker JMeter (no local JMeter install required)

Start the stack first (`docker compose --profile observability up -d`), then run on the Compose network:

```powershell
docker run --rm `
  --network documind_backend_default `
  -v "${PWD}:/work:ro" `
  -v "C:\documind_screenshots\jmeter_load:/out" `
  justb4/jmeter:5.5 `
  -n -t /work/load_tests/documind_extract.jmx `
  "-Jhost=api" "-Jport=8000" `
  "-Jthreads=5" "-Jloops=6" "-Jrampup=10" `
  "-Jsample_file=/work/tests/fixtures/sample_receipt.png" `
  "-Jresponse_timeout=180000" `
  -l /out/results.jtl `
  -e -o /out/html_report
```
