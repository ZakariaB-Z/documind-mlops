"""Unit tests for load_tests/check_results.py and the JMeter test plan XML."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from load_tests import check_results

REPO_ROOT = Path(__file__).resolve().parents[2]
JMX_PATH = REPO_ROOT / "load_tests" / "documind_extract.jmx"
HEADER = "timeStamp,elapsed,label,responseCode,success\n"


def _write_jtl(path: Path, rows: list[tuple[int, int, str, int, bool]]) -> Path:
    lines = [HEADER.strip()]
    for ts, elapsed, label, code, ok in rows:
        lines.append(f"{ts},{elapsed},{label},{code},{'true' if ok else 'false'}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_check_results_passes_within_thresholds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Arrange
    rows = [(1_700_000_000_000 + i * 500, 1200 + i * 50, "POST /extract", 200, True) for i in range(30)]
    jtl = _write_jtl(tmp_path / "pass.jtl", rows)
    json_out = tmp_path / "summary.json"

    # Act
    rc = check_results.main([str(jtl), "--max-p95-ms", "5000", "--max-error-rate", "5.0", "--json-out", str(json_out)])
    out = capsys.readouterr().out
    payload = json.loads(json_out.read_text(encoding="utf-8"))

    # Assert
    assert rc == 0
    assert "VERDICT: PASS" in out
    assert payload["passed"] is True
    assert payload["summary"]["count"] == 30
    assert payload["summary"]["error_rate_pct"] == pytest.approx(0.0)
    assert payload["summary"]["p95_ms"] < 5000.0


def test_check_results_fails_on_p95_exceeded(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Arrange
    rows = [(1_700_000_000_000 + i * 500, 6000 + i * 20, "POST /extract", 200, True) for i in range(25)]
    jtl = _write_jtl(tmp_path / "slow.jtl", rows)

    # Act
    rc = check_results.main([str(jtl), "--max-p95-ms", "5000"])
    out = capsys.readouterr().out

    # Assert
    assert rc == 1
    assert "VERDICT: FAIL" in out
    assert "p95 latency" in out


def test_check_results_fails_on_error_rate_exceeded(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Arrange
    rows = [(1_700_000_000_000 + i * 500, 800, "POST /extract", 500 if i < 3 else 200, i >= 3) for i in range(25)]
    jtl = _write_jtl(tmp_path / "errors.jtl", rows)

    # Act
    rc = check_results.main([str(jtl), "--max-error-rate", "5.0"])
    out = capsys.readouterr().out

    # Assert
    assert rc == 1
    assert "VERDICT: FAIL" in out
    assert "Error rate 12.00%" in out


def test_check_results_fails_on_too_few_samples(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Arrange
    rows = [(1_700_000_000_000 + i * 500, 500, "POST /extract", 200, True) for i in range(5)]
    jtl = _write_jtl(tmp_path / "few.jtl", rows)

    # Act
    rc = check_results.main([str(jtl), "--min-samples", "20"])
    out = capsys.readouterr().out

    # Assert
    assert rc == 1
    assert "Sample count 5 < required minimum 20" in out


@pytest.mark.parametrize(
    "content",
    [
        "",
        "foo,bar\n1,2\n",
        HEADER + "not_a_ts,100,POST /extract,200,true\n",
        HEADER + "1700000000000,-10,POST /extract,200,true\n",
        HEADER + "1700000000000,100,POST /extract,200,maybe\n",
    ],
)
def test_check_results_rejects_empty_or_invalid_csv(
    tmp_path: Path, content: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    jtl = tmp_path / "bad.jtl"
    jtl.write_text(content, encoding="utf-8")

    # Act
    rc = check_results.main([str(jtl)])
    err = capsys.readouterr().err

    # Assert
    assert rc == 1
    assert "ERROR:" in err


def test_check_results_handles_missing_file_and_label_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange: missing file
    assert check_results.main([str(tmp_path / "nope.jtl")]) == 1
    assert "JTL file not found" in capsys.readouterr().err

    # Arrange: mixed samplers filtered to POST /extract
    rows = [(1_700_000_000_000, 15, "GET /health", 200, True)] + [
        (1_700_000_001_000 + i * 200, 900, "POST /extract", 200, True) for i in range(20)
    ]
    jtl = _write_jtl(tmp_path / "mixed.jtl", rows)

    # Act
    rc = check_results.main([str(jtl), "--label", "POST /extract"])
    out = capsys.readouterr().out

    # Assert
    assert rc == 0
    assert "POST /extract" in out
    assert "20" in out


def test_jmeter_plan_xml_is_valid_multipart_upload() -> None:
    # Arrange / Act
    tree = ET.parse(JMX_PATH)
    root = tree.getroot()
    text = JMX_PATH.read_text(encoding="utf-8")
    samplers = {el.attrib.get("testname") for el in root.iter("HTTPSamplerProxy")}
    props = {el.attrib.get("name"): el.text for el in root.iter("boolProp")}
    str_props = {el.attrib.get("name"): el.text for el in root.iter("stringProp")}

    # Assert
    assert root.tag == "jmeterTestPlan"
    assert {"GET /health", "POST /extract"} <= samplers
    assert props.get("HTTPSampler.DO_MULTIPART_POST") == "true"
    assert str_props.get("File.paramname") == "file"
    assert str_props.get("HTTPSampler.path") == "/extract?doc_type=${DOC_TYPE}&format=json"
    assert "Assertion.response_code" in text


def test_jmeter_gui_plan_has_expected_structure() -> None:
    # Arrange / Act
    root = ET.parse(REPO_ROOT / "load_tests" / "documind_gui.jmx").getroot()
    names = {el.attrib["testname"] for el in root.iter() if "testname" in el.attrib}
    props = {el.attrib.get("name"): el.text for el in root.iter() if el.tag in {"stringProp", "boolProp"}}
    listeners = {el.attrib["guiclass"] for el in root.iter("ResultCollector")}

    # Assert
    assert {"Thread Group", "HTTP Header Manager", "HTTP Request", "Response Assertion"} <= names
    assert listeners == {"SummaryReport", "StatVisualizer"}
    assert props["ThreadGroup.num_threads"] == "${__P(threads,20)}"
    assert props["LoopController.loops"] == "${__P(loops,10)}"
    assert props["HTTPSampler.DO_MULTIPART_POST"] == "true"
    # A forced Content-Type would drop the multipart boundary and break the upload.
    assert props["Header.name"] == "Accept"
