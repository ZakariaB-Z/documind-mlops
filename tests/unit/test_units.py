"""Fast unit tests (no Tesseract needed):  pytest -q"""

import json

from documind.data.loader import find_samples, parse_annotation, read_annotation, select_samples, template_of
from documind.inference.export import fields_to_row, rows_to_csv


def test_template_of():
    assert template_of("Template12_Instance34") == "template12"
    assert template_of("Template3_Instance0") == "template3"


def test_parse_coco(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(
        json.dumps(
            {
                "images": [],
                "categories": [{"id": 1, "name": "TOTAL"}],
                "annotations": [{"bbox": [10, 20, 30, 40], "category_id": 1}],
            }
        )
    )
    assert parse_annotation(p, (100, 100)) == [("TOTAL", (10, 20, 40, 60))]


def test_fields_to_csv():
    fields = [
        {"label": "VENDOR", "text": "Atlas Supplies", "confidence": 0.9, "bbox": [10, 10, 150, 30], "page": 1},
        {"label": "DATE", "text": "01/02/2024", "confidence": 0.95, "bbox": [70, 80, 180, 100], "page": 1},
    ]
    row = fields_to_row(fields)
    csv_bytes = rows_to_csv([{"file": "a.jpg", **row}], ["file", "VENDOR", "DATE"])
    assert csv_bytes.decode("utf-8-sig").splitlines() == ["file,VENDOR,DATE", "a.jpg,Atlas Supplies,01/02/2024"]


def test_read_original_fatura_like_formats(tmp_path):
    # class -> {text, bbox}
    p = tmp_path / "o.json"
    p.write_text(
        json.dumps({"TOTAL": {"text": "$1", "bbox": [1, 2, 30, 40]}, "BUYER": {"text": "x", "bbox": [5, 6, 7, 8]}})
    )
    assert {(b.label, b.vals) for b in read_annotation(p).boxes} == {("TOTAL", (1, 2, 30, 40)), ("BUYER", (5, 6, 7, 8))}
    # class -> list of {box: {xmin..}}
    p.write_text(json.dumps({"seller name": [{"bounding_box": {"xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4}}]}))
    (b,) = read_annotation(p).boxes
    assert (b.label, b.vals, b.hint) == ("SELLER_NAME", (1, 2, 3, 4), "xyxy")
    # HuggingFace / LayoutLM
    p.write_text(
        json.dumps(
            {
                "words": ["a", "b"],
                "bboxes": [[1, 2, 3, 4], [5, 6, 7, 8]],
                "ner_tags": [0, 2],
                "label_names": ["O", "B-DATE", "TOTAL"],
            }
        )
    )
    assert [b.label for b in read_annotation(p).boxes] == ["O", "TOTAL"]


def test_uses_all_images_by_default_and_keeps_one_copy_of_coloured_duplicates(tmp_path):
    for sub in ("white", "colored"):
        (tmp_path / sub).mkdir()
        for t in (1, 2):
            for k in range(5):
                (tmp_path / sub / f"Template{t}_Instance{k}.jpg").write_bytes(b"x")
    (tmp_path / "ann").mkdir()
    for t in (1, 2):
        for k in range(5):
            (tmp_path / "ann" / f"Template{t}_Instance{k}.json").write_text("{}")
    one = find_samples(tmp_path)
    assert len(one) == 10 and not any(s["colored"] for s in one)
    assert len(find_samples(tmp_path, include_colored=True)) == 20
    assert len(select_samples(one, 0, 0, 1)) == 10  # 0 = everything
    assert len(select_samples(one, 3, 0, 1)) == 6  # 3 per template x 2 templates


# ---------------------------------------------------------------- features v2 / audit / metrics
def test_parse_amount():
    from documind.features.patterns import parse_amount

    assert parse_amount("$1,234.50") == 1234.5
    assert parse_amount("1.234,50") == 1234.5
    assert parse_amount("12,5") == 12.5
    assert parse_amount("abc") is None


def test_date_regex_knows_fatura_dates():
    from documind.features.patterns import DATE_RE

    for ok in ("20-Mar-2008", "16-Oct-2016", "20/03/2008", "2008-03-20", "Mar-20-2008"):
        assert DATE_RE.match(ok), ok
    for no in ("Date:", "Total", "12-345", "20-Mar"):
        assert not DATE_RE.match(no), no
