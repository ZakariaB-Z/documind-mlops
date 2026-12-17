"""Loan contracts: the amount in figures against the amount in words, the two signatures, the names of the two parties.
No detector model and no OCR run: the readings are small fake dicts, the page is drawn here."""

import cv2
import numpy as np
import pytest

from documind.inference import contract_text as C
from documind.inference import contracts as K
from documind.inference.cheques import parse_amount


# ---------------------------------------------------------------------------------------------------- the amount in figures
@pytest.mark.parametrize(
    "text,value",
    [
        ("20 000 MAD", 20000),
        ("20.000 MAD", 20000),
        ("20,000 MAD", 20000),
        ("20\u202f000 MAD", 20000),
        ("20\u2009000", 20000),
        ("20\u00a0000", 20000),
        ("1.234.567,89", 1234567.89),
        ("1,234.50", 1234.5),
        ("100,000.00", 100000.0),
        ("6 103,22 MAD", 6103.22),
        ("6 103.22", 6103.22),
        ("12 345,50", 12345.5),
        ("450", 450),
        ("250,00", 250),
        ("1 250 00", 1250),
        ("0.500", 0.5),
    ],
)
def test_an_amount_is_read_with_any_thousands_mark(text, value):
    """'20.000 MAD' used to be 20.00: a dot or comma followed by exactly three digits is a thousands mark (an amount has two decimals)."""
    assert parse_amount(text) == value


def _f(text, **kw):
    return {"value": text, "raw_text": text, "box_confidence": 0.9, "bbox": [0, 0, 10, 10], "n_boxes": 1, **kw}


WORDS = _f("vingt mille dirhams")


def test_the_words_choose_between_the_box_reading_and_the_sentence_reading():
    box = {"amount": _f("20 00 MAD"), "amount_words": WORDS}  # the box lost the thousands: 20.00
    text = {"amount": _f("20000.00 MAD", source="text")}
    got = K.merge_readings(box, text)
    assert got["amount"]["raw_text"] == "20000.00 MAD" and got["amount"]["replaced"] == "20 00 MAD"
    r = K.interpret(got)
    assert r["values"]["amount"] == "20000.00" and r["values"]["amount_check"] == "ok"
    assert [w["code"] for w in r["warnings"] if w["code"].startswith("amount")] == ["amount_reread"]
    assert "20 00 MAD" in r["warnings"][0]["message"]  # the reading that was set aside is shown


def test_the_box_reading_stays_when_it_agrees_with_the_words_or_when_nothing_does():
    good = K.merge_readings(
        {"amount": _f("20 000 MAD"), "amount_words": WORDS}, {"amount": _f("2000.00 MAD", source="text")}
    )
    assert good["amount"]["raw_text"] == "20 000 MAD" and "replaced" not in good["amount"]
    neither = K.merge_readings(
        {"amount": _f("20 00 MAD"), "amount_words": WORDS}, {"amount": _f("30000.00 MAD", source="text")}
    )
    assert neither["amount"]["raw_text"] == "20 00 MAD"
    r = K.interpret(neither)
    assert (
        r["values"]["amount_check"] == "mismatch"
        and "'20 00 MAD'" in r["warnings"][0]["message"]
        and "'vingt mille dirhams'" in r["warnings"][0]["message"]
    )
    nowords = K.merge_readings({"amount": _f("20 00 MAD")}, {"amount": _f("20000.00 MAD", source="text")})
    assert (
        nowords["amount"]["raw_text"] == "20 00 MAD"
    )  # no words to decide with: nothing is changed behind the person's back


# ---------------------------------------------------------------------------------------------------- two signatures, one party
def test_two_signatures_side_by_side_given_to_the_same_party_are_split_left_lender_right_borrower():
    box = lambda x: [x, 1260.0, x + 250, 1340.0]
    dets = [("signature_lender", box(700), 0.6), ("signature_lender", box(100), 0.8), ("amount", [0, 0, 5, 5], 0.9)]
    out = K._split_signatures(dets, 1000)
    assert [d[0] for d in out] == ["signature_borrower", "signature_lender", "amount"]
    assert K._split_signatures(dets[:1] + dets[2:], 1000) == dets[:1] + dets[2:]  # one box: untouched
    two_classes = [("signature_lender", box(100), 0.8), ("signature_borrower", box(700), 0.8)]
    assert K._split_signatures(two_classes, 1000) == two_classes  # already two parties
    stacked = [("signature_lender", [100, 1000, 350, 1080], 0.8), ("signature_lender", [120, 1250, 370, 1330], 0.8)]
    assert K._split_signatures(stacked, 1000) == stacked  # one above the other: not guessed


# ---------------------------------------------------------------------------------------------------- the page: cards with a heading, a label and handwriting
def w(text, x0, y0, wd=None, h=17, conf=92.0):
    return {
        "text": text,
        "conf": conf,
        "x0": float(x0),
        "y0": float(y0),
        "x1": float(x0 + (wd or 9 * len(text))),
        "y1": float(y0 + h),
    }


def page(left_ink=True, right_ink=True):
    gray = np.full((1400, 1000), 255, np.uint8)
    for x in (40, 470, 520, 970):  # the vertical edges of the two cards
        cv2.line(gray, (x, 1180), (x, 1380), 0, 2)
    for x0, x1 in ((60, 450), (540, 950)):  # the underline of each signature
        cv2.line(gray, (x0, 1345), (x1, 1345), 0, 2)

    def ink(x0, x1):
        pts = np.array([[x, 1300 + int(24 * np.sin(x / 9.0))] for x in range(x0, x1, 4)], np.int32)
        cv2.polylines(gray, [pts], False, 0, 2)

    if left_ink:
        ink(180, 420)
    if right_ink:
        ink(680, 930)
    words = [
        w("a", 60, 1000),
        w("compter", 80, 1000),
        w("de", 160, 1000),
        w("la", 190, 1000),
        w("signature", 215, 1000),
        w("du", 300, 1000),
        w("présent", 330, 1000),  # a sentence
        w("L’Emprunteur", 60, 1060),
        w("dispose", 190, 1060),  # a mention in the text, near the left column
        w("Prêteur", 200, 1190),
        w("L’Emprunteur", 700, 1190),  # the headings of the two cards
        w("Signature", 60, 1270),
        w(":", 135, 1270, 6),
        w("Signature", 560, 1270),
        w(":", 635, 1270, 6),
    ]
    return gray, words


def test_each_card_gets_its_own_party_and_a_sentence_is_not_a_signature():
    gray, words = page()
    sig = C.find_signatures(gray, words)
    assert sorted(sig) == ["signature_borrower", "signature_lender"]
    assert (
        sig["signature_lender"]["bbox"][2] < 500 and sig["signature_borrower"]["bbox"][0] > 520
    )  # left card = lender, right card = borrower
    assert (
        sig["signature_lender"]["bbox"][0] >= 170 and sig["signature_borrower"]["bbox"][2] <= 940
    )  # the box fits the handwriting, not the card edges


def test_an_empty_card_is_reported_as_unsigned():
    assert sorted(C.find_signatures(*page(right_ink=False))) == ["signature_lender"]
    assert sorted(C.find_signatures(*page(left_ink=False))) == ["signature_borrower"]
    assert C.find_signatures(*page(left_ink=False, right_ink=False)) == {}


def test_two_signatures_never_end_up_as_the_same_party_when_the_headings_are_unreadable():
    gray, words = page()
    words = [
        x for x in words if x["text"] not in ("Prêteur", "L’Emprunteur") or x["y0"] < 1100
    ]  # no card heading at all
    assert sorted(C.find_signatures(gray, words)) == ["signature_borrower", "signature_lender"]


# ---------------------------------------------------------------------------------------------------- the names of the parties
def line(text, x=60, y=100):
    out = []
    for t in text.split():
        out.append(w(t, x, y))
        x += 9 * len(t) + 8
    return out


@pytest.mark.parametrize("prete", ["Prêteur", "Préteur", "Preteur"])
def test_the_lender_is_found_whatever_the_accent_of_preteur(prete):
    words = line(
        f"Le {prete} : Ahmed El Mansouri , titulaire de la CIN n° CD123456 , domicilié au 12 Avenue Hassan II", y=100
    ) + line("L’Emprunteur : Mohamed Benali , titulaire de la CIN n° BB987654 ,", y=140)
    f, _ = C.parse_terms(words, 1000.0, 1400.0)
    assert f["lender_name"]["raw_text"] == "Ahmed El Mansouri" and f["borrower_name"]["raw_text"] == "Mohamed Benali"


def test_a_name_never_runs_on_into_the_next_label_of_the_signature_block():
    words = line("Nom : Ahmed El Mansouri", x=60, y=1230) + line(
        "Nom : Mohamed Benali", x=560, y=1230
    )  # one OCR line: both cards side by side
    f, _ = C.parse_terms(words, 1000.0, 1400.0)
    assert f["lender_name"]["raw_text"] == "Ahmed El Mansouri" and f["borrower_name"]["raw_text"] == "Mohamed Benali"


# ---------------------------------------------------------------------------------------------------- a contract without "Signature :" labels (framed boxes under the headings)
def page_without_labels(left_ink=True, right_ink=True):
    gray = np.full((1500, 1000), 255, np.uint8)
    cv2.rectangle(
        gray, (90, 1300), (420, 1340), 0, -1
    )  # the solid heading bars (white text on navy: the OCR reads nothing there)
    cv2.rectangle(gray, (590, 1300), (930, 1340), 0, -1)
    for x0, x1 in ((90, 420), (590, 930)):  # the frame of each box
        cv2.rectangle(gray, (x0, 1350), (x1, 1470), 0, 2)

    def ink(x0, x1):
        pts = np.array([[x, 1410 + int(30 * np.sin(x / 11.0))] for x in range(x0, x1, 4)], np.int32)
        cv2.polylines(gray, [pts], False, 0, 2)

    if left_ink:
        ink(130, 380)
    if right_ink:
        ink(640, 890)
    words = line("Fait à : Casablanca Le : 01 / 12 / 2025", x=60, y=1250) + line(
        "Le présent contrat est établi en deux exemplaires originaux", x=60, y=1210
    )
    return gray, words


def test_signatures_are_found_in_framed_boxes_without_a_label_or_a_readable_heading():
    sig = C.find_signatures(*page_without_labels())
    assert sorted(sig) == ["signature_borrower", "signature_lender"]
    assert sig["signature_lender"]["bbox"][2] < 500 and sig["signature_borrower"]["bbox"][0] > 500
    assert (
        sig["signature_lender"]["bbox"][1] > 1340 and sig["signature_borrower"]["bbox"][1] > 1340
    )  # inside the boxes, not on the heading bars


def test_an_empty_box_without_label_is_unsigned_and_printed_text_is_not_a_signature():
    assert sorted(C.find_signatures(*page_without_labels(right_ink=False))) == ["signature_lender"]
    assert sorted(C.find_signatures(*page_without_labels(left_ink=False))) == ["signature_borrower"]
    assert C.find_signatures(*page_without_labels(left_ink=False, right_ink=False)) == {}


# ---------------------------------------------------------------------------------------------------- the terms of a contract with the parties side by side
def test_parties_side_by_side_with_nom_et_prenom_and_a_loan_repaid_in_one_go():
    words = (
        line("Le prêteur : L'emprunteur :", y=100)
        + line("Nom et prénom : Ahmed El Mansouri Nom et prénom : Yassine Benali", y=130)
        + line("CIN : BK123456 CIN : CD789012", y=160)
        + line("Adresse : 12 Rue des Lilas, Casablanca Adresse : 45 Av. Hassan II, Rabat", y=190)
        + line("Le montant du prêt est fixé à : 50 000 MAD ( Cinquante mille dirhams ) .", y=300)
        + line("L'emprunteur s'engage à rembourser intégralement la somme au plus tard le : 31/12/2026", y=360)
        + line("Par versement en une seule fois.", y=380)
        + line("Le présent prêt est accordé : Sans intéréts .", y=420)
        + line("Fait 4 : Casablanca Le: 01/12/2025", y=1250)
    )
    f, na = C.parse_terms(words, 1000.0, 1400.0)
    got = {k: v["raw_text"] for k, v in f.items()}
    assert got["lender_name"] == "Ahmed El Mansouri" and got["borrower_name"] == "Yassine Benali"
    assert got["borrower_id"] == "CD789012" and got["borrower_address"] == "45 Av. Hassan II, Rabat"
    assert got["amount"] == "50000.00 MAD" and got["amount_words"] == "Cinquante mille dirhams"
    assert got["interest_rate"] == "0 %" and got["place"] == "Casablanca" and got["signing_date"] == "01/12/2025"
    assert (
        "duration" in na and "monthly_payment" in na and "duration" not in f
    )  # no duration to ask for: it is repaid on 31/12/2026
    r = K.interpret(K.merge_readings({}, f), na)
    assert not [x for x in r["warnings"] if x["code"] == "missing_field" and "duration" in x["message"]]


def test_a_loan_with_a_duration_still_needs_it():
    words = line("Le montant du prêt est de 20 000 MAD ( vingt mille dirhams ) .", y=300) + line(
        "Le taux est de 8,55 % .", y=330
    )
    f, na = C.parse_terms(words, 1000.0, 1400.0)
    assert "duration" not in na


def test_an_iban_printed_without_the_word_iban_is_found():
    words = line("Les échéances sont prévues sur le compte du Prêteur n° MA64 6217 8743 7044 8695 2831 5606 .", y=500)
    f, na = C.parse_terms(words, 1000.0, 1400.0)
    assert f["iban"]["raw_text"].replace(" ", "") == "MA6462178743704486952831" + "5606" and "iban" not in na
    r = K.interpret(K.merge_readings({}, f), na)
    assert r["values"]["iban"] == "MA64621787437044869528315606" and r["checks"]["iban_length_ok"] is True
