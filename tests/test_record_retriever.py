"""Record retriever on fixture data (no network)."""

import json
import math
from pathlib import Path

import pytest

from loupe.data.hancock import load_records
from loupe.tools.record_retriever import RecordRetriever

FIX = Path(__file__).parent / "fixtures" / "hancock"


@pytest.fixture
def rr() -> RecordRetriever:
    recs = load_records(FIX)
    recs["001"].pathological["infiltration_depth_in_mm"] = math.nan
    ranges = json.loads((FIX / "blood_data_reference_ranges.json").read_text())
    return RecordRetriever(recs, ranges)


def test_all_groups_and_leakage_filter(rr: RecordRetriever) -> None:
    out = rr.get_patient_record("1")
    assert out["patient_id"] == "001"
    assert set(out) == {"patient_id", "demographics", "pathology", "treatment", "blood", "withheld_fields"}
    assert out["demographics"]["sex"] == "male"
    assert out["pathology"]["primary_tumor_site"] == "Oropharynx"
    assert "histologic_type" not in out["pathology"] and "perineural_invasion_Pn" not in out["pathology"]
    assert out["withheld_fields"] == ["histologic_type", "perineural_invasion_Pn"]
    assert out["pathology"]["infiltration_depth_in_mm"] is None  # NaN -> None
    json.dumps(out)  # JSON-serialisable


def test_blood_flags(rr: RecordRetriever) -> None:
    blood = {b["analyte"]: b for b in rr.get_patient_record("001", "blood")["blood"]}
    assert blood["Hemoglobin"]["flag"] == "L"  # 13.1 < 13.5 (male)
    assert blood["Leukocytes"]["flag"] == "N"


def test_field_filtering(rr: RecordRetriever) -> None:
    out = rr.get_patient_record("002", ["demographics"])
    assert set(out) == {"patient_id", "demographics", "withheld_fields"}
    assert rr.get_patient_record("002", "blood")["blood"] == []


def test_errors_are_dicts(rr: RecordRetriever) -> None:
    assert "not found" in rr.get_patient_record("999")["error"]
    assert "unknown field group" in rr.get_patient_record("001", ["vitals"])["error"]


def test_exclusion_configurable() -> None:
    rr = RecordRetriever(load_records(FIX), excluded_fields=[])
    assert rr.get_patient_record("001", "pathology")["pathology"]["histologic_type"] == "SCC_Basaloid"


def test_humanize_codes_off_is_unchanged_and_on_rewords() -> None:
    import yaml

    from loupe.config import REPO_ROOT

    recs = load_records(FIX)
    recs["001"].pathological["grading"] = "hpv_association_p16"
    recs["002"].pathological["grading"] = "G2"
    plain = RecordRetriever(recs)
    assert plain.get_patient_record("001", "pathology")["pathology"]["grading"] == "hpv_association_p16"
    wording = yaml.safe_load((REPO_ROOT / "configs/record_codes.yaml").read_text())
    rr = RecordRetriever(recs, code_wording=wording)
    path = rr.get_patient_record("001", "pathology")["pathology"]
    assert path["grading"] == "not graded (HPV-positive oropharyngeal carcinoma; recorded as hpv_association_p16)"
    assert rr.get_patient_record("002", "pathology")["pathology"]["grading"] == "G2"  # unlisted values unchanged
    assert path["primary_tumor_site"] == "Oropharynx"
    # every reworded value keeps the raw code
    for field, codes in wording.items():
        for raw, shown in codes.items():
            assert f"recorded as {raw})" in shown, (field, raw)


def test_record_only_uses_routed_wording() -> None:
    from loupe.config import load_config

    a = load_config().raw["agent"]
    assert a["record_only"]["humanize_record_codes"] is True and a["routed"]["humanize_record_codes"] is True


def test_factory_humanize_flag() -> None:
    from loupe.config import load_config
    from loupe.mock_env import mock_config
    from loupe.tools.factory import build_record_retriever

    cfg = mock_config(load_config())
    assert cfg.raw["tools"]["humanize_record_codes"] is False
    assert build_record_retriever(cfg).code_wording == {}
    assert build_record_retriever(cfg, humanize=True).code_wording["grading"]
