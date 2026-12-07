"""Tool 1: return structured HANCOCK data for a patient, grouped and leakage-filtered.

Field groups: demographics, pathology, treatment, blood (or all). Outcome/follow-up fields
(survival, recurrence, progression, metastasis) are never returned. Fields listed in
`excluded_fields` (default: the labels that directly encode the H&E benchmark answers) are
dropped and reported in `withheld_fields` so the omission is visible in traces.
Errors are returned as {"error": ...} dicts, never raised, so the planner can read them.

With `code_wording` (tools.humanize_record_codes, configs/record_codes.yaml) coded values such as
`grading: hpv_association_p16` are shown as `"not reported (recorded as hpv_association_p16)"`. Without it the
output is exactly the original output.
"""

from __future__ import annotations

import time
from typing import Any

from loupe.data.hancock import PatientRecord, normalize_pid
from loupe.tools.calllog import CallLog, json_safe

GROUPS = ("demographics", "pathology", "treatment", "blood")
DEMOGRAPHIC_FIELDS = ["age_at_initial_diagnosis", "sex", "smoking_status", "year_of_initial_diagnosis"]
TREATMENT_FIELDS = ["first_treatment_intent", "first_treatment_modality", "days_to_first_treatment",
                    "adjuvant_treatment_intent", "adjuvant_radiotherapy", "adjuvant_radiotherapy_modality",
                    "adjuvant_systemic_therapy", "adjuvant_systemic_therapy_modality",
                    "adjuvant_radiochemotherapy"]
# Answers of MTBBench Q0 (histologic type) and Q1 (perineural / lymphovascular / vascular invasion).
DEFAULT_EXCLUDED = ("histologic_type", "perineural_invasion_Pn", "lymphovascular_invasion_L",
                    "vascular_invasion_V")


class RecordRetriever:
    """Look up grouped, leakage-filtered patient records."""

    def __init__(self, records: dict[str, PatientRecord],
                 reference_ranges: list[dict[str, Any]] | None = None,
                 excluded_fields: tuple[str, ...] | list[str] = DEFAULT_EXCLUDED,
                 call_log: CallLog | None = None, code_wording: dict[str, dict] | None = None) -> None:
        self.records = records
        self.code_wording = code_wording or {}
        self.ranges = {r["analyte_name"]: r for r in (reference_ranges or [])}
        self.excluded = set(excluded_fields)
        self.log = call_log or CallLog(None)

    def get_patient_record(self, patient_id: str, fields: list[str] | str | None = None) -> dict:
        """Return the requested field groups for one patient (default: all groups)."""
        t0 = time.time()
        out = self._get(patient_id, fields)
        self.log.record("get_patient_record", {"patient_id": patient_id, "fields": fields}, out,
                        time.time() - t0)
        return out

    def _get(self, patient_id: str, fields: list[str] | str | None) -> dict:
        groups = [fields] if isinstance(fields, str) else list(fields or ["all"])
        if "all" in groups:
            groups = list(GROUPS)
        unknown = [g for g in groups if g not in GROUPS]
        if unknown:
            return {"error": f"unknown field group(s) {unknown}; valid: {list(GROUPS) + ['all']}"}
        pid = normalize_pid(patient_id)
        rec = self.records.get(pid)
        if rec is None:
            return {"error": f"patient '{patient_id}' not found"}
        out: dict[str, Any] = {"patient_id": pid}
        withheld: list[str] = []
        for g in groups:
            out[g] = self._group(rec, g, withheld)
        out["withheld_fields"] = sorted(set(withheld))
        return json_safe(out)

    def _group(self, rec: PatientRecord, group: str, withheld: list[str]) -> Any:
        if group == "demographics":
            src, keys = rec.clinical, DEMOGRAPHIC_FIELDS
        elif group == "treatment":
            src, keys = rec.clinical, TREATMENT_FIELDS
        elif group == "pathology":
            src, keys = rec.pathological, list(rec.pathological)
        else:
            return self._blood(rec)
        result = {}
        for k in keys:
            if k in self.excluded:
                withheld.append(k)
            elif k in src:
                v = src[k]
                result[k] = self.code_wording.get(k, {}).get(v, v) if isinstance(v, str) else v
        return result

    def _blood(self, rec: PatientRecord) -> list[dict[str, Any]]:
        """Most recent pre-treatment value per analyte, with a reference-range flag (L/N/H)."""
        sex = rec.clinical.get("sex")
        latest: dict[str, dict] = {}
        for row in rec.blood:
            name = row.get("analyte_name")
            d = row.get("days_before_first_treatment")
            prev = latest.get(name, {}).get("days_before_first_treatment", 1e9)
            if name and (name not in latest or (d is not None and d < prev)):
                latest[name] = row
        out = []
        for name, row in sorted(latest.items()):
            v = row.get("value")
            item = {"analyte": name, "value": round(v, 3) if isinstance(v, float) else v, "unit": row.get("unit"),
                    "days_before_first_treatment": row.get("days_before_first_treatment"),
                    "flag": self._flag(name, row.get("value"), sex)}
            out.append(item)
        return out

    def _flag(self, analyte: str, value: Any, sex: str | None) -> str | None:
        r = self.ranges.get(analyte)
        if r is None or not isinstance(value, int | float) or sex not in ("male", "female"):
            return None
        lo, hi = r.get(f"normal_{sex}_min"), r.get(f"normal_{sex}_max")
        if isinstance(lo, int | float) and value < lo:
            return "L"
        if isinstance(hi, int | float) and value > hi:
            return "H"
        return "N"
