"""HANCOCK structured records and slide listing.

Structured data (StructuredData.zip) holds clinical_data.json, pathological_data.json
(one record per patient, key `patient_id` as a zero-padded 3-digit string) and
blood_data.json (one row per measurement). Slides are listed from the remote index
written by scripts/build_slide_index.py (outputs/subset/slide_index.csv).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PatientRecord:
    """All structured data for one HANCOCK patient."""

    patient_id: str
    clinical: dict[str, Any] = field(default_factory=dict)
    pathological: dict[str, Any] = field(default_factory=dict)
    blood: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class SlideRef:
    """One slide file: where it lives remotely and where it goes locally."""

    patient_id: str
    kind: str
    archive: str
    member: str
    filename: str
    file_size: int


def normalize_pid(pid: str | int) -> str:
    """HANCOCK ids are zero-padded 3-digit strings ('7' -> '007')."""
    return str(pid).strip().zfill(3)


def _by_pid(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {normalize_pid(r["patient_id"]): {k: v for k, v in r.items() if k != "patient_id"}
            for r in rows}


def load_records(structured_dir: str | Path) -> dict[str, PatientRecord]:
    """Load clinical, pathological and blood data into {patient_id: PatientRecord}."""
    d = Path(structured_dir)
    clinical = _by_pid(json.loads((d / "clinical_data.json").read_text()))
    patho = _by_pid(json.loads((d / "pathological_data.json").read_text()))
    records = {pid: PatientRecord(pid) for pid in sorted(set(clinical) | set(patho))}
    for pid, r in clinical.items():
        records[pid].clinical = r
    for pid, r in patho.items():
        records[pid].pathological = r
    blood_file = d / "blood_data.json"
    if blood_file.exists():
        for row in json.loads(blood_file.read_text()):
            pid = normalize_pid(row["patient_id"])
            records.setdefault(pid, PatientRecord(pid)).blood.append(
                {k: v for k, v in row.items() if k != "patient_id"})
    return records


def load_slide_index(index_csv: str | Path) -> list[SlideRef]:
    """Read the slide index CSV (one row per remote slide)."""
    with Path(index_csv).open() as f:
        return [SlideRef(r["patient_id"], r["kind"], r["archive"], r["member"], r["filename"],
                         int(r["file_size"])) for r in csv.DictReader(f)]


def list_slides(patient_id: str | int, index: list[SlideRef], kind: str | None = None) -> list[SlideRef]:
    """Slides for one patient, optionally filtered by kind ('PrimaryTumor_HE', 'LymphNode_HE')."""
    pid = normalize_pid(patient_id)
    return [s for s in index if s.patient_id == pid and (kind is None or s.kind == kind)]


def local_slide_path(slide: SlideRef, slides_dir: str | Path) -> Path:
    """Where a downloaded slide is stored: <slides_dir>/<kind>/<filename>."""
    return Path(slides_dir) / slide.kind / slide.filename
