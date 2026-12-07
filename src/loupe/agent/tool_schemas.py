"""Gemini function declarations for the planner's tools.

Format: google-genai FunctionDeclaration dicts with an OpenAPI-style `parameters` object
(the format verified against the live API). `submit_answer` restricts `answer` to the
current question's option letters via an enum. With use_localizer=False, `get_crop` is
omitted, so the planner can only analyze the thumbnail.
"""

from __future__ import annotations

RECORD = {
    "name": "get_patient_record",
    "description": (
        "Retrieve structured clinical data for the patient: demographics, pathology report fields (site, "
        "pT/pN stage, grade, p16, margins, lymph nodes), treatment, and pre-treatment blood values flagged "
        "L/N/H. Fields that would directly reveal the answer are withheld (listed in withheld_fields). "
        "Use it for clinical context; it does not replace examining the slide."),
    "parameters": {
        "type": "object",
        "properties": {
            "patient_id": {"type": "string", "description": "The patient id given in the task."},
            "fields": {"type": "array", "description": "Field groups to return (default all).",
                       "items": {"type": "string", "enum": ["demographics", "pathology", "treatment", "blood", "all"]}},
        },
        "required": ["patient_id"],
    },
}

OPEN_SLIDE = {
    "name": "open_slide",
    "description": (
        "Open the patient's H&E whole-slide image. Returns its size, native magnification and an 8x8 grid "
        "(cells A1..H8; rows A-H top to bottom, columns 1-8 left to right) with the cells that contain "
        "tissue and their tissue fraction. Call this first. Afterwards the image id 'thumbnail' (the whole "
        "slide at very low magnification) can be passed to analyze_image."),
    "parameters": {
        "type": "object",
        "properties": {"slide_id": {"type": "string", "description": "The slide id given in the task."}},
        "required": ["slide_id"],
    },
}

GET_CROP = {
    "name": "get_crop",
    "description": (
        "Zoom into one grid cell and register the view as an image for analyze_image (returns its image id). "
        "Without magnification: the whole cell at low power (~5x), good for architecture and locating tumor. "
        "magnification=10: 0.9 mm field (architecture, tumor-stroma interface, nerves and vessels near tumor). "
        "magnification=20: 0.45 mm field (cell morphology, keratinization, tumor in or around nerves/vessels). "
        "magnification=40: 0.22 mm field (nuclear detail). Only cells listed as tissue cells are useful; the "
        "field is centred on the tissue inside the cell."),
    "parameters": {
        "type": "object",
        "properties": {
            "slide_id": {"type": "string"},
            "cell_id": {"type": "string", "description": "Grid cell such as 'C4'."},
            "magnification": {"type": "number", "description": "Optional: 5, 10, 20 or 40."},
        },
        "required": ["slide_id", "cell_id"],
    },
}

ANALYZE = {
    "name": "analyze_image",
    "description": (
        "Ask the pathology vision model (MedGemma) one specific question about one registered image "
        "('thumbnail' or an image id returned by get_crop). Returns a short text answer. Ask focused visual "
        "questions (e.g. 'Are there keratin pearls?', 'Is tumor present inside or around a nerve?'), one "
        "finding at a time. The model can be wrong; corroborate important findings in more than one image."),
    "parameters": {
        "type": "object",
        "properties": {
            "image_id": {"type": "string", "description": "'thumbnail' or an image id from get_crop."},
            "question": {"type": "string"},
        },
        "required": ["image_id", "question"],
    },
}


CLASSIFY_CROP = {
    "name": "classify_crop",
    "description": (
        "Score one registered image ('thumbnail' or an image id from get_crop) against 2-8 explicit candidate "
        "descriptions with CONCH, a pathology image-text model. Returns a probability per candidate (they sum "
        "to 1) and the top candidate. It forces a choice between the alternatives you give; it does not explain. "
        "Write candidates as short histology descriptions, e.g. ['tumor cells invading a nerve', 'a nerve without "
        "tumor', 'tumor without nerves', 'normal stroma']."),
    "parameters": {
        "type": "object",
        "properties": {
            "image_id": {"type": "string", "description": "'thumbnail' or an image id from get_crop."},
            "candidates": {"type": "array", "items": {"type": "string"},
                           "description": "2 to 8 distinct candidate descriptions."},
        },
        "required": ["image_id", "candidates"],
    },
}


SCREEN_SLIDE = {
    "name": "screen_slide",
    "description": (
        "Screen the whole slide for one finding with CONCH, a pathology image-text model, using fixed (frozen) "
        "class descriptions: the top-8 tissue cells are cropped and scored. finding='histologic_type' scores each "
        "answer option and returns per-option scores and the top option; an invasion finding returns P(present) per "
        "crop, an aggregated score and a present/absent decision. Both return the 3 most relevant crops (image ids "
        "usable with inspect)."),
    "parameters": {
        "type": "object",
        "properties": {
            "finding": {"type": "string", "enum": ["histologic_type", "perineural", "vascular", "lymphovascular"]},
        },
        "required": ["finding"],
    },
}


INSPECT = {
    "name": "inspect",
    "description": (
        "Zoom into one grid cell and ask the pathology vision model one question about it, in a single call. "
        "Returns the image id, the effective magnification, the model's short description and a verdict "
        "(present / absent / undetermined / unparsed) read from its final line. With finding (perineural, vascular "
        "or lymphovascular) the model is instead asked two fixed questions with opposite wording, and the verdict is "
        "present or absent only if both answers agree. cell_id='thumbnail' asks about the whole-slide thumbnail."),
    "parameters": {
        "type": "object",
        "properties": {
            "cell_id": {"type": "string", "description": "Grid cell such as 'C4', or 'thumbnail'."},
            "magnification": {"type": "number", "description": "5, 10, 20 or 40 (ignored for 'thumbnail')."},
            "question": {"type": "string", "description": "One focused visual question."},
            "finding": {"type": "string", "enum": ["perineural", "vascular", "lymphovascular"],
                        "description": "Optional: run the two-wording check for this invasion type."},
        },
        "required": ["cell_id", "magnification", "question"],
    },
}


def submit_answer(option_letters: list[str]) -> dict:
    """Final-answer declaration restricted to this question's option letters."""
    return {
        "name": "submit_answer",
        "description": "Submit the final answer exactly once, with the evidence it is based on.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {"type": "string", "enum": list(option_letters),
                           "description": "The letter of the single best option."},
                "evidence": {"type": "array", "items": {"type": "string"},
                             "description": "Short items, each citing an image id (e.g. 'C4_20x_896: ...') "
                                            "or a record field, that support the answer."},
                "rationale": {"type": "string", "description": "One or two sentences."},
            },
            "required": ["answer", "evidence"],
        },
    }


def declarations(option_letters: list[str], use_localizer: bool = True, use_conch: bool = False) -> list[dict]:
    """All tool declarations for one question and agent variant (classify_crop only if use_conch)."""
    tools = [RECORD, OPEN_SLIDE] + ([GET_CROP] if use_localizer else []) + [ANALYZE]
    tools += [CLASSIFY_CROP] if use_conch else []
    return tools + [submit_answer(option_letters)]


def tool_names(use_localizer: bool = True, use_conch: bool = False) -> list[str]:
    """Names of the investigation tools (excluding submit_answer) for a variant."""
    return [t["name"] for t in declarations(["A"], use_localizer, use_conch)][:-1]
