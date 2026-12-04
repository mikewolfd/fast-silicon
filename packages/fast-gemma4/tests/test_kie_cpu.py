"""CPU tests pinning the fs-nglf joint-KIE prompt contract."""

from __future__ import annotations

from fast_gemma4 import JOINT_KIE_PREFIX, build_joint_kie_prompt

# The exact template the fs-nglf M5 confirm gate measured (+8.91 pp on 100 CORD receipts).
# A byte change here invalidates those numbers, so any edit needs a new pre-registered gate.
_MEASURED_TEMPLATE = (
    "A dedicated OCR model produced the verbatim transcript of this same image shown below. "
    "Use the image for layout (which value belongs to which label, row, column, subtotal or total) "
    "and copy text and digits exactly from the transcript.\n"
    "OCR transcript:\n<transcript>\n{transcript}\n</transcript>\n\n"
)


def test_joint_kie_prefix_matches_measured_template_cpu() -> None:
    assert JOINT_KIE_PREFIX == _MEASURED_TEMPLATE


def test_build_joint_kie_prompt_composition_cpu() -> None:
    task = "Extract the receipt fields as JSON.\nSchema: {}"
    transcript = "COFFEE 2x 3.50\nTOTAL 7.00"
    joint = build_joint_kie_prompt(task, transcript)
    assert joint == _MEASURED_TEMPLATE.format(transcript=transcript) + task
    # The transcript body must appear verbatim, inside the tags, before the task prompt.
    assert "<transcript>\n" + transcript + "\n</transcript>" in joint
    assert joint.endswith(task)


def test_build_joint_kie_prompt_passthrough_without_transcript_cpu() -> None:
    task = "Extract the receipt fields as JSON."
    assert build_joint_kie_prompt(task, None) == task
    assert build_joint_kie_prompt(task, "") == task
