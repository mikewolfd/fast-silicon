"""Joint image+transcript prompting for schema-constrained KIE (fs-nglf, landed 2026-12-04).

Gemma-4-E2B at 280 soft tokens reads layout well but loses small digits; OvisOCR3-0.8B
transcribes verbatim but is weak at semantic field assignment. Feeding E2B BOTH its image
and the OCR transcript beat image-only E2B by +8.91 pp grounded field F1 on 100 held-out
CORD-v2 receipts (95% CI [+4.7, +13.3], 64W/30L/6T, 100% valid JSON, 0 loops; +10.8 pp on
the 50 receipts never used during discovery). The transcript step costs ~1.49x end-to-end
wall. Dropping the image and sending the transcript alone is a known dead end (-15 pp):
the image must stay in the call for layout grounding.

Usage with any verbatim OCR transcript (e.g. fast_ocr OvisOCR3 output)::

    prompt = build_joint_kie_prompt(task_prompt, transcript)
    engine.generate(prompt, images=[image], json_schema=schema, enable_thinking=False)
"""

from __future__ import annotations

# Pre-registered template, frozen before any eval output was seen. Byte-identical to the
# template the fs-nglf gate measured; tests pin it, so change it only with a new gate.
JOINT_KIE_PREFIX = (
    "A dedicated OCR model produced the verbatim transcript of this same image shown below. "
    "Use the image for layout (which value belongs to which label, row, column, subtotal or total) "
    "and copy text and digits exactly from the transcript.\n"
    "OCR transcript:\n<transcript>\n{transcript}\n</transcript>\n\n"
)


def build_joint_kie_prompt(task_prompt: str, transcript: str | None) -> str:
    """Prepend the joint-KIE transcript prefix to ``task_prompt``.

    With a non-empty ``transcript`` this is the E2B KIE default for dense receipts, tables
    and forms. With ``None`` or an empty transcript the task prompt passes through
    unchanged (plain image-only KIE), so callers can wire an optional transcript source
    without branching.
    """
    if not transcript:
        return task_prompt
    return JOINT_KIE_PREFIX.format(transcript=transcript) + task_prompt


__all__ = ["JOINT_KIE_PREFIX", "build_joint_kie_prompt"]
