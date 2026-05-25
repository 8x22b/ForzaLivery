from __future__ import annotations

from collections.abc import Sequence


_TEMPLATE_SUMMARY = "Recommended reusable template: 498 squares + 1 triangle + 1 circle."


def recommended_forza_template_summary() -> str:
    return _TEMPLATE_SUMMARY


def recommended_forza_template_session_note() -> str:
    return (
        f"{_TEMPLATE_SUMMARY} Open it once after each Forza launch so FD6 can cache "
        "the square, triangle, and ellipse primitive families for that session."
    )


def format_missing_primitive_bundle_message(missing_families: Sequence[str]) -> str:
    missing = ", ".join(sorted(set(missing_families)))
    return (
        "The current vinyl group does not contain all required primitive references "
        f"for this import: {missing}. {recommended_forza_template_session_note()} "
        "Then retry the injection."
    )
