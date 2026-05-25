from __future__ import annotations

from fd6.inject.template_guidance import (
    format_missing_primitive_bundle_message,
    recommended_forza_template_session_note,
    recommended_forza_template_summary,
)


def test_recommended_forza_template_summary_is_specific() -> None:
    assert recommended_forza_template_summary() == "Recommended reusable template: 498 squares + 1 triangle + 1 circle."


def test_recommended_forza_template_session_note_mentions_session_warmup() -> None:
    note = recommended_forza_template_session_note()

    assert "498 squares + 1 triangle + 1 circle" in note
    assert "each Forza launch" in note
    assert "triangle" in note
    assert "ellipse primitive families" in note


def test_format_missing_primitive_bundle_message_includes_missing_families_and_guidance() -> None:
    message = format_missing_primitive_bundle_message(["triangle", "ellipse"])

    assert "ellipse, triangle" in message
    assert "498 squares + 1 triangle + 1 circle" in message
    assert "Then retry the injection." in message
