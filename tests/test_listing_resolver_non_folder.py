"""Regression test: non-folder queries like git commits skip folder listing."""

from __future__ import annotations

from jarvis.runner import extract_listing_folder_query


def test_git_commit_listing_goal_does_not_resolve_as_folder() -> None:
    assert extract_listing_folder_query("Check project status and list recent git commits") is None
    assert extract_listing_folder_query("show latest logs") is None


def test_explicit_folder_listing_still_resolves() -> None:
    assert extract_listing_folder_query("list clips in drafts") == "drafts"
