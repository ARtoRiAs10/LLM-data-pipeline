"""Smoke test: the Streamlit app runs end-to-end (AppTest) without errors."""

import os

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402


def test_dashboard_app_runs_without_exception(monkeypatch):
    monkeypatch.setenv("DASHBOARD_AUTO_REFRESH", "0")  # no infinite rerun loop
    app_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "app.py"
    )
    at = AppTest.from_file(app_path, default_timeout=120).run()
    assert not at.exception
    assert at.title and "Live Dashboard" in at.title[0].value
