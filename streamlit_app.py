"""Streamlit Cloud entrypoint (repo root) — shim to the pipeline dashboard.

Streamlit Cloud's scanner looks for streamlit_app.py at the repo root;
the actual dashboard lives in llm-data-pipeline/dashboard/app.py.
Set DEMO_MODE=true (secret/env) for sample-data display without a backend.
"""
import os
import runpy

_target = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "llm-data-pipeline", "dashboard", "app.py",
)
runpy.run_path(_target, run_name="__main__")
