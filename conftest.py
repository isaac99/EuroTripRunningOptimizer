"""Repo-root pytest config: make `app` importable and tests CWD-independent.

Tests are intended to run from the repo root (so api.py/optimize.py relative
paths like ``gpx/`` and ``backend/data/out`` resolve), e.g.::

    .venv/bin/python -m pytest

`backend/` is put on sys.path so ``import app.<module>`` works regardless of CWD,
matching the ``sys.path.insert`` shim the individual test files also carry.
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.join(REPO_ROOT, "backend")
for p in (BACKEND, os.path.join(BACKEND, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)
