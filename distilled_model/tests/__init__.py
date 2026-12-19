"""Test suite marker.

Run this fork from its own project root (``cd distilled_model``) so its
``stateroute`` package resolves locally. Mutating the process-wide import path
from this package initializer made a combined repository test run silently
resolve ``stateroute`` to the distilled fork instead of the shared model.
"""
