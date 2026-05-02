from __future__ import annotations

import pytest


def test_mcp_app_importable_when_mcp_installed():
    pytest.importorskip("mcp")
    from valuagent.mcp.app import mcp as app

    assert app.name == "valuagent"
