from __future__ import annotations

from valuagent.mcp.app import mcp


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
