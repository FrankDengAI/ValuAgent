from __future__ import annotations

import argparse
import json
import sys

from valuagent.harness.call_graph import get_call_graph_markdown
from valuagent.harness.session import ValuAgentHarness


def main() -> None:
    p = argparse.ArgumentParser(description="ValuAgent debug harness (forward shapes / loss scalars).")
    p.add_argument("--config", type=str, default="configs/experiment/smoke.yaml")
    p.add_argument(
        "--op",
        choices=["shapes", "loss", "summary", "callgraph"],
        default="shapes",
    )
    p.add_argument("--inference", action="store_true", help="Use with --op shapes")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--epoch", type=int, default=0)
    args = p.parse_args()
    if args.op == "callgraph":
        print(get_call_graph_markdown())
        return
    h = ValuAgentHarness.from_experiment_path(args.config, device="cpu", cli_argv=sys.argv[1:])
    if args.op == "summary":
        print(json.dumps(h.merged_config_summary(), indent=2))
        return
    if args.op == "shapes":
        print(json.dumps(h.forward_shapes(inference=args.inference, batch_size=args.batch_size), indent=2))
        return
    if args.op == "loss":
        print(json.dumps(h.loss_breakdown(epoch=args.epoch, batch_size=args.batch_size), indent=2))
        return


if __name__ == "__main__":
    main()
