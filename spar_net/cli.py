"""Small command-line utilities for inspecting the public release."""

from __future__ import annotations

import argparse
import json

from .ablation import ABLATION_VARIANTS
from .config import MODEL_NAME, SPARConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="SPAR-Net utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("describe")
    subparsers.add_parser("list-ablations")
    args = parser.parse_args()

    if args.command == "describe":
        payload = {
            "model": MODEL_NAME,
            "modules": [
                "Scribble-Anchored Anisotropic Semantic Region",
                "Uncertainty-Aware Cross-Slice Propagation",
                "Multi-Class Boundary Negotiation",
            ],
            "default_config": SPARConfig().__dict__,
        }
        print(json.dumps(payload, indent=2))
    else:
        for variant in ABLATION_VARIANTS:
            print(variant.name)


if __name__ == "__main__":
    main()
