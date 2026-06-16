#!/usr/bin/env python3
"""CLI for NIMA image quality scoring.

Usage:
    python cli.py image.jpg
    python cli.py image1.jpg image2.jpg --json
"""
import argparse
import json
import sys
from pathlib import Path

from scorer import NIMAScorer


def main():
    parser = argparse.ArgumentParser(
        description="Score image aesthetic and technical quality using NIMA."
    )
    parser.add_argument("images", nargs="+", help="Image file paths")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    paths = [Path(p) for p in args.images]
    missing = [p for p in paths if not p.exists()]
    if missing:
        for p in missing:
            print(f"Error: file not found: {p}", file=sys.stderr)
        sys.exit(1)

    scorer = NIMAScorer()

    if len(paths) == 1:
        result = scorer.score(paths[0])
        if args.json:
            print(json.dumps({
                "file": str(paths[0]),
                "aesthetic_score": round(result.aesthetic_score, 4),
                "aesthetic_std": round(result.aesthetic_std, 4),
                "technical_score": round(result.technical_score, 4),
                "technical_std": round(result.technical_std, 4),
                "aesthetic_distribution": [round(x, 4) for x in result.aesthetic_distribution],
                "technical_distribution": [round(x, 4) for x in result.technical_distribution],
            }, indent=2))
        else:
            print(f"\n{paths[0].name}")
            print("-" * 40)
            print(result.summary())
    else:
        results = scorer.score_batch(paths)
        if args.json:
            output = []
            for p, r in zip(paths, results):
                output.append({
                    "file": str(p),
                    "aesthetic_score": round(r.aesthetic_score, 4),
                    "aesthetic_std": round(r.aesthetic_std, 4),
                    "technical_score": round(r.technical_score, 4),
                    "technical_std": round(r.technical_std, 4),
                })
            print(json.dumps(output, indent=2))
        else:
            for p, r in zip(paths, results):
                print(f"\n{p.name}")
                print("-" * 40)
                print(r.summary())


if __name__ == "__main__":
    main()
