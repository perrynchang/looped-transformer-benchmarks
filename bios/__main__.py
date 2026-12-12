"""Run with python3 -m bios generate ... or python3 -m bios validate ..."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .dataset import Config, build_dataset
from .manipulation import ManipulationConfig, build_manipulation
from .manipulation_validate import validate_manipulation
from .validate import validate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and validate the project's synthetic biographies")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Create a new dataset directory; refuses overwrite")
    generate.add_argument("--config", type=Path, help="JSON configuration (otherwise use pilot defaults)")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--num-people", type=int, help="Override population size")
    generate.add_argument("--seed", type=int, help="Override dataset seed")
    validate = commands.add_parser("validate", help="Check all files, splits, facts, and spans")
    validate.add_argument("data_directory", type=Path)
    manipulate = commands.add_parser("generate-manipulation", help="Derive classification/comparison data from existing BIO facts")
    manipulate.add_argument("--source", type=Path, required=True)
    manipulate.add_argument("--output", type=Path, required=True)
    manipulate.add_argument("--config", type=Path)
    check_manipulation = commands.add_parser("validate-manipulation", help="Check manipulation facts, answers, formats and splits")
    check_manipulation.add_argument("data_directory", type=Path)
    tokenize = commands.add_parser("tokenize", help="Tokenize BIO and QA with standard GPT-2 IDs")
    tokenize.add_argument("--bio-source", type=Path, required=True)
    tokenize.add_argument("--manipulation-source", type=Path, required=True)
    tokenize.add_argument("--output", type=Path, required=True)
    tokenize.add_argument("--tokenizer-file", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "generate":
            values = json.loads(args.config.read_text(encoding="utf-8")) if args.config else asdict(Config())
            for key in ("num_people", "seed"):
                if getattr(args, key) is not None:
                    values[key] = getattr(args, key)
            config = Config.from_dict(values)
            print(f"Generating {config.num_people:,} people in {args.output} ...", flush=True)
            result = build_dataset(config, args.output)
        elif args.command == "validate":
            result = validate_dataset(args.data_directory)
        elif args.command == "generate-manipulation":
            values = json.loads(args.config.read_text(encoding="utf-8")) if args.config else asdict(ManipulationConfig())
            config = ManipulationConfig.from_dict(values)
            print(f"Generating manipulation tasks from {args.source} in {args.output} ...", flush=True)
            result = build_manipulation(args.source, config, args.output)
        elif args.command == "tokenize":
            from .tokenization import build_tokenized
            result = build_tokenized(args.bio_source, args.manipulation_source, args.output, args.tokenizer_file)
        else:
            result = validate_manipulation(args.data_directory)
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
