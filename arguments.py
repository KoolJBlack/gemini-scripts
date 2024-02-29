import argparse
from enum import Enum
from pathlib import Path


class BenchmarkMode(str, Enum):
    BENCHMARK = "benchmark"
    VALIDATE = "validate"


class BenchmarkArgumentType(str, Enum):
    LITERAL = "literal"
    FILE = "file"


def parse_arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmark_gemini",
        description="Python script for benchmarking and validating gemini on mobile.",
    )
    parser.add_argument(
        "--benchmark_mode",
        type=BenchmarkMode,
        choices=list(BenchmarkMode),
        default=BenchmarkMode.BENCHMARK,
        help="Specifies mode: benchmarking or validation.",
        required=False,
    )
    parser.add_argument(
        "--benchmark_argument_type",
        type=BenchmarkArgumentType,
        choices=list(BenchmarkArgumentType),
        default=BenchmarkArgumentType.LITERAL,
        help="Selects method for deriving benchmark arguments",
        required=False,
    )
    parser.add_argument(
        "--print_exec_commands",
        action=argparse.BooleanOptionalAction,
        required=False,
        default=True,
        help="Prints commands executed by script to shell.",
    )
    parser.add_argument(
        "--overwrite_compilation",
        action=argparse.BooleanOptionalAction,
        required=False,
        default=False,
        help="When false, reuses previously compiled artifacts if they exist. Speeds up repeated benchmark runs.",
    )
    parser.add_argument(
        "--mlir_input",
        type=str,
        required=False,
        help="Folder that contains mlir files to process. Will default to config if not provided.",
    )
    parser.add_argument(
        "--adb_commands_path",
        type=str,
        help="When provided, outputs a script of adb commands to run benchmarks synced to device. Use to bypass script for repeated runs.",
        required=False,
    )
    parser.add_argument(
        "--results_csv_path",
        type=Path,
        help="Path to write benchmark results csv.",
        required=False,
    )
    parser.add_argument(
        "--iree_config_path",
        type=Path,
        help="Path to iree config. Will be used instead of default when provided.",
        required=False,
    )
    parser.add_argument(
        "--system_config_path",
        type=Path,
        help="Path to system config. Will be used instead of default when provided.",
        required=False,
    )
    return parser.parse_args()


"""Parsed arguments for program."""
args = parse_arguments()

# Force argument type to file for validating models.
if args.benchmark_mode == BenchmarkMode.VALIDATE:
    args.benchmark_argument_type = BenchmarkArgumentType.FILE
