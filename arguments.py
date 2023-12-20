import argparse
from pathlib import Path
import enum


@enum.unique
class Mode(str, enum.Enum):
    LINUX = "linux"
    ANDROID = "android"

    def __str__(self):
        return self.value


def parse_arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Description of argument parser.")
    parser.add_argument(
        "--print_commands",
        action=argparse.BooleanOptionalAction,
        required=False,
        default=True,
    )
    parser.add_argument(
        "--overwrite_compilation",
        action=argparse.BooleanOptionalAction,
        required=False,
        default=False,
        help="Reuses previously compiled artifacts if they exist. Speeds up repeated benchmark runs.",
    )
    parser.add_argument(
        "--mode",
        type=Mode,
        help="platform to compile and run for",
        choices=list(Mode),
        required=False,
        default=Mode.ANDROID,
    )
    parser.add_argument(
        "--mlir_input",
        type=str,
        help="folder that contains mlir files to process",
        required=False,
    )
    parser.add_argument(
        "--adb_commands_path",
        type=str,
        help="path to write android adb commands",
        required=False,
    )
    parser.add_argument(
        "--results_csv_path",
        type=Path,
        help="Path to write results csv",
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
