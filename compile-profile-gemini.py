#!/usr/bin/env python3

# Simple script to compile and run Gemini models.
# Supports android

import os
from pathlib import Path
import subprocess
from typing import List, Optional
import re
import argparse
import enum

PRINT_COMMANDS = None
DRY_RUN = None
OVERWRITE_COMPILATION = None

iree_data_path = Path(os.getenv("IREE_DATA"))
iree_tmp_path = Path(os.getenv("IREE_TMP"))


# ============= Utils =============


def run_command(command: List[str]):
    """Run command string"""
    if PRINT_COMMANDS:
        print("\n".join(command))
    if not DRY_RUN:
        subprocess.run(command)
    else:
        print(f"Not running command |{command[0]}...| due to DRY_RUN")


def extract_gemini_signature(mlir_path: Path) -> List[str]:
    """Opens a Gemini model and returns input args as list of strings."""

    def extract_signature(function_line: str) -> List[str]:
        inputs = []
        signature = function_line.split("->")[0]
        specs = re.findall(r"tensor\<[0-9a-z]*\>", signature)
        for spec in specs:
            shape = spec[len("tensor<") : -1]
            if "x" not in shape:
                shape = "x" + shape
            # print(f"  --input={shape}=0 \\")
            inputs.append(f"--input={shape}=0")
        return inputs

    with open(mlir_path) as f:
        f.readline()  # Throw away first line
        func_def = f.readline()
        return extract_signature(func_def)


def compile_model(
    input_mlir_path: Path,
    output_vmfb_path: Path,
    iree_llvmcpu_target_cpu: Optional[str],
    iree_llvmcpu_target_triple: Optional[str],
    data_tiling: bool = False,
    microkernels: bool = False,
) -> None:
    """Compile model with options."""
    compile_cpu_command = [
        f"{os.getenv('IREE_BUILD')}/tools/iree-compile",
        "--iree-input-type=stablehlo",
        "--iree-hal-target-backends=llvm-cpu",
        "--iree-llvmcpu-link-embedded=true",
        "--iree-vm-emit-polyglot-zip=false",
        "--iree-llvmcpu-debug-symbols=false",
        "--iree-vm-bytecode-module-strip-source-map=true",
        "--mlir-print-debuginfo",
    ]
    if iree_llvmcpu_target_cpu:
        compile_cpu_command.append(
            f"--iree-llvmcpu-target-cpu={iree_llvmcpu_target_cpu}"
        )
    if iree_llvmcpu_target_triple:
        compile_cpu_command.append(
            f"--iree-llvmcpu-target-triple={iree_llvmcpu_target_triple}"
        )
    if data_tiling:
        compile_cpu_command.extend(
            [
                "--iree-opt-data-tiling",
                # "--iree-llvmcpu-target-cpu-features=+dotprod",
                # "--iree-llvmcpu-target-cpu-features=+dotprod,+i8mm",
            ]
        )
    if microkernels:
        compile_cpu_command.extend(
            [
                "--iree-llvmcpu-enable-microkernels",
            ]
        )
    compile_cpu_command.extend(
        [
            str(input_mlir_path),
            "-o",
            str(output_vmfb_path),
        ]
    )
    if OVERWRITE_COMPILATION or not output_vmfb_path.exists():
        run_command(compile_cpu_command)


class TextFileWriter:
    def __init__(self, file_path: Path, clear_on_start: bool = True):
        self.file_path = file_path
        if clear_on_start and self.file_path.exists():
            file_path.unlink()

    def write_lines(self, lines: List[str]):
        with open(self.file_path, "a+t") as f:
            for line in lines:
                f.write(line + "\n")

    def write_line(self, line: str):
        with open(self.file_path, "a+t") as f:
            f.write(line + "\n")


# ============= Useful Functions =============


def compile_profile_local(root_model_path: Path):
    print("=== running compiling local Linux ===")
    # Glob all of the file paths to compile and benchmark under the input root dir.
    mlir_paths = root_model_path.glob("**/*.mlir")
    mlir_paths = [path for path in mlir_paths]
    print(f"Found {len(mlir_paths)} mlir files: {mlir_paths}")

    mlir_paths.sort(key=lambda path: path.parent.name)

    for mlir_path in mlir_paths:
        model_name = mlir_path.stem
        parent_dir_name = mlir_path.parent.name
        compiled_model_path = Path.cwd().joinpath(
            "vmfb", mlir_path.with_suffix(".vmfb").name
        )
        print(f"\nProcessing model: {parent_dir_name} : {model_name}")

        print(f"Running compilation on {mlir_path}")
        compile_model(
            input_mlir_path=mlir_path,
            output_vmfb_path=compiled_model_path,
            iree_llvmcpu_target_cpu="znver2",
            iree_llvmcpu_target_triple="x86_64-unknown-linux-gnu",
        )

        # Extract the run argument inputs from the mlir file
        # Cheat by assuming the second line of the mlir file is always func.func.
        inputs = extract_gemini_signature(mlir_path)

        print(f"Running benchmark-module on {compiled_model_path}")
        run_benchmark_command = [
            f"{os.getenv('IREE_BUILD')}/tools/iree-benchmark-module",
            f"--module={compiled_model_path}",
            "--device=local-task",
            "--function=main",
            "--print_statistics",
        ]
        run_benchmark_command.extend(inputs)
        run_command(run_benchmark_command)


def compile_android(root_model_path: Path, adb_commands_path: Optional[Path]):
    print("=== running compiling android ===")
    # Glob all of the file paths to compile and benchmark under the input root dir.
    mlir_paths = root_model_path.glob("**/*.mlir")
    mlir_paths = [path for path in mlir_paths]
    print(f"Found {len(mlir_paths)} mlir files: {mlir_paths}")

    file_writer = None
    if adb_commands_path:
        file_writer = TextFileWriter(Path(adb_commands_path))

    for mlir_path in mlir_paths:
        model_name = mlir_path.stem
        parent_dir_name = mlir_path.parent.name
        vmfb_path = iree_tmp_path.joinpath(
            "android_root", "models", "llvm-cpu"
        ).joinpath(parent_dir_name + "-" + mlir_path.with_suffix(".vmfb").name[3:])
        print(f"\nProcessing android model: {parent_dir_name} : {model_name}")

        print(f"Running compilation on {mlir_path}")
        compile_model(
            input_mlir_path=mlir_path,
            output_vmfb_path=vmfb_path,
            iree_llvmcpu_target_cpu="cortex-a715",
            iree_llvmcpu_target_triple="aarch64-none-linux-android29",
        )

        # Print the command for running via adb
        generate_adb_benchmark_command(
            mlir_path=mlir_path,
            vmfb_file=vmfb_path.name,
            model_name=model_name,
            file_writer=file_writer,
        )


def generate_adb_benchmark_command(
    mlir_path: Path,
    vmfb_file: str,
    model_name: str,
    file_writer: Optional[TextFileWriter],
):
    """Prints adb command to benchmark model."""
    taskset = "taskset -a 1e0"
    device_root_dir = Path("/data/local/tmp/android_root")
    benchmark_module_binary_path = device_root_dir.joinpath("iree-benchmark-module")
    android_vmfb_path = device_root_dir.joinpath("models", "llvm-cpu", vmfb_file)

    inputs = extract_gemini_signature(mlir_path)
    run_benchmark_command = [
        f"adb shell {taskset} .{benchmark_module_binary_path}",
        f"--module={android_vmfb_path}",
        "--device=local-task",
        "--function=main",
        "--print_statistics",
    ]
    run_benchmark_command.extend(inputs)
    # Add ending slash for pretty printing
    run_benchmark_command = list(map(lambda x: x + " \\", run_benchmark_command))
    print(f"*** Command to run {mlir_path} on android:")
    print("\n".join(run_benchmark_command)[:-2])  # Remove the last slash
    print("***")
    if file_writer:
        file_writer.write_line(f"# --- Run model: {model_name}")
        file_writer.write_lines(run_benchmark_command)
        file_writer.write_line("# ---\n")


# ============= Main =============


def main(args: argparse.ArgumentParser):
    global PRINT_COMMANDS, DRY_RUN, OVERWRITE_COMPILATION
    PRINT_COMMANDS = args.print_commands
    DRY_RUN = args.dry_run
    OVERWRITE_COMPILATION = args.overwrite_compilation

    root_model_path = None
    if args.mlir_input:
        root_model_path = Path(args.mlir_input)

    # For debugging
    print("--globals:")
    # print("\n".join(globals()))
    print(globals())
    print("--locals:")
    # print("\n".join(locals()))
    print(locals())

    if args.mode == Mode.ANDROID:
        if not root_model_path:
            root_model_path = iree_data_path.joinpath("android_models")
        compile_android(root_model_path, args.adb_commands_path)
    elif args.mode == Mode.LINUX:
        if not root_model_path:
            root_model_path = iree_data_path.joinpath("linux_models")
        compile_profile_local(root_model_path)


@enum.unique
class Mode(str, enum.Enum):
    LINUX = "linux"
    ANDROID = "android"

    def __str__(self):
        return self.value


def parse_arguments():
    parser = argparse.ArgumentParser(description="Description of argument parser.")
    parser.add_argument(
        "--print_commands",
        action=argparse.BooleanOptionalAction,
        required=False,
        default=True,
    )
    parser.add_argument(
        "--dry_run",
        action=argparse.BooleanOptionalAction,
        required=False,
        default=False,
    )
    parser.add_argument(
        "--overwrite_compilation",
        action=argparse.BooleanOptionalAction,
        required=False,
        default=True,
    )
    parser.add_argument(
        "--mode",
        type=Mode,
        help="platform to compile and run for",
        choices=list(Mode),
        required=True,
        default=Mode.LINUX,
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
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_arguments())
