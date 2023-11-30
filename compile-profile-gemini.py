#!/usr/bin/env python3

# Simple script to compile and run Gemini models.
# Supports android

import os
import stat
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


def format_command_list(command: List[str]):
    formatted_commands = list(map(lambda x: x + " \\", command))
    formatted_commands[-1] = formatted_commands[-1][:-2]  # Remove the last slash
    formatted_commands = "\n".join(formatted_commands)
    return formatted_commands


def run_command(command: List[str], shell: bool = False):
    """Run command string"""
    formatted_commands = format_command_list(command)
    if PRINT_COMMANDS:
        separator_len = 10
        print("=" * separator_len + "-->")
        print(formatted_commands)
        print("=" * separator_len)
    if not DRY_RUN:
        if shell:
            print(f"formatted_commands type: {type(formatted_commands)}")
            subprocess.run(formatted_commands, shell=True)
        else:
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
    iree_llvmcpu_target_cpu: Optional[str] = None,
    iree_llvmcpu_target_triple: Optional[str] = None,
    iree_llvmcpu_target_cpu_features: Optional[str] = None,
    data_tiling: bool = False,
    microkernels: bool = False,
    iree_llvmcpu_link_embedded: bool = False,
    iree_hal_dump_executable_files_to: Optional[Path] = None,
) -> None:
    link_embedded = "false"
    if iree_llvmcpu_link_embedded:
        link_embedded = "true"

    """Compile model with options."""
    compile_cpu_command = [
        f"{os.getenv('IREE_BUILD')}/tools/iree-compile",
        "--iree-input-type=stablehlo",
        "--iree-hal-target-backends=llvm-cpu",
        f"--iree-llvmcpu-link-embedded={link_embedded}",
        "--iree-vm-emit-polyglot-zip=true",
        "--iree-llvmcpu-debug-symbols=true",
        "--iree-vm-bytecode-module-strip-source-map=false",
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
            ]
        )
    if microkernels:
        compile_cpu_command.extend(
            [
                "--iree-llvmcpu-enable-ukernels=all",
            ]
        )
    if iree_hal_dump_executable_files_to:
        compile_cpu_command.extend(
            [
                f"--iree-hal-dump-executable-files-to={iree_hal_dump_executable_files_to}",
            ]
        )
    compile_cpu_command.extend(
        [
            str(input_mlir_path),
            "-o",
            str(output_vmfb_path),
        ]
    )
    if iree_llvmcpu_target_cpu_features:
        compile_cpu_command.extend(iree_llvmcpu_target_cpu_features)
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
    
    def make_exec(self):
        # Make file exec
        st = os.stat(self.file_path)
        os.chmod(self.file_path, st.st_mode | stat.S_IEXEC)

def print_file_size(file_path: Path):
    file_stats = os.stat(file_path)
    # megabytes = file_stats.st_size / (1024 * 1024)
    gigabytes = file_stats.st_size / (1024 * 1024 * 1024)
    print(f"Size of {file_path.name} -- GigaBytes: {gigabytes}")
    # print(f" -- MegaBytes: {megabytes}")
    # print(f" -- GigaBytes: {gigabytes}")


# ============= Useful Functions =============


def compile_profile_local(root_model_path: Path, show_sudo_benchmark: bool = True):
    print("=== running compiling local Linux ===")
    # Glob all of the file paths to compile and benchmark under the input root dir.
    mlir_paths = root_model_path.glob("**/*.mlir")
    mlir_paths = [path for path in mlir_paths]
    print(f"Found {len(mlir_paths)} mlir files: {mlir_paths}")

    mlir_paths.sort(key=lambda path: path.parent.name)

    for mlir_path in mlir_paths:
        # Compile with 4 variants to test data_tiling and microkernels
        options_combinations = [
            # {"data_tiling": False, "microkernels": False},
            # {"data_tiling": True, "microkernels": False},
            # {"data_tiling": False, "microkernels": True},
            {"data_tiling": True, "microkernels": True},
        ]
        for options in options_combinations:
            data_tiling = options["data_tiling"]
            microkernels = options["microkernels"]

            model_name = mlir_path.stem
            if model_name.startswith("lm."):
                model_name = model_name[3:]
            if data_tiling:
                model_name += "-data_tiling"
            if microkernels:
                model_name += "-microkernels"

            parent_dir_name = mlir_path.parent.name
            vmfb_path = (
                iree_tmp_path.joinpath(
                    "gemini",
                    "vmfb",
                )
                .joinpath(parent_dir_name + "-" + model_name)
                .with_suffix(".vmfb")
            )

            print(f"\nProcessing model: {parent_dir_name} : {model_name}")

            print(f"Running compilation on {mlir_path}")
            compile_model(
                input_mlir_path=mlir_path,
                output_vmfb_path=vmfb_path,
                iree_llvmcpu_target_cpu="znver2",
                iree_llvmcpu_target_triple="x86_64-unknown-linux-gnu",
                iree_hal_dump_executable_files_to=Path("/tmp/iree-benchmarks"),
            )

            # Extract the run argument inputs from the mlir file
            # Cheat by assuming the second line of the mlir file is always func.func.
            inputs = extract_gemini_signature(mlir_path)

            print(f"Running benchmark-module on {vmfb_path}")
            run_benchmark_command = [
                "IREE_PRESERVE_DYLIB_TEMP_FILES=/tmp/dylib",
                f"{os.getenv('IREE_BUILD')}/tools/iree-benchmark-module",
                f"--module={vmfb_path}",
                "--device=local-task",
                "--function=main",
                "--print_statistics",
            ]
            run_benchmark_command.extend(inputs)
            run_command(run_benchmark_command, shell=True)
            if show_sudo_benchmark:
                run_benchmark_command.insert(0, 'sudo sh -c "ulimit -n 50000 &&')
                run_benchmark_command[-1] += ' "'
                formatted_commands = format_command_list(run_benchmark_command)
                separator_len = 10
                print(
                    "=" * separator_len + "sudo_benchmark" + "=" * separator_len + "-->"
                )
                print(formatted_commands)
                print("=" * separator_len)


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
        # Compile with 4 variants to test data_tiling and microkernels
        options_combinations = [
            {"data_tiling": False, "microkernels": False},
            {"data_tiling": True, "microkernels": False},
            {"data_tiling": False, "microkernels": True},
            {"data_tiling": True, "microkernels": True},
        ]
        for options in options_combinations:
            data_tiling = options["data_tiling"]
            microkernels = options["microkernels"]

            model_name = mlir_path.stem
            if model_name.startswith("lm."):
                model_name = model_name[3:]
            if data_tiling:
                model_name += "-data_tiling"
            if microkernels:
                model_name += "-microkernels"

            parent_dir_name = mlir_path.parent.name
            vmfb_path = (
                iree_tmp_path.joinpath("android_root", "models", "llvm-cpu")
                .joinpath(parent_dir_name + "-" + model_name)
                .with_suffix(".vmfb")
            )
            # ).joinpath(parent_dir_name + "-" + mlir_path.with_suffix(".vmfb").name[3:])
            print(f"\nProcessing android model: {parent_dir_name} : {model_name}")

            print(f"Running compilation on {mlir_path}")

            iree_llvmcpu_target_cpu_features = [
                # "--iree-llvmcpu-target-cpu-features=+dotprod",
                # "--iree-llvmcpu-target-cpu-features=+dotprod,+i8mm",
                # "--iree-llvmcpu-target-cpu-features=+dotprod,+fp-armv8,+fullfp16,+fp16fml,+i8mm,+lse",
                # "--iree-llvmcpu-target-cpu-features=+reserve-x18,+bf16,+crc,+dotprod,+flagm,+fp-armv8,+fullfp16,+fp16fml,+i8mm,+lse,+mte,+pauth,+perfmon,+predres,+spe,+ras,+rcpc,+rdm,+sb,+neon,+ssbs",
                # "--iree-llvmcpu-target-cpu-features=+reserve-x18,+bf16,+crc,+dotprod,+flagm,+fp-armv8,+fullfp16,+fp16fml,+i8mm,+lse,+mte,+pauth,+perfmon,+predres,+spe,+ras,+rcpc,+rdm,+sb,+neon,+ssbs,+sve,+sve2-bitperm,+sve2",
                # Diego Features
                "--iree-llvmcpu-target-cpu-features=+v9a,+fullfp16,fp-armv8,+neon,+aes,+sha2,+crc,+lse,+rdm,+complxnum,+rcpc,+sha3,+sm4,+dotprod,+fp16fml,+dit,+flagm,+ssbs,+sb,+sve2-aes,+sve2-bitperm,+sve2-sha3,+sve2-sm4,+altnzcv,+fptoint,+bf16,+i8mm,+bti"
            ]
            compile_model(
                input_mlir_path=mlir_path,
                output_vmfb_path=vmfb_path,
                # iree_llvmcpu_target_cpu="cortex-a715",
                iree_llvmcpu_target_triple="aarch64-none-linux-android34",
                iree_llvmcpu_target_cpu_features=iree_llvmcpu_target_cpu_features,
                data_tiling=data_tiling,
                microkernels=microkernels,
            )

            # Note the file size
            print_file_size(vmfb_path)

            # Print the command for running via adb
            generate_adb_benchmark_command(
                mlir_path=mlir_path,
                parent_dir_name=parent_dir_name,
                vmfb_file=vmfb_path.name,
                model_name=model_name,
                file_writer=file_writer,
            )


def generate_adb_benchmark_command(
    mlir_path: Path,
    parent_dir_name: str,
    vmfb_file: str,
    model_name: str,
    file_writer: Optional[TextFileWriter],
):
    """Prints adb command to benchmark model."""
    taskset = "taskset -a 1f0"
    pixel_8_pro_task_topology_cpu_ids = "--task_topology_cpu_ids=0,1,2,3,4"
    device_root_dir = Path("/data/local/tmp/android_root")
    benchmark_module_binary_path = device_root_dir.joinpath("iree-benchmark-module")
    android_vmfb_path = device_root_dir.joinpath("models", "llvm-cpu", vmfb_file)

    inputs = extract_gemini_signature(mlir_path)
    run_benchmark_command = [
        # "IREE_PRESERVE_DYLIB_TEMP_FILES=1",
        f"adb shell {taskset} .{benchmark_module_binary_path}",
        # f"adb shell .{benchmark_module_binary_path}",
        f"--module={android_vmfb_path}",
        "--device=local-task",
        "--function=main",
        "--print_statistics",
    ]
    run_benchmark_command.extend(inputs)
    # run_benchmark_command.extend(
    #     [f"{pixel_8_pro_task_topology_cpu_ids}", "--dump_task_topologies"]
    # )
    # Add ending slash for pretty printing
    run_benchmark_command = list(map(lambda x: x + " \\", run_benchmark_command))
    run_benchmark_command[-1] = run_benchmark_command[-1][:-2]  # Remove the last slash
    print(f"*** Command to run {mlir_path} on android:")
    print("\n".join(run_benchmark_command))
    print("***")
    if file_writer:
        file_writer.write_line(f"# --- Run model: {model_name}")
        file_writer.write_line(f"echo Running model: {parent_dir_name} - {model_name}")
        file_writer.write_lines(run_benchmark_command)
        file_writer.write_line("# ---\n")
    file_writer.make_exec()


# ============= Main =============


def main(args: argparse.ArgumentParser):
    global PRINT_COMMANDS, DRY_RUN, OVERWRITE_COMPILATION
    PRINT_COMMANDS = args.print_commands
    DRY_RUN = args.dry_run
    OVERWRITE_COMPILATION = args.overwrite_compilation

    root_model_path = None
    if args.mlir_input:
        root_model_path = Path(args.mlir_input)
        if not root_model_path.is_absolute():
            root_model_path = iree_data_path.joinpath(args.mlir_input)

    # For debugging
    # print("--globals:")
    # print(globals())
    # print("--locals:")
    # print(locals())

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
        default=False,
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
    # parser.add_argument(
    #     "--benchmark_sudo",
    #     action=argparse.BooleanOptionalAction,
    #     required=False,
    #     default=False,
    # )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_arguments())
