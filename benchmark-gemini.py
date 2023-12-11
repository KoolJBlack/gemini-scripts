# Simple script to compile and run Gemini models. Follows the 

import os
from pathlib import Path
from typing import List, Optional
import re
import argparse
from arguments import args, Mode
from config import config, config_paths
from utils import TextFileWriter, print_file_size, run_command

# ============= Gemini =============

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

# ============= Compilation =============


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
    if args.overwrite_compilation or not output_vmfb_path.exists():
        run_command(compile_cpu_command, print_command=args.print_commands)


# ============= Useful Functions =============

def benchmark_android(model_input_path: Path, adb_commands_path: Optional[Path]):
    compile_android_cpu(model_input_path, adb_commands_path)

def compile_android_cpu(model_input_path: Path, adb_commands_path: Optional[Path]):
    """Compile android models."""
    print("=== running compiling android ===")
    # Glob all of the file paths to compile and benchmark under the input root dir.
    mlir_paths = model_input_path.glob("**/*.mlir")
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
                config_paths["local_cpu_vmfb_path"]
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
                "--iree-llvmcpu-target-cpu-features="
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
    model_input_path = None
    if args.mlir_input:
        model_input_path = Path(args.mlir_input)
    else:
        model_input_path = config_paths["input_mlir_folder"]

    if args.mode == Mode.ANDROID:
        benchmark_android(model_input_path, args.adb_commands_path)

    elif args.mode == Mode.LINUX:
       raise RuntimeError("not implemented yet...")


if __name__ == "__main__":
    main(args)
