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


def compile_llvmcpu(
    input_mlir_path: Path,
    output_vmfb_path: Path,
    input_type: str = "stablehlo",
    iree_llvmcpu_target_cpu: Optional[str] = None,
    iree_llvmcpu_target_triple: Optional[str] = None,
    iree_llvmcpu_target_cpu_features: Optional[str] = None,
    additional_flags: Optional[List[str]] = None,
    iree_hal_dump_executable_files_to: Optional[Path] = None,
) -> None:
    """Compile model with options."""

    # Basic compile options
    compile_cpu_command = [
        f"{os.getenv('IREE_BUILD')}/tools/iree-compile",
        f"--iree-input-type={input_type}",
        "--iree-hal-target-backends=llvm-cpu",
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
    if iree_llvmcpu_target_cpu_features:
        compile_cpu_command.append(
            f"--iree-llvmcpu-target-cpu-features={iree_llvmcpu_target_cpu_features}"
        )

    # For debugging and inspection
    compile_cpu_command.extend(
        [
            f"--iree-llvmcpu-link-embedded=false",
            "--iree-vm-emit-polyglot-zip=true",
            "--iree-llvmcpu-debug-symbols=true",
            "--iree-vm-bytecode-module-strip-source-map=false",
        ]
    )

    if iree_hal_dump_executable_files_to:
        compile_cpu_command.extend(
            [
                f"--iree-hal-dump-executable-files-to={iree_hal_dump_executable_files_to}",
            ]
        )

    if additional_flags:
        compile_cpu_command.extend(additional_flags)

    # Input and output files
    compile_cpu_command.extend(
        [
            str(input_mlir_path),
            "-o",
            str(output_vmfb_path),
        ]
    )

    if not args.overwrite_compilation and output_vmfb_path.exists():
        print(f"Skipping compilation. File already exists.")
        return

    run_command(compile_cpu_command, print_command=args.print_commands)
    if not output_vmfb_path.exists():
        raise RuntimeError(f"Failed to compile model: {input_mlir_path}")


# ============= Useful Functions =============


def benchmark_android(model_input_path: Path, adb_commands_path: Optional[Path]):
    """Run a set of android benchmarks from start to finish."""

    # Find all input mlir files.
    mlir_paths = model_input_path.glob("**/*.mlir")
    mlir_paths = [path for path in mlir_paths]
    print(f"Found {len(mlir_paths)} mlir files: {mlir_paths}")

    print("\n===== Running Android Compilation =====\n")
    compiled_vmfb_paths = compile_android_cpu(mlir_paths, adb_commands_path)

    file_writer = None
    if adb_commands_path:
        file_writer = TextFileWriter(Path(adb_commands_path))
        file_writer.make_exec()

    print("\n===== Generating Android Benchmark Commands =====\n")
    for mlir_path, vmfb_path in zip(mlir_paths, compiled_vmfb_paths):
        # Note the file size
        print_file_size(vmfb_path)

        # Print the command for running via adb
        model_name = vmfb_path.name
        run_benchmark_commands = generate_adb_benchmark_command(
            model_name=model_name,
            mlir_path=mlir_path,
            vmfb_file=vmfb_path.name,
        )
        print(run_benchmark_commands)


def compile_android_cpu(
    input_mlir_paths: List[Path], adb_commands_path: Optional[Path]
) -> List[Path]:
    """Compiles list of input mlir files. Returns paths to compiles models matching input list."""
    compiled_vmfb_paths = []
    for mlir_path in input_mlir_paths:
        cpu_variants = config["cpu_variants"]
        print(f"Running compilation for {len(cpu_variants)} cpu_variants.")

        # Empty variant if none are provided
        if not cpu_variants:
            cpu_variants.append({"name": None, "flags": []})

        for variant in cpu_variants:
            print(f"\nProcessing model {mlir_path} with variant: {variant['name']}")

            # Model name based on input mlir file and variant (if provided)
            model_name = mlir_path.stem
            if model_name.startswith("lm."):
                model_name = model_name[3:]
                parent_dir_name = mlir_path.parent.name
                model_name = parent_dir_name + "-" + model_name
            if variant["name"]:
                model_name += "-" + variant["name"]
            vmfb_path = (
                config_paths["local_cpu_vmfb_path"]
                .joinpath(model_name)
                .with_suffix(".vmfb")
            )

            print(f"Compiling android model for cpu: {model_name}")

            # iree_llvmcpu_target_cpu_features = [
            #     "--iree-llvmcpu-target-cpu-features=+dotprod",
            #     "--iree-llvmcpu-target-cpu-features=+dotprod,+i8mm",
            #     "--iree-llvmcpu-target-cpu-features=+dotprod,+fp-armv8,+fullfp16,+fp16fml,+i8mm,+lse",
            #     "--iree-llvmcpu-target-cpu-features=+reserve-x18,+bf16,+crc,+dotprod,+flagm,+fp-armv8,+fullfp16,+fp16fml,+i8mm,+lse,+mte,+pauth,+perfmon,+predres,+spe,+ras,+rcpc,+rdm,+sb,+neon,+ssbs",
            #     "--iree-llvmcpu-target-cpu-features=+reserve-x18,+bf16,+crc,+dotprod,+flagm,+fp-armv8,+fullfp16,+fp16fml,+i8mm,+lse,+mte,+pauth,+perfmon,+predres,+spe,+ras,+rcpc,+rdm,+sb,+neon,+ssbs,+sve,+sve2-bitperm,+sve2",
            # ]
            compile_llvmcpu(
                input_mlir_path=mlir_path,
                output_vmfb_path=vmfb_path,
                iree_llvmcpu_target_triple="aarch64-none-linux-android34",
                iree_llvmcpu_target_cpu_features=config["iree-compile"][
                    "iree_llvmcpu_target_cpu_features"
                ],
            )
            compiled_vmfb_paths.append(vmfb_path)

    return compiled_vmfb_paths


def generate_adb_benchmark_command(
    model_name: str, mlir_path: Path, vmfb_file: str
) -> str:
    """Generates and returns adb commands to run model on phone.
    Returns multiline string of commands.
    """
    taskset = ""
    if config["iree-benchmark-module"]["taskset"]:
        taskset = config["iree-benchmark-module"]["taskset"]
    device_root_dir = Path("/data/local/tmp/android_root")

    benchmark_module_binary_path = device_root_dir.joinpath("iree-benchmark-module")
    android_vmfb_path = config_paths["device_cpu_vmfb_path"].joinpath(vmfb_file)

    inputs = extract_gemini_signature(mlir_path)

    run_benchmark_command = [
        # "IREE_PRESERVE_DYLIB_TEMP_FILES=1",
        f"adb shell {taskset} .{benchmark_module_binary_path}",
        f"--module={android_vmfb_path}",
        "--device=local-task",
        "--function=main",
        "--print_statistics",
    ]
    run_benchmark_command.extend(inputs)

    if config["iree-benchmark-module"]["task_topology_cpu_ids"]:
        run_benchmark_command.append(
            f"--task_topology_cpu_ids={config['iree-benchmark-module']['task_topology_cpu_ids']}"
        )

    # Add ending slash for pretty printing
    run_benchmark_command = list(map(lambda x: x + " \\", run_benchmark_command))
    run_benchmark_command[-1] = run_benchmark_command[-1][:-2]  # Remove the last slash

    commands = [
        f"# --- Run model: {model_name}",
        f"echo Running model: {model_name}",
    ]
    commands.extend(run_benchmark_command)
    commands.append("# ---\n")
    return "\n".join(commands)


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
