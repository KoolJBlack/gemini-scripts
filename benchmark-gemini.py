"""
Simple script to compile and run Gemini models. 

Example usages:
...
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Optional, Sequence, Any

from arguments import args, Mode, argparse
from config import config, config_paths
from utils import TextFileWriter, print_file_size, run_command

# ============= Report =============


# ============= Android =============


def execute_cmd(
    args: Sequence[Any], verbose: bool = False, **kwargs
) -> subprocess.CompletedProcess:
    """Executes a command and returns the completed process.

    A thin wrapper around subprocess.run that sets some useful defaults and
    optionally prints out the command being run.

    Raises:
      CalledProcessError if the command fails.
    """
    if verbose:
        print(f"cmd: {args}")
    try:
        return subprocess.run(args, check=True, text=True, **kwargs)
    except subprocess.CalledProcessError as exc:
        print(
            (
                f"\n\nThe following command failed:\n\n{args}"
                f"\n\nReturn code: {exc.returncode}\n\n"
            )
        )
        if exc.stdout:
            print(f"Stdout:\n\n{exc.stdout}\n\n")
        if exc.stderr:
            print(f"Stderr:\n\n{exc.stderr}\n\n")
        raise exc

def adb_start_cmd(
    cmd_args: Sequence[str],
    cwd: PurePosixPath = config_paths["device_root_path"],
    verbose: bool = False,
) -> subprocess.Popen:
    """Executes command with adb shell in a directory and returns the handle
    without waiting for completion.

    Args:
      cmd_args: a list containing the command to execute and its parameters
      cwd: the directory to execute the command in

    Returns:
      A Popen object for the started command.
    """
    cmd = ["adb", "shell", "cd", cwd, "&&"]
    cmd.extend(cmd_args)

    if verbose:
        print(f"cmd: {cmd}")
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)

def adb_push_file(
    source: Path,
    dest: PurePosixPath,
    sync: bool = False,
    verbose: bool = False,
) -> PurePosixPath:
    """Pushes content onto the Android device.

    Args:
      source: the path to the source file.
      dest: the full dest path on the device.
      sync: only push files that are newer on the host than the device 

    Returns:
      The full path to the content on the Android device.
    """
    # When the output is a TTY, keep the default progress info output.
    # In other cases, redirect progress info to null to avoid bloating log files.
    stdout_redirect = None if sys.stdout.isatty() else subprocess.DEVNULL
    execute_cmd(
        ["adb", "push", "--sync" if sync else None ,source.resolve(), dest],
        verbose=verbose,
        stdout=stdout_redirect,
    )
    return dest

def adb_path_exists(android_path: PurePosixPath, verbose: bool = False):
    """Run stat to check if the path exists."""
    proc = adb_start_cmd(["stat", str(android_path)], verbose=verbose)
    return proc.wait() == 0

def adb_sync_dir(
    source_dir: Path,
    dest_dir: PurePosixPath,
    verbose: bool = False,
) -> PurePosixPath:
    """Pushes """
    if not source_dir.is_dir():
       raise RuntimeError("Can only sync directories.")
    src_dir = str(source_dir.resolve()) + "/."
    stdout_redirect = None if sys.stdout.isatty() else subprocess.DEVNULL
    execute_cmd(
        ["adb", "push", "--sync", src_dir, dest_dir],
        verbose=verbose,
        stdout=stdout_redirect,
    )
    return dest_dir

# ============= Gemini =============


def extract_gemini_signature(mlir_path: Path) -> Sequence[str]:
    """Opens a Gemini model and returns input args as list of strings."""
    def extract_signature(function_line: str) -> Sequence[str]:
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
    additional_flags: Optional[Sequence[str]] = None,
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

    print("\n===== Setup Local Root =====\n")

    # Establish the local android folder and prepare file structure
    local_root_path = config_paths["local_root_path"]
    local_cpu_vmfb_path = config_paths["local_cpu_vmfb_path"]
    local_benchmark_module_path = config_paths["local_benchmark_module_path"]
    local_scaling_governor = config_paths["local_scaling_governor"]
    if not local_root_path.exists():
        print(f"Setting up local android root: {local_root_path}")
        local_root_path.mkdir()
        local_cpu_vmfb_path.mkdir(parents=True)

    if not local_benchmark_module_path.exists():
        iree_benchmark_module_path = config_paths["iree_benchmark_module_path"]
        print(f"Copying benchmark module: {iree_benchmark_module_path}")
        shutil.copyfile(iree_benchmark_module_path,local_benchmark_module_path)
    
    if not local_scaling_governor.exists():
        print(f"Copying scaling governor: {iree_benchmark_module_path}")
        shutil.copyfile(config_paths["iree_scaling_governor"],local_scaling_governor)
    

    print("\n===== Running Android Compilation =====\n")
    # Find all input mlir files.
    mlir_paths = model_input_path.glob("**/*.mlir")
    mlir_paths = [path for path in mlir_paths]
    print(f"Found {len(mlir_paths)} mlir files: {mlir_paths}")

    compiled_vmfb_paths = compile_android_cpu(mlir_paths, adb_commands_path)

    file_writer = None
    if adb_commands_path:
        file_writer = TextFileWriter(Path(adb_commands_path))
        file_writer.make_exec()

    print("\n===== Generating Android Benchmark Commands =====\n")
    benchmark_commands = []
    for mlir_path, vmfb_path in zip(mlir_paths, compiled_vmfb_paths):
        # Note the file size
        print_file_size(vmfb_path)

        # Print the command for running via adb
        model_name = vmfb_path.name
        run_benchmark_command = generate_adb_benchmark_command(
            model_name=model_name,
            mlir_path=mlir_path,
            vmfb_file=vmfb_path.name,
        )
        print(run_benchmark_command)
        benchmark_commands.append(run_benchmark_command)
    
    print("\n===== Pushing Artifacts to Device =====\n")
    # exists = adb_path_exists(config_paths["device_root_dir"])
    device_root_path = config_paths["device_root_path"]
    adb_sync_dir(local_root_path, device_root_path, verbose=True)
    
    print("\n===== Running Benchmarks =====\n")
    for mlir_path, vmfb_path, benchmark_command in zip(mlir_paths, compiled_vmfb_paths, benchmark_commands):
        run_command()
        print(f"")


def compile_android_cpu(
    input_mlir_paths: Sequence[Path], adb_commands_path: Optional[Path]
) -> Sequence[Path]:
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
