"""Runs a folder of Gemini model benchmarks on an Android device.

This script interacts with an Android phone via `adb` while using provided
paths to interact with compiled iree binaries and resources.

It expects that `adb` is installed, and there is iree tools cross-compiled
towards Android as well as a local `iree-compile` binary to use.

The script is configured via config files for the system running the script
as well as additional options for compilation and benchmarking. See the
`default_iree_config.toml` and `default_system_config.toml` for how
configuration is done. There are flags to override with custom configs.

Two additional flags are provided to write out and produce a CSV of benchmark 
results and the commands used to run benchmarks on the phone. 

Example usages:

  # Using the default configs while producing an adb commands file 
  # and results csv:
   python benchmark_gemini.py \
    --adb_commands_path=path/to/adb-commands.sh \
    --results_csv_path=path/to/results.csv

  # Providing your own custom configs (either is optional):
   python benchmark_gemini.py \
    --results_csv_path=path/to/results.csv \
    --iree_config_path=path/to/my_iree_config.toml \
    --system_config_path=path/to/my_system_config.toml
"""

import atexit
import pathlib
import re
import shutil
import subprocess
from typing import Optional, Sequence
from dataclasses import dataclass

from arguments import args
from config import config, path_config, PathConfig
from results import CSVResultWriter, parse_benchmark_module_stdout
from utils import (
    TextFileWriter,
    get_file_size,
    execute_cmd,
    adb_sync_dir,
    get_git_commit,
)


@dataclass
class BenchmarkVariant:
    name: str
    flags: Sequence[str]


@dataclass
class BenchmarkCase:
    model_name: str
    mlir_path: pathlib.Path
    local_vmfb_path: pathlib.PurePosixPath
    device_vmfb_path: pathlib.PurePosixPath
    benchmark_variant: Optional[BenchmarkVariant]

    @staticmethod
    def build_for_cpu(
        mlir_path: pathlib.Path,
        path_config: PathConfig,
        benchmark_variant: Optional[BenchmarkVariant] = None,
    ):
        # Model name based on input mlir file and variant (if provided)
        model_name = mlir_path.stem
        if model_name.startswith("lm."):
            # Remove "lm" prefix that gemini models export with.
            model_name = model_name[3:]
            parent_dir_name = mlir_path.parent.name
            model_name = parent_dir_name + "-" + model_name
        if benchmark_variant:
            model_name += "-" + benchmark_variant.name

        local_vmfb_path = path_config.local_cpu_vmfb_path.joinpath(
            model_name
        ).with_suffix(".vmfb")
        device_vmfb_path = path_config.device_cpu_vmfb_path.joinpath(
            model_name
        ).with_suffix(".vmfb")
        return BenchmarkCase(
            model_name=model_name,
            mlir_path=mlir_path,
            local_vmfb_path=local_vmfb_path,
            device_vmfb_path=device_vmfb_path,
            benchmark_variant=benchmark_variant,
        )

    def generate_inputs_for_model(self) -> Sequence[str]:
        """Returns a list of flags for inputs to run model"""
        return extract_gemini_signature(self.mlir_path)

    def description_str(self):
        variant_str = (
            f" --variant: {self.benchmark_variant.name}"
            if self.benchmark_variant
            else ""
        )
        return f"{self.model_name}{variant_str}"


def extract_gemini_signature(mlir_path: pathlib.Path) -> Sequence[str]:
    """Opens a Gemini model and returns input args as list of strings."""

    def extract_signature(function_line: str) -> Sequence[str]:
        inputs = []
        signature = function_line.split("->")[0]
        specs = re.findall(r"tensor\<[0-9a-z]*\>", signature)
        for spec in specs:
            shape = spec[len("tensor<") : -1]
            if "x" not in shape:
                shape = "x" + shape
            inputs.append(f"--input={shape}=0")
        if not inputs:
            raise RuntimeError(
                f"Unable to extract Gemini signature. Parsing line: {signature}"
            )
        return inputs

    with open(mlir_path) as f:
        parse_line = f.readline().strip()
        while True:
            # Skip lines until func definition
            if parse_line.startswith("func.func"):
                break
            parse_line = f.readline().strip()
        return extract_signature(parse_line)


def assemble_benchmark_cases(mlir_input_path: pathlib.Path) -> Sequence[BenchmarkCase]:
    cpu_variants = []
    for variant in config["cpu_variants"]:
        cpu_variants.append(BenchmarkVariant(variant["name"], variant["flags"]))

    benchmark_cases = []
    mlir_paths = mlir_input_path.glob("**/*.mlir")
    mlir_paths = [path for path in mlir_paths]
    for mlir_path in mlir_paths:
        if not cpu_variants:
            benchmark_cases.append(
                BenchmarkCase.build_for_cpu(
                    mlir_path=mlir_path,
                    path_config=path_config,
                )
            )
        else:
            for variant in cpu_variants:
                benchmark_cases.append(
                    BenchmarkCase.build_for_cpu(
                        mlir_path=mlir_path,
                        path_config=path_config,
                        benchmark_variant=variant,
                    )
                )

    print(
        f"Found {len(mlir_paths)} mlir models and {len(cpu_variants)} variant(s). {len(benchmark_cases)} total benchmark(s)"
    )
    return benchmark_cases


def compile_llvm_cpu(
    input_mlir_path: pathlib.Path,
    output_vmfb_path: pathlib.Path,
    input_type: str = "stablehlo",
    iree_llvmcpu_target_cpu: Optional[str] = None,
    iree_llvmcpu_target_triple: Optional[str] = None,
    iree_llvmcpu_target_cpu_features: Optional[str] = None,
    additional_flags: Optional[Sequence[str]] = None,
    debug_tracing_flags: bool = True,
    iree_hal_dump_executable_files_to: Optional[pathlib.Path] = None,
) -> None:
    """Compile model with options for the llvm-cpu backend."""

    # Basic compile options
    compile_cpu_command = [
        path_config.iree_compile_path,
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

    if debug_tracing_flags:
        compile_cpu_command.extend(
            [
                f"--iree-llvmcpu-link-embedded=false",
                "--iree-vm-emit-polyglot-zip=true",
                "--iree-llvmcpu-debug-symbols=true",
                "--iree-vm-bytecode-module-strip-source-map=false",
            ]
        )
    else:
        compile_cpu_command.extend(
            [
                f"--iree-llvmcpu-link-embedded=true",
                "--iree-vm-emit-polyglot-zip=false",
                "--iree-llvmcpu-debug-symbols=false",
                "--iree-vm-bytecode-module-strip-source-map=true",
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
        print(f"Skipping compilation. File already exists: {output_vmfb_path}")
        return

    execute_cmd(compile_cpu_command, verbose=args.print_exec_commands)

    if not output_vmfb_path.exists():
        raise RuntimeError(f"Failed to compile model: {input_mlir_path}")


def generate_adb_benchmark_command(
    benchmark_case: BenchmarkCase,
    device_benchmark_module_path: pathlib.PurePosixPath,
    taskset: Optional[str],
    benchmark_repetitions: Optional[int],
) -> Sequence[str]:
    """Generates and returns adb commands to run model on phone.
    Returns multiline string of commands.
    """
    run_benchmark_command = [
        # "IREE_PRESERVE_DYLIB_TEMP_FILES=1",
        f"adb",
        f"shell {taskset} .{device_benchmark_module_path}",
        f"--module={benchmark_case.device_vmfb_path}",
        "--device=local-task",
        "--function=main",
        "--print_statistics",
    ]
    run_benchmark_command.extend(benchmark_case.generate_inputs_for_model())

    if config["iree-benchmark-module"]["task_topology_cpu_ids"]:
        run_benchmark_command.append(
            f"--task_topology_cpu_ids={config['iree-benchmark-module']['task_topology_cpu_ids']}"
        )
    if benchmark_repetitions:
        run_benchmark_command.append(f"--benchmark_repetitions={benchmark_repetitions}")
    return run_benchmark_command


def set_cpu_frequency_scaling_governor(governor: str):
    print(f"\n***Setting cpu scaling governor: {governor}***\n")
    execute_cmd(
        [
            "adb",
            "shell",
            "su",
            "root",
            "sh",
            str(path_config.device_scaling_governor),
            governor,
        ],
        stdout=subprocess.DEVNULL,
    )


def set_thermal_throttling(enabled: bool):
    print(f"\n***Setting thermal throttling to: {int(enabled)}***\n")
    execute_cmd(
        [
            "adb",
            "shell",
            "su",
            "root",
            "setprop",
            "persist.vendor.disable.thermal.control",
            str(int(enabled)),
        ],
        stdout=subprocess.DEVNULL,
    )


def benchmark_android(
    mlir_input_path: pathlib.Path, adb_commands_path: Optional[pathlib.Path]
):
    """Runs android benchmarks from start to finish."""
    # Setup benchmark cases
    benchmark_cases = assemble_benchmark_cases(mlir_input_path)

    commit = get_git_commit(path_config.iree_source_path)
    print(f"Current IREE commit: {commit}")

    print("\n===== Setup Local Root =====\n")
    # Establish the local android folder and prepare file structure
    if not path_config.local_root_path.exists():
        print(f"Setting up local android root: {path_config.local_root_path}")
        path_config.local_root_path.mkdir()
        path_config.local_cpu_vmfb_path.mkdir(parents=True)

    if not path_config.local_benchmark_module_path.exists():
        print(f"Copying benchmark module: {path_config.iree_benchmark_module_path}")
        shutil.copyfile(
            path_config.iree_benchmark_module_path,
            path_config.local_benchmark_module_path,
        )
        shutil.copymode(
            path_config.iree_benchmark_module_path,
            path_config.local_benchmark_module_path,
        )

    if not path_config.local_scaling_governor.exists():
        print(f"Copying scaling governor: {path_config.iree_scaling_governor}")
        shutil.copyfile(
            path_config.iree_scaling_governor, path_config.local_scaling_governor
        )

    print("\n===== Running Android Compilation =====\n")
    iree_hal_dump_executable_files_to = config["iree-compile"]["debug-tracing-flags"]
    if not iree_hal_dump_executable_files_to:
        iree_hal_dump_executable_files_to = None
    for benchmark_case in benchmark_cases:
        print(f"Compiling benchmark: {benchmark_case.description_str()}")
        additional_flags = []
        additional_flags.extend(config["iree-compile"]["global-cpu-flags"])
        additional_flags.extend(benchmark_case.benchmark_variant.flags)
        compile_llvm_cpu(
            input_mlir_path=benchmark_case.mlir_path,
            output_vmfb_path=benchmark_case.local_vmfb_path,
            iree_llvmcpu_target_triple="aarch64-none-linux-android34",
            iree_llvmcpu_target_cpu_features=config["iree-compile"][
                "iree_llvmcpu_target_cpu_features"
            ],
            additional_flags=additional_flags,
            debug_tracing_flags=config["iree-compile"]["debug-tracing-flags"],
            iree_hal_dump_executable_files_to=iree_hal_dump_executable_files_to,
        )

    # Ensure we're running as root
    execute_cmd(["adb", "root"])

    print("\n===== Pushing Artifacts to Device =====\n")
    adb_sync_dir(
        path_config.local_root_path, path_config.device_root_path, verbose=True
    )

    print("\n===== Generating Android Benchmark Commands =====\n")
    if adb_commands_path:
        file_writer = TextFileWriter(pathlib.Path(adb_commands_path))
        file_writer.make_exec()

        benchmark_commands = []
        for benchmark_case in benchmark_cases:
            # Print the command for running via adb
            run_benchmark_command = generate_adb_benchmark_command(
                benchmark_case=benchmark_case,
                device_benchmark_module_path=path_config.device_benchmark_module_path,
                taskset=config["iree-benchmark-module"]["taskset"],
                benchmark_repetitions=config["iree-benchmark-module"][
                    "benchmark_repetitions"
                ],
            )
            print(run_benchmark_command)
            benchmark_commands.append(run_benchmark_command)

            # Format benchmark command to run in console.
            run_benchmark_command = list(
                map(lambda x: x + " \\", run_benchmark_command)
            )
            run_benchmark_command[-1] = run_benchmark_command[-1][
                :-2
            ]  # Remove the last slash

            commands = [
                f"# --- Benchmark model: {benchmark_case.description_str()}",
                f"echo Running benchmark: {benchmark_case.description_str()}",
            ]
            commands.extend(run_benchmark_command)
            commands.append("# ---\n")
            file_writer.write_lines(commands)

    # Set CPU Scaling frequency for performance. Reset at exit.
    set_cpu_frequency_scaling_governor("performance")
    set_thermal_throttling(True)
    atexit.register(set_thermal_throttling, False)
    atexit.register(set_cpu_frequency_scaling_governor, "schedutil")

    csv_results_writer = (
        CSVResultWriter(args.results_csv_path) if args.results_csv_path else None
    )
    if csv_results_writer:
        csv_results_writer.initialize_output_csv()

    print("\n===== Running Benchmarks =====\n")
    for benchmark_case, benchmark_command in zip(benchmark_cases, benchmark_commands):
        print(f"Running benchmark: {benchmark_case.description_str()}")

        # Note the file size
        megabytes, _ = get_file_size(benchmark_case.local_vmfb_path)
        print(
            f"Size of compiled VMFB for {benchmark_case.model_name} -- MegaBytes: {megabytes}"
        )

        if csv_results_writer:
            # Redirect stdout/stderr for recording results to CSV
            process = execute_cmd(
                benchmark_command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                shell=True,
            )
            stdout = process.stdout.strip()
            print(stdout)
            (
                cpu_time_ms,
                benchmark_repetitions,
                peak_mem_bytes,
            ) = parse_benchmark_module_stdout(stdout=stdout)
            csv_results_writer.write_csv_result(
                model_name=benchmark_case.model_name,
                variant_name=benchmark_case.benchmark_variant.name,
                cpu_time=cpu_time_ms,
                benchmark_repetitions=benchmark_repetitions,
                peak_memory_bytes=peak_mem_bytes,
                vmfb_size_mb=megabytes,
            )
        else:
            execute_cmd(benchmark_command, shell=True)


if __name__ == "__main__":
    benchmark_android(path_config.input_mlir_folder, args.adb_commands_path)
