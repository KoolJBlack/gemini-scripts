import os
import pathlib
import tomllib
import sys
from dataclasses import dataclass

from arguments import args, argparse


def _check_dir_path(path):
    path = pathlib.Path(path)
    if path.is_dir():
        return path
    else:
        raise argparse.ArgumentTypeError(path)


def _check_file_path(path):
    path = pathlib.Path(path)
    if path.is_file():
        return path
    else:
        raise argparse.ArgumentTypeError(f"'{path}' is not found")


def _check_exe_path(path):
    path = pathlib.Path(path)
    if os.access(path, os.X_OK):
        return path
    else:
        raise argparse.ArgumentTypeError(f"'{path}' is not an executable")


# Use flags for configs if provided
iree_config_path = (
    pathlib.Path(args.iree_config_path)
    if args.iree_config_path
    else pathlib.Path(__file__).parent / "default_iree_config.toml"
)
system_config_path = (
    pathlib.Path(args.system_config_path)
    if args.system_config_path
    else pathlib.Path(__file__).parent / "default_system_config.toml"
)
system_config_text = system_config_path.read_text()
iree_config_text = iree_config_path.read_text()

# Join the two configs together when parsing.
config = tomllib.loads(system_config_text + iree_config_text)


@dataclass
class PathConfig:
    """Config for paths used during compilation and benchmarking."""

    input_mlir_folder: pathlib.Path
    # Local source
    iree_source_path: pathlib.Path
    # Local binary
    iree_compile_path: pathlib.Path
    # IREE Android binaries
    iree_benchmark_module_path: pathlib.Path
    iree_run_module_path: pathlib.Path
    iree_scaling_governor: pathlib.Path

    local_benchmark_module_path: pathlib.Path
    local_run_module_path: pathlib.Path
    local_scaling_governor: pathlib.Path

    # Local and remote android files
    local_root_path: pathlib.Path
    local_cpu_vmfb_path: pathlib.Path
    local_gpu_vmfb_path: pathlib.Path

    device_root_path: pathlib.PurePosixPath
    device_benchmark_module_path: pathlib.PurePosixPath
    device_run_module_path: pathlib.PurePosixPath
    device_scaling_governor: pathlib.PurePosixPath
    device_cpu_vmfb_path: pathlib.PurePosixPath
    device_gpu_vmfb_path: pathlib.PurePosixPath

    # Local and remote io file paths
    local_cpu_input: pathlib.Path
    local_cpu_expected_results: pathlib.Path
    local_cpu_actual_results: pathlib.Path
    device_cpu_input: pathlib.PurePosixPath
    device_cpu_expected_results: pathlib.PurePosixPath
    device_cpu_actual_results: pathlib.PurePosixPath

    @staticmethod
    def build_from_args(args: argparse.ArgumentParser):
        if args.mlir_input:
            model_input_path = _check_dir_path(args.mlir_input)
        else:
            model_input_path = _check_dir_path(
                config["system_paths"]["input_mlir_folder"]
            )

        return PathConfig(
            input_mlir_folder=model_input_path,
            iree_source_path=_check_dir_path(
                pathlib.Path(config["system_paths"]["iree_source_path"])
            ),
            iree_compile_path=_check_exe_path(
                pathlib.Path(config["system_paths"]["iree_build_path"]).joinpath(
                    "tools", "iree-compile"
                )
            ),
            iree_benchmark_module_path=_check_exe_path(
                pathlib.Path(config["system_paths"]["android_build_path"]).joinpath(
                    "tools", "iree-benchmark-module"
                )
            ),
            iree_run_module_path=_check_exe_path(
                pathlib.Path(config["system_paths"]["android_build_path"]).joinpath(
                    "tools", "iree-run-module"
                )
            ),
            iree_scaling_governor=_check_file_path(
                pathlib.Path(config["system_paths"]["iree_source_path"]).joinpath(
                    "build_tools", "benchmarks", "set_android_scaling_governor.sh"
                )
            ),
            local_benchmark_module_path=pathlib.Path(
                config["android_paths"]["local_root_dir"]
            ).joinpath("iree-benchmark-module"),
            local_run_module_path=pathlib.Path(
                config["android_paths"]["local_root_dir"]
            ).joinpath("iree-run-module"),
            local_scaling_governor=pathlib.Path(
                config["android_paths"]["local_root_dir"]
            ).joinpath("set_android_scaling_governor.sh"),
            local_root_path=pathlib.Path(config["android_paths"]["local_root_dir"]),
            local_cpu_vmfb_path=pathlib.Path(
                config["android_paths"]["local_root_dir"]
            ).joinpath(config["android_paths"]["subdirs"]["cpu_models"]),
            local_gpu_vmfb_path=pathlib.Path(
                config["android_paths"]["local_root_dir"]
            ).joinpath(config["android_paths"]["subdirs"]["gpu_models"]),
            device_root_path=pathlib.PurePosixPath(
                config["android_paths"]["device_root_dir"]
            ),
            device_benchmark_module_path=pathlib.PurePosixPath(
                config["android_paths"]["device_root_dir"]
            ).joinpath("iree-benchmark-module"),
            device_run_module_path=pathlib.PurePosixPath(
                config["android_paths"]["device_root_dir"]
            ).joinpath("iree-run-module"),
            device_scaling_governor=pathlib.Path(
                config["android_paths"]["device_root_dir"]
            ).joinpath("set_android_scaling_governor.sh"),
            device_cpu_vmfb_path=pathlib.PurePosixPath(
                config["android_paths"]["device_root_dir"]
            ).joinpath(config["android_paths"]["subdirs"]["cpu_models"]),
            device_gpu_vmfb_path=pathlib.PurePosixPath(
                config["android_paths"]["device_root_dir"]
            ).joinpath(config["android_paths"]["subdirs"]["gpu_models"]),
            local_cpu_input=pathlib.Path(
                config["android_paths"]["local_root_dir"]
            ).joinpath(config["android_paths"]["subdirs"]["cpu_input"]),
            local_cpu_expected_results=pathlib.Path(
                config["android_paths"]["local_root_dir"]
            ).joinpath(config["android_paths"]["subdirs"]["cpu_expected_results"]),
            local_cpu_actual_results=pathlib.Path(
                config["android_paths"]["local_root_dir"]
            ).joinpath(config["android_paths"]["subdirs"]["cpu_actual_results"]),
            device_cpu_input=pathlib.PurePosixPath(
                config["android_paths"]["device_root_dir"]
            ).joinpath(config["android_paths"]["subdirs"]["cpu_input"]),
            device_cpu_expected_results=pathlib.PurePosixPath(
                config["android_paths"]["device_root_dir"]
            ).joinpath(config["android_paths"]["subdirs"]["cpu_expected_results"]),
            device_cpu_actual_results=pathlib.PurePosixPath(
                config["android_paths"]["device_root_dir"]
            ).joinpath(config["android_paths"]["subdirs"]["cpu_actual_results"]),
        )


path_config = None
if len(sys.argv) > 1:
    path_config = PathConfig.build_from_args(args)
else:
    print("WARNING: config module loaded with `args`. `path_config` is not set!")
