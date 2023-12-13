from pathlib import Path
import tomllib
import arguments
import pprint

# Use default config or given config.
if arguments.args.config_path:
    config_path = Path(arguments.args.config_path)
else:
    config_path = Path(__file__).parent / "default_config.toml"

with config_path.open(mode="rb") as fp:
    config = tomllib.load(fp)
# Todo: Validate config

pp = pprint.PrettyPrinter(indent=2)
pp.pprint(config)

# Setup relevant paths
config_paths = {
    "input_mlir_folder" : Path(config["system_paths"]["input_mlir_folder"]),

    # Local binary
    "iree_compile_path": Path(config["system_paths"]["iree_build_path"]).joinpath("tools", "iree-compile"),
    
    # IREE Android binaries
    "iree_benchmark_module_path": Path(config["system_paths"]["android_build_path"]).joinpath("tools", "iree-benchmark-module"),
    "iree_scaling_governor": Path(config["system_paths"]["iree_source_path"]).joinpath("set_android_scaling_governor.sh"),

    "local_benchmark_module_path": Path(config["android_paths"]["local_root_dir"]).joinpath("iree-benchmark-module"),
    "local_scaling_governor": Path(config["android_paths"]["local_root_dir"]).joinpath("set_android_scaling_governor.sh"),

    # Local and remote android files
    "local_root_path": Path(config["android_paths"]["local_root_dir"]),
    "local_cpu_vmfb_path": Path(config["android_paths"]["local_root_dir"]).joinpath(config["android_paths"]["subdirs"]["cpu_models"]),
    
    "device_root_path": Path(config["android_paths"]["device_root_dir"]),
    "device_benchmark_module_path": Path(config["android_paths"]["device_root_dir"]).joinpath("iree-benchmark-module"),
    "device_cpu_vmfb_path": Path(config["android_paths"]["device_root_dir"]).joinpath(config["android_paths"]["subdirs"]["cpu_models"]),    
}

