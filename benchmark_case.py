import pathlib
import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

from arguments import args, BenchmarkArgumentType, BenchmarkMode
from config import PathConfig

gemini_input_npy_suffix_mapping = [
    "_input_ids.npy",
    "_input_prefix_lengths.npy",
    "_input_key.npy",
]
gemini_output_npy_suffix_mapping = [
    "_xla_decode_lengths.npy",
    "_xla_generated_ids.npy",
    "_xla_output_ids.npy",  # check this -- input prompt plus 256 generated tokens.
    "_xla_prefix_lengths.npy",
    "_xla_scores.npy",  # See if this matches up but if not don't worry about it.
]

gemma_input_npy_suffix_mapping = [
    "_input_ids.npy",
    "_input_prefix_lengths.npy",
    "_input_key.npy",
]
gemma_output_npy_suffix_mapping = []


@dataclass
class BenchmarkArgument:
    arg: str
    type: BenchmarkArgumentType
    input: bool  # if true, input arg, else output arg
    source_file: Optional[pathlib.Path]
    is_file: bool = field(init=False)

    def __post_init__(self):
        self.is_file = (
            self.type == BenchmarkArgumentType.GEMINI
            or self.type == BenchmarkArgumentType.GEMMA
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
    benchmark_arguments: Sequence[BenchmarkArgument]
    local_cpu_input_dir: pathlib.Path
    local_cpu_expected_results_dir: pathlib.Path
    local_cpu_actual_results_dir: pathlib.Path
    device_cpu_input_dir: pathlib.PurePosixPath
    device_cpu_expected_results_dir: pathlib.PurePosixPath
    device_cpu_actual_results_dir: pathlib.PurePosixPath
    iree_compile_path_override: Optional[pathlib.Path]
    iree_compile_additional_flags: Sequence[str]

    @staticmethod
    def build_custom_for_cpu(
        model_name: str,
        mlir_path: pathlib.Path,
        iree_compile_path: Optional[pathlib.Path],
        iree_compile_flags: Sequence[str],
        path_config: PathConfig,
        benchmark_variant: Optional[BenchmarkVariant] = None,
        benchmark_argument_type: BenchmarkArgumentType = BenchmarkArgumentType.LITERAL,
    ):
        local_vmfb_path = path_config.local_cpu_vmfb_path.joinpath(
            model_name
        ).with_suffix(".vmfb")
        device_vmfb_path = path_config.device_cpu_vmfb_path.joinpath(
            model_name
        ).with_suffix(".vmfb")

        # Benchmark argument setup
        benchmark_arguments = setup_gemini_arguments(mlir_path, benchmark_argument_type)

        # File argument paths
        local_cpu_input_dir = path_config.local_cpu_input.joinpath(model_name)
        local_cpu_expected_results_dir = (
            path_config.local_cpu_expected_results.joinpath(model_name)
        )
        local_cpu_actual_results_dir = path_config.local_cpu_actual_results.joinpath(
            model_name
        )
        device_cpu_input_dir = path_config.device_cpu_input.joinpath(model_name)
        device_cpu_expected_results_dir = (
            path_config.device_cpu_expected_results.joinpath(model_name)
        )
        device_cpu_actual_results_dir = path_config.device_cpu_actual_results.joinpath(
            model_name
        )

        return BenchmarkCase(
            model_name=model_name,
            mlir_path=mlir_path,
            local_vmfb_path=local_vmfb_path,
            device_vmfb_path=device_vmfb_path,
            benchmark_variant=benchmark_variant,
            benchmark_arguments=benchmark_arguments,
            local_cpu_input_dir=local_cpu_input_dir,
            local_cpu_expected_results_dir=local_cpu_expected_results_dir,
            local_cpu_actual_results_dir=local_cpu_actual_results_dir,
            device_cpu_input_dir=device_cpu_input_dir,
            device_cpu_expected_results_dir=device_cpu_expected_results_dir,
            device_cpu_actual_results_dir=device_cpu_actual_results_dir,
            iree_compile_path_override=iree_compile_path,
            iree_compile_additional_flags=iree_compile_flags,
        )

    @staticmethod
    def build_for_cpu(
        mlir_path: pathlib.Path,
        path_config: PathConfig,
        benchmark_variant: Optional[BenchmarkVariant] = None,
        benchmark_argument_type: BenchmarkArgumentType = BenchmarkArgumentType.LITERAL,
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

        # Benchmark argument setup
        benchmark_arguments = setup_gemini_arguments(mlir_path, benchmark_argument_type)

        # File argument paths
        local_cpu_input_dir = path_config.local_cpu_input.joinpath(model_name)
        local_cpu_expected_results_dir = (
            path_config.local_cpu_expected_results.joinpath(model_name)
        )
        local_cpu_actual_results_dir = path_config.local_cpu_actual_results.joinpath(
            model_name
        )
        device_cpu_input_dir = path_config.device_cpu_input.joinpath(model_name)
        device_cpu_expected_results_dir = (
            path_config.device_cpu_expected_results.joinpath(model_name)
        )
        device_cpu_actual_results_dir = path_config.device_cpu_actual_results.joinpath(
            model_name
        )

        return BenchmarkCase(
            model_name=model_name,
            mlir_path=mlir_path,
            local_vmfb_path=local_vmfb_path,
            device_vmfb_path=device_vmfb_path,
            benchmark_variant=benchmark_variant,
            benchmark_arguments=benchmark_arguments,
            local_cpu_input_dir=local_cpu_input_dir,
            local_cpu_expected_results_dir=local_cpu_expected_results_dir,
            local_cpu_actual_results_dir=local_cpu_actual_results_dir,
            device_cpu_input_dir=device_cpu_input_dir,
            device_cpu_expected_results_dir=device_cpu_expected_results_dir,
            device_cpu_actual_results_dir=device_cpu_actual_results_dir,
            iree_compile_path_override=None,
            iree_compile_additional_flags=[],
        )

    def description_str(self):
        variant_str = (
            f" --variant: {self.benchmark_variant.name}"
            if self.benchmark_variant
            else ""
        )
        return f"{self.model_name}{variant_str}"


def extract_gemini_input_signature(mlir_path: pathlib.Path) -> Sequence[str]:
    """Opens a Gemini model and returns zero'd input args as list of strings."""

    def extract_signature(function_line: str) -> Sequence[str]:
        inputs = []
        signature = function_line.split("->")[0]
        specs = re.findall(r"tensor\<[0-9a-z]*\>", signature)
        for spec in specs:
            shape = spec[len("tensor<") : -1]
            if "x" not in shape:
                shape = "x" + shape
            inputs.append(f"{shape}=0")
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


def setup_gemini_arguments(
    mlir_path: pathlib.Path, benchmark_argument_type: BenchmarkArgumentType
) -> Sequence[BenchmarkArgument]:
    """Sets up arguments based on a Gemini model."""
    benchmark_arguments = []
    if benchmark_argument_type == BenchmarkArgumentType.LITERAL:
        inputs = extract_gemini_input_signature(mlir_path)
        benchmark_arguments = [
            BenchmarkArgument(input, BenchmarkArgumentType.LITERAL, True, None)
            for input in inputs
        ]
    elif (
        benchmark_argument_type == BenchmarkArgumentType.GEMINI
        or benchmark_argument_type == BenchmarkArgumentType.GEMMA
    ):
        # Gemini npy files should be in the same folder as the model. Map them to arguments using known order.
        def build_file_argument(
            npy_suffix: str, input: bool, parent_dir_files: list[pathlib.Path]
        ):
            selected_file = None
            for file in parent_dir_files:
                if str(file).endswith(npy_suffix):
                    selected_file = file
                    break
            if not selected_file:
                raise RuntimeError(
                    f"Unable to find gemini input with suffix: {npy_suffix}"
                )
            return BenchmarkArgument(
                selected_file.name, benchmark_argument_type, input, selected_file
            )

        parent_dir_files = list(mlir_path.parent.glob("*.npy"))
        if benchmark_argument_type == BenchmarkArgumentType.GEMINI:
            for input_npy_suffix in gemini_input_npy_suffix_mapping:
                benchmark_arguments.append(
                    build_file_argument(input_npy_suffix, True, parent_dir_files)
                )
            for output_npy_suffix in gemini_output_npy_suffix_mapping:
                benchmark_arguments.append(
                    build_file_argument(output_npy_suffix, False, parent_dir_files)
                )
        elif benchmark_argument_type == BenchmarkArgumentType.GEMMA:
            for input_npy_suffix in gemma_input_npy_suffix_mapping:
                benchmark_arguments.append(
                    build_file_argument(input_npy_suffix, True, parent_dir_files)
                )
            for output_npy_suffix in gemma_output_npy_suffix_mapping:
                benchmark_arguments.append(
                    build_file_argument(output_npy_suffix, False, parent_dir_files)
                )
    else:
        raise RuntimeError("Unhandled benchmark argument type.")
    return benchmark_arguments
