import pathlib
import csv
import re

from typing import Optional, Tuple

MODEL_NAME_KEY = "model_name"
VARIANT_NAME_KEY = "variant_name"
CPU_TIME_KEY = "cpu_time"
REPETITIONS = "repetitions"
PEAK_MEMORY_BYTES_KEY = "peak_memory_bytes"
VMFB_SIZE_MB_KEY = "vmfb_size_mb"

RESULT_DICT_KEYS = [
    MODEL_NAME_KEY,
    VARIANT_NAME_KEY,
    CPU_TIME_KEY,
    REPETITIONS,
    PEAK_MEMORY_BYTES_KEY,
    VMFB_SIZE_MB_KEY,
]


class CSVResultWriter:
    """Class for writing benchmark results to CSV."""

    def __init__(self, output_csv_path: pathlib.Path):
        self.output_csv_path = output_csv_path
        self.field_names = RESULT_DICT_KEYS

    def initialize_output_csv(self, force: bool = False):
        """Setup CSV output if it doesn't exist."""
        if not self.output_csv_path.exists() or force:
            with open(self.output_csv_path, mode="w", newline="") as csv_f:
                writer = csv.writer(csv_f)
                writer.writerow(self.field_names)

    def write_csv_result(
        self,
        model_name: str,
        variant_name: Optional[str],
        cpu_time: float,
        benchmark_repetitions: int,
        peak_memory_bytes: Optional[float],
        vmfb_size_mb: Optional[float],
    ):
        """Save a profile result to csv."""
        with open(self.output_csv_path, mode="a", newline="") as csv_f:
            writer = csv.DictWriter(csv_f, fieldnames=self.field_names)
            writer.writerow(
                {
                    MODEL_NAME_KEY: model_name,
                    VARIANT_NAME_KEY: variant_name,
                    CPU_TIME_KEY: cpu_time,
                    REPETITIONS: benchmark_repetitions,
                    PEAK_MEMORY_BYTES_KEY: peak_memory_bytes,
                    VMFB_SIZE_MB_KEY: vmfb_size_mb,
                }
            )

    def write_empty_line(self):
        with open(self.output_csv_path, mode="a", newline="") as csv_f:
            writer = csv.DictWriter(csv_f, fieldnames=self.field_names)
            writer.writerow({})


def parse_benchmark_module_stdout(stdout: str) -> Tuple[int, int, Optional[int]]:
    """Parses the stdout from a benchmark module run.

    Returns a tuple of:
        - linear benchmark time in ms (average value if multiple repetitions)
        - number of repetitions
        - peak memory in bytes (if reported, else None)
    """
    # Values to search
    cpu_time_ms = []
    cpu_time_mean_ms = None
    peak_mem_bytes = None

    # Patterns to match
    cpu_time_ms_pattern = re.compile(
        "^\w+/\w+/real_time\s+(?P<time_ms>\d+)\sms\s+(?P<cpu_time_ms>\d+)\sms"
    )
    cpu_time_mean_ms_pattern = re.compile(
        "^\w+/\w+/real_time_mean\s+(?P<time_ms>\d+)\sms\s+(?P<cpu_time_ms>\d+)\sms"
    )
    peak_mem_bytes_pattern = re.compile(
        "^DEVICE_LOCAL:\s+(?P<peak_mem_bytes>\d+)B peak"
    )

    for line in stdout.splitlines():
        if match := cpu_time_ms_pattern.search(line):
            if time_ms := match.group("time_ms"):
                cpu_time_ms.append(time_ms)
        if match := cpu_time_mean_ms_pattern.search(line):
            cpu_time_mean_ms = match.group("time_ms")
        if match := peak_mem_bytes_pattern.search(line):
            peak_mem_bytes = match.group("peak_mem_bytes")

    result_time_ms = cpu_time_mean_ms if cpu_time_mean_ms else cpu_time_ms[0]
    return result_time_ms, len(cpu_time_ms), peak_mem_bytes
