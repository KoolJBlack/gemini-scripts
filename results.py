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

stdout = """
---> FD limits -> soft limit= 32768      hard limit= 32768 
2023-12-18T19:57:39-05:00
Running ./data/local/tmp/android_root/iree-benchmark-module
Run on (9 X 1704 MHz CPU s)
Load Average: 1.11, 1.16, 1.30
***WARNING*** CPU scaling is enabled, the benchmark real time measurements may be noisy and will incur extra overhead.
------------------------------------------------------------------------------------------------
Benchmark                                      Time             CPU   Iterations UserCounters...
------------------------------------------------------------------------------------------------
BM_main/process_time/real_time             57551 ms       156385 ms            1 items_per_second=0.0173758/s
BM_main/process_time/real_time             57902 ms       158108 ms            1 items_per_second=0.0172705/s
BM_main/process_time/real_time             54781 ms       145970 ms            1 items_per_second=0.0182546/s
BM_main/process_time/real_time_mean        56745 ms       153488 ms            3 items_per_second=0.0176336/s
BM_main/process_time/real_time_median      57551 ms       156385 ms            3 items_per_second=0.0173758/s
BM_main/process_time/real_time_stddev       1710 ms         6567 ms            3 items_per_second=540.381u/s
BM_main/process_time/real_time_cv           3.01 %          4.28 %             3 items_per_second=3.06%
[[ iree_hal_allocator_t memory statistics ]]
  HOST_LOCAL:          128B peak /        99207B allocated /        99207B freed /            0B live
DEVICE_LOCAL:    735618320B peak /  80385488344B allocated /  80385488344B freed /            0B live
"""

def parse_benchmark_module_stdout(stdout: str) -> Tuple[int, int, Optional[int]]:
    """Parses the stdout from a benchmark module run.
    
    Returns a tuple of:
        linear benchmark time in ms (average value if multiple repetitions)
        number of repetitions
        peak memory in bytes (if reported, else None)
    """
    # Values to search
    cpu_time_ms = []
    cpu_time_mean_ms = None
    peak_mem_bytes = None

    # Patterns to match
    cpu_time_ms_pattern = re.compile("^\w+/\w+/real_time\s+(?P<time_ms>\d+)\sms\s+(?P<cpu_time_ms>\d+)\sms")
    cpu_time_mean_ms_pattern = re.compile("^\w+/\w+/real_time_mean\s+(?P<time_ms>\d+)\sms\s+(?P<cpu_time_ms>\d+)\sms")
    peak_mem_bytes_pattern = re.compile("^DEVICE_LOCAL:\s+(?P<peak_mem_bytes>\d+)B peak")

    for line in stdout.splitlines():
        if (match := cpu_time_ms_pattern.search(line)):
            if (time_ms := match.group("time_ms")):
                cpu_time_ms.append(time_ms)
        if (match := cpu_time_mean_ms_pattern.search(line)):
            cpu_time_mean_ms = match.group("time_ms")
        if (match := peak_mem_bytes_pattern.search(line)):
            peak_mem_bytes = match.group("peak_mem_bytes")
    print(cpu_time_ms)
    print(cpu_time_mean_ms)
    print(peak_mem_bytes)

    result_time_ms = cpu_time_mean_ms if cpu_time_mean_ms else cpu_time_ms[0]
    return result_time_ms, len(cpu_time_ms), peak_mem_bytes

def main():
    cpu_time_ms, benchmark_repetitions, peak_mem_bytes = parse_benchmark_module_stdout(stdout=stdout)
    print(f"cpu_time_ms: {cpu_time_ms}, benchmark_repetitions: {benchmark_repetitions}, peak_mem_bytes: {peak_mem_bytes}")


if __name__ == "__main__":
    main()

