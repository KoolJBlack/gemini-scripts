import subprocess
import stat
import os
from pathlib import Path
from typing import List


class TextFileWriter:
    """Writes output to a persistent file."""

    def __init__(self, file_path: Path, clear_on_start: bool = True):
        self.file_path = file_path
        if clear_on_start and self.file_path.exists():
            file_path.unlink()
        file_path.touch()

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
    """Prints the size of a file in GBs to console."""
    file_stats = os.stat(file_path)
    # megabytes = file_stats.st_size / (1024 * 1024)
    gigabytes = file_stats.st_size / (1024 * 1024 * 1024)
    print(f"Size of {file_path.name} -- GigaBytes: {gigabytes}")


def format_command_list(command: List[str]):
    formatted_commands = list(map(lambda x: x + " \\", command))
    formatted_commands[-1] = formatted_commands[-1][:-2]  # Remove the last slash
    formatted_commands = "\n".join(formatted_commands)
    return formatted_commands


def run_command(command: List[str], shell: bool = False, print_command: bool = False):
    """Run command via shell."""
    formatted_commands = format_command_list(command)
    if print_command:
        separator_len = 10
        print("=" * separator_len + "-->")
        print(formatted_commands)
        print("=" * separator_len)
    if shell:
        subprocess.run(formatted_commands, shell=True)
    else:
        subprocess.run(command)
