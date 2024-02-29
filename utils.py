import os
import pathlib
import subprocess
import stat
import sys
from typing import Sequence, Any, Tuple


class TextFileWriter:
    """Writes output to a persistent file."""

    def __init__(self, file_path: pathlib.Path, clear_on_start: bool = True):
        self.file_path = file_path
        if clear_on_start and self.file_path.exists():
            file_path.unlink()
        file_path.touch()

    def write_lines(self, lines: Sequence[str]):
        with open(self.file_path, "a+t") as f:
            for line in lines:
                f.write(line + "\n")

    def write_line(self, line: str):
        with open(self.file_path, "a+t") as f:
            f.write(line + "\n")

    def make_exec(self):
        st = os.stat(self.file_path)
        os.chmod(self.file_path, st.st_mode | stat.S_IEXEC)


def get_file_size(file_path: pathlib.Path) -> Tuple[float, float]:
    """Returns the size of a file in MBs and GBs."""
    file_stats = os.stat(file_path)
    megabytes = file_stats.st_size / (1024 * 1024)
    gigabytes = file_stats.st_size / (1024 * 1024 * 1024)
    return megabytes, gigabytes


def format_command_list(command: Sequence[Any]):
    formatted_commands = list(map(lambda x: str(x) + " \\", command))
    formatted_commands[-1] = formatted_commands[-1][:-2]  # Remove the last slash
    formatted_commands = "\n".join(formatted_commands)
    return formatted_commands


def execute_cmd(
    args: Sequence[Any], verbose: bool = False, **kwargs
) -> subprocess.CompletedProcess:
    """Executes a command and returns the completed process.

    A thin wrapper around subprocess.run that sets some useful defaults and
    optionally prints out the command being run.

    Raises:
      CalledProcessError if the command fails.
    """
    formatted_commands = format_command_list(args)
    if verbose:
        separator_len = 10
        print("=" * separator_len + "-->")
        print(formatted_commands)
        print("=" * separator_len)
    try:
        if "shell" in kwargs.keys() and kwargs["shell"]:
            return subprocess.run(formatted_commands, check=True, text=True, **kwargs)
        else:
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


def get_git_commit(path_to_repo: pathlib.Path) -> str:
    """Returns the short commit hash oof the repo."""
    return execute_cmd(
        [f"cd {path_to_repo}; git rev-parse --short HEAD"],
        shell=True,
        stdout=subprocess.PIPE,
    ).stdout

# ============= Android =============

def adb_exec(args: Sequence[str], verbose: bool = False) -> subprocess.CompletedProcess:
    """Executes a command via ADB shell and returns the completed process."""
    run_command = ["adb", "shell"]
    run_command.extend(args)
    stdout_redirect = None if sys.stdout.isatty() else subprocess.DEVNULL
    return execute_cmd(
        run_command,
        verbose=verbose,
        stdout=stdout_redirect,
    )


def adb_sync_dir(
    source_dir: pathlib.Path,
    dest_dir: pathlib.PurePosixPath,
    verbose: bool = False,
) -> pathlib.PurePosixPath:
    """Pushes content onto the Android device.

    Args:
      source: the path to the source file.
      dest: the full dest path on the device.
      sync: only push files that are newer on the host than the device

    Returns:
      The full path to the content on the Android device.
    """
    if not source_dir.is_dir():
        raise RuntimeError("Can only push sync directories.")
    src_dir = str(source_dir.resolve()) + "/."
    stdout_redirect = None if sys.stdout.isatty() else subprocess.DEVNULL
    execute_cmd(
        ["adb", "push", "--sync", src_dir, dest_dir],
        verbose=verbose,
        stdout=stdout_redirect,
    )
    return dest_dir


def adb_pull_dir(
    source: pathlib.PurePosixPath,
    destination: pathlib.Path,
    verbose: bool = False,
) -> pathlib.PurePosixPath:
    """Pulls content from the Android device.

    Args:
      src: the full src path from the device.
      dest: the path to the source dir..
      sync: only pull files that are newer on the device than the host

    Returns:
      The full path to the content on the host.
    """
    if not destination.is_dir():
        raise RuntimeError(f"Can only pull directories: {destination}")
    dest_dir = str(destination.resolve()) + "/."
    src_dir = str(source) + "/."
    stdout_redirect = None if sys.stdout.isatty() else subprocess.DEVNULL
    execute_cmd(
        ["adb", "pull", "--sync", src_dir, dest_dir],
        verbose=verbose,
        stdout=stdout_redirect,
    )
    return destination


def adb_push_file(
    source: pathlib.Path,
    dest: pathlib.PurePosixPath,
    sync: bool = False,
    verbose: bool = False,
) -> pathlib.PurePosixPath:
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
        ["adb", "push", "--sync" if sync else None, source.resolve(), dest],
        verbose=verbose,
        stdout=stdout_redirect,
    )
    return dest
