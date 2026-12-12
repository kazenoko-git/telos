"""Open ordinary Télos commands from an interactive terminal menu."""

import argparse
import shlex
import subprocess
import sys


COMMANDS = ("generate", "serve", "dataprep", "pretrain", "posttrain", "eval", "bench", "afm", "test")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    if not sys.stdin.isatty():
        raise SystemExit("Télos TUI needs an interactive terminal. Use `telos <command>` for scripts.")
    print("Télos Terminal\nEnter a number or command followed by flags. Enter q to quit.\n")
    for index, name in enumerate(COMMANDS, 1):
        print(f"  {index}. {name}")
    while True:
        try:
            raw = input("\ntelos › ").strip()
            if raw.lower() in {"q", "quit", "exit"}:
                return
            parts = shlex.split(raw)
        except (EOFError, KeyboardInterrupt):
            print()
            return
        except ValueError as error:
            print(error)
            continue
        if not parts:
            continue
        name, *args = parts
        if name.isascii() and name.isdecimal() and len(name) <= 2 and 0 < int(name) <= len(COMMANDS):
            name = COMMANDS[int(name) - 1]
        if name not in COMMANDS:
            print("Choose a number or one of: " + ", ".join(COMMANDS))
            continue
        try:
            status = subprocess.run([sys.executable, "-m", "telos", name, *(args or ["--help"])]).returncode
        except KeyboardInterrupt:
            print("\nInterrupted")
            continue
        if status:
            print(f"Exited with status {status}")
