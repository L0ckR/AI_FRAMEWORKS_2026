"""Запуск ноутбуков тем же интерпретатором, в котором установлены зависимости."""
import argparse
import os
from pathlib import Path
import tempfile

import nbformat
from nbclient import NotebookClient

from .dataset import ROOT, prepare_data


def execute(number):
    notebook_path, = (ROOT / "notebooks").glob(f"{number:02d}-*.ipynb")
    notebook = nbformat.read(notebook_path, as_version=4)
    print(f"Выполняется {notebook_path.name}", flush=True)
    client = NotebookClient(notebook, timeout=3600, kernel_name="python3",
                            resources={"metadata": {"path": str(notebook_path.parent)}})
    client.execute()
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".ipynb",
                                     dir=notebook_path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        nbformat.write(notebook, handle)
    os.replace(temporary, notebook_path)
    print(f"Готово: {notebook_path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=int, nargs="*", help="Номера работ, 6 — сводка")
    args = parser.parse_args()
    numbers = args.numbers or list(range(1, 7))
    if any(n not in range(1, 7) for n in numbers):
        parser.error("Допустимы номера от 1 до 6")
    if any(n != 6 for n in numbers):
        prepare_data()
    for number in numbers:
        execute(number)


if __name__ == "__main__":
    main()
