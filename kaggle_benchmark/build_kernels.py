"""Build standalone Kaggle GPU Notebook Kernels from modular data_loader.py & benchmark_engine.py."""

from __future__ import annotations

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
KERNELS_DIR = BASE_DIR / "kernels"

KERNEL_SPECS = [
    {
        "dataset_key": "ieee_cis",
        "slug": "payment-bench-ieee-cis",
        "title": "Payment Bench IEEE CIS",
        "dataset_sources": [],
        "competition_sources": ["ieee-fraud-detection"],
    },
    {
        "dataset_key": "neurips_baf",
        "slug": "payment-bench-neurips-baf",
        "title": "Payment Bench NeurIPS BAF",
        "dataset_sources": ["sgpjesus/bank-account-fraud-dataset-neurips-2022"],
        "competition_sources": [],
    },
    {
        "dataset_key": "ulb_creditcard",
        "slug": "payment-bench-ulb-cc",
        "title": "Payment Bench ULB CC",
        "dataset_sources": ["mlg-ulb/creditcardfraud"],
        "competition_sources": [],
    },
]


def strip_future_imports(src: str) -> str:
    lines = [line for line in src.splitlines() if not line.strip().startswith("from __future__ import")]
    return "\n".join(lines)


def build_all(username: str = "trietnguyen1") -> None:
    loader_src = strip_future_imports((BASE_DIR / "data_loader.py").read_text(encoding="utf-8"))
    engine_src = strip_future_imports((BASE_DIR / "benchmark_engine.py").read_text(encoding="utf-8"))

    for spec in KERNEL_SPECS:
        kdir = KERNELS_DIR / spec["dataset_key"]
        kdir.mkdir(parents=True, exist_ok=True)

        full_code = (
            "from __future__ import annotations\n\n"
            "# ==================== MODULE 1: DATA LOADER ====================\n"
            f"{loader_src}\n\n"
            "# ==================== MODULE 2: BENCHMARK ENGINE ====================\n"
            f"{engine_src}\n\n"
            "# ==================== ENTRYPOINT ====================\n"
            "if __name__ == '__main__':\n"
            "    t_all = time.perf_counter()\n"
            f"    dataset_obj = load_dataset('{spec['dataset_key']}', '/kaggle/input')\n"
            "    run_full_benchmark_on_dataset(dataset_obj, '/kaggle/working')\n"
            "    print(f'\\nTotal Wall-Clock Execution Time: {time.perf_counter() - t_all:.1f}s')\n"
        )

        # Save readable Python script alongside notebook
        (kdir / "run_benchmark.py").write_text(full_code, encoding="utf-8")

        nb_obj = {
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {"trusted": True},
                    "outputs": [],
                    "source": [line + "\n" for line in full_code.splitlines()],
                }
            ],
        }
        nb_filename = f"{spec['slug']}.ipynb"
        (kdir / nb_filename).write_text(json.dumps(nb_obj, indent=1), encoding="utf-8")

        meta_obj = {
            "id": f"{username}/{spec['slug']}",
            "title": spec["title"],
            "code_file": nb_filename,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": spec["dataset_sources"],
            "competition_sources": spec["competition_sources"],
            "kernel_sources": [],
            "model_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
        print(f"Built kernel package: {kdir} -> {meta_obj['id']}")


if __name__ == "__main__":
    build_all()
