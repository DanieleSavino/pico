"""Pins how scripts/utils.sh runs the NCCL libraries that ship with PICO."""

import subprocess
import unittest
from pathlib import Path

REPOSITORY_DIR = Path(__file__).resolve().parents[2]

SCRIPT = r"""
source scripts/utils.sh >/dev/null 2>&1
unset NCCL_ALGO NCCL_PROTO
export MPI_LIB=NCCL COLLECTIVE_TYPE=ALLREDUCE DEBUG_MODE=yes SIZES=1024 TYPES=float
export MPI_TASKS=4 N_NODES=1 SKIP="" ALGOS="$1"
IS_SEGMENTED=(no no no no)
run_bench() { echo "RUN $2 algo=${NCCL_ALGO-unset} proto=${NCCL_PROTO-unset}"; }
run_all_tests 2>/dev/null | grep '^RUN'
"""


def run_algorithms(*names):
    result = subprocess.run(
        ["bash", "-c", SCRIPT, "bash", " ".join(names)],
        cwd=REPOSITORY_DIR, check=True, capture_output=True, text=True,
    )
    return result.stdout.splitlines()


class StockNcclTests(unittest.TestCase):
    def test_ring_sweeps_every_protocol(self):
        self.assertEqual(
            run_algorithms("ring_nccl"),
            [
                "RUN ring_nccl_simple algo=Ring proto=Simple",
                "RUN ring_nccl_ll algo=Ring proto=LL",
                "RUN ring_nccl_ll128 algo=Ring proto=LL128",
            ],
        )

    def test_other_algorithms_run_once_without_a_protocol(self):
        self.assertEqual(
            run_algorithms("ring_nccl", "tree_nccl", "nvlstree_nccl")[3:],
            [
                "RUN tree_nccl algo=Tree proto=unset",
                "RUN nvlstree_nccl algo=NVLSTree proto=unset",
            ],
        )


if __name__ == "__main__":
    unittest.main()
