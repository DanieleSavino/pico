"""Custom NCCL libraries from the entry to the exported script and the runs."""

import copy
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_custom_libs import make_tree
from test_export_builder import base_config

import custom_libs
from export_builder import ExportValidationError, render_shell_exports
from models import AlgorithmSelection, CollectiveType, LibrarySelection, SessionConfig, TestType

REPOSITORY_DIR = Path(__file__).resolve().parents[2]

FAKE_MAKEFILE = """
src.build:
	@mkdir -p $(BUILDDIR)/include $(BUILDDIR)/lib
	@echo '#define NCCL_MAJOR 9' > $(BUILDDIR)/include/nccl.h
	@printf 'NCCL version 9.9.9 compiled\\0NCCL git version b fed9876\\0' > $(BUILDDIR)/lib/libnccl.so
	@printf '%s' '$(NVCC_GENCODE)' > $(BUILDDIR)/gencode
"""

DRIVER = r"""
cd "$REPOSITORY" || exit 9
source scripts/utils.sh
source "$EXPORTS"
unset NCCL_ALGO NCCL_PROTO NCCL_HOME
export PICO_DIR="$REPOSITORY" DEBUG_MODE=yes DRY_RUN="${DRY:-no}"
module() { echo "MODULE $*"; }; export -f module
make() {
    if [[ "$*" == *src.build* ]]; then command make "$@"; else echo "PICO_MAKE NCCL_HOME=$NCCL_HOME PICOCC=$PICOCC"; fi
}; export -f make
printf '#!/bin/bash\necho "RUN ${*: -2:1} algo=${NCCL_ALGO-unset} proto=${NCCL_PROTO-unset} x=${NCCL_X-unset} y=${NCCL_Y-unset} home=$NCCL_HOME ld=${LD_LIBRARY_PATH%%%%:*}"\n' > "$WORK/launcher"
chmod +x "$WORK/launcher"
export RUN="$WORK/launcher"
mkdir -p "$OUTPUT_DIR" "$PICO_BUILD_DIR"
before="$LD_LIBRARY_PATH"
compile_all_libraries_tui || { echo "COMPILE FAILED"; exit 1; }
[[ -n "$AFTER_COMPILE" ]] && eval "$AFTER_COMPILE"
export LIB_0_PICO_EXEC_GPU=pico
iter=0
run_library_tui 0 iter || { echo "RUN FAILED"; exit 1; }
[[ "$LD_LIBRARY_PATH" == "$before" ]] && echo "LD RESTORED"
echo "LEFT home=${NCCL_HOME-unset} algo=${NCCL_ALGO-unset} y=${NCCL_Y-unset} custom=${PICO_CUSTOM_LIB-unset}"
echo "VERSION $LIB_0_MPI_LIB_VERSION"
"""


class CustomExportTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tree = make_tree(self.root / "my fork")
        (self.tree / "Makefile").write_text(FAKE_MAKEFILE)
        patcher = mock.patch.object(custom_libs, "FORK_BUILD_DIR", self.root / "forks")
        patcher.start()
        self.addCleanup(patcher.stop)

    def config(self, algorithms, **options):
        entry = custom_libs.make_entry(
            str(self.tree), modules=["gcc/12", "cuda/12.2"], **options
        )
        resolved = custom_libs.resolve_entry("fork", entry)
        library = LibrarySelection.from_dict(resolved, "fork")
        library.tests = {TestType.GPU: [4]}
        available = custom_libs.algorithms_for(resolved["custom"], "allreduce")
        library.algorithms = {
            CollectiveType.ALLREDUCE: [
                AlgorithmSelection.from_dict(name, "allreduce", available[name])
                for name in algorithms
            ]
        }
        config = base_config(gpu=True)
        config["test"]["dimensions"].update(
            dtype="float", sizes_elements=[1024], sizes_bytes=[4096]
        )
        session = SessionConfig()
        session.libraries = [library]
        config["libraries"] = session.to_dict()["libraries"]
        return json.loads(json.dumps(config))

    def drive(self, config, **environment):
        exports = self.root / "test.sh"
        exports.write_text(render_shell_exports(config))
        return subprocess.run(
            ["bash", "-c", DRIVER],
            env={
                **os.environ, "REPOSITORY": str(REPOSITORY_DIR),
                "EXPORTS": str(exports), "WORK": str(self.root),
                "OUTPUT_DIR": str(self.root / "out"),
                "PICO_BUILD_DIR": str(self.root / "job"), **environment,
            },
            capture_output=True, text=True, check=False,
        )


class RenderTests(CustomExportTestCase):
    def test_values_are_never_expanded(self):
        hostile = "$(touch hacked) `id` 'x' \"$HOME\" a,b"
        config = self.config(
            ["bine_v_nccl"],
            variables={"NCCL_Y": hostile},
            variants={"v": {"algo": "BINE", "vars": {"NCCL_X": hostile}}},
        )
        script = render_shell_exports(config)
        result = subprocess.run(
            ["bash", "-c", 'eval "$1"; printf "%s\\n" "$LIB_0_VAR_NCCL_Y" '
             '"$LIB_0_ALLREDUCE_ALG_0_VAR_NCCL_X" "$LIB_0_MODULES"', "bash", script],
            cwd=self.root, check=True, capture_output=True, text=True,
        )
        self.assertEqual(
            result.stdout.splitlines(), [hostile, hostile, "gcc/12,cuda/12.2"]
        )
        self.assertFalse((self.root / "hacked").exists())

    def test_incomplete_or_invalid_custom_data_is_rejected(self):
        config = self.config(["bine_nccl"])
        missing = copy.deepcopy(config)
        missing["libraries"][0]["custom"] = None
        with self.assertRaisesRegex(ExportValidationError, "custom is required"):
            render_shell_exports(missing)
        config["libraries"][0]["custom"]["vars"] = {"A;B": "1"}
        with self.assertRaisesRegex(ExportValidationError, "invalid variable"):
            render_shell_exports(config)


class RunTests(CustomExportTestCase):
    def test_each_run_gets_its_own_settings(self):
        result = self.drive(self.config(
            ["default_nccl", "bine_v_nccl", "nvlstree_nccl"],
            protocols=["SIMPLE", "LL"],
            variables={"NCCL_Y": "a b"},
            variants={"v": {"algo": "BINE", "vars": {"NCCL_X": "HIER"}}},
        ))
        home = self.root / "job" / "forks" / "lib_0"
        tail = f"y=a b home={home} ld={home}/lib"
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(
            [line for line in lines if line.startswith("RUN ")],
            [
                f"RUN default_nccl algo=unset proto=unset x=unset {tail}",
                f"RUN bine_v_nccl_simple algo=BINE proto=SIMPLE x=HIER {tail}",
                f"RUN bine_v_nccl_ll algo=BINE proto=LL x=HIER {tail}",
                f"RUN nvlstree_nccl_simple algo=NVLSTREE proto=SIMPLE x=unset {tail}",
            ],
        )
        self.assertIn(f"PICO_MAKE NCCL_HOME={home} PICOCC=mpicc", lines)
        self.assertIn("MODULE load cuda/12.2", lines)
        self.assertIn("LD RESTORED", lines)
        self.assertIn("LEFT home=unset algo=unset y=unset custom=unset", lines)
        self.assertIn("VERSION 2.30.4+gabc1234.dirty", lines)
        source = (self.root / "out" / "lib_0_source.txt").read_text()
        self.assertIn(f"path: {self.tree}\n", source)
        self.assertIn("variable: NCCL_Y=a b", source)
        self.assertRegex(source, r"sha256: [0-9a-f]{64}\n")

    def test_a_rebuild_does_not_change_a_prepared_job(self):
        library = self.tree / "build" / "lib" / "libnccl.so"
        result = self.drive(
            self.config(["bine_nccl"]), AFTER_COMPILE=f"echo new > '{library}'"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        copied = self.root / "job" / "forks" / "lib_0" / "lib" / "libnccl.so"
        self.assertIn(b"NCCL version 2.30.4", copied.read_bytes())

    def test_without_a_snapshot_the_fork_is_used_directly(self):
        result = self.drive(self.config(["bine_nccl"], snapshot=False))
        self.assertIn(f"home={self.tree}/build ", result.stdout)

    def test_build_mode_builds_privately_with_the_given_arguments(self):
        original = (self.tree / "build" / "lib" / "libnccl.so").read_bytes()
        gencode = "-gencode arch=compute_80,code=sm_80"
        result = self.drive(self.config(
            ["bine_nccl"], build_mode="build", build_args={"NVCC_GENCODE": gencode}
        ))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("VERSION 9.9.9+gfed9876", result.stdout)
        self.assertEqual(
            (self.root / "forks" / "fork" / "gencode").read_text(), gencode
        )
        self.assertEqual(
            (self.tree / "build" / "lib" / "libnccl.so").read_bytes(), original
        )

    def test_a_failed_build_stops_the_submission(self):
        (self.tree / "Makefile").write_text("src.build:\n\t@false\n")
        result = self.drive(self.config(["bine_nccl"], build_mode="build"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("COMPILE FAILED", result.stdout)

    def test_dry_run_neither_builds_nor_copies(self):
        result = self.drive(
            self.config(["bine_nccl"], build_mode="build"), DRY="yes"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.root / "forks").exists())
        self.assertFalse((self.root / "job" / "forks").exists())


if __name__ == "__main__":
    unittest.main()
