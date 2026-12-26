import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_custom_exports import FAKE_MAKEFILE
from test_custom_libs import make_tree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import custom_libs  # noqa: E402
import pico_lib  # noqa: E402


class PicoLibTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tree = make_tree(self.root / "nccl")
        (self.tree / "Makefile").write_text(FAKE_MAKEFILE)
        (self.root / "env" / "site").mkdir(parents=True)
        for name, path in (("ENV_DIR", "env"), ("FORK_BUILD_DIR", "forks")):
            patcher = mock.patch.object(custom_libs, name, self.root / path)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_command(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = pico_lib.main([*arguments, "--env", "site"])
        return code, output.getvalue(), errors.getvalue()

    def add(self, *options):
        return self.run_command(
            "add", "fork", "--path", str(self.tree), "--cuda-version", "12.2", *options
        )

    def test_add_check_and_remove(self):
        code, output, _ = self.add(
            "--protocols", "simple,ll", "--var", "NCCL_Y=a=b",
            "--variant", "hier:BINE:NCCL_X=HIER,NCCL_Z=1",
        )
        self.assertEqual(code, 0)
        self.assertIn("NCCL 2.30.4+gabc1234.dirty", output)
        self.assertRegex(output, r"bine_hier_nccl +SIMPLE,LL +NCCL_X=HIER NCCL_Z=1")
        entry = json.loads(self.run_command("show", "fork")[1])
        self.assertEqual(entry["vars"], {"NCCL_Y": "a=b"})
        self.assertIn("fork\t2.30.4", self.run_command("list")[1])

        self.assertIn("already exists", self.add()[2])
        self.assertEqual(self.add("--replace")[0], 0)
        self.assertEqual(self.run_command("remove", "fork")[0], 0)
        self.assertEqual(self.run_command("show", "fork")[0], 1)

    def test_a_rejected_entry_is_not_saved(self):
        code, _, errors = self.add("--variant", "a:NOPE:NCCL_X=1")
        self.assertEqual(code, 1)
        self.assertIn("no algorithm NOPE", errors)
        self.assertEqual(custom_libs.load_entries("site"), {})

    def test_build_uses_the_private_directory(self):
        self.add("--build", "--build-arg", "NVCC_GENCODE=-gencode arch=a,code=b")
        # Real environment: no modules are listed, so none is loaded.
        self.assertEqual(self.run_command("build", "fork", "--jobs", "2")[0], 0)
        built = self.root / "forks" / "fork"
        self.assertTrue((built / "lib" / "libnccl.so").is_file())
        self.assertEqual((built / "gencode").read_text(), "-gencode arch=a,code=b")
        self.assertIn("NCCL 9.9.9+gfed9876", self.run_command("check", "fork")[1])

    def test_build_refuses_to_touch_an_existing_build(self):
        self.add()
        code, _, errors = self.run_command("build", "fork")
        self.assertEqual(code, 1)
        self.assertIn("already in", errors)


if __name__ == "__main__":
    unittest.main()
