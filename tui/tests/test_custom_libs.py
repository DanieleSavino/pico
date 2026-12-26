import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TUI_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TUI_DIR))

import custom_libs  # noqa: E402
from custom_libs import CustomLibraryError  # noqa: E402

GENERATOR = '''
import os, sys
all_protos = ["LL","LL128","SIMPLE"]
gensrc = sys.argv[1]
for name in os.listdir(gensrc):
  os.remove(os.path.join(gensrc, name))
algos_of_coll = {
  "AllGather": ["RING","NVLS","BINE"],
  "AllReduce": ["TREE","RING","NVLS_TREE","BINE"],
  "Broadcast": ["RING"],
  "SendRecv":  [None]
}
def required_cuda(coll, redop, ty, algo, proto):
  if coll in ("SendRecv", "Generic", "Nop"): return (0, 0)
  if proto!="SIMPLE" and algo not in ("RING","TREE","BINE"): return None
'''


def make_tree(root, *, built=True, commit="abc1234-dirty", generator=GENERATOR):
    root = Path(root)
    (root / "src" / "device").mkdir(parents=True)
    (root / "makefiles").mkdir()
    (root / "Makefile").write_text("all:\n")
    (root / "makefiles" / "version.mk").write_text(
        "NCCL_MAJOR   := 2\nNCCL_MINOR   := 31\nNCCL_PATCH   := 0\n"
    )
    if generator is not None:
        (root / "src" / "device" / "generate.py").write_text(generator)
    if built:
        make_prefix(root / "build", commit=commit)
    return root


def make_prefix(prefix, *, version="2.30.4", commit="abc1234-dirty"):
    (prefix / "include").mkdir(parents=True)
    (prefix / "lib").mkdir()
    major, minor, patch = version.split(".")
    (prefix / "include" / "nccl.h").write_text(
        f"#define NCCL_MAJOR {major}\n#define NCCL_MINOR {minor}\n"
        f"#define NCCL_PATCH {patch}\n"
    )
    content = f"\0NCCL version {version} compiled with CUDA 12.2\0".encode()
    if commit:
        content += f"NCCL git version topic/x {commit}\0".encode()
    (prefix / "lib" / "libnccl.so").write_bytes(content)
    return prefix


class CustomLibsTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def entry(self, path=None, **options):
        options.setdefault("modules", ["cuda/12.2", "openmpi/4.1.6"])
        return custom_libs.make_entry(str(path or self.root / "nccl"), **options)


class InspectTests(CustomLibsTestCase):
    def test_version_and_commit_come_from_the_library(self):
        info = custom_libs.inspect(str(make_tree(self.root / "nccl")))
        self.assertEqual(info.version, "2.30.4")
        self.assertEqual(info.commit, "abc1234-dirty")
        self.assertEqual(info.label, "2.30.4+gabc1234.dirty")

    def test_unbuilt_tree_uses_the_source_version(self):
        info = custom_libs.inspect(str(make_tree(self.root / "nccl", built=False)))
        self.assertFalse(info.built)
        self.assertEqual(info.label, "2.31.0")

    def test_algorithms_are_parsed_without_running_the_generator(self):
        tree = make_tree(self.root / "nccl")
        with mock.patch("os.remove", side_effect=AssertionError("script was run")):
            algorithms = custom_libs.inspect(str(tree)).algorithms
        self.assertEqual(algorithms["allreduce"]["BINE"], ["SIMPLE", "LL", "LL128"])
        self.assertEqual(algorithms["allreduce"]["NVLS_TREE"], ["SIMPLE"])
        self.assertEqual(list(algorithms["bcast"]), ["RING"])
        self.assertNotIn("reduce", algorithms)

    def test_unknown_protocol_rule_falls_back_to_ring_and_tree(self):
        generator = GENERATOR.split("def required_cuda")[0]
        tree = make_tree(self.root / "nccl", generator=generator)
        algorithms = custom_libs.inspect(str(tree)).algorithms["allreduce"]
        self.assertEqual(algorithms["TREE"], ["SIMPLE", "LL", "LL128"])
        self.assertEqual(algorithms["BINE"], ["SIMPLE"])

    def test_generator_without_a_table_is_rejected(self):
        tree = make_tree(self.root / "nccl", generator="x = 1\n")
        with self.assertRaisesRegex(CustomLibraryError, "algos_of_coll"):
            custom_libs.inspect(str(tree))

    def test_installed_prefix_uses_the_stock_list_of_its_version(self):
        old = make_prefix(self.root / "old", version="2.19.3", commit=None)
        new = make_prefix(self.root / "new", version="2.24.3", commit=None)
        self.assertNotIn("PAT", custom_libs.inspect(str(old)).algorithms["allgather"])
        self.assertIn("PAT", custom_libs.inspect(str(new)).algorithms["allgather"])
        self.assertEqual(custom_libs.inspect(str(old)).label, "2.19.3")

    def test_the_build_directory_of_a_tree_finds_its_sources(self):
        tree = make_tree(self.root / "nccl")
        info = custom_libs.inspect(str(tree / "build"))
        self.assertEqual(info.source, tree)
        self.assertIn("BINE", info.algorithms["allreduce"])

    def test_wrong_directories_are_rejected(self):
        with self.assertRaisesRegex(CustomLibraryError, "not a directory"):
            custom_libs.inspect(str(self.root / "missing"))
        with self.assertRaisesRegex(CustomLibraryError, "neither"):
            custom_libs.inspect(str(self.root))


class EntryTests(CustomLibsTestCase):
    def setUp(self):
        super().setUp()
        make_tree(self.root / "nccl")

    def resolve(self, **options):
        return custom_libs.resolve_entry("fork", self.entry(**options))["custom"]

    def test_variants_and_protocols_become_algorithms(self):
        custom = self.resolve(
            protocols=["SIMPLE", "LL"],
            variants={
                "hier-send": {"algo": "BINE", "vars": {"NCCL_X": "HIER"}},
                "ag": {"algo": "bine", "collectives": ["allgather"], "vars": {"NCCL_X": "1"}},
            },
        )
        algorithms = custom_libs.algorithms_for(custom, "allreduce")
        self.assertIn("default_nccl", algorithms)
        self.assertEqual(algorithms["nvlstree_nccl"]["selection"], "NVLSTREE")
        self.assertEqual(algorithms["nvlstree_nccl"]["protocols"], ["SIMPLE"])
        variant = algorithms["bine_hier-send_nccl"]
        self.assertEqual(variant["selection"], "BINE")
        self.assertEqual(variant["protocols"], ["SIMPLE", "LL"])
        self.assertEqual(variant["env"], {"NCCL_X": "HIER"})
        self.assertEqual(algorithms["bine_nccl"]["env"], {})
        self.assertNotIn("bine_ag_nccl", algorithms)
        self.assertIn("bine_ag_nccl", custom_libs.algorithms_for(custom, "allgather"))
        self.assertEqual(custom_libs.algorithms_for(custom, "alltoall"), {})

    def test_algorithms_without_a_wanted_protocol_are_left_out(self):
        algorithms = custom_libs.algorithms_for(
            self.resolve(protocols=["LL"]), "allreduce"
        )
        self.assertIn("ring_nccl", algorithms)
        self.assertNotIn("nvlstree_nccl", algorithms)

    def test_variant_of_an_unknown_algorithm_is_rejected(self):
        with self.assertRaisesRegex(CustomLibraryError, "no algorithm NOPE"):
            self.resolve(variants={"a": {"algo": "NOPE", "vars": {"NCCL_X": "1"}}})

    def test_existing_mode_needs_a_built_library(self):
        make_tree(self.root / "unbuilt", built=False)
        with self.assertRaisesRegex(CustomLibraryError, "no built NCCL"):
            custom_libs.resolve_entry("f", self.entry(self.root / "unbuilt"))

    def test_build_mode_uses_a_private_directory(self):
        entry = self.entry(build_mode="build")
        custom = custom_libs.resolve_entry("my fork", entry)["custom"]
        self.assertEqual(
            custom["prefix"], str(custom_libs.PICO_DIR / "build" / "forks" / "my_fork")
        )

    def test_unsafe_or_reserved_values_are_reported(self):
        good = self.entry()
        self.assertEqual(custom_libs.validate_entry("fork", good), [])
        cases = {
            "name": ("a/b", {}),
            "NCCL_ALGO": ("f", {"vars": {"NCCL_ALGO": "RING"}}),
            "LIB_0_X": ("f", {"vars": {"LIB_0_X": "1"}}),
            "valid variable name": ("f", {"vars": {"A-B": "1"}}),
            "one-line": ("f", {"vars": {"NCCL_X": "a\nb"}}),
            "module names": ("f", {"load": {"type": "path", "path": "/x", "modules": ["a;b"]}}),
            "BUILDDIR": ("f", {"build": {"args": {"BUILDDIR": "/x"}}}),
            "protocols": ("f", {"protocols": ["FAST"]}),
            "variants.a_b": ("f", {"variants": {"a_b": {"algo": "BINE", "vars": {"X": "1"}}}}),
            "vars is required": ("f", {"variants": {"a": {"algo": "BINE"}}}),
            "same name": ("f", {"variants": {
                "a": {"algo": "BINE", "vars": {"NCCL_X": "1"}},
                "A": {"algo": "BINE", "vars": {"NCCL_X": "2"}}}}),
            "GPU_LIB_VERSION": ("f", {"metadata": {}}),
        }
        for expected, (name, change) in cases.items():
            with self.subTest(expected):
                entry = {**copy.deepcopy(good), **change}
                self.assertIn(expected, "; ".join(custom_libs.validate_entry(name, entry)))


class FileTests(CustomLibsTestCase):
    def setUp(self):
        super().setUp()
        make_tree(self.root / "nccl")
        environments = self.root / "environment"
        (environments / "site").mkdir(parents=True)
        (environments / "site" / "site_libraries.json").write_text(
            json.dumps({"LIBRARY": {"NCCL 2.22.3": {}}})
        )
        patcher = mock.patch.object(custom_libs, "ENV_DIR", environments)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_save_load_rename_and_remove(self):
        entry = self.entry()
        custom_libs.save_entry("site", "fork", entry)
        self.assertEqual(custom_libs.load_entries("site"), {"fork": entry})
        with self.assertRaisesRegex(CustomLibraryError, "already exists"):
            custom_libs.save_entry("site", "fork", entry)
        custom_libs.save_entry("site", "fork2", entry, replaces="fork")
        self.assertEqual(list(custom_libs.load_entries("site")), ["fork2"])
        custom_libs.remove_entry("site", "fork2")
        self.assertEqual(custom_libs.load_entries("site"), {})

    def test_stock_names_and_unknown_environments_are_refused(self):
        with self.assertRaisesRegex(CustomLibraryError, "already a library"):
            custom_libs.save_entry("site", "NCCL 2.22.3", self.entry())
        with self.assertRaisesRegex(CustomLibraryError, "unknown environment"):
            custom_libs.load_entries("../site")

    def test_one_bad_entry_does_not_hide_the_others(self):
        good, bad = self.entry(), self.entry(self.root / "gone")
        custom_libs.custom_file("site").write_text(
            json.dumps({"LIBRARY": {"good": good, "bad": bad}})
        )
        libraries, problems = custom_libs.load_resolved("site")
        self.assertEqual(list(libraries), ["good"])
        self.assertIn("not a directory", problems["bad"])

    def test_invalid_json_is_a_problem_not_a_crash(self):
        custom_libs.custom_file("site").write_text("{")
        libraries, problems = custom_libs.load_resolved("site")
        self.assertEqual(libraries, {})
        self.assertIn("not valid", problems["site_custom.json"])


if __name__ == "__main__":
    unittest.main()
