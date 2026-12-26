"""Drives the real screens: register a fork, select it, look at the summary."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from textual.app import App
from textual.widgets import Button, Checkbox, Input, Label, Select, TextArea

from test_custom_libs import make_tree

import custom_libs
from config_loader import conf_get_general, lib_get_libraries
from models import CDtype, CollectiveType, SessionConfig, TestDimension
from summary_builder import build_effective_summary, calculate_case_counts
from tui.steps.algorithms import AlgorithmsStep
from tui.steps.custom_library import CustomLibraryScreen
from tui.steps.libraries import LibrariesStep

TUI_DIR = Path(__file__).resolve().parents[1]


class StepApp(App):
    CSS_PATH = TUI_DIR / "style.tcss"

    def __init__(self, session):
        super().__init__()
        self.session = session

    def on_mount(self):
        self.push_screen(LibrariesStep(self.session))


class CustomLibraryTuiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tree = make_tree(self.root / "nccl")
        (self.root / "env" / "local").mkdir(parents=True)
        patcher = mock.patch.object(custom_libs, "ENV_DIR", self.root / "env")
        patcher.start()
        self.addCleanup(patcher.stop)

        self.session = SessionConfig()
        self.session.environment.from_dict(conf_get_general("local"))
        self.session.test.number_of_nodes = 1
        self.session.test.dimensions = TestDimension(dtype=CDtype.FLOAT)
        self.session.test.dimensions.sizes_elements = [1024]
        self.session.test.dimensions.sizes_bytes = [4096]
        self.session.test.dimensions.segsizes_bytes = [0]

    def save(self, name="fork", **options):
        entry = custom_libs.make_entry(
            str(self.tree), modules=["cuda/12.2"], **options
        )
        custom_libs.save_entry("local", name, entry)

    def text(self, app, selector):
        return str(app.screen.query_one(selector, Label).render())

    async def press(self, app, pilot, selector):
        app.screen.query_one(selector, Button).press()
        await pilot.pause()
        await pilot.pause()

    async def test_register_select_and_export_a_fork(self):
        app = StepApp(self.session)
        async with app.run_test(size=(140, 60)) as pilot:
            await pilot.pause()
            await self.press(app, pilot, "#custom-libraries")
            form = app.screen
            self.assertIsInstance(form, CustomLibraryScreen)
            form.query_one("#custom-name", Input).value = "my fork"
            form.query_one("#custom-path", Input).value = str(self.tree)
            form.query_one("#custom-modules", Input).value = "gcc/12.2.0, cuda/12.2"
            form.query_one("#custom-protocols", Input).value = "simple, ll"
            await pilot.pause()
            self.assertIn("2.30.4+gabc1234.dirty, built", self.text(app, "#custom-status"))

            form.query_one("#custom-variants", TextArea).text = "{"
            await self.press(app, pilot, "#custom-save")
            self.assertIn("Variants", self.text(app, "#custom-error"))
            self.assertEqual(custom_libs.load_entries("local"), {})

            form.query_one("#custom-variants", TextArea).text = json.dumps(
                {"hier": {"algo": "BINE", "vars": {"NCCL_X": "HIER"}}}
            )
            await self.press(app, pilot, "#custom-save")
            self.assertEqual(self.text(app, "#custom-error"), "")
            self.assertEqual(list(custom_libs.load_entries("local")), ["my fork"])
            await self.press(app, pilot, "#custom-close")

            step = app.screen
            self.assertIsInstance(step, LibrariesStep)
            step.query_one("#lib-sel-1", Select).value = "my fork"
            await pilot.pause()
            self.assertTrue(step.query_one("#cpu-tasks-1", Input).disabled)
            step.query_one("#gpu-tasks-1", Input).value = "4"
            step.query_one("#checkbox-1", Checkbox).value = True
            await pilot.pause()
            await self.press(app, pilot, "#next")

            self.assertIsInstance(app.screen, AlgorithmsStep)
            boxes = {str(box.label): box for box in app.screen.query(Checkbox)}
            for name in ("bine_hier_nccl", "tree_nccl"):
                boxes[f"(my fork) {name}"].value = True
            await pilot.pause()
            app.screen._AlgorithmsStep__store_selections()

        library = self.session.libraries[0]
        chosen = library.algorithms[CollectiveType.ALLREDUCE]
        self.assertEqual([a.name for a in chosen], ["tree_nccl", "bine_hier_nccl"])
        self.assertEqual(calculate_case_counts(self.session).runnable, 4)
        summary = build_effective_summary(self.session, TUI_DIR, git_description="x")
        self.assertIn("uses the existing build", summary)
        self.assertIn("protocols=SIMPLE/LL, NCCL_X=HIER", summary)

    async def test_edit_rename_and_remove(self):
        self.save(variables={"NCCL_Y": "1"})
        app = StepApp(self.session)
        async with app.run_test(size=(140, 60)) as pilot:
            await pilot.pause()
            app.screen.query_one("#lib-sel-1", Select).value = "fork"
            await pilot.pause()
            app.screen.query_one("#gpu-tasks-1", Input).value = "4"
            await self.press(app, pilot, "#custom-libraries")
            form = app.screen
            form.query_one("#custom-entry", Select).value = "fork"
            await pilot.pause()
            self.assertIn("NCCL_Y", form.query_one("#custom-vars", TextArea).text)
            form.query_one("#custom-desc", Input).value = "changed"
            await self.press(app, pilot, "#custom-save")
            await self.press(app, pilot, "#custom-close")
            # The row keeps its selection and tasks.
            self.assertEqual(app.screen.query_one("#lib-sel-1", Select).value, "fork")
            self.assertEqual(app.screen.query_one("#gpu-tasks-1", Input).value, "4")
            entry = custom_libs.load_entries("local")["fork"]
            self.assertEqual((entry["desc"], entry["vars"]), ("changed", {"NCCL_Y": "1"}))

            await self.press(app, pilot, "#custom-libraries")
            form = app.screen
            form.query_one("#custom-entry", Select).value = "fork"
            await pilot.pause()
            await self.press(app, pilot, "#custom-remove")
            self.assertIn("fork", custom_libs.load_entries("local"))
            await self.press(app, pilot, "#custom-remove")
            self.assertEqual(custom_libs.load_entries("local"), {})
            await self.press(app, pilot, "#custom-close")
            self.assertTrue(app.screen.query_one("#lib-sel-1", Select).is_blank())

    async def test_an_unusable_library_is_explained_not_offered(self):
        self.save()
        (self.tree / "build" / "lib" / "libnccl.so").unlink()
        app = StepApp(self.session)
        async with app.run_test(size=(140, 60)) as pilot:
            await pilot.pause()
            self.assertIn("no built NCCL", self.text(app, "#custom-problems"))
        self.assertNotIn("fork", lib_get_libraries("local")["LIBRARY"])

    async def test_a_broken_file_is_not_overwritten(self):
        path = custom_libs.custom_file("local")
        path.write_text("{ not json")
        app = StepApp(self.session)
        async with app.run_test(size=(140, 60)) as pilot:
            await pilot.pause()
            await self.press(app, pilot, "#custom-libraries")
            self.assertIn("not valid", self.text(app, "#custom-error"))
            self.assertTrue(app.screen.query_one("#custom-save", Button).disabled)
        self.assertEqual(path.read_text(), "{ not json")


if __name__ == "__main__":
    unittest.main()
