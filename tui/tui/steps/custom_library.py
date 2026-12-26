# Copyright (c) 2025 Daniele De Sensi e Saverio Pasqualoni
# Licensed under the MIT License

"""Form to add, edit or remove an NCCL build or fork of the user."""

import json
from typing import Any, Dict, Optional

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Input, Label, Select, Static, Switch, TextArea

import custom_libs
from custom_libs import CustomLibraryError

NEW_LIBRARY = "\0new"

EXAMPLE_VARIANTS = """\
{
  "my-variant": {
    "algo": "BINE",
    "vars": {"NCCL_BINE_VARIANT": "HIER"}
  }
}"""


def _json_object(text: str, field: str) -> Dict[str, Any]:
    if not text.strip():
        return {}
    try:
        value = json.loads(text)
    except ValueError as error:
        raise CustomLibraryError(f"{field}: {error}") from error
    if not isinstance(value, dict):
        raise CustomLibraryError(f"{field} must be a JSON object")
    return value


def _to_json(value: Dict[str, Any]) -> str:
    return json.dumps(value, indent=2) if value else ""


def _csv(text: str) -> list:
    return [item.strip() for item in text.split(",") if item.strip()]


class CustomLibraryScreen(ModalScreen[bool]):
    """Dismisses with True when the custom file changed."""

    BINDINGS = [("escape", "close", "Close")]

    def __init__(self, env: str) -> None:
        super().__init__()
        self.env = env
        self.changed = False
        self.current: Optional[str] = None      # entry being edited
        self.entries: Dict[str, Any] = {}
        self.confirm_remove = False

    def compose(self) -> ComposeResult:
        def field(label: str, widget) -> Horizontal:
            return Horizontal(
                Static(label, classes="field-label-small"), widget, classes="form-row"
            )

        with Vertical(id="custom-dialog"):
            yield Static("Custom NCCL libraries", classes="field-label")
            with VerticalScroll(id="custom-form"):
                yield field("Library", Select(
                    [("New library", NEW_LIBRARY)], id="custom-entry", allow_blank=False
                ))
                yield field("Name", Input(id="custom-name", placeholder="nccl-bine"))
                yield field("Path", Input(
                    id="custom-path",
                    placeholder="NCCL source tree, or directory with include/ and lib/",
                ))
                yield Label("", id="custom-status")
                yield field("Description", Input(id="custom-desc"))
                yield field("Modules", Input(
                    id="custom-modules",
                    placeholder="gcc/12.2.0, cuda/12.2, openmpi/...",
                ))
                yield field("CUDA version", Input(
                    id="custom-cuda", placeholder="taken from the cuda/ module"
                ))
                yield field("Protocols", Input(
                    id="custom-protocols",
                    placeholder="SIMPLE, LL, LL128, DEFAULT; empty: all available",
                ))
                yield field("Build", Select(
                    [("use the build that is in the path", "existing"),
                     ("PICO builds it in build/forks", "build")],
                    id="custom-mode", allow_blank=False,
                ))
                yield field("Rebuild at every run", Switch(id="custom-before-run"))
                yield field("Copy library per run", Switch(True, id="custom-snapshot"))
                yield field("Parallel jobs", Input("16", id="custom-jobs", type="integer"))
                yield Static("Build arguments (JSON)", classes="field-label")
                yield TextArea(id="custom-args", classes="custom-json")
                yield Static("Variables for every run (JSON)", classes="field-label")
                yield TextArea(id="custom-vars", classes="custom-json")
                yield Static(
                    "Variants (JSON): algorithms with their own variables",
                    classes="field-label",
                )
                yield TextArea(
                    id="custom-variants", classes="custom-json",
                    placeholder=EXAMPLE_VARIANTS,
                )
            yield Label("", id="custom-error", classes="error", markup=False)
            yield Horizontal(
                Button("Save", id="custom-save"),
                Button("Remove", id="custom-remove"),
                Button("Close", id="custom-close"),
                classes="custom-buttons",
            )
        yield Footer()

    def on_mount(self) -> None:
        self._reload(None)

    # ─── Entry <-> form ─────────────────────────────────────────────────────────

    def _reload(self, select: Optional[str]) -> None:
        try:
            self.entries = custom_libs.load_entries(self.env)
        except CustomLibraryError as error:
            # Saving would overwrite a file that the user has to repair first.
            self.entries = {}
            self._show_error(str(error))
            self.query_one("#custom-save", Button).disabled = True
        chooser = self.query_one("#custom-entry", Select)
        with self.prevent(Select.Changed):
            chooser.set_options(
                [("New library", NEW_LIBRARY), *((name, name) for name in self.entries)]
            )
            chooser.value = select or NEW_LIBRARY
        self._fill(select)

    def _fill(self, name: Optional[str]) -> None:
        self.current = name
        entry = self.entries.get(name, {}) if name else {}
        entry = entry if isinstance(entry, dict) else {}
        load, build = entry.get("load", {}), entry.get("build", {})
        values = {
            "name": name or "",
            "path": load.get("path", ""),
            # A generated description would keep the old path after an edit.
            "desc": "" if entry.get("desc", "").startswith("Custom NCCL from ")
                    else entry.get("desc", ""),
            "modules": ", ".join(load.get("modules", [])),
            "cuda": entry.get("metadata", {}).get("GPU_LIB_VERSION", ""),
            "protocols": ", ".join(entry.get("protocols", [])),
            "jobs": str(build.get("jobs", 16)),
        }
        for field, value in values.items():
            self.query_one(f"#custom-{field}", Input).value = value
        mode = build.get("mode", "existing")
        self.query_one("#custom-mode", Select).value = (
            mode if mode in custom_libs.BUILD_MODES else "existing"
        )
        self.query_one("#custom-before-run", Switch).value = bool(build.get("before_run"))
        self.query_one("#custom-snapshot", Switch).value = bool(build.get("snapshot", True))
        for field, value in (
            ("args", build.get("args")),
            ("vars", entry.get("vars")),
            ("variants", entry.get("variants")),
        ):
            self.query_one(f"#custom-{field}", TextArea).text = _to_json(value or {})
        self.query_one("#custom-remove", Button).disabled = name is None
        self._reset_remove()
        self._show_status()

    def _collect(self) -> Dict[str, Any]:
        def text(field: str) -> str:
            return self.query_one(f"#custom-{field}", Input).value.strip()

        def data(field: str, label: str) -> Dict[str, Any]:
            return _json_object(self.query_one(f"#custom-{field}", TextArea).text, label)

        if not text("path"):
            raise CustomLibraryError("path is required")
        if not text("jobs").isdigit():
            raise CustomLibraryError("parallel jobs must be a positive integer")
        entry = custom_libs.make_entry(
            str(custom_libs.expand_path(text("path"))),
            modules=_csv(text("modules")),
            desc=text("desc"),
            build_mode=str(self.query_one("#custom-mode", Select).value),
            build_args=data("args", "Build arguments"),
            jobs=int(text("jobs")),
            before_run=self.query_one("#custom-before-run", Switch).value,
            snapshot=self.query_one("#custom-snapshot", Switch).value,
            gpu_lib_version=text("cuda") or None,
            protocols=[protocol.upper() for protocol in _csv(text("protocols"))],
            variables=data("vars", "Variables"),
            variants=data("variants", "Variants"),
        )
        # Keep what the form does not show, e.g. metadata added by hand.
        previous = self.entries.get(self.current, {}) if self.current else {}
        if isinstance(previous, dict):
            metadata = {**previous.get("metadata", {}), **entry["metadata"]}
            entry = {**previous, **entry, "metadata": metadata}
        return entry

    # ─── Messages ───────────────────────────────────────────────────────────────

    def _show_error(self, message: str) -> None:
        self.query_one("#custom-error", Label).update(message)

    def _show_status(self) -> None:
        path = self.query_one("#custom-path", Input).value.strip()
        message = ""
        if path:
            try:
                info = custom_libs.inspect(path)
                names = {name for table in info.algorithms.values() for name in table}
                state = "built" if info.built else "not built"
                message = f"NCCL {info.label}, {state}, algorithms: {', '.join(sorted(names))}"
            except (CustomLibraryError, OSError) as error:
                message = str(error)
        self.query_one("#custom-status", Label).update(message)

    def _reset_remove(self) -> None:
        self.confirm_remove = False
        self.query_one("#custom-remove", Button).label = "Remove"

    # ─── Events ─────────────────────────────────────────────────────────────────

    @on(Select.Changed, "#custom-entry")
    def _entry_chosen(self, event: Select.Changed) -> None:
        name = None if event.value == NEW_LIBRARY else str(event.value)
        if name == self.current:
            return      # set by _reload, which has filled the form already
        self._show_error("")
        self._fill(name)

    @on(Input.Changed, "#custom-path")
    def _path_changed(self) -> None:
        self._show_status()

    @on(Button.Pressed, "#custom-save")
    def _save(self) -> None:
        name = self.query_one("#custom-name", Input).value.strip()
        try:
            custom_libs.save_entry(self.env, name, self._collect(), replaces=self.current)
        except (CustomLibraryError, OSError) as error:
            self._show_error(str(error))
            return
        self.changed = True
        self._show_error("")
        self._reload(name)
        self.notify(f"{name} saved")

    @on(Button.Pressed, "#custom-remove")
    def _remove(self) -> None:
        if not self.current:
            return
        if not self.confirm_remove:
            self.confirm_remove = True
            self.query_one("#custom-remove", Button).label = "Really remove?"
            return
        try:
            custom_libs.remove_entry(self.env, self.current)
        except (CustomLibraryError, OSError) as error:
            self._show_error(str(error))
            return
        self.changed = True
        self._reload(None)

    @on(Button.Pressed, "#custom-close")
    def action_close(self) -> None:
        self.dismiss(self.changed)
