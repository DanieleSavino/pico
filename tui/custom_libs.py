# Copyright (c) 2025 Daniele De Sensi e Saverio Pasqualoni
# Licensed under the MIT License

"""
User-registered NCCL builds and forks.

Each environment can have a personal, git-ignored file next to its library list:

    config/environment/<env>/<env>_custom.json

It has the layout of `<env>_libraries.json`, with entries whose load type is
"path". This module reads, checks and writes that file, and works out what a
given NCCL tree contains (version, commit, algorithms).

Standard library only: it is shared by the TUI and `scripts/pico_lib.py`.
"""

import ast
import functools
import json
import mmap
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PICO_DIR = Path(__file__).resolve().parent.parent
ENV_DIR = PICO_DIR / "config" / "environment"
STOCK_ALGORITHMS_DIR = PICO_DIR / "config" / "algorithms" / "NCCL" / "NCCL"
FORK_BUILD_DIR = PICO_DIR / "build" / "forks"

LOAD_TYPE = "path"
BUILD_MODES = ("existing", "build")
PROTOCOLS = ("SIMPLE", "LL", "LL128")
# Pseudo-protocol: leave NCCL_PROTO unset, so that NCCL picks one.
DEFAULT_PROTOCOL = "DEFAULT"
# Pseudo-algorithm: leave NCCL_ALGO unset, so that NCCL (or its tuner) picks one.
DEFAULT_SELECTION = "default"

# PICO collective -> name in NCCL's generate.py
NCCL_COLLECTIVES = {
    "allgather": "AllGather",
    "allreduce": "AllReduce",
    "bcast": "Broadcast",
    "reduce": "Reduce",
    "reduce_scatter": "ReduceScatter",
}
# The element count is split among the ranks: PICO stops the run if it is too small.
SPLIT_COLLECTIVES = ("allgather", "reduce_scatter")

_LIBRARY_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$")
_VARIANT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,39}$")
_VARIABLE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MODULE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./+-]*$")

# Set by PICO itself for every run, or able to break the run if replaced.
_RESERVED_VARIABLES = {
    "NCCL_ALGO", "NCCL_PROTO", "NCCL_HOME", "PATH", "LD_LIBRARY_PATH",
    "LD_PRELOAD", "HOME", "SHELL", "IFS", "BASH_ENV", "ENV", "PWD", "USER",
    "COLLECTIVE_TYPE", "OUTPUT_LEVEL", "OUTPUT_DIR", "DATA_DIR", "SEGSIZE",
    "RUN", "RUNFLAGS", "SIZES", "TYPES", "ALGOS", "SKIP", "TIMESTAMP",
    "LOCATION", "N_NODES", "MODULES", "GENERAL_MODULES", "DEBUG_MODE",
    "DRY_RUN", "INSTRUMENT",
}
_RESERVED_PREFIXES = ("LIB_", "PICO_", "SLURM_", "SBATCH_", "BASH_FUNC_")


class CustomLibraryError(ValueError):
    """A custom library entry, or the tree it points to, cannot be used."""


# ----------------------------------------------------------------------------
# What is inside an NCCL tree
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class NcclInfo:
    source: Optional[Path]      # source tree, None for an installed prefix
    prefix: Path                # directory with include/ and lib/
    built: bool
    version: str                # e.g. 2.30.4
    commit: Optional[str]       # commit the library was built from, e.g. dcbdcbe-dirty
    branch: Optional[str] = None
    algorithms: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Version with the commit, so that two forks stay apart in the results."""
        if not self.commit or self.commit == "unknown":
            return self.version
        commit = re.sub(r"[^A-Za-z0-9]+", ".", self.commit).strip(".")
        return f"{self.version}+g{commit}"


def source_mismatch(info: NcclInfo) -> Optional[str]:
    """Explain when the library was built from another commit than the sources.

    The algorithm list is read from the sources, so the two may then disagree.
    """
    if not (info.built and info.source and info.commit):
        return None
    try:
        current = subprocess.run(
            ["git", "-C", str(info.source), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    built_from = info.commit.split("-")[0]
    if not re.fullmatch(r"[0-9a-f]{7,40}", built_from) or current.startswith(built_from):
        return None
    return (
        f"the library was built from commit {info.commit}, but the sources are at "
        f"{current[:len(built_from)]}: algorithms may differ until it is rebuilt"
    )


def expand_path(path: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path)))).absolute()


def _is_prefix(path: Path) -> bool:
    return (path / "include" / "nccl.h").is_file() and (
        path / "lib" / "libnccl.so"
    ).is_file()


def _is_source(path: Path) -> bool:
    return (path / "Makefile").is_file() and (path / "src" / "device").is_dir()


def library_identity(library: Path) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """(version, branch, commit) embedded in libnccl.so; None where missing.

    The library is asked, not the source tree: the tree may have moved on to
    another commit since the last build.
    """
    stat = library.stat()
    return _library_identity(str(library), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=32)
def _library_identity(path: str, _mtime: int, size: int):
    if size == 0:
        return None, None, None
    with open(path, "rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            version = re.search(rb"NCCL version (\d+\.\d+\.\d+)", data)
            git = re.search(rb"NCCL git version ([^\s\0]+) ([^\s\0]+)\0", data)
            return (
                version.group(1).decode() if version else None,
                git.group(1).decode() if git else None,
                git.group(2).decode() if git else None,
            )


def _header_version(header: Path) -> Optional[str]:
    text = header.read_text(errors="replace")
    parts = [
        re.search(rf"^#define\s+NCCL_{name}\s+(\d+)", text, re.MULTILINE)
        for name in ("MAJOR", "MINOR", "PATCH")
    ]
    return ".".join(part.group(1) for part in parts if part) if all(parts) else None


def _source_version(source: Path) -> Optional[str]:
    makefile = source / "makefiles" / "version.mk"
    if not makefile.is_file():
        return None
    text = makefile.read_text(errors="replace")
    parts = [
        re.search(rf"^NCCL_{name}\s*:?=\s*(\d+)", text, re.MULTILINE)
        for name in ("MAJOR", "MINOR", "PATCH")
    ]
    return ".".join(part.group(1) for part in parts if part) if all(parts) else None


def parse_generator(script: Path) -> Dict[str, Dict[str, List[str]]]:
    """Read {collective: {algorithm: [protocols]}} from src/device/generate.py.

    The script is parsed, never executed: running it deletes the files of its
    output directory.
    """
    try:
        tree = ast.parse(script.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError) as error:
        raise CustomLibraryError(f"cannot read {script}: {error}") from error

    constants: Dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in (
                "algos_of_coll",
                "all_protos",
            ):
                try:
                    constants[target.id] = ast.literal_eval(node.value)
                except ValueError:
                    pass

    by_collective = constants.get("algos_of_coll")
    if not isinstance(by_collective, dict):
        raise CustomLibraryError(f"no algorithm table (algos_of_coll) in {script}")
    known = constants.get("all_protos") or PROTOCOLS
    protocols = [name for name in PROTOCOLS if name in known]
    every_protocol = _algorithms_with_every_protocol(tree)

    result: Dict[str, Dict[str, List[str]]] = {}
    for collective, nccl_name in NCCL_COLLECTIVES.items():
        algorithms = [name for name in by_collective.get(nccl_name, []) if name]
        if algorithms:
            result[collective] = {
                name: (
                    list(protocols)
                    if name in every_protocol
                    else [p for p in protocols if p == "SIMPLE"]
                )
                for name in algorithms
            }
    return result


def _algorithms_with_every_protocol(tree: ast.Module) -> Tuple[str, ...]:
    """The tuple in `if proto!="SIMPLE" and algo not in (...): return None`."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        constants = {
            item.value for item in ast.walk(node.test) if isinstance(item, ast.Constant)
        }
        if "SIMPLE" not in constants:
            continue
        for compare in ast.walk(node.test):
            if (
                isinstance(compare, ast.Compare)
                and isinstance(compare.left, ast.Name)
                and compare.left.id == "algo"
                and isinstance(compare.ops[0], ast.NotIn)
            ):
                try:
                    return tuple(ast.literal_eval(compare.comparators[0]))
                except ValueError:
                    pass
    return ("RING", "TREE")


def _version_tuple(version: str) -> Tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version.split("+")[0])[:3])


def _stock_algorithms(version: str) -> Dict[str, Dict[str, List[str]]]:
    """PICO's own NCCL list, for installed libraries that come without sources."""
    result: Dict[str, Dict[str, List[str]]] = {}
    for collective in NCCL_COLLECTIVES:
        path = STOCK_ALGORITHMS_DIR / f"{collective}.json"
        if not path.is_file():
            continue
        result[collective] = {
            meta["selection"].upper(): (
                list(PROTOCOLS)
                if meta["selection"] in ("ring", "tree")
                else ["SIMPLE"]
            )
            for meta in json.loads(path.read_text()).values()
            if _version_tuple(meta["version"]) <= _version_tuple(version)
        }
    return result


def private_build_dir(name: str) -> Path:
    """Where PICO builds a fork itself, away from the fork's own build directory."""
    return FORK_BUILD_DIR / re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def inspect(path: str, *, prefix: Optional[Path] = None) -> NcclInfo:
    """Describe the NCCL source tree or installed prefix at `path`."""
    root = expand_path(path)
    if not root.is_dir():
        raise CustomLibraryError(f"{root} is not a directory")

    source = root if _is_source(root) else None
    if source is None:
        if not _is_prefix(root):
            raise CustomLibraryError(
                f"{root} is neither an NCCL source tree nor an installed NCCL "
                "(include/nccl.h and lib/libnccl.so)"
            )
        if _is_source(root.parent) and root.name == "build":
            source = root.parent
        prefix = root
    elif prefix is None:
        prefix = root / "build"

    built = _is_prefix(prefix)
    version = branch = commit = None
    if built:
        version, branch, commit = library_identity(prefix / "lib" / "libnccl.so")
        version = version or _header_version(prefix / "include" / "nccl.h")
    if version is None and source is not None:
        version = _source_version(source)
    if version is None:
        raise CustomLibraryError(f"cannot find the NCCL version of {root}")

    generator = source / "src" / "device" / "generate.py" if source else None
    algorithms = (
        parse_generator(generator)
        if generator and generator.is_file()
        else _stock_algorithms(version)
    )
    return NcclInfo(source, prefix, built, version, commit, branch, algorithms)


# ----------------------------------------------------------------------------
# Entries of the custom file
# ----------------------------------------------------------------------------

def make_entry(
    path: str,
    *,
    modules: List[str],
    desc: str = "",
    build_mode: str = "existing",
    build_args: Optional[Dict[str, str]] = None,
    jobs: int = 16,
    before_run: bool = False,
    snapshot: bool = True,
    gpu_lib_version: Optional[str] = None,
    protocols: Optional[List[str]] = None,
    variables: Optional[Dict[str, str]] = None,
    variants: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cuda = next(
        (m.split("/", 1)[1] for m in modules if m.lower().startswith("cuda/")), None
    )
    return {
        "desc": desc or f"Custom NCCL from {path}",
        "standard": "nccl",
        "lib_type": "nccl",
        "version": "auto",
        "compiler": "mpicc",
        "load": {"type": LOAD_TYPE, "path": path, "modules": list(modules)},
        "build": {
            "mode": build_mode,
            "args": dict(build_args or {}),
            "jobs": jobs,
            "before_run": before_run,
            "snapshot": snapshot,
        },
        "gpu": {"support": True, "load": {"type": "default"}},
        "metadata": {
            "GPU_LIB": "CUDA",
            "GPU_LIB_VERSION": gpu_lib_version or cuda or "",
        },
        "protocols": list(protocols or []),
        "vars": dict(variables or {}),
        "variants": dict(variants or {}),
    }


def _check_variables(variables: Any, where: str, errors: List[str]) -> None:
    if not isinstance(variables, dict):
        errors.append(f"{where} must be an object of NAME: value")
        return
    for name, value in variables.items():
        if not isinstance(name, str) or not _VARIABLE_RE.fullmatch(name):
            errors.append(f"{where}: {name!r} is not a valid variable name")
        elif name in _RESERVED_VARIABLES or name.startswith(_RESERVED_PREFIXES):
            errors.append(f"{where}: {name} is managed by PICO and cannot be set here")
        if not isinstance(value, str) or re.search(r"[\x00\r\n]", value):
            errors.append(f"{where}: the value of {name} must be a one-line string")


def validate_entry(name: str, entry: Any) -> List[str]:
    """Problems of an entry by itself, without looking at the path."""
    errors: List[str] = []
    if not isinstance(name, str) or not _LIBRARY_NAME_RE.fullmatch(name):
        errors.append(
            "name: use up to 64 letters, digits, spaces, dots, dashes or underscores"
        )
    if not isinstance(entry, dict):
        return errors + ["the entry must be an object"]
    if (
        str(entry.get("standard", "")).lower() != "nccl"
        or str(entry.get("lib_type", "")).lower() != "nccl"
    ):
        errors.append("standard and lib_type must be nccl")

    load = entry.get("load")
    if not isinstance(load, dict) or load.get("type") != LOAD_TYPE:
        errors.append(f"load.type must be {LOAD_TYPE!r}")
    else:
        if not isinstance(load.get("path"), str) or not load["path"].strip():
            errors.append("load.path is required")
        elif re.search(r"[\x00\r\n:]", load["path"]):
            errors.append("load.path contains characters that cannot be used in a path")
        modules = load.get("modules", [])
        if not isinstance(modules, list) or not all(
            isinstance(module, str) and _MODULE_RE.fullmatch(module)
            for module in modules
        ):
            errors.append("load.modules must be a list of module names")

    build = entry.get("build", {})
    if not isinstance(build, dict):
        errors.append("build must be an object")
    else:
        if build.get("mode", "existing") not in BUILD_MODES:
            errors.append(f"build.mode must be one of: {', '.join(BUILD_MODES)}")
        jobs = build.get("jobs", 16)
        if not isinstance(jobs, int) or isinstance(jobs, bool) or jobs < 1:
            errors.append("build.jobs must be a positive integer")
        for key in ("before_run", "snapshot"):
            if not isinstance(build.get(key, False), bool):
                errors.append(f"build.{key} must be true or false")
        arguments = build.get("args", {})
        if not isinstance(arguments, dict) or not all(
            isinstance(key, str)
            and _VARIABLE_RE.fullmatch(key)
            and isinstance(value, str)
            and not re.search(r"[\x00\r\n]", value)
            for key, value in arguments.items()
        ):
            errors.append("build.args must be an object of make variables")
        elif "BUILDDIR" in arguments:
            errors.append("build.args: BUILDDIR is chosen by PICO")

    metadata = entry.get("metadata", {})
    if not isinstance(metadata, dict) or not metadata.get("GPU_LIB_VERSION"):
        errors.append(
            "metadata.GPU_LIB_VERSION is required (taken from a cuda/<version> module)"
        )

    protocols = entry.get("protocols", [])
    allowed = PROTOCOLS + (DEFAULT_PROTOCOL,)
    if not isinstance(protocols, list) or any(p not in allowed for p in protocols):
        errors.append(f"protocols must be a list of: {', '.join(allowed)}")

    _check_variables(entry.get("vars", {}), "vars", errors)

    variants = entry.get("variants", {})
    if not isinstance(variants, dict):
        errors.append("variants must be an object")
    else:
        seen: Dict[str, str] = {}
        for variant, data in variants.items():
            where = f"variants.{variant}"
            if not isinstance(variant, str) or not _VARIANT_NAME_RE.fullmatch(variant):
                errors.append(f"{where}: use up to 40 letters, digits or dashes")
                continue
            if not isinstance(data, dict):
                errors.append(f"{where} must be an object")
                continue
            algorithm = data.get("algo")
            if not isinstance(algorithm, str) or not algorithm.strip():
                errors.append(f"{where}.algo is required")
            else:
                key = f"{_runtime_name(algorithm)}/{variant.lower()}"
                if key in seen:
                    errors.append(f"{where} and variants.{seen[key]} have the same name")
                seen[key] = variant
            collectives = data.get("collectives", [])
            if not isinstance(collectives, list) or any(
                c not in NCCL_COLLECTIVES for c in collectives
            ):
                errors.append(
                    f"{where}.collectives must be a list of: "
                    f"{', '.join(NCCL_COLLECTIVES)}"
                )
            if not data.get("vars"):
                errors.append(f"{where}.vars is required")
            else:
                _check_variables(data["vars"], f"{where}.vars", errors)
    return errors


def _runtime_name(algorithm: str) -> str:
    """generate.py's NVLS_TREE is NVLSTree in NCCL_ALGO (case does not matter)."""
    return algorithm.replace("_", "").upper()


def resolve_entry(name: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    """Check an entry against its tree and fill in what PICO derives from it."""
    errors = validate_entry(name, entry)
    if errors:
        raise CustomLibraryError("; ".join(errors))

    load = entry["load"]
    build = {
        "mode": "existing", "args": {}, "jobs": 16,
        "before_run": False, "snapshot": True, **entry.get("build", {}),
    }
    if build["mode"] == "build":
        info = inspect(load["path"], prefix=private_build_dir(name))
        if not _is_source(expand_path(load["path"])):
            raise CustomLibraryError("build.mode is 'build', but the path has no NCCL sources")
    else:
        info = inspect(load["path"])
        if not info.built:
            raise CustomLibraryError(
                f"{info.prefix} has no built NCCL; build it, or set build.mode to 'build'"
            )

    known = {
        _runtime_name(algorithm): algorithm
        for algorithms in info.algorithms.values()
        for algorithm in algorithms
    }
    for variant, data in entry.get("variants", {}).items():
        if _runtime_name(data["algo"]) not in known:
            raise CustomLibraryError(
                f"variants.{variant}: {info.version} has no algorithm {data['algo']} "
                f"(it has {', '.join(sorted(known.values()))})"
            )

    resolved = {key: value for key, value in entry.items()}
    resolved["version"] = info.label
    resolved["custom"] = {
        "path": str(expand_path(load["path"])),
        "prefix": str(info.prefix),
        "built": info.built,
        "modules": list(load.get("modules", [])),
        "build": build,
        "protocols": list(entry.get("protocols", [])),
        "vars": dict(entry.get("vars", {})),
        "variants": dict(entry.get("variants", {})),
        "algorithms": info.algorithms,
        "warnings": _entry_warnings(info, build),
    }
    return resolved


def _entry_warnings(info: NcclInfo, build: Dict[str, Any]) -> List[str]:
    warnings = []
    mismatch = source_mismatch(info)
    if mismatch:
        warnings.append(mismatch)
    if build["args"].get("ONLY_FUNCS"):
        warnings.append(
            "ONLY_FUNCS leaves kernels out of the build: some of the listed "
            "algorithms may not be available"
        )
    if info.source is None:
        warnings.append(
            "no NCCL sources: algorithms come from PICO's own list for this version"
        )
    return warnings


def algorithms_for(custom: Dict[str, Any], collective: str) -> Dict[str, Dict[str, Any]]:
    """Algorithms of a resolved library, in the layout of config/algorithms/*.json.

    Two extra keys tell the scripts exactly what to run: `protocols` and `env`.
    """
    available = custom["algorithms"].get(collective)
    if not available:
        return {}

    wanted = custom["protocols"]
    constraints = (
        [{"key": "count", "conditions": [{"operator": ">=", "value": "comm_sz"}]}]
        if collective in SPLIT_COLLECTIVES
        else []
    )

    def describe(desc: str, selection: str, protocols: List[str], env, tags):
        return {
            "desc": desc, "version": "0", "selection": selection,
            "constraints": constraints, "tags": tags,
            "protocols": protocols, "env": dict(env),
        }

    result = {
        "default_nccl": describe(
            "NCCL's own choice of algorithm and protocol.",
            DEFAULT_SELECTION, [DEFAULT_PROTOCOL], {}, ["default"],
        )
    }
    for algorithm, supported in available.items():
        protocols = [
            p for p in (wanted or supported) if p in supported or p == DEFAULT_PROTOCOL
        ]
        if not protocols:
            continue
        runtime = _runtime_name(algorithm)
        base = runtime.lower()
        result[f"{base}_nccl"] = describe(
            f"NCCL {algorithm}, protocols: {', '.join(protocols)}.",
            runtime, protocols, {}, [base, collective],
        )
        for variant, data in custom["variants"].items():
            limited_to = data.get("collectives") or [collective]
            if _runtime_name(data["algo"]) != runtime or collective not in limited_to:
                continue
            settings = " ".join(f"{k}={v}" for k, v in data["vars"].items())
            result[f"{base}_{variant.lower()}_nccl"] = describe(
                f"NCCL {algorithm} with {settings}, protocols: {', '.join(protocols)}.",
                runtime, protocols, data["vars"], [base, collective, "variant"],
            )
    return result


# ----------------------------------------------------------------------------
# The file
# ----------------------------------------------------------------------------

def custom_file(env: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", env) or not (ENV_DIR / env).is_dir():
        raise CustomLibraryError(f"unknown environment {env!r}")
    return ENV_DIR / env / f"{env}_custom.json"


def stock_names(env: str) -> List[str]:
    path = ENV_DIR / env / f"{env}_libraries.json"
    return list(json.loads(path.read_text()).get("LIBRARY", {})) if path.is_file() else []


def load_entries(env: str) -> Dict[str, Any]:
    path = custom_file(env)
    if not path.is_file():
        return {}
    try:
        entries = json.loads(path.read_text(encoding="utf-8")).get("LIBRARY", {})
    except (ValueError, AttributeError) as error:
        raise CustomLibraryError(f"{path} is not valid: {error}") from error
    if not isinstance(entries, dict):
        raise CustomLibraryError(f"{path}: LIBRARY must be an object")
    return entries


def _write_entries(env: str, entries: Dict[str, Any]) -> None:
    path = custom_file(env)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump({"LIBRARY": entries}, output, indent=2)
            output.write("\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def save_entry(env: str, name: str, entry: Dict[str, Any], *, replaces: Optional[str] = None) -> None:
    """Add or update an entry; `replaces` is its previous name when renaming."""
    entries = load_entries(env)
    if name in stock_names(env):
        raise CustomLibraryError(f"{name!r} is already a library of {env}")
    if name in entries and name != replaces:
        raise CustomLibraryError(f"{name!r} already exists; edit it or pick another name")
    resolve_entry(name, entry)
    if replaces and replaces != name:
        entries.pop(replaces, None)
    entries[name] = entry
    _write_entries(env, entries)


def remove_entry(env: str, name: str) -> None:
    entries = load_entries(env)
    if name not in entries:
        raise CustomLibraryError(f"no custom library {name!r} in {env}")
    del entries[name]
    _write_entries(env, entries)


def load_resolved(env: str) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """({name: resolved entry}, {name: problem}); one bad entry hides only itself."""
    libraries: Dict[str, Any] = {}
    problems: Dict[str, str] = {}
    try:
        entries = load_entries(env)
    except CustomLibraryError as error:
        return {}, {custom_file(env).name: str(error)}
    stock = stock_names(env)
    for name, entry in entries.items():
        if name in stock:
            problems[name] = "has the name of a library that PICO already defines"
            continue
        try:
            libraries[name] = resolve_entry(name, entry)
        except (CustomLibraryError, OSError) as error:
            problems[name] = str(error)
    return libraries, problems

