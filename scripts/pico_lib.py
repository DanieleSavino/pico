#!/usr/bin/env python3
# Copyright (c) 2025 Daniele De Sensi e Saverio Pasqualoni
# Licensed under the MIT License

"""
Manage your own NCCL builds and forks, so that the TUI can select them.

  pico_lib.py add nccl-bine --env leonardo --path ~/dev/nccl \\
      --modules gcc/12.2.0,cuda/12.2,openmpi/4.1.6--gcc--12.2.0-cuda-12.2 \\
      --variant hier-send:BINE:NCCL_BINE_VARIANT=HIER,NCCL_BINE_BUFFER_MANAGEMENT=SEND
  pico_lib.py check nccl-bine --env leonardo
  pico_lib.py build nccl-bine --env leonardo

Libraries are saved in config/environment/<env>/<env>_custom.json, which git
ignores. The file can also be edited by hand or from the TUI.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

if sys.version_info < (3, 8):
    sys.exit("pico_lib.py needs Python 3.8 or later, e.g. module load python")

PICO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PICO_DIR / "tui"))

import custom_libs  # noqa: E402
from custom_libs import CustomLibraryError  # noqa: E402

BUILD_SCRIPT = """
source scripts/utils.sh || exit 1
load_modules "$LIB_0_MODULES" || exit 1
build_custom_lib 0
"""


def _assignment(text):
    name, separator, value = text.partition("=")
    if not separator or not name:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    return name, value


def _variant(text):
    parts = text.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"expected NAME:ALGORITHM:VAR=VALUE[,VAR=VALUE...], got {text!r}"
        )
    name, algorithm, variables = parts
    return name, {
        "algo": algorithm,
        "vars": dict(_assignment(item) for item in variables.split(",")),
    }


def _csv(text):
    return [item.strip() for item in text.split(",") if item.strip()]


def get_entry(arguments):
    entries = custom_libs.load_entries(arguments.env)
    if arguments.name not in entries:
        known = ", ".join(entries) or "none"
        raise CustomLibraryError(
            f"no custom library {arguments.name!r} in {arguments.env} (known: {known})"
        )
    return entries[arguments.name]


def command_add(arguments):
    entry = custom_libs.make_entry(
        str(custom_libs.expand_path(arguments.path)),
        modules=arguments.modules,
        desc=arguments.desc,
        build_mode="build" if arguments.build else "existing",
        build_args=dict(arguments.build_arg),
        jobs=arguments.jobs,
        before_run=arguments.build_before_run,
        snapshot=not arguments.no_snapshot,
        gpu_lib_version=arguments.cuda_version,
        protocols=[protocol.upper() for protocol in arguments.protocols],
        variables=dict(arguments.var),
        variants=dict(arguments.variant),
    )
    custom_libs.save_entry(
        arguments.env, arguments.name, entry,
        replaces=arguments.name if arguments.replace else None,
    )
    print(f"Saved in {custom_libs.custom_file(arguments.env)}")
    command_check(arguments)


def command_list(arguments):
    libraries, problems = custom_libs.load_resolved(arguments.env)
    if not libraries and not problems:
        print(f"No custom libraries in {arguments.env}")
    for name, library in libraries.items():
        print(f"{name}\t{library['version']}\t{library['custom']['path']}")
    for name, problem in problems.items():
        print(f"{name}\tunusable: {problem}")


def command_show(arguments):
    print(json.dumps(get_entry(arguments), indent=2))


def command_check(arguments):
    library = custom_libs.resolve_entry(arguments.name, get_entry(arguments))
    custom = library["custom"]
    print(f"{arguments.name}: NCCL {library['version']}")
    print(f"  library:  {custom['prefix']}{'' if custom['built'] else ' (not built yet)'}")
    print(f"  modules:  {', '.join(custom['modules']) or 'none'}")
    for collective in custom_libs.NCCL_COLLECTIVES:
        algorithms = custom_libs.algorithms_for(custom, collective)
        if algorithms:
            print(f"  {collective}:")
        for name, algorithm in algorithms.items():
            variables = " ".join(f"{k}={v}" for k, v in algorithm["env"].items())
            print(f"    {name:<28} {','.join(algorithm['protocols']):<16} {variables}".rstrip())
    for warning in custom["warnings"]:
        print(f"  warning: {warning}")


def command_build(arguments):
    library = custom_libs.resolve_entry(arguments.name, get_entry(arguments))
    custom = library["custom"]
    build = custom["build"]
    if build["mode"] != "build":
        raise CustomLibraryError(
            f"{arguments.name} uses the build that is already in {custom['prefix']}; "
            "to let PICO build it in its own directory, set build.mode to 'build'"
        )
    environment = {
        **os.environ,
        "LIB_0_NAME": arguments.name,
        "LIB_0_PATH": custom["path"],
        "LIB_0_PREFIX": custom["prefix"],
        "LIB_0_MODULES": ",".join(custom["modules"]),
        "LIB_0_BUILD_MODE": "build",
        "LIB_0_BUILD_JOBS": str(arguments.jobs or build["jobs"]),
        "LIB_0_BUILD_ARGS": " ".join(build["args"]),
        **{f"LIB_0_BUILD_ARG_{name}": value for name, value in build["args"].items()},
    }
    return subprocess.run(
        ["bash", "-c", BUILD_SCRIPT], cwd=PICO_DIR, env=environment, check=False
    ).returncode


def command_remove(arguments):
    build_dir = custom_libs.private_build_dir(arguments.name)
    custom_libs.remove_entry(arguments.env, arguments.name)
    print(f"Removed {arguments.name} from {arguments.env}")
    if build_dir.is_dir():
        print(f"Its build is still in {build_dir}")


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, function, summary, *, named=True):
        subparser = commands.add_parser(name, help=summary, description=summary)
        subparser.set_defaults(function=function)
        if named:
            subparser.add_argument("name", help="name of the library")
        subparser.add_argument("--env", required=True, help="environment, e.g. leonardo")
        return subparser

    add = command("add", command_add, "register an NCCL source tree or installed NCCL")
    add.add_argument("--path", required=True,
                     help="NCCL source tree, or a directory with include/ and lib/")
    add.add_argument("--modules", type=_csv, default=[], metavar="A,B",
                     help="modules to load, in order")
    add.add_argument("--cuda-version", help="default: taken from the cuda/ module")
    add.add_argument("--desc", default="", help="description shown in the TUI")
    add.add_argument("--protocols", type=_csv, default=[], metavar="A,B",
                     help="SIMPLE, LL, LL128 or DEFAULT (NCCL chooses); "
                          "default: all that the algorithm has")
    add.add_argument("--var", type=_assignment, action="append", default=[],
                     metavar="NAME=VALUE", help="variable for every run")
    add.add_argument("--variant", type=_variant, action="append", default=[],
                     metavar="NAME:ALGO:VAR=VALUE[,...]",
                     help="extra algorithm entry with its own variables")
    add.add_argument("--build", action="store_true",
                     help="let PICO build it in build/forks (default: use <path>/build)")
    add.add_argument("--build-arg", type=_assignment, action="append", default=[],
                     metavar="NAME=VALUE", help="argument for NCCL's make")
    add.add_argument("--jobs", type=int, default=16, help="parallel make jobs")
    add.add_argument("--build-before-run", action="store_true",
                     help="rebuild at every submission, not only when missing")
    add.add_argument("--no-snapshot", action="store_true",
                     help="do not copy libnccl.so for each submission")
    add.add_argument("--replace", action="store_true", help="overwrite an existing entry")

    command("list", command_list, "list the custom libraries", named=False)
    command("show", command_show, "print an entry of the custom file")
    command("check", command_check, "show version, algorithms and problems")
    build = command("build", command_build, "build the library in build/forks")
    build.add_argument("--jobs", type=int, help="default: from the entry")
    command("remove", command_remove, "forget a library; no build is deleted")
    return parser.parse_args(argv)


def main(argv=None):
    arguments = parse_arguments(argv)
    try:
        return arguments.function(arguments) or 0
    except (CustomLibraryError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
