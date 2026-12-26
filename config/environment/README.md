# Environment Configuration Guide

PICO supports two configuration systems:
- **TUI format** (recommended) — `config/environment/<name>/` with JSON files
- **Legacy CLI format** — `config/environments/<name>.sh` (see existing files for reference)

---

## Directory Structure

```
config/environment/<name>/
├── <name>_general.json       # Required
├── <name>_libraries.json     # Required
├── <name>_custom.json        # Optional, your own NCCL builds (ignored by git)
└── <name>_slurm.json         # Optional (only if slurm: true)
```

---

## Schema Reference

### `<name>_general.json`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | yes | Environment identifier |
| `desc` | string | yes | Human-readable description |
| `slurm` | bool | yes | `true` for SLURM clusters, `false` for local execution |
| `launcher` | string | recommended | MPI launcher command (for example, `"srun"` or `"mpiexec"`); legacy descriptors fall back to `srun`/`mpirun` based on `slurm` |
| `launcher_flags` | string | no | Arguments passed to every launcher invocation |
| `python_module` | string | no | Module to load for Python (e.g. `"python/3.11"`) |
| `other_var` | object | no | Extra environment variables to export (e.g. `{"UCX_IB_SL": "1"}`) |

### `<name>_libraries.json`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `NETWORK_LIB` | string | yes | Network library name (e.g. `"ucx"`) |
| `NETWORK_LIB_VERSION` | string | yes | Network library version |
| `LIBRARY` | object | yes | Map of library name to library entry |

**Library entry fields:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `desc` | string | yes | Human-readable description |
| `standard` | string | yes | `"mpi"` or `"nccl"` |
| `lib_type` | string | yes | `"Open-MPI"`, `"MPICH"`, `"Cray-MPICH"`, `"Intel-MPI"`, or `"nccl"` |
| `version` | string | yes | Library version |
| `compiler` | string | yes | Compiler wrapper (e.g. `"mpicc"`, `"cc"`, `"nvcc"`) |
| `load` | object | yes | Loading mechanism (see below) |
| `gpu` | object | no | GPU support: `{ "support": bool, "load": { ... } }` |
| `metadata` | object | no | Key-value pairs for result metadata CSV |

**Load mechanism:**

| Type | Fields | Description |
|------|--------|-------------|
| `"default"` | `{ "type": "default" }` | No special setup needed |
| `"module"` | `{ "type": "module", "module": "..." }` | Load via `module load` |
| `"env_var"` | `{ "type": "env_var", "vars": { "PATH": "...", ... } }` | Set environment variables |
| `"path"` | see `<name>_custom.json` below | Your own NCCL build or fork |

### `<name>_custom.json`

Your own NCCL builds and forks. The file is personal: git ignores it, and
`scripts/pico_lib.py` or the TUI ("Custom NCCL..." in the Libraries step) write
it. Its libraries appear in the TUI after those of `<name>_libraries.json`.

```bash
scripts/pico_lib.py add nccl-bine --env leonardo --path ~/dev/nccl \
    --modules gcc/12.2.0,cuda/12.2,openmpi/4.1.6--gcc--12.2.0-cuda-12.2 \
    --protocols SIMPLE,LL \
    --variant hier-send:BINE:NCCL_BINE_VARIANT=HIER,NCCL_BINE_BUFFER_MANAGEMENT=SEND
scripts/pico_lib.py check nccl-bine --env leonardo    # version, algorithms, warnings
```

It needs Python 3.8 or later. The other commands are `list`, `show`, `build`
and `remove`. An entry has the fields of a library entry, with `standard` and
`lib_type` set to `"nccl"`, plus:

| Field | Description |
|-------|-------------|
| `load.type` | `"path"` |
| `load.path` | NCCL source tree (its build is in `build/`), or a directory with `include/nccl.h` and `lib/libnccl.so` |
| `load.modules` | Modules to load, in order: compiler, CUDA, MPI |
| `build.mode` | `"existing"`: use the build that is in the path, never write to it. `"build"`: PICO builds the sources in `build/forks/<library>`, when missing or with `pico_lib.py build` |
| `build.args`, `build.jobs` | Arguments for NCCL's `make` (e.g. `NVCC_GENCODE`), and number of parallel jobs |
| `build.before_run` | `true`: run `make` again at every submission |
| `build.snapshot` | `true` (default): each submission uses its own copy of `libnccl.so`, so a rebuild cannot change queued jobs |
| `protocols` | Protocols to test: `SIMPLE`, `LL`, `LL128`, or `DEFAULT` to let NCCL choose. Empty: all that the algorithm has |
| `vars` | Environment variables for every run |
| `variants` | Extra algorithm entries, each with its own variables |

```json
"variants": {
  "hier-send": {
    "algo": "BINE",
    "collectives": ["allreduce"],
    "vars": { "NCCL_BINE_VARIANT": "HIER", "NCCL_BINE_BUFFER_MANAGEMENT": "SEND" }
  }
}
```

This adds `bine_hier-send_nccl`, saved in the results as
`bine_hier-send_nccl_simple`, `bine_hier-send_nccl_ll`, and so on.
`collectives` is optional.

The version is read from `libnccl.so` and includes the commit it was built from,
e.g. `2.30.4+gb06e2b9`. The algorithms are read from `src/device/generate.py` in
the sources, so a fork's own algorithms appear without further configuration;
without sources, PICO's list for that version is used. The list shows what the
sources support: some algorithms need specific hardware, and a build with
`ONLY_FUNCS` leaves some out. Results contain `lib_<i>_source.txt`, with path,
version, checksum, modules, build arguments and variables.

### `<name>_slurm.json`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `PARTITIONS` | object | yes | Map of partition name to partition entry |

**Partition entry fields:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `desc` | string | yes | Partition description |
| `is_gpu` | bool | yes | Whether this is a GPU partition |
| `gpus_per_node` | int | if GPU | Number of GPUs per node |
| `cpus_per_node` | int | yes | Number of CPUs per node |
| `sockets_per_node` | int | no | Sockets per node |
| `QOS` | object | yes | Map of QoS name to QoS entry |

**QoS entry fields:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `required` | bool | yes | Whether the QoS must be explicitly selected |
| `desc` | string | yes | QoS description |
| `nodes_limit` | object | yes | `{ "min": int, "max": int }` — node count range |
| `time_limit` | string | yes | Wall time limit (format `"HH:MM:SS"` or `"D-HH:MM:SS"`) |
| `extra_requirements` | object | no | Extra SLURM requirements (e.g. `{"tasks_per_node": 32, "gres": "gpu:4"}`) |

---

## Examples

### Local machine (no SLURM)

`mybox_general.json`:
```json
{
  "name": "mybox",
  "desc": "My development machine.",
  "slurm": false,
  "launcher": "mpiexec",
  "launcher_flags": "--map-by :OVERSUBSCRIBE"
}
```

`mybox_libraries.json`:
```json
{
  "NETWORK_LIB": "ucx",
  "NETWORK_LIB_VERSION": "1.14.0",
  "LIBRARY": {
    "Open MPI": {
      "desc": "Default system Open MPI.",
      "standard": "mpi",
      "lib_type": "Open-MPI",
      "version": "5.0.7",
      "compiler": "mpicc",
      "gpu": { "support": false },
      "load": { "type": "default" },
      "metadata": {
        "MPI_LIB_COMPILER": "gcc",
        "MPI_LIB_COMPILER_VERSION": "14.2.1"
      }
    },
    "Custom MPICH": {
      "desc": "Locally built MPICH.",
      "standard": "mpi",
      "lib_type": "MPICH",
      "version": "4.2.0",
      "compiler": "mpicc",
      "gpu": { "support": false },
      "load": {
        "type": "env_var",
        "vars": {
          "PATH": "/opt/mpich/bin:$PATH",
          "LD_LIBRARY_PATH": "/opt/mpich/lib:$LD_LIBRARY_PATH"
        }
      },
      "metadata": {
        "MPI_LIB_COMPILER": "gcc",
        "MPI_LIB_COMPILER_VERSION": "14.2.1"
      }
    }
  }
}
```

### SLURM cluster with GPU support

`supercloud_general.json`:
```json
{
  "name": "supercloud",
  "desc": "SuperCloud HPC cluster.",
  "slurm": true,
  "launcher": "srun",
  "python_module": "python/3.12.0",
  "other_var": {
    "UCX_MAX_RNDV_RAILS": "2"
  }
}
```

`supercloud_libraries.json`:
```json
{
  "NETWORK_LIB": "ucx",
  "NETWORK_LIB_VERSION": "1.15.0",
  "LIBRARY": {
    "Open MPI 5.0": {
      "desc": "Open MPI 5.0 with CUDA support.",
      "standard": "mpi",
      "lib_type": "Open-MPI",
      "version": "5.0.0",
      "compiler": "mpicc",
      "load": {
        "type": "module",
        "module": "openmpi/5.0.0--gcc--12.3.0"
      },
      "gpu": {
        "support": true,
        "load": {
          "type": "module",
          "module": "cuda/12.2"
        }
      },
      "metadata": {
        "MPI_LIB_COMPILER": "gcc",
        "MPI_LIB_COMPILER_VERSION": "12.3.0",
        "GPU_LIB": "CUDA",
        "GPU_LIB_VERSION": "12.2"
      }
    },
    "NCCL 2.20": {
      "desc": "NVIDIA NCCL for GPU collectives.",
      "standard": "nccl",
      "lib_type": "nccl",
      "version": "2.20.5",
      "compiler": "nvcc",
      "load": {
        "type": "module",
        "module": "nccl/2.20.5--cuda-12.2"
      },
      "gpu": {
        "support": true,
        "load": { "type": "default" }
      },
      "metadata": {
        "GPU_LIB": "CUDA",
        "GPU_LIB_VERSION": "12.2"
      }
    }
  }
}
```

`supercloud_slurm.json`:
```json
{
  "PARTITIONS": {
    "gpu_prod": {
      "desc": "Production GPU partition.",
      "is_gpu": true,
      "gpus_per_node": 4,
      "cpus_per_node": 64,
      "sockets_per_node": 2,
      "QOS": {
        "default": {
          "required": false,
          "desc": "Default QoS.",
          "nodes_limit": { "min": 2, "max": 64 },
          "time_limit": "24:00:00"
        },
        "long": {
          "required": true,
          "desc": "Long-running jobs.",
          "nodes_limit": { "min": 2, "max": 8 },
          "time_limit": "7-00:00:00",
          "extra_requirements": {
            "tasks_per_node": 64,
            "gres": "gpu:4"
          }
        }
      }
    },
    "cpu_prod": {
      "desc": "Production CPU partition.",
      "is_gpu": false,
      "cpus_per_node": 128,
      "sockets_per_node": 2,
      "QOS": {
        "default": {
          "required": false,
          "desc": "Default QoS.",
          "nodes_limit": { "min": 2, "max": 256 },
          "time_limit": "48:00:00"
        }
      }
    }
  }
}
```

---

## Step-by-step: Adding a New Environment

1. **Create the directory:** `mkdir config/environment/<name>/`
2. **Create `general.json`:** Set name, description, and whether the cluster uses SLURM
3. **Create `libraries.json`:** List all available MPI and NCCL libraries with their loading mechanism
4. **If SLURM, create `slurm.json`:** Define partitions and QoS options
5. **Verify:** Launch the TUI — the new environment will appear in the "Configure" step

See `config/environment/local/`, `config/environment/leonardo/`, and `config/environment/lumi/` for complete real-world examples.

---

## Legacy CLI Format

For the CLI workflow (being phased out), environments are shell scripts under `config/environments/<name>.sh`. Required variables include:

- `PICOCC` — MPI compiler wrapper
- `RUN` — job launcher (`mpiexec`, `srun`)
- `MPI_LIB` / `MPI_LIB_VERSION`
- `PARTITION_CPUS_PER_NODE` / `PARTITION_GPUS_PER_NODE`
- (non-local only) `PARTITION` / `PICO_ACCOUNT`
- `load_other_env_var()` — exported function for dynamic setup

See `config/environments/local.sh` for a working example.
