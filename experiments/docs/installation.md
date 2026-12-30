# Installation

For offline replay, use [the reproduction guide](reproducibility.md). The
device build below uses Linux on x86-64, Git, Bash, GNU coreutils, Python 3.12,
Podman and a built TT-Metalium tree. The host needs a working Tenstorrent
driver, access to the p150a and the 1 GiB huge-page mount before running a job.
All commands start in the research directory (`ozTT/experiments/`).

## TT-Metalium

The measurements used tt-metal commit `ec685d2af0a5374016b76f67b5677a12b360988a`.
The image digest is pinned in [scripts/provenance.sh](../scripts/provenance.sh).
If a compatible build already exists, set `TT_METAL_SRC` to that directory and
skip the clone and build portion below. For a new, dedicated tree, use

```bash
source scripts/provenance.sh
podman pull "$PROV_IMAGE"
git clone https://github.com/tenstorrent/tt-metal.git "$PROV_METAL_SRC"
git -C "$PROV_METAL_SRC" checkout --detach ec685d2af0a5374016b76f67b5677a12b360988a
git -C "$PROV_METAL_SRC" submodule update --init --recursive
podman run --rm -e HOME=/tmp -v "$PROV_METAL_SRC:/tt-metal" -w /tt-metal \
  "$PROV_IMAGE" bash -lc './build_metal.sh --build-programming-examples --enable-ccache --disable-profiler --without-python-bindings'
```

## Build and smoke test

```bash
JOBS=4 bash scripts/build.sh
bash scripts/smoke.sh
```

The build verifies the measured source files and compiles all targets from
[src/Makefile](../src/Makefile). At run time the device reads the kernel
sources from the same container path, `/home/user/tt/src`. Keep the source
tree together with the executables. Compiling for a different host can change
binary fingerprints because the build uses `-march=native`.

The smoke test prints the directory of its logs and both `VERIFY` records.
The first call can spend time compiling kernels. Device runs take a per-device
file lock. For full sweeps the temperature check expects one Blackhole sensor.

| Environment variable | Default or purpose |
|---|---|
| `TT_METAL_SRC` | `$HOME/tt-metal-src`, containing `build_Release/lib` |
| `TT_IMAGE` | Override the pinned image for a separate build |
| `TT_DEVICE` | `/dev/tenstorrent/0` |
| `TT_HUGEPAGES` | `/dev/hugepages-1G` |
| `TT_HOME_MOUNT` | Dedicated container home for the JIT cache under `$XDG_CACHE_HOME/ttgemm/home` or `$HOME/.cache/ttgemm/home` |
| `TT_DEVICE_LOCK_WAIT` | Seconds to wait for the device lock. Use 0 to fail immediately. |

## Optional OpenBLAS comparisons

The CPU comparisons and full-output checks use a separate image containing
GCC 12, OpenBLAS and libquadmath. Build it before those experiments.

```bash
podman build -f scripts/Dockerfile.dgemmref -t localhost/ttgemm-dgemmref:latest scripts
```

The [experiment guide](experiments.md) lists the NVIDIA dependencies separately.
