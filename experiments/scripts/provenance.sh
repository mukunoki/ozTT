#!/usr/bin/env bash
# Common paths for the Blackhole build and device runners.
PROV_IMAGE="${TT_IMAGE:-ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64@sha256:4a3c44e68374e6a0ac9db95f0db78e4888d80016728267fde0e93ba737894ea1}"
PROV_METAL_SRC="${TT_METAL_SRC:-$HOME/tt-metal-src}"
PROV_DEVICE="${TT_DEVICE:-/dev/tenstorrent/0}"
