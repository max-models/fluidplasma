#!/usr/bin/env bash
# Fetch fluidplasma's runs from the profiling catalogue into profiling/data (only fluidplasma's
# folder). Without network it warns and keeps the runs fetched before, if any: the docs build
# without them.
set -euo pipefail
cd "$(dirname "$0")"
new=$(mktemp -d data.XXXXXX)
trap 'rm -rf "$new"' EXIT
if git clone -q --depth 1 --filter=blob:none --sparse \
    https://github.com/max-models/profiling-catalog "$new" &&
    git -C "$new" sparse-checkout set fluidplasma; then
    rm -rf data
    mv "$new" data
else
    echo "warning: the profiling runs could not be fetched; the docs show those of the last fetch" >&2
fi
