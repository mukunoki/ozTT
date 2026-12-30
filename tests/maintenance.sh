#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from the repository root via make test-tools. No device is opened.
set -euo pipefail
build=$1
format=$2
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

reject() {
    local reason=$1
    shift
    if "$@" >"$tmp/log" 2>&1; then
        printf 'Unexpected success: %s\n' "$*" >&2
        exit 1
    fi
    grep -Fq -- "$reason" "$tmp/log" || { cat "$tmp/log" >&2; exit 1; }
}

# A complete relocated tree is accepted. Even a same-size edit in a shared
# header must reject an explicit path instead of falling back to another tree.
for group in common ozaki1 ozaki2; do
    mkdir -p "$tmp/$group"
    cp -R "src/backend/$group/kernels" "$tmp/$group/"
done
check=("$build/ozTTgemm_test" --host-only "$tmp")
"${check[@]}"
header=$tmp/common/kernels/f64_tf.h
mv "$header" "$tmp/original"
reject "$header" "${check[@]}"
sed '1s/^../XX/' "$tmp/original" >"$header"
reject "$header" "${check[@]}"

list=("$build/ozTTgemm_evaluate" --list --suite table --formats "$format")
"${list[@]}" --sizes 32704 >"$tmp/plan"
grep -q "^table,32704,I,$format," "$tmp/plan"
reject '32-bit offsets' "${list[@]}" --sizes 32768
reject '32-bit offsets' "${list[@]}" --phi-size 32768
reject 'duplicate value in --sizes' "${list[@]}" --sizes 128,128
reject 'duplicate value in --formats' "$build/ozTTgemm_evaluate" --list --formats "$format,$format"
reject 'duplicate value in --phis' "${list[@]}" --phis 1,1.0
reject 'repeated option' "${list[@]}" --formats "$format"
if grep -q 'DECLARE(BFP8,' "$build/formats.inc"; then
    "$build/ozTTgemm_evaluate" --list --suite phi --phis 1,1.0000000000001 >"$tmp/plan"
    grep -Fq ',BFP8,1,0,' "$tmp/plan"
    grep -Fq ',BFP8,1.0000000000001,0,' "$tmp/plan"
fi

# clean must leave unknown directories and unrelated contents alone.
mkdir "$tmp/out"
touch "$tmp/out/test.o" "$tmp/out/keep"
make -s BUILD_DIR="$tmp/out" clean
test -f "$tmp/out/test.o"
make -s BUILD_DIR="$tmp/out" "$tmp/out/.build-config"
make -s BUILD_DIR="$tmp/out" clean
test ! -e "$tmp/out/test.o"
test -f "$tmp/out/keep"
echo 'kernel, evaluator and cleanup checks passed'
