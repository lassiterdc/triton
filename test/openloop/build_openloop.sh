#!/usr/bin/env bash
# The fork's one build entry point for the open-loop driver (test/openloop/openloop_driver.c).
#
# Builds libswmm5 from external/swmm and the driver linked against it, then writes
# openloop_build_receipt.json beside the driver:
#   commit            git rev-parse HEAD of the tree that was built
#   driver_sha256     sha256 of the built openloop_driver
#   libswmm5_sha256   sha256 of the libswmm5 the driver links
# This script is the only producer of that receipt. It refuses, and writes no receipt, when
# the tree is dirty (any line of `git status --porcelain -uall`), because a receipt naming a
# commit would then describe bytes that commit does not contain. A receipt left by an earlier
# build is removed before anything else, so a refusal never leaves a stale one behind.
#
# Usage: build_openloop.sh OUT_DIR
#   OUT_DIR  where the build and the driver go. Keep it outside the tree, or ignored by git:
#            a tree whose own build output is untracked is dirty and is refused.
# Needs cc, cmake and git; no MPI and no TRITON host build.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 OUT_DIR" >&2
  exit 2
fi

TREE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$1"
OUT="$(cd "$1" && pwd)"
CC="${CC:-cc}"
CMAKE="${CMAKE:-cmake}"
SWMM="$TREE/external/swmm"
SWMM_INC="$SWMM/src/solver/include"
RECEIPT="$OUT/openloop_build_receipt.json"

rm -f "$RECEIPT"

# Nothing is built unless this machine declares that it may.
if [ "${HHEMT_COMPILE_VENUE:-}" != toolchain ]; then
  echo "build_openloop.sh: REFUSED: nothing is built unless HHEMT_COMPILE_VENUE=toolchain is set" >&2
  exit 2
fi

dirty="$(git -C "$TREE" status --porcelain -uall)"
if [ -n "$dirty" ]; then
  echo "build_openloop.sh: refusing to build: the tree $TREE is dirty, so no receipt can name its commit:" >&2
  echo "$dirty" >&2
  exit 1
fi
COMMIT="$(git -C "$TREE" rev-parse HEAD)"

"$CMAKE" -S "$SWMM" -B "$OUT/swmm_build" -DCMAKE_BUILD_TYPE=Release
"$CMAKE" --build "$OUT/swmm_build" -j "$(nproc)"

LIBDIR="$OUT/swmm_build/src/solver"
LIB=""
for f in "$LIBDIR"/libswmm5.so "$LIBDIR"/libswmm5.dylib "$LIBDIR"/libswmm5.a; do
  if [ -e "$f" ]; then LIB="$f"; break; fi
done
if [ -z "$LIB" ]; then
  echo "build_openloop.sh: the build left no libswmm5 in $LIBDIR" >&2
  exit 1
fi

DRIVER="$OUT/openloop_driver"
"$CC" -fopenmp -O2 -Wall -o "$DRIVER" "$TREE/test/openloop/openloop_driver.c" \
  -I "$SWMM_INC" -L "$LIBDIR" -lswmm5 -lm -Wl,-rpath,"$LIBDIR"

# The tree must still be clean and at the same commit once the build is done.
if [ "$(git -C "$TREE" rev-parse HEAD)" != "$COMMIT" ] || [ -n "$(git -C "$TREE" status --porcelain -uall)" ]; then
  echo "build_openloop.sh: the tree changed during the build; no receipt written" >&2
  exit 1
fi

DRIVER_SHA="$(sha256sum "$DRIVER" | cut -d' ' -f1)"
LIB_SHA="$(sha256sum "$LIB" | cut -d' ' -f1)"
printf '{\n  "commit": "%s",\n  "driver_sha256": "%s",\n  "libswmm5_sha256": "%s"\n}\n' \
  "$COMMIT" "$DRIVER_SHA" "$LIB_SHA" > "$RECEIPT"
echo "build_openloop.sh: wrote $RECEIPT"
