#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
src=../nmr_live/csrc
exports=_malloc,_free,_nmr_decoder_init,_nmr_decoder_decode_chunk,_nmr_decoder_destroy
objdir=$(mktemp -d)
trap 'rm -rf "$objdir"' EXIT
cflags=(-std=c99 -msimd128 -flto -Wall -Wextra -Wshadow -Wpedantic -Werror -fvisibility=hidden -DNMR_DECODER_ONLY=1 -I"$src")
objs=()
for f in "$src"/nmr_pool_tables.c "$src"/rans_entropy.c "$src"/rans_streams.c "$src"/nmr_decoder.c; do
  o="$objdir/$(basename "${f%.c}").o"
  emcc "${cflags[@]}" -Os -c "$f" -o "$o"
  objs+=("$o")
done
for f in "$src"/rans_v3.c "$src"/dct_rdoq.c "$src"/mc_reconstruct.c "$src"/klt_c99.c; do
  o="$objdir/$(basename "${f%.c}").o"
  emcc "${cflags[@]}" -O3 -c "$f" -o "$o"
  objs+=("$o")
done
emcc -O3 -msimd128 -flto "${objs[@]}" \
  --no-entry -sMODULARIZE=1 -sEXPORT_ES6=1 -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=1048576 \
  -sEXPORTED_FUNCTIONS="$exports" -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32 \
  -o build/nmr_wasm.js
