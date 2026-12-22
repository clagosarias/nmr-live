#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
src=../nmr_live/csrc
exports=_malloc,_free,_nmr_decoder_init,_nmr_decoder_init_live,_nmr_decoder_decode_chunk,_nmr_decoder_decode_chunk_tier,_nmr_decoder_destroy,_nmr_decoder_get_last_has_mv,_nmr_decoder_get_last_n_sub,_nmr_decoder_get_subpel_scale,_nmr_decoder_get_obmc,_nmr_decoder_get_mvs_8,_nmr_decoder_get_split_flags,_nmr_decoder_get_sub_deltas,_nmr_slerp_f32,_nmr_mc_slerp_f32,_nmr_latent_channel_stats_f32,_nmr_latent_affine_f32
objdir=$(mktemp -d)
trap 'rm -rf "$objdir"' EXIT
cflags=(-std=c99 -msimd128 -flto -fno-math-errno -fno-trapping-math -Wall -Wextra -Wshadow -Wpedantic -Werror -fvisibility=hidden -DNMR_DECODER_ONLY=1 -I"$src")
objs=()
for f in "$src"/nmr_pool_tables.c; do
  o="$objdir/$(basename "${f%.c}").o"
  emcc "${cflags[@]}" -Os -c "$f" -o "$o"
  objs+=("$o")
done
for f in "$src"/rans_entropy.c "$src"/rans_streams.c "$src"/nmr_decoder.c "$src"/rans_v3.c "$src"/dct_rdoq.c "$src"/mc_reconstruct.c "$src"/klt_c99.c; do
  o="$objdir/$(basename "${f%.c}").o"
  emcc "${cflags[@]}" -O3 -c "$f" -o "$o"
  objs+=("$o")
done
emcc -O3 -msimd128 -flto "${objs[@]}" \
  --no-entry -sMODULARIZE=1 -sEXPORT_ES6=1 -sINITIAL_MEMORY=8388608 -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=1048576 \
  -sEXPORTED_FUNCTIONS="$exports" -sEXPORTED_RUNTIME_METHODS=HEAP8,HEAPU8,HEAPF32,HEAPF64 \
  -o build/nmr_wasm.js
