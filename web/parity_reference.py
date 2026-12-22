"""Generate temporary native reference tensors and deterministic protocol fixtures."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nmr_live import (
    Nmr2LivePacker,
    apply_latent_grade,
    interpolate_latents,
    interpolate_latents_2x,
    pack_nmrl,
    unpack_nmrl,
    unpack_nmrl_with_motion,
)
from nmr_live._codec_wire import (
    NMR2_FLAG_CHANNEL_SKIP,
    NMR2_FLAG_PROGRESSIVE_KLT,
    _assemble_nmr2_container,
    truncate_nmrl_tier,
)
from nmr_live.rans import encode_dct_blocks_rans
from nmr_live.runtime import slerp_latent_pair

directory = Path(sys.argv[1])
rng = np.random.default_rng(202672)
base = rng.normal(0, .85, (1, 16, 1, 32, 48))
packer = Nmr2LivePacker(rgb_size=(384, 256), fps_num=16, quality=3, prompt="KLT · refresh")
shift = np.linspace(-.6, .6, 16)[None, :, None, None, None]
y, x = np.mgrid[0:np.pi:32j, 0:np.pi:48j]
phase = np.arange(16)[:, None, None, None] * .2
cut = np.sin(1.3*x + phase)*np.cos(1.1*y) + shift
last = -np.cos(2.7*x - phase)*np.sin(2.1*y + phase) - 1.1
for scene, refresh, length in ((base, False, 5), (base+shift, True, 3), (cut, False, 4), (last, True, 4)):
    block = scene + rng.normal(0, .04, (1, 16, length, 32, 48))
    packer.push_block(block.astype(np.float32), force_klt_refresh=refresh)
modern = packer.finalize_nmrl()
(directory / 'modern.nmrl').write_bytes(modern)

q = rng.integers(-4, 5, (16, 4, 6, 8, 8), dtype=np.int16)
v2 = _assemble_nmr2_container(
    quality=4, channels=16, fps_num=16, fps_den=1, rgb_w=384, rgb_h=256,
    n_rgb_frames=1, lat_h=32, lat_w=48, prompt="", metadata={}, means=np.zeros(16),
    ch_w=np.ones(16), klt_u=np.eye(16), chunk_blobs=[b'\0'+encode_dct_blocks_rans(q, version=2, dc_dpcm=True)])
(directory / 'rans2.nmrl').write_bytes(v2)

# Semi-static clip exercising NMR2_FLAG_CHANNEL_SKIP (0x40) + V3_FLAG_CHANNEL_SKIP (0x02) + upper-KLT block skip
z_chskip = np.repeat(base, 6, axis=2).astype(np.float32)
for t in range(1, 6):
    z_chskip[:, :, t, 8:24, 12:36] += rng.normal(0.0, 0.35, size=(1, 16, 16, 24)).astype(np.float32)
chskip = pack_nmrl(z_chskip, rgb_size=(384, 256), n_rgb_frames=21, fps_num=16, quality=3, prompt="chskip", version=2)
(directory / 'chskip.nmrl').write_bytes(chskip)

# Progressive KLT fixture (NMR2_FLAG_PROGRESSIVE_KLT = 0x20) + zero-re-encoding tier prefixes
prog = pack_nmrl(z_chskip, rgb_size=(384, 256), n_rgb_frames=21, fps_num=16, quality=5, prompt="prog", version=2, progressive=True)
(directory / 'prog.nmrl').write_bytes(prog)
(directory / 'prog_t0.nmrl').write_bytes(truncate_nmrl_tier(prog, 0))
(directory / 'prog_t1.nmrl').write_bytes(truncate_nmrl_tier(prog, 1))


def save(name, z):
    z[0].swapaxes(0, 1).astype('<f4').tofile(directory / name)


for file in sorted([*(ROOT/'assets/demos').glob('*.nmrl'), *directory.glob('*.nmrl')]):
    data = file.read_bytes()
    z, h, audit, motions = unpack_nmrl_with_motion(data)
    if file.stem == 'modern':
        tags = {data[o] for o in h.chunk_offsets}
        assert (h.flags & ~NMR2_FLAG_CHANNEL_SKIP) == 31 and tags >= {2, 3, 4, 5, 6, 7}, (h.flags, tags)
        assert data[h.chunk_offsets[0]+1] == 3
        assert {data[o+1] & 12 for o in h.chunk_offsets if data[o] in (3, 5)} == {0, 4, 8}
        save("slow", interpolate_latents_2x(z))
        save("mc_slow2x", interpolate_latents(z, factor=2, mode="mc-slerp", motions=motions))
        save("mc_slow4x", interpolate_latents(z, factor=4, mode="mc-slerp", motions=motions))
        save("look", apply_latent_grade(z, contrast=1.2, warmth=-.5))
        save("blend", np.stack([slerp_latent_pair(z[:, :, 5+i], z[:, :, 8+i], (i+1)/4)
                                for i in range(3)], axis=2))
    elif file.stem == 'chskip':
        assert (h.flags & NMR2_FLAG_CHANNEL_SKIP) != 0, f"Expected NMR2_FLAG_CHANNEL_SKIP on chskip.nmrl, got {h.flags:#x}"
    elif file.stem in ('prog', 'prog_t0', 'prog_t1'):
        assert (h.flags & NMR2_FLAG_PROGRESSIVE_KLT) != 0, f"Expected NMR2_FLAG_PROGRESSIVE_KLT on {file.name}, got {h.flags:#x}"
    elif file.stem == 'alpine_lake':
        save("alpine_mc_slow2x", interpolate_latents(z, factor=2, mode="mc-slerp", motions=motions))
        save("alpine_mc_slow4x", interpolate_latents(z, factor=4, mode="mc-slerp", motions=motions))
    save(file.stem, z)
    print(json.dumps([str(file), file.stem, audit]))
