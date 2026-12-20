# Wan 2.1 decoder study on the Mac mini M4

**Archived on 19 December 2026.** LightTAE v2 remains the default. LightVAE-Pro is the only new decoder available in Studio. The Flash-VAED and Lite measurements are historical results from the comparison.

[Per-clip measurements and hashes](wan-decoder-results.json) · [Café conversation](wan-decoder-comparisons/cafe_conversation.png) · [Golden retriever meadow](wan-decoder-comparisons/golden_retriever_meadow.png) · [Alpine lake](wan-decoder-comparisons/alpine_lake.png)

Each PNG shows frame 12 at native resolution. LightTAE v2 and LightVAE-Pro appear on the top row. Flash-VAED and the official Wan 2.1 teacher appear on the bottom row.

## Mac mini M4 results

LightTAE v2 stays the default. Pro improves the six-clip average by 5.87 dB, with closer agreement on edges in every sample. Compare the flowers and grass in the meadow and the sweater texture in the café. Pro preserves the motion blur already present in the teacher's rendering of the dog. Flash has the lowest time to first frame but trails LightTAE by 1.24 dB and scores lower on all six clips.

| Decoder | 1× fps | 2× Fast CAS fps | TTFF ms (1× / 2×) | Peak GB (1× / 2×) | MB | PSNR dB | SSIM Y | Edge RMS | Edge cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TAEHV | 22.48 | 17.44 | 171 / 187 | 1.19 / 1.64 | 22.7 | 30.52 | 0.8862 | 104.0% | 0.8498 |
| LightTAE v2 | 22.55 | 17.50 | 172 / 188 | 1.19 / 1.64 | 45.3 | 32.24 | 0.9071 | 94.3% | 0.8751 |
| LightVAE 3D | 4.57 | 4.58 | 261 / 276 | 2.57 / 3.05 | 32.2 | 33.37 | 0.9260 | 90.4% | 0.9144 |
| Flash-VAED | 15.47 | 12.93 | 101 / 118 | 1.63 / 2.11 | 23.5 | 31.00 | 0.8814 | 93.9% | 0.8441 |
| LightVAE-Pro | 2.68 | 2.61 | 488 / 494 | 2.07 / 2.55 | 179.0 | 38.12 | 0.9753 | 100.2% | 0.9733 |

**Playback.** Measured on an Apple M4 with 16 GiB unified memory and MLX 0.32.5 in FP16. Each resolution was warmed with startup and steady chunks. Each mode decoded all 406 frames, once per clip. The table divides total frames by total wall time. This includes NMR2 unpack, streaming decode, optional Fast CAS, transfer to NumPy and concatenation. It excludes disk reads, model loading, warmup, JPEG transport and browser rendering. TTFF is the median warm time to the first returned frame. Peak is the largest MLX active allocation peak across clips, including weights, in decimal GB. It excludes host-side frame lists, Metal's idle cache and other applications. The 0.01 fps difference between LightVAE 3D modes is timing noise. Its longest clip ran more slowly at 1×.

**Promotion check.** Five clips (349 frames) were 832×480. Only `live_steered_demo` was 832×448. At exactly 832×480 native, TAEHV achieved 22.32 fps, LightTAE 22.39, LightVAE 3D 4.50, Flash 15.31 and Pro 2.65. Flash dipped to 14.54 on waves. Compiling with `mx.compile` increased Flash from 14.75 to 15.31 fps over the five clips. On the 65-frame café clip, Pro increased from 2.48 to 2.72 fps. The timed runs used compilation for both ports. Flash missed the quality requirement. Pro missed the frame-rate requirement, and its 2× peak exceeded 2.5 GB.

**Fidelity.** I decoded the first four latents (13 RGB frames per clip, 78 total) with the [official Wan 2.1 VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/blob/main/vae/diffusion_pytorch_model.safetensors) using Diffusers 0.36.0 and PyTorch 2.10.0 in FP16 on MPS. The scored windows include startup and three steady chunks. The later frames are timed only. The teacher and candidates receive identical unpacked latents. This measures decoder agreement and cannot estimate losses before the stream was created. Historical source-reconstruction PSNR numbers, including the 29.7 dB baseline, have a different reference.

Native RGB8 PSNR uses a single MSE over each clip sample. SSIM uses BT.601 luma, an 11×11 Gaussian window with sigma 1.5 and a five-pixel border exclusion. Edge RMS is the ratio of Sobel gradient magnitudes in RMS terms, with 100% matching teacher energy. Gradient cosine measures spatial and directional agreement, with 1.0 indicating perfect alignment. Extra edge energy can come from spurious detail. Each quality column averages the six per-clip scores equally. [Raw timings, quality data and SHA-256 hashes](wan-decoder-results.json) include both eager controls.

**Correctness.** On a fixed random input of shape `[1,16,5,6,9]` (NumPy default RNG seed 42, FP32), maximum absolute errors vs the upstream PyTorch implementations on RGB in [0,1] were 4.23×10⁻⁶ for Flash and 2.12×10⁻⁶ for Pro. The study also compared with an independent, whole-video PyTorch graph. In both precisions, interleaved streaming produces the same RGB bytes as standalone video decoding. The 105-frame regression for each student used a spatial crop of the full morph sequence to check continuity beyond the upstream sample length.

## Using LightVAE-Pro

Select **Decoder · LightVAE-Pro** in Studio or run `nmr-live play assets/demos --decoder lightvae_pro`. Enable **Split Compare** to see LightTAE v2 on the left. Both sides use the same enhancement settings. Select native 1× to compare raw decoder output.

The 179 MB checkpoint downloads on first use. To prefetch it explicitly, use `nmr-live setup --playback-only --with-pro`. The loader checks SHA-256 `15597278a84b3b416f5f41552ed38a6145a403e5792760979f7bb74f7fb5c0eb` before installing the file in `$NMR_CACHE_DIR/models/lightvae_pro/`. For a read-only shared cache, set `NMR_LIGHTVAE_PRO_CACHE_DIR` to a writable model directory.

## Checkpoints and compatibility

The demo streams contain normalized 16-channel Wan 2.1 latents. Both students undo normalization once in FP32, using `z * WAN21_LATENTS_STD + WAN21_LATENTS_MEAN`, before `conv2`. Both produce RGB at 8× the spatial dimensions. The first latent bypasses both temporal upsamplers, yielding one frame. Each subsequent latent yields four. No stream conversion is required.

### Flash-VAED

The [released Wan architecture](https://github.com/Aoko955/Flash-VAED/blob/54a27aaa2d11db5e9c52a0be075ec0500f8e13b3/models/wan/model_hybrid_aggressive.py) has a 16→16 projection, a causal 16→384 stem and two depthwise-separable residual blocks around single-head spatial attention. Stages 0 and 1 have three separable residual blocks each. Both double time and space, projecting 384→192 then 384→24. The 192→384 residual uses a learned shortcut. Stages 2 and 3 have three ordinary 2D residual blocks each at 24 and 12 channels, separated by spatial upsampling. The published weights store dense 2D filters after pruning. The RGB head is again causal 3D. There are 20 active histories. The experimental MLX implementation kept them across the entire stream, including past index 20 where the upstream demo resets its 81-frame sample.

The [Wan checkpoint directory](https://huggingface.co/Aoko955/Flash-VAED/tree/4e329b3b17871056cca1ec18e235eab2b17907e6/models/wan) has `Flash_VAED_Wan.pth` (23,508,831 bytes) and `Wan_VAE_Teacher.pth` (507,609,880 bytes). The other model directory is for LTX. Only the student is needed. The [repository](https://github.com/Aoko955/Flash-VAED#%EF%B8%8F-acknowledgements--license) refers to upstream licenses. Neither its tree nor the model card declares a separate Flash weight license. Check redistribution rights before bundling. The study used an independent MLX port with checkpoint SHA-256 `ebada35583a7a2c6bd96caf50270394bf7fb5967d92519214ad97c408ad135ad` from the publisher.

The [authors' 37.61 dB](https://github.com/Aoko955/Flash-VAED#-results) is UCF-101 reconstruction quality against source pixels. The measurements below compare playback to teacher-decoded pixels from the same quantized NMR2 latents. These two tests use different targets.

### LightVAE-Lite and Pro

[Apache-2.0 weights](https://huggingface.co/lightx2v/LightVAE/tree/33cd518b3308cda8850f6e97b24acc5f8c5e8040) have a separate Wan 2.1 family. Wan 2.2 A14B also uses this family. The files named `wan22` are for TI2V-5B and the H3 files are for MiniMax.

| Wan 2.1 file | Bytes |
|---|---:|
| lightvae-lite-wan21-decoder.safetensors | 70,875,748 |
| lightvae-lite-wan21-decoder_v2.safetensors | 70,876,308 |
| lightvae-lite-wan21-decoder-comfy.safetensors | 70,801,436 |
| lightvae-pro-wan21-decoder.safetensors | 179,047,668 |
| lightvae-pro-wan21-decoder-comfy.safetensors | 178,905,228 |

The [Lite config](https://github.com/ModelTC/LightVAE/blob/4359cdfac1a27c22e21f57bb92802b18f8d98f70/lightvae/config/lightvae-lite-wan21.json) retains residuals 0, 2, 5, 8 and 11. The [Pro config](https://github.com/ModelTC/LightVAE/blob/4359cdfac1a27c22e21f57bb92802b18f8d98f70/lightvae/config/lightvae-pro-wan21.json) keeps all 14. Both preserve the Wan channel widths, spatial attention and upsamplers. [Temporal low-rank convolution](https://github.com/ModelTC/LightVAE/blob/4359cdfac1a27c22e21f57bb92802b18f8d98f70/lightvae/tlr.py) computes one full spatial response and projects the previous two frames through a shared expansion. Lite uses ranks 59 at the stem, 147/133 in the middle, 162/164 and 139/166 in the first two stages, 163 and 188 at the temporal upsamplers, zero in the last two stages and 2 at the head. This leaves ten histories. The older `lightvaew2_1` channel-pruned decoder uses a different graph. Pro uses those ranks on the same layers and adds 156/151 in the middle, 170/169 and 167/154 in stage 0 and 178/172 and 179/159 in stage 1. All six high-resolution blocks have zero temporal rank. Pro retains 20 active histories. The MLX port folds the current-frame correction into the spatial filters in FP32, saves only the two pending low-rank contributions per layer and processes the large spatial blocks one frame at a time.

I screened both Lite releases against the same six 13-frame teacher samples. The original averaged 31.52 dB and v2 averaged 31.45 dB. Pro gave the largest quality gain and was retained as the optional Studio decoder. Use the plain Pro safetensors checkpoint. The [ModelTC wrapper](https://github.com/ModelTC/LightVAE/blob/4359cdfac1a27c22e21f57bb92802b18f8d98f70/lightvae/wan21_lightvae_decoder.py) accepts normalized latents and applies the checkpoint statistics internally.

### Excluded releases

* [Turbo-VAED](https://huggingface.co/hustvl/Turbo-VAED/tree/122de7b488a7109b453fc9a5c05d23e363dffbbf) lists MIT weights for Cog, DC, Hunyuan and LTX only. The files `Turbo-VAED-{Cog,DC,Hunyuan,LTX}.pth` are respectively 238,333,753, 201,223,769, 183,791,417 and 169,190,033 bytes. The [official Wan announcement](https://github.com/hustvl/Turbo-VAED#-get-turbo-vaed-wan) points to [Turbo-VAED-Wan2.2-TI2V-5B.ckpt](https://huggingface.co/zy12123/Turbo-VAED-Wan2.2-TI2V-5B/tree/a75c91084250866b3b2de557d3d4409a3f6cb247), 1,756,272,594 bytes, Apache-2.0. Its [teacher](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/blob/main/vae/config.json) uses 48 channels, stride 4×16×16 and patch size 2. The Turbo code uses a 3D residual decoder with separable convolutions and pixel shuffle. Its Wan JSON referenced in the demo was absent at the inspected revision. No compatible 16-channel Turbo checkpoint surfaced.
* [Hummingbird-XT](https://huggingface.co/amd/HummingbirdXT/blob/main/vae/wan22_v1_tiling_16_12/config.json) uses 48 channels and a noncausal decoder. [MobileWan](https://huggingface.co/Qualcomm-AI-Research/mobilewan) targets the 5B transformer. [FlashDecoder](https://github.com/mingukkang/FlashDecoder) describes a rolling-cache transformer evaluated with Wan 2.2. I found no released Wan 2.1 checkpoint for it. The [older LightX2V weights](https://huggingface.co/lightx2v/Autoencoders/tree/main) include the existing baselines.

<details>
<summary>Remaining files outside the Wan 2.1 family</summary>

| Repository | File | Bytes |
|---|---|---:|
| Flash-VAED | `models/ltx/Flash_VAED_LTX.pth` | 989,558,282 |
| Flash-VAED | `models/ltx/teacher/config.json` | 501 |
| Flash-VAED | `models/ltx/teacher/diffusion_pytorch_model.safetensors` | 1,676,798,532 |
| LightVAE | `lightvae-lite-h3-decoder-comfy.safetensors` | 3,248,357,112 |
| LightVAE | `lightvae-lite-h3-decoder-int8-convrot.safetensors` | 833,732,248 |
| LightVAE | `lightvae-lite-h3-decoder.safetensors` | 3,248,356,840 |
| LightVAE | `lightvae-lite-h3-encoder-comfy.safetensors` | 406,335,616 |
| LightVAE | `lightvae-lite-h3-encoder.safetensors` | 406,335,344 |
| LightVAE | `lightvae-lite-wan22-decoder-comfy.safetensors` | 609,779,704 |
| LightVAE | `lightvae-lite-wan22-decoder.safetensors` | 609,707,592 |
| LightVAE | `lightvae-pro-wan22-decoder-comfy.safetensors` | 1,384,713,840 |
| LightVAE | `lightvae-pro-wan22-decoder.safetensors` | 1,384,550,888 |

The Flash repository also contains `.gitattributes`. The two Turbo repositories and LightVAE include `.gitattributes` and `README.md`.

</details>
