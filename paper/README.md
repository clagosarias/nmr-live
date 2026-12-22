# NMR Live — Reproducible Technical Report & Paper Artifacts

This directory contains the reproducible data, vector figures, LaTeX tables, and manuscript draft for the **NMR Live** arXiv Technical Report / ACM MMSys submission.

## Directory Layout

- `data/*.json` — Versioned raw benchmark outputs produced by `scripts/bench_*.py` and `web/bench_webgpu_m4.mjs`.
- `figures/*.svg` — Publication-grade vector SVG figures auto-generated from `data/*.json`:
  - `fig1_progressive_klt_rd.svg` — NMR2.5 Progressive KLT R-D curves & Tier 0 decode speedup (`2.08× CPU / 2.25× WASM`, `0.00 dB` drift)
  - `fig2_mc_slerp_ablation.svg` — Zero-wire-cost `MC-SLERP` held-out reconstruction (`+0.821 dB` Latent, `+1.132 dB` LightTAE v2, `+0.983 dB` LightVAE-Pro)
  - `fig3_moq_wan_resilience.svg` — WebTransport/MoQ progressive tier-dropping vs. HTTP/TCP stall rate & p95 frame latency
  - `fig4_webgpu_profile_m4.svg` — Apple M4 Metal-3 WebGPU `LightTAE v2` INT8 pass breakdown & accelerator ablation (`f16` vs `subgroups` vs `dot4`)
  - `fig5_sparse_attn_and_split_compute.svg` — M4 MLX radial sparse attention speedup (`1.91×–2.07×`) & split-compute bitrate savings
- `tables/*.tex` & `tables/ALL_TABLES.md` — Auto-generated LaTeX and Markdown tables (`\input{tables/...}`).
- `nmr_live_tech_report.tex` & `references.bib` — Complete ACM SIGCONF / arXiv LaTeX draft.

## Regenerating All Figures and Tables (Zero Extra Dependencies)

```bash
python3 scripts/build_paper_artifacts.py
```

## Plugging in the 1-Shot Cloud H100 / L40S CUDA Run

On a CUDA GPU host with `AutoencoderKLWan` (`diffusers`, `torch`), run:

```bash
python3 scripts/bench_cloud_split_compute.py --mode cuda --out-json paper/data/cloud_split_compute_cuda.json
python3 scripts/build_paper_artifacts.py
```

`build_paper_artifacts.py` automatically detects `paper/data/cloud_split_compute_cuda.json` and upgrades `tables/table6_split_compute.tex` with the measured H100/L40S 3D-VAE VRAM, CUDA Event latency, and NVENC numbers.
