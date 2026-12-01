# M4 Pro GenRM Profile Certification (ENG-6a)

- **Ticket:** `fs-6lfc`
- **Verdict:** **PASS**
- **Hardware:** Apple M4 Pro (48 GB, macOS build `25G5057c`, MLX `0.32.4`)
- **Model:** `mlx-community/Qwen3.5-4B-OptiQ-4bit` (`4d4b423e71999777417dd587f429c9ad06e15dc0`)
- **Runtime setup:** `backend="fast-qwen3-mlx"`, `batch_size=1`, `prefill_mode="default"`, `prefill_chunk_tokens=512`, `state_precision="fp32"`, `cache_precision="bf16"`, `fast_qwen3_use_gdn_metal=false`, `mlx_enable_tf32=true`, `mlx_metal_no_nax=false`

## Baseline vs Certified Profile

Before refitting, running `decision-models verify --determinism` against the Base-M5 profile failed on M4 Pro with `chip family M4 Pro not verified`, `digest_matches=false`, and `largest_score_difference=0.4998926167006785` (`stored_behaviour_digest=5ded991dc4758eaeb986a108e4f4161ab4efee2ae7a17afa0eea318257a51f80` vs observed `bf9e47111fce7471037c627522999c1ca81cf16cea9021589ace53b95de20a5e`).

Refitting via `decision-models refit --backend genrm` on the 612-item passage-disjoint RAGTruth development split (`ids_sha256=6499afe11bb271e493d5cc37f5e38b8a4177634fc112acebef2a1569b89f47a2`) produced the certified M4 Pro profile (`artifacts/lab-20261201/m4pro-genrm/m4pro_genrm_profile.json`):

| Metric | Value |
| --- | --- |
| `threshold` | `-0.8118934286867479` |
| `noise_band` | `0.37495057143780397` (`baseline_floor`) |
| `confidence_margin` | `0.6873780251253688` |
| `fit coverage` | `0.75` (`459 / 612`) |
| `fit accuracy_on_answered` | `0.8867102396514162` (`407 / 459`) |
| `fit flips` | `0` |
| `behaviour_digest` | `bf9e47111fce7471037c627522999c1ca81cf16cea9021589ace53b95de20a5e` |

## Determinism Verification After Refit

Re-running `decision-models verify --determinism --backend genrm` against the fitted M4 Pro profile (`artifacts/lab-20261201/m4pro-genrm/verify_certified.json`) exited `0`:

- `passed`: `true` (`32 / 32` items, verdict coverage `yes: 16`, `uncertain: 16`)
- `digest_matches`: `true`
- `score_bits_identical`: `true`
- `largest_score_difference`: `0.0` (`largest_raw_score_difference: 0.0`)
- `changed_verdicts`: `0` (`changed_answered_verdicts: 0`)
