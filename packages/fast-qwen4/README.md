# fast-qwen4

Native Qwen4-Exp text inference for Apple Silicon, with chat, schema-constrained JSON, rolling batch extraction, Lightning MTP speculative decoding, and an OpenAI-compatible HTTP server.

## Quickstart (Python)

```python
from fast_qwen4 import FastQwen4Engine

with FastQwen4Engine("oQ4e") as engine:
    result = engine.chat([{"role": "user", "content": "What is a delta update?"}])
    print(result.text)
```

Use `generate` for raw text or token IDs, `chat` for conversation turns (including tools and bounded two-pass thinking), `generate_batch` for rolling-batch execution, and `extract_json(prompt, schema)` for a single parsed JSON value.

## Offline Path Defaults

Checkpoints and optional per-layer embedding (PLE) sidecars are resolved **locally by default** (no network download unless `--download` / `local_files_only=False` is passed):

- Checkpoint default: cached `oQ4e` preset (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`), overridable via `--model` or `FAST_QWEN4_MODEL_DIR`.
- Optional PLE override: `--ple-path` or `FAST_QWEN4_PLE_PATH` (row-packed PLE file, upstream shard, or shard directory).
- Cache root: `FAST_QWEN4_HOME` (stores pruned vocabulary row maps under `artifacts/vocab`).
- Bare path inspection: `fast-qwen4 [--model ...] [--ple-path ...] [--download]` prints resolved `model_dir` and `ple_path` JSON without importing MLX.

## CLI Commands

All six subcommands accept `--model`, `--ple-path`, `--download`, `--ple-mmap {auto,on,off}`, `--vocab-profile {full,ascii_128k,latin_141k}`, `--mtp {auto,on,off}`, and `--gdn-state-mode {auto,fp32,int8_blk32,int8_ef4}`.

- `fast-qwen4 generate PROMPT` — raw greedy generation (512 answer tokens by default); routes through `chat` when thinking is enabled (`--reasoning-effort` or positive `--thinking-budget-tokens`).
- `fast-qwen4 chat [PROMPT | --messages FILE]` — single-turn prompt or JSON message array with optional `--system`, `--json-schema`, and thinking controls.
- `fast-qwen4 extract-parquet --input IN --output OUT` — resumable Parquet extraction (`--batch-size 8` sets GPU rolling batch width, `--shard-rows 4096`, `--text-col`, `--keep-cols`, `--drop-text-col`, `--resume`).
- `fast-qwen4 extract-jsonl --input IN --output OUT` — JSON/JSONL batch extraction (`--text-key text`, `--batch-size 8`).
- `fast-qwen4 serve` — OpenAI-compatible HTTP server (`--host 127.0.0.1`, `--port 8080`, `--batch-size 8`, `--coalesce-ms 0.0`).
- `fast-qwen4 bench` — synthetic smoke run through `generate_batch` (`--batch-size 1`, `--answer-max-tokens 64`) emitting effective settings and batch stats (not the hardware gate).

### Extraction Examples

```bash
# Parquet -> sharded resumable Parquet output
fast-qwen4 extract-parquet \
  --input docs.parquet \
  --output extracted_shards/ \
  --json-schema schema.json \
  --batch-size 8 \
  --resume

# JSONL -> JSONL output with bounded two-pass thinking
fast-qwen4 extract-jsonl \
  --input docs.jsonl \
  --output extracted.jsonl \
  --json-schema schema.json \
  --thinking-budget-tokens 256 \
  --answer-max-tokens 512 \
  --batch-size 8
```

### OpenAI HTTP Server Examples

```bash
fast-qwen4 serve --host 127.0.0.1 --port 8080 --batch-size 8 --coalesce-ms 10
```

Structured JSON Schema response:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Extract company and date: Alpha Corp filed on 2026-03-14."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "filing",
        "schema": {
          "type": "object",
          "properties": {"company": {"type": "string"}, "date": {"type": "string"}},
          "required": ["company", "date"],
          "additionalProperties": false
        }
      }
    }
  }'
```

Tool calling and incremental SSE streaming:

```bash
# Tool definitions (returns normalized OpenAI tool_calls with finish_reason="tool_calls")
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Check weather in Boston"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
      }
    }]
  }'

# Incremental SSE streaming (holds engine lock, bypasses micro-batch coalescing)
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Explain delta updates briefly."}], "stream": true}'
```

## Requested vs. Effective Runtime Modes

- **Lightning MTP (`--mtp auto|on|off`):** MTP weights are loaded lazily on the first eligible `B == 1` greedy request. At `B >= 2` active slots, MTP **never** runs — even when `--mtp on` is requested. On `auto`, chip-aware policy skips MTP on chips/workloads where draft overhead exceeds benefit.
- **Router precision.** The engine and CLI default to BF16 expert routing. Single-stream BF16 inference uses reference-compatible masked attention when the mask fits. Pass `--fp32-router` or `fp32_router=True` to use FP32 expert selection and combination. This can change which experts are selected and the tokens generated.
- **GDN recurrent state (`--gdn-state-mode auto|fp32|int8_blk32|int8_ef4`):** Live decode state resolves `auto` to `fp32` while leaving explicit INT8 modes (`int8_blk32`, `int8_ef4`) available for memory/long-context gating. Live GDN state precision is independent of rolling prefix-cache storage.
- **PLE mapping (`--ple-mmap auto|on|off`):** Interactive single-request and HTTP serving use the `interactive` profile (reading PLE rows on demand); extraction and multi-slot `bench` use `batch`. Combining `--ple-mmap off` with an effective `--ple-path` / `FAST_QWEN4_PLE_PATH` override is rejected because override tables require mapped access.
- **Vocabulary profile (`--vocab-profile full|ascii_128k|latin_141k`):** Selects output LM-head rows only while feeding original token IDs to input embeddings. `full` remains the default (248,077 rows; `ascii_128k` = 128,190; `latin_141k` = 140,586); all pruned profiles keep every byte token and all 33 added tokens.
- **Tokenizer-only imports:** `Qwen4Tokenizer`, `Qwen4GrammarHelper`, `Qwen4VocabRemapper`, and `fast-qwen4 --help` do not import `mlx` or `transformers`.
