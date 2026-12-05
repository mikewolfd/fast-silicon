# fast-qwen4

Native Qwen4-Exp text inference for Apple Silicon, with chat and schema-constrained JSON.

```python
from fast_qwen4 import FastQwen4Engine

with FastQwen4Engine("oQ4e") as engine:
    result = engine.chat([{"role": "user", "content": "What is a delta update?"}])
    print(result.text)
```

Use `generate` for raw text or token IDs and `extract_json(prompt, schema)` for
a parsed value. The loader reads one checkpoint shard at a time and skips
vision and multi-token prediction (MTP) weights by default. The interactive
profile reads per-layer embedding rows from disk. Pass `load_mtp=True` to expose
the optional draft module on `engine.model.mtp`.

Run `fast-qwen4 --help` for the local checkpoint and optional PLE sidecar resolver.
The checkpoint defaults to the cached `oQ4e` preset. Use `--model` or
`FAST_QWEN4_MODEL_DIR` to override it. Use `--ple-path` or `FAST_QWEN4_PLE_PATH`
to point to a row-packed per-layer embedding file, an upstream shard, or a shard
directory. Paths are resolved locally unless you opt in with `--download`.

Use `Qwen4Tokenizer(model_dir)` for local `tiktoken.model` and
`tokenizer_config.json` files. Use its `apply_chat_template(messages, tokenize=True)`
to encode message data without treating literal control strings as control tokens.
Assistant response parsing takes the body IDs, including any prefilled think tags
but without the assistant role header.

The `Qwen4VocabRemapper` profiles select output rows only. Keep the padded input
embeddings and feed original token IDs to the model. On the default checkpoint,
`full` keeps 248,077 mapped rows, `ascii_128k` keeps 128,190 rows, and
`latin_141k` keeps 140,586 rows. The smaller profiles keep all 256 individual
byte tokens and all 33 added tokens, so a pruned token can still be represented
without changing its bytes. Set `FAST_QWEN4_HOME` to relocate the row-map cache.
