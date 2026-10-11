# QR-head runtime components

This directory contains the runtime subset needed by RARG's `model_server.py`
for:

- truncating recalled documents to a shared token budget;
- splitting documents into line-aware paragraphs;
- producing the embedding-ranked paragraph preview returned by
  `embed_recall`;
- optionally running QR-head paragraph/document reranking.

Training corpora, head-discovery experiments, intermediate logs, and internal
evaluation artifacts are intentionally not included.

## RARG+ / RARG++ paragraph preview

The public RARG+ and RARG++ scripts normally set:

```bash
PARAGRAPH_RERANK_MODEL=emb
NO_RERANKER=1
```

For this mode, `paragraph_splitter.py` is the required runtime module. It
truncates the top recalled documents, splits them into paragraphs, records line
ranges, and lets the embedding engine select the top paragraphs shown inside
the `<qr_paragraphs>` block.

## Tokenizer configuration

Document truncation needs a tokenizer. The path is resolved in this order:

1. the explicit `tokenizer_path` function/CLI argument;
2. `PARAGRAPH_TOKENIZER_PATH`;
3. `QR_MODEL_PATH`;
4. `models/Qwen3-4B-Instruct-2507` under the RARG repository.

For example:

```bash
export PARAGRAPH_TOKENIZER_PATH=/path/to/Qwen3-4B-Instruct-2507
```

The tokenizer is only loaded when truncation is invoked.

## Optional QR-head reranker

The additional files in this directory support the optional configuration:

```bash
PARAGRAPH_RERANK_MODEL=qr
NO_RERANKER=0
QR_MODEL_PATH=/path/to/Qwen3-4B-Instruct-2507
```

The default RARG+ / RARG++ embedding-preview configurations do not load this
QR reranker.

The optional QR-head path was developed with `transformers==4.51.0` and
`flash_attn==2.8.3`. The embedding-only paragraph preview does not require
FlashAttention.
