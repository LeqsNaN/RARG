"""
QR Head Reranker — Rerank documents using QR attention heads.

Given a question and a list of documents, this module computes relevance scores
by examining attention patterns of specific "QR heads" in a modified Qwen3 model.
The model runs only up to the layer needed by the QR heads (saving compute),
uses flash_attention_2 for the forward pass, then manually computes attention
weights from cached Q/K states for scoring.

Usage as a module:
    from qr_rerank import QRReranker
    reranker = QRReranker(model_path="MindscapeRAG/QRRanker")
    results = reranker.rerank(question, documents, topk=10)

Usage from CLI:
    python qr_rerank.py --model_path ... --data_path ... --topk 10
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
from transformers import AutoTokenizer
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from custom_modeling_qwen3_new_1 import Qwen3Model
from custom_cache_new import DynamicCacheWithQuery


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QR_MODEL_PATH = str(REPO_ROOT / "models" / "Qwen3-4B-Instruct-2507")


# =============================================================================
# Attention scoring utilities
# =============================================================================

def _get_causal_mask(query_len: int, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build a causal mask: positions can only attend to earlier positions."""
    causal_mask = torch.full((query_len, seq_len), torch.finfo(dtype).min, device=device, dtype=dtype)
    # Allow attending to positions <= current position
    row_ids = torch.arange(seq_len - query_len, seq_len, device=device).unsqueeze(1)
    col_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    causal_mask = torch.where(col_ids <= row_ids, torch.zeros_like(causal_mask), causal_mask)
    return causal_mask


def _get_attn_weights(key_states: torch.Tensor, query_states: torch.Tensor) -> torch.Tensor:
    """
    Compute attention weights between query and key states (single head).

    Args:
        key_states: [bsz, 1, kv_len, head_dim]
        query_states: [bsz, 1, q_len, head_dim]

    Returns:
        attn_weights: [bsz, 1, q_len, kv_len] (softmax-normalized)
    """
    q_len = query_states.size(2)
    head_dim = query_states.size(3)
    kv_seq_len = key_states.size(2)

    scale = 1.0 / math.sqrt(head_dim)
    attn_weights = torch.matmul(query_states * scale, key_states.transpose(2, 3))

    causal_mask = _get_causal_mask(q_len, kv_seq_len, attn_weights.device, attn_weights.dtype)
    attn_weights = attn_weights + causal_mask.unsqueeze(0).unsqueeze(0)

    attn_lses = torch.logsumexp(attn_weights, dim=-1, keepdim=True)
    attn_weights = torch.exp(attn_weights - attn_lses)
    return attn_weights


def compute_chunk_attn_scores(
    query_cache: List[torch.Tensor],
    key_cache: List[torch.Tensor],
    null_query_cache: Optional[List[torch.Tensor]],
    null_key_cache: Optional[List[torch.Tensor]],
    qr_head_list: str,
    chunk_ranges: List[List[int]],
    chunk_upper_bound: int,
    query_upper_bound: int,
    null_query_upper_bound: Optional[int] = None,
) -> torch.Tensor:
    """
    Compute per-document attention scores using only the specified QR heads.

    Only layers/heads in qr_head_list are computed — layers without any QR head
    are skipped entirely, and within a layer only the relevant heads are extracted.

    Args:
        query_cache: List of query states per layer [bsz, num_heads, q_len, head_dim]
        key_cache: List of key states per layer [bsz, num_kv_heads, seq_len, head_dim]
        null_query_cache: Optional null-query states for calibration
        null_key_cache: Optional null-key states for calibration
        qr_head_list: Comma-separated "layer-head" pairs, e.g. "20-15,21-11"
        chunk_ranges: List of [start, end] token ranges for each document
        chunk_upper_bound: Token index where documents end
        query_upper_bound: Token index bound for query
        null_query_upper_bound: Token index bound for null query (unused, kept for API compat)

    Returns:
        scores: [bsz, num_chunks] tensor of document scores
    """
    # Parse QR heads into {layer: [head_indices]}
    head_pairs = [tuple(map(int, h.split('-'))) for h in qr_head_list.split(',')]
    layer_to_heads = {}
    for layer, head in head_pairs:
        if layer not in layer_to_heads:
            layer_to_heads[layer] = []
        layer_to_heads[layer].append(head)

    # Determine GQA group size from first available layer
    sample_layer = next(iter(layer_to_heads))
    num_heads = query_cache[sample_layer].size(1)
    num_kv_heads = key_cache[sample_layer].size(1)
    group_size = num_heads // num_kv_heads

    all_head_scores = []  # will collect [bsz, num_chunks] per QR head

    if null_query_cache is None:
        # No calibration: score = sum of attn(query, key) over chunk tokens
        for layer_idx, head_indices in layer_to_heads.items():
            query_state = query_cache[layer_idx]   # [bsz, num_heads, q_len, head_dim]
            key_state = key_cache[layer_idx]       # [bsz, num_kv_heads, seq_len, head_dim]
            key_state = key_state[:, :, :query_upper_bound, :]

            for head_idx in head_indices:
                kv_idx = head_idx // group_size
                # Extract single head: [bsz, 1, q_len/seq_len, head_dim]
                q = query_state[:, head_idx:head_idx+1, :, :]
                k = key_state[:, kv_idx:kv_idx+1, :, :]

                # attn_weights: [bsz, 1, q_len, kv_len]
                attn_weights = _get_attn_weights(k, q)
                # Average over query tokens: [bsz, 1, kv_len]
                attn_weights = attn_weights.mean(dim=-2)

                # Sum over each chunk range: [bsz, 1] per chunk
                chunk_scores = []
                for chunk_r in chunk_ranges:
                    chunk_scores.append(attn_weights[:, :, chunk_r[0]:chunk_r[1]].sum(dim=-1))
                # [bsz, 1, num_chunks] -> squeeze -> [bsz, num_chunks]
                chunk_scores = torch.stack(chunk_scores, dim=2).squeeze(1)
                all_head_scores.append(chunk_scores)
    else:
        # With calibration
        for layer_idx, head_indices in layer_to_heads.items():
            query_state = query_cache[layer_idx]
            key_state = key_cache[layer_idx]         # query-region keys only
            null_query_state = null_query_cache[layer_idx]
            null_key_state = null_key_cache[layer_idx]  # full (chunk + null_query) keys

            for head_idx in head_indices:
                kv_idx = head_idx // group_size

                # --- Null attention ---
                null_q = null_query_state[:, head_idx:head_idx+1, :, :]
                null_k = null_key_state[:, kv_idx:kv_idx+1, :, :]
                null_attn = _get_attn_weights(null_k, null_q)
                null_attn = null_attn.mean(dim=-2)
                null_chunk_attn = null_attn[:, :, :chunk_upper_bound]

                # --- Real attention (null_chunk_keys + real_query_keys) ---
                real_q = query_state[:, head_idx:head_idx+1, :, :]
                combined_k = torch.cat(
                    [null_key_state[:, kv_idx:kv_idx+1, :chunk_upper_bound, :],
                     key_state[:, kv_idx:kv_idx+1, :, :]],
                    dim=2
                )[:, :, :query_upper_bound, :]
                real_attn = _get_attn_weights(combined_k, real_q)
                real_attn = real_attn.mean(dim=-2)
                real_chunk_attn = real_attn[:, :, :chunk_upper_bound]

                # Calibrated: real - null
                calibrated = real_chunk_attn - null_chunk_attn

                chunk_scores = []
                for chunk_r in chunk_ranges:
                    chunk_scores.append(calibrated[:, :, chunk_r[0]:chunk_r[1]].sum(dim=-1))
                chunk_scores = torch.stack(chunk_scores, dim=2).squeeze(1)
                all_head_scores.append(chunk_scores)

    # Stack all QR head scores: [bsz, num_qr_heads, num_chunks]
    all_head_scores = torch.stack(all_head_scores, dim=1).float()

    # TP gather if needed
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    if ws > 1:
        rank = int(os.environ.get("RANK", "0"))
        all_head_scores = all_head_scores.contiguous()
        gathered = [torch.empty_like(all_head_scores) for _ in range(ws)]
        dist.all_gather(gathered, all_head_scores)
        gathered[rank] = all_head_scores
        all_head_scores = torch.cat(gathered, dim=1)

    # Sum across all QR heads: [bsz, num_chunks]
    scores = all_head_scores.sum(dim=1)

    return scores


# =============================================================================
# Input construction (follows discover_qr_heads.py format)
# =============================================================================

def build_input(
    question: str,
    documents: List[str],
    tokenizer,
    model_name: str,
    max_length: int = 262144,
    separators: Optional[List[str]] = None,
) -> dict:
    """
    Build tokenized input for the QR reranker.

    Format (from discover_qr_heads.py):
        <|im_start|>user
        Here are some retrieved chunks:

         doc1_text

         doc2_text

        Use the retrieved chunks to answer the user's query.

        Query: {question}<|im_end|>
        <|im_start|>assistant
        <think>

        </think>


    Args:
        question: The query string
        documents: List of document/paragraph texts
        tokenizer: The tokenizer instance
        model_name: Model name (used to determine think block)
        max_length: Maximum sequence length
        separators: Optional list of separator strings to use BEFORE each document
                    (length = len(documents)). separators[0] is ignored (first doc
                    has no preceding separator). If None, defaults to "\n\n" between
                    all documents. Use "" for no separator (continuation paragraphs).

    Returns dict with: input_ids, chunk_ranges, query_position_ids, chunk_upper_bound
    """
    prompt_prefix = "<|im_start|>user\n"
    prompt_suffix = "<|im_end|>\n<|im_start|>assistant\n"
    prompt_separator = "\n\n"
    retrieval_instruction_chunk = "Here are some retrieved chunks:"
    retrieval_instruction = "Use the retrieved chunks to answer the user's query."

    # Non-instruct models get think block
    if "instruct" in model_name.lower():
        think_block = ""
    else:
        think_block = "<think>\n\n</think>\n\n"

    # Build chunk part
    chunk_part = prompt_prefix + retrieval_instruction_chunk + prompt_separator

    chunk_ranges = []
    for i, doc in enumerate(documents):
        text = " " + doc.replace("<|endoftext|>", "").strip()
        if i > 0:
            if separators is not None:
                chunk_part += separators[i]
            else:
                chunk_part += prompt_separator
        start = len(chunk_part)
        chunk_part += text
        end = len(chunk_part)
        chunk_ranges.append([start, end])

    # Trailing separator before prompt
    chunk_part += prompt_separator

    # Build prompt part
    prompt_part = (
        retrieval_instruction + prompt_separator
        + f"Query: {question}" + prompt_suffix + think_block
    )

    full_seq = chunk_part + prompt_part

    # Tokenize
    tok_out = tokenizer(
        full_seq, max_length=max_length, truncation=True,
        add_special_tokens=False, return_offsets_mapping=True
    )
    input_ids = tok_out["input_ids"]
    offset_mapping = tok_out["offset_mapping"]

    # Build char -> token index mapping
    char_to_token = {}
    for tok_idx, (s, e) in enumerate(offset_mapping):
        for c in range(s, e):
            char_to_token[c] = tok_idx

    max_mapped_char = max(char_to_token.keys()) if char_to_token else 0

    def _safe_char_to_tok(char_idx: int) -> int:
        """Lookup char->token with fallback: search nearby if exact char not mapped."""
        if char_idx in char_to_token:
            return char_to_token[char_idx]
        # Char not in mapping — clamp to valid range and search backward then forward
        clamped = min(char_idx, max_mapped_char)
        for offset in range(0, 50):
            if clamped - offset >= 0 and (clamped - offset) in char_to_token:
                return char_to_token[clamped - offset]
            if (clamped + offset) in char_to_token:
                return char_to_token[clamped + offset]
        # Last resort: return last token index
        return len(input_ids) - 1

    # Map chunk ranges from char to token
    # When total text exceeds max_length, tokenizer truncates — handle gracefully
    chunk_end_char = len(chunk_part) - 1
    if chunk_end_char > max_mapped_char:
        # Truncated: use the last token position
        chunk_upper_bound = len(input_ids)
    else:
        chunk_upper_bound = _safe_char_to_tok(chunk_end_char) + 1

    mapped_chunk_ranges = []
    for cr in chunk_ranges:
        # Skip chunks entirely beyond the truncation boundary
        if cr[0] > max_mapped_char:
            continue
        start_tok = _safe_char_to_tok(cr[0])
        # If end is beyond mapping, clamp to last mapped position
        end_char = min(cr[1] - 1, max_mapped_char)
        end_tok = _safe_char_to_tok(end_char)
        if start_tok <= end_tok:
            mapped_chunk_ranges.append([start_tok, end_tok + 1])

    # Find query token positions
    query_text = question
    query_char_start = full_seq.index(f"Query: {question}") + len("Query: ")
    query_char_end = query_char_start + len(question) - 1
    if query_char_start > max_mapped_char:
        # Query was truncated away — use last positions as fallback
        query_start_tok = len(input_ids) - 2
        query_end_tok = len(input_ids) - 1
    else:
        query_start_tok = _safe_char_to_tok(query_char_start)
        query_end_tok = _safe_char_to_tok(min(query_char_end, max_mapped_char))
    query_position_ids = list(range(query_start_tok, query_end_tok + 1))

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long).unsqueeze(0),
        "attention_mask": torch.ones(1, len(input_ids), dtype=torch.long),
        "chunk_ranges": mapped_chunk_ranges,
        "chunk_upper_bound": chunk_upper_bound,
        "query_position_ids": query_position_ids,
        "chunk_part": chunk_part,  # needed for null input
    }


def build_null_input(
    chunk_part: str,
    tokenizer,
    model_name: str,
    chunk_upper_bound: int,
    max_length: int = 262144,
) -> dict:
    """
    Build null-query input for calibration (query = "N/A").
    Returns only the query portion tokens (after chunk_upper_bound).
    """
    prompt_suffix = "<|im_end|>\n<|im_start|>assistant\n"
    prompt_separator = "\n\n"
    retrieval_instruction = "Use the retrieved chunks to answer the user's query."

    if "instruct" in model_name.lower():
        think_block = ""
    else:
        think_block = "<think>\n\n</think>\n\n"

    null_prompt_part = (
        retrieval_instruction + prompt_separator
        + "Query: N/A" + prompt_suffix + think_block
    )

    full_seq_null = chunk_part + null_prompt_part

    tok_out = tokenizer(
        full_seq_null, max_length=max_length, truncation=True,
        add_special_tokens=False, return_offsets_mapping=True
    )
    null_input_ids = tok_out["input_ids"]
    null_offset_mapping = tok_out["offset_mapping"]

    # Build char -> token mapping
    char_to_token = {}
    for tok_idx, (s, e) in enumerate(null_offset_mapping):
        for c in range(s, e):
            char_to_token[c] = tok_idx

    # Find "N/A" position in the null prompt
    na_text = "N/A"
    na_char_start = full_seq_null.index("Query: N/A") + len("Query: ")
    na_char_end = na_char_start + len(na_text) - 1
    na_start_tok = char_to_token[na_char_start]
    na_end_tok = char_to_token[na_char_end]
    # Relative to chunk_upper_bound
    null_query_position_ids = [i - chunk_upper_bound for i in range(na_start_tok, na_end_tok + 1)]

    # Only return tokens after the chunk part (reuses cached chunk KV)
    null_input_ids_tail = null_input_ids[chunk_upper_bound:]

    return {
        "null_input_ids": torch.tensor(null_input_ids_tail, dtype=torch.long).unsqueeze(0),
        "null_query_position_ids": null_query_position_ids,
    }


# =============================================================================
# QRReranker class
# =============================================================================

class QRReranker:
    """
    Reranker using QR attention heads from a modified Qwen3 model.

    Args:
        model_path: Path to the pretrained model
        qr_head_list: Comma-separated "layer-head" pairs
        calibration: Whether to use null-query calibration
        use_tp: Whether to use tensor parallelism (requires torchrun)
        device: CUDA device
        dtype: Model precision (float16 recommended for memory)
    """

    DEFAULT_QR_HEADS = (
        "20-15,21-11,17-27,23-10,22-4,21-10,21-8,21-18,"
        "18-15,18-19,17-25,17-17,24-13,17-4,19-12,21-31"
    )

    def __init__(
        self,
        model_path: str = "MindscapeRAG/QRRanker",
        qr_head_list: Optional[str] = None,
        calibration: bool = True,
        use_tp: bool = False,
        device: str = "cuda:0",
        dtype: str = "float16",
    ):
        self.model_path = model_path
        self.qr_head_list = qr_head_list or self.DEFAULT_QR_HEADS
        self.calibration = calibration
        self.use_tp = use_tp
        self.dtype = getattr(torch, dtype)

        # Determine device
        if use_tp:
            rank = int(os.environ.get("RANK", "0"))
            self.device = torch.device(f"cuda:{rank}")
            torch.cuda.set_device(self.device)
            if not dist.is_initialized():
                dist.init_process_group("nccl", device_id=self.device)
        else:
            self.device = torch.device(device)

        # Compute qr_end_layer from head list
        head_pairs = [tuple(map(int, h.split('-'))) for h in self.qr_head_list.split(',')]
        max_layer = max(layer for layer, _ in head_pairs)
        self.qr_end_layer = max_layer + 1

        # Load model
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        config = Qwen3Config.from_pretrained(model_path)
        config.qr_end_layer = self.qr_end_layer

        load_kwargs = {
            "attn_implementation": "flash_attention_2",
            "torch_dtype": self.dtype,
            "config": config,
        }
        if use_tp:
            load_kwargs["tp_plan"] = "auto"

        self.model = Qwen3Model.from_pretrained(model_path, **load_kwargs)

        if not use_tp:
            self.model = self.model.to(self.device)

        self.model.eval()
        self.model_name = model_path.split("/")[-1].lower()

        print(f"[QRReranker] Loaded model: {model_path}")
        print(f"[QRReranker] qr_end_layer={self.qr_end_layer}, heads={self.qr_head_list}")
        print(f"[QRReranker] calibration={calibration}, device={self.device}, dtype={dtype}")

    @torch.no_grad()
    def rerank(
        self,
        question: str,
        documents: List[str],
        topk: int,
        max_length: int = 262144,
        separators: Optional[List[str]] = None,
    ) -> List[Tuple[int, float]]:
        """
        Rerank documents by QR head attention scores.

        Args:
            question: The query string
            documents: List of document texts
            topk: Number of top documents to return
            separators: Optional list of separator strings between documents.
                        If None, uses "\n\n" between all. Use "" for continuation
                        paragraphs (no separator between this and previous).

        Returns:
            List of (doc_index, score) tuples sorted by descending score.
            Length is min(topk, len(documents)).
        """
        if not documents:
            return []
        topk = min(topk, len(documents))

        # 1. Build input
        inp = build_input(question, documents, self.tokenizer, self.model_name, max_length, separators=separators)
        input_ids = inp["input_ids"].to(self.device)
        attention_mask = inp["attention_mask"].to(self.device)
        chunk_ranges = inp["chunk_ranges"]
        chunk_upper_bound = inp["chunk_upper_bound"]
        query_position_ids = inp["query_position_ids"]
        query_upper_bound = query_position_ids[-1] + 1

        # If no chunks survived tokenization truncation, return original order
        if not chunk_ranges:
            return [(i, 0.0) for i in range(min(topk, len(documents)))]

        # 2. Forward pass — cache Q and K at query positions
        past_kv = DynamicCacheWithQuery(query_indices=query_position_ids)
        output = self.model(
            input_ids,
            attention_mask,
            past_key_values=past_kv,
        )
        past_kv = output.past_key_values

        # Determine which layers have QR heads
        qr_layers = set()
        for h in self.qr_head_list.split(','):
            qr_layers.add(int(h.split('-')[0]))

        # Extract Q/K caches
        query_states = past_kv.query_cache  # list of [bsz, num_heads, q_len, head_dim]
        key_states = past_kv.key_cache      # list of [bsz, num_kv_heads, seq_len, head_dim]

        # 3. Calibration pass (optional)
        null_query_states = None
        null_key_states = None
        null_query_upper_bound = None

        if self.calibration:
            # Save query-region keys from the real forward (only QR layers)
            key_states_for_scoring = [
                k[:, :, chunk_upper_bound:, :] if (i in qr_layers and k is not None) else None
                for i, k in enumerate(key_states)
            ]

            # Build null input
            null_inp = build_null_input(
                inp["chunk_part"], self.tokenizer, self.model_name,
                chunk_upper_bound, max_length
            )
            null_input_ids = null_inp["null_input_ids"].to(self.device)
            null_query_position_ids = null_inp["null_query_position_ids"]
            null_query_upper_bound = null_query_position_ids[-1] + 1

            # Truncate cache to chunk_upper_bound for null pass
            # (null forward needs full KV for all layers as flash_attn prefix cache)
            for i in range(len(past_kv.key_cache)):
                past_kv.key_cache[i] = past_kv.key_cache[i][:, :, :chunk_upper_bound, :]
                past_kv.value_cache[i] = past_kv.value_cache[i][:, :, :chunk_upper_bound, :]
            past_kv._seen_tokens = chunk_upper_bound
            past_kv.query_cache = []
            past_kv._query_indices = null_query_position_ids

            # Forward null query (appends to existing cached chunk KV)
            null_seq_len = chunk_upper_bound + null_input_ids.shape[1]
            null_attn_mask = torch.ones(1, null_seq_len, dtype=torch.long, device=self.device)
            null_output = self.model(
                null_input_ids,
                null_attn_mask,
                past_key_values=past_kv,
            )
            null_past_kv = null_output.past_key_values
            null_query_states = null_past_kv.query_cache
            null_key_states = null_past_kv.key_cache

            # Now free everything we don't need for scoring
            # Free non-QR layers from null cache
            for i in range(len(null_key_states)):
                if i not in qr_layers:
                    null_key_states[i] = None
                    if i < len(null_query_states):
                        null_query_states[i] = None
            # Free all value caches
            for i in range(len(null_past_kv.value_cache)):
                null_past_kv.value_cache[i] = None
            # Free non-QR real query states
            for i in range(len(query_states)):
                if i not in qr_layers:
                    query_states[i] = None
            torch.cuda.empty_cache()

        else:
            key_states_for_scoring = key_states
            # No calibration: free value cache and non-QR layers immediately
            for i in range(len(past_kv.value_cache)):
                past_kv.value_cache[i] = None
            for i in range(len(key_states)):
                if i not in qr_layers:
                    key_states[i] = None
                    if i < len(query_states):
                        query_states[i] = None
            torch.cuda.empty_cache()

        # 4. Compute attention scores
        if self.calibration:
            scores = compute_chunk_attn_scores(
                query_cache=query_states,
                key_cache=key_states_for_scoring,
                null_query_cache=null_query_states,
                null_key_cache=null_key_states,
                qr_head_list=self.qr_head_list,
                chunk_ranges=chunk_ranges,
                chunk_upper_bound=chunk_upper_bound,
                query_upper_bound=query_upper_bound,
                null_query_upper_bound=null_query_upper_bound,
            )
        else:
            scores = compute_chunk_attn_scores(
                query_cache=query_states,
                key_cache=key_states_for_scoring,
                null_query_cache=None,
                null_key_cache=None,
                qr_head_list=self.qr_head_list,
                chunk_ranges=chunk_ranges,
                chunk_upper_bound=chunk_upper_bound,
                query_upper_bound=query_upper_bound,
            )

        # [num_chunks]
        scores = scores.squeeze(0)

        # 5. Get topk
        topk_scores, topk_indices = torch.topk(scores, k=topk)
        results = [
            (int(idx), float(score))
            for idx, score in zip(topk_indices.cpu(), topk_scores.cpu())
        ]

        # 6. Cleanup
        del past_kv, output, input_ids, attention_mask, query_states, key_states
        if self.calibration:
            del null_past_kv, null_output, null_input_ids, null_query_states, null_key_states
        del key_states_for_scoring, scores
        torch.cuda.empty_cache()

        return results


# =============================================================================
# Paragraph-level reranking with line number tracking
# =============================================================================

def rerank_paragraphs(
    question: str,
    documents: List[Tuple[str, str]],
    reranker: "QRReranker",
    topk_paragraphs: int = 5,
    max_total_tokens: int = 40000,
    min_chars: int = 400,
    max_chars: int = 1200,
    target_chars: int = 600,
) -> List[dict]:
    """
    Full pipeline: truncate documents → split into paragraphs → rerank with QR heads.

    For paragraphs that are continuations of a split (no trailing \\n), no prompt_separator
    is inserted between them during reranking — they are treated as contiguous text.
    Complete paragraphs (ending with \\n) are separated by prompt_separator ("\\n\\n").

    Args:
        question: The query string
        documents: List of (doc_text, doc_title) tuples. doc_title is typically
                   the filename (without extension) of the source document.
        reranker: QRReranker instance
        topk_paragraphs: Number of top paragraphs to return
        max_total_tokens: Token budget for all docs combined (truncation threshold)
        min_chars, max_chars, target_chars: paragraph splitting params

    Returns:
        List of dicts (sorted by score descending), each containing:
            - "text": paragraph text (stripped of trailing \\n)
            - "doc_title": source document filename/title
            - "doc_index": index of the source document in the input list
            - "start_line": 1-based start line in the (truncated) document
            - "end_line": 1-based end line in the (truncated) document
            - "score": QR attention score
            - "para_index": original paragraph index before reranking
    """
    from paragraph_splitter import truncate_documents, split_documents_to_paragraphs

    # 0. Truncate documents to fit within token budget
    truncated_docs = truncate_documents(documents, max_total_tokens=max_total_tokens)

    # 1. Split all documents into paragraphs
    para_info = split_documents_to_paragraphs(
        truncated_docs, min_chars=min_chars, max_chars=max_chars, target_chars=target_chars
    )
    # para_info: List of (paragraph_text, doc_index, start_line, end_line)

    if not para_info:
        return []

    # 2. Build separators list based on trailing \n convention:
    #    - If paragraph ends with \n → it's a complete paragraph → next one gets "\n\n" separator
    #    - If paragraph does NOT end with \n → it's a split piece → next one gets "" (no separator)
    all_texts = [p for p, _, _, _ in para_info]
    separators = [""]  # first paragraph has no preceding separator (ignored by build_input)
    for i in range(1, len(all_texts)):
        prev_para = all_texts[i - 1]
        if prev_para.endswith("\n"):
            separators.append("\n\n")
        else:
            separators.append("")

    # 3. Strip trailing \n from paragraph texts before feeding to reranker
    #    (the \n is a metadata marker, not part of the content to score)
    stripped_texts = [p.rstrip("\n") for p in all_texts]

    # 4. Rerank
    topk = min(topk_paragraphs, len(stripped_texts))
    ranked = reranker.rerank(
        question, stripped_texts, topk=topk, separators=separators
    )

    # 5. Build result with metadata
    results = []
    for para_idx, score in ranked:
        para_text, doc_idx, start_line, end_line = para_info[para_idx]
        doc_title = truncated_docs[doc_idx][1]
        results.append({
            "text": para_text.rstrip("\n"),
            "doc_title": doc_title,
            "doc_index": doc_idx,
            "start_line": start_line,
            "end_line": end_line,
            "score": score,
            "para_index": para_idx,
        })

    return results


def rerank_paragraphs_by_tiers(
    question: str,
    documents: List[Tuple[str, str]],
    reranker: "QRReranker",
    tier_specs: List[Tuple[int, int, int]],
    max_total_tokens: int = 40000,
    min_chars: int = 400,
    max_chars: int = 1200,
    target_chars: int = 600,
) -> List[dict]:
    """
    Multi-tier paragraph reranking over an already ranked document list.

    Each tier spec is a tuple: (start_doc_idx, end_doc_idx, topk_paragraphs).
    For each slice of documents, paragraph reranking is performed independently,
    then the selected paragraphs are merged in tier order.

    Example:
        tier_specs = [
            (0, 10, 5),
            (10, 20, 2),
            (20, 30, 1),
            (30, 40, 1),
            (40, 50, 1),
        ]

    Args:
        question: The query string
        documents: List of (doc_text, doc_title) tuples, already ranked upstream
        reranker: QRReranker instance
        tier_specs: List of (start, end, topk) document tiers
        max_total_tokens, min_chars, max_chars, target_chars: splitting params

    Returns:
        List of paragraph result dicts in tier order. `doc_index` is adjusted to
        the original index in the full `documents` input, not the tier-local one.
    """
    all_results = []

    for start_idx, end_idx, topk in tier_specs:
        if topk <= 0:
            continue
        if start_idx >= len(documents):
            continue

        tier_docs = documents[start_idx:end_idx]
        if not tier_docs:
            continue

        tier_results = rerank_paragraphs(
            question=question,
            documents=tier_docs,
            reranker=reranker,
            topk_paragraphs=topk,
            max_total_tokens=max_total_tokens,
            min_chars=min_chars,
            max_chars=max_chars,
            target_chars=target_chars,
        )

        for item in tier_results:
            adjusted = dict(item)
            adjusted["doc_index"] = int(adjusted["doc_index"]) + start_idx
            all_results.append(adjusted)

    return all_results


def rerank_paragraphs_top50(
    question: str,
    documents: List[Tuple[str, str]],
    reranker: "QRReranker",
    max_total_tokens: int = 40000,
    min_chars: int = 400,
    max_chars: int = 1200,
    target_chars: int = 600,
) -> List[dict]:
    """
    Five-tier paragraph reranking for the top-50 recalled documents.

    Selection plan:
    - documents[0:10]   -> take 5 paragraphs
    - documents[10:20]  -> take 2 paragraphs
    - documents[20:30]  -> take 1 paragraph
    - documents[30:40]  -> take 1 paragraph
    - documents[40:50]  -> take 1 paragraph

    Returns:
        List of selected paragraph dicts, same schema as `rerank_paragraphs()`.
    """
    return rerank_paragraphs_by_tiers(
        question=question,
        documents=documents,
        reranker=reranker,
        tier_specs=[
            (0, 10, 5),
            (10, 20, 2),
            (20, 30, 1),
            (30, 40, 1),
            (40, 50, 1),
        ],
        max_total_tokens=max_total_tokens,
        min_chars=min_chars,
        max_chars=max_chars,
        target_chars=target_chars,
    )


def format_reranked_paragraphs(results: List[dict]) -> str:
    """
    Format selected paragraph dicts into the same grouped output used by
    `rerank_and_format()`.
    """
    if not results:
        return ""

    from collections import OrderedDict

    doc_groups: OrderedDict = OrderedDict()
    for r in results:
        title = r["doc_title"]
        if title not in doc_groups:
            doc_groups[title] = []
        doc_groups[title].append(r)

    for title in doc_groups:
        doc_groups[title].sort(key=lambda r: r["start_line"])

    parts = []
    for title, paragraphs in doc_groups.items():
        doc_lines = [f"{title}:"]
        for p in paragraphs:
            start = p["start_line"]
            end = p["end_line"]
            line_label = f"Line {start}-{end}" if end > start else f"Line {start}"
            doc_lines.append("")
            doc_lines.append(f"{line_label}: {p['text']}")
        parts.append("\n".join(doc_lines))

    return "\n\n---\n\n".join(parts)


def rerank_top50_and_format(
    question: str,
    documents: List[Tuple[str, str]],
    reranker: "QRReranker",
    max_total_tokens: int = 40000,
    min_chars: int = 400,
    max_chars: int = 1200,
    target_chars: int = 600,
) -> str:
    """
    Convenience wrapper: apply the fixed top-50 tiering rule and return a
    formatted string grouped by document.
    """
    results = rerank_paragraphs_top50(
        question=question,
        documents=documents,
        reranker=reranker,
        max_total_tokens=max_total_tokens,
        min_chars=min_chars,
        max_chars=max_chars,
        target_chars=target_chars,
    )
    return format_reranked_paragraphs(results)


def rerank_and_format(
    question: str,
    documents: List[Tuple[str, str]],
    reranker: "QRReranker",
    top_tier1: int = 10,
    top_tier2: int = 20,
    topk_tier1: int = 7,
    topk_tier2: int = 3,
    max_total_tokens: int = 40000,
    min_chars: int = 400,
    max_chars: int = 1200,
    target_chars: int = 600,
) -> str:
    """
    Two-tier paragraph reranking with formatted output.

    - Tier 1: documents[0:top_tier1] → rerank paragraphs → take top topk_tier1
    - Tier 2: documents[top_tier1:top_tier2] → rerank paragraphs → take top topk_tier2
    - Merge results, group by document filename, sort paragraphs within each doc by line number.

    Args:
        question: The query string
        documents: List of (doc_text, doc_title) tuples, ordered by embedding similarity
        reranker: QRReranker instance
        top_tier1: Number of top docs for tier 1 (default 10)
        top_tier2: End index for tier 2 docs (default 20, so tier2 = docs[10:20])
        topk_tier1: Number of paragraphs to take from tier 1 (default 7)
        topk_tier2: Number of paragraphs to take from tier 2 (default 3)
        max_total_tokens, min_chars, max_chars, target_chars: splitting params

    Returns:
        Formatted string:
            filename1:
            Line 42:
            paragraph text here...
            Line 108:
            another paragraph text...

            filename2:
            Line 5:
            paragraph text here...
    """
    all_results = rerank_paragraphs_by_tiers(
        question=question,
        documents=documents,
        reranker=reranker,
        tier_specs=[
            (0, top_tier1, topk_tier1),
            (top_tier1, top_tier2, topk_tier2),
        ],
        max_total_tokens=max_total_tokens,
        min_chars=min_chars,
        max_chars=max_chars,
        target_chars=target_chars,
    )
    return format_reranked_paragraphs(all_results)


# =============================================================================
# CLI interface
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="QR Head Reranker")
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.environ.get("QR_MODEL_PATH", DEFAULT_QR_MODEL_PATH),
        help="Path to the pretrained QR model (default: QR_MODEL_PATH or repo-local models directory)",
    )
    parser.add_argument("--qr_head_list", type=str,
                        default="20-15,21-11,17-27,23-10,22-4,21-10,21-8,21-18,18-15,18-19,17-25,17-17,24-13,17-4,19-12,21-31",
                        help="Comma-separated layer-head pairs")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to JSON/JSONL data file with 'question' and 'paragraphs'/'documents' fields")
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Output directory")
    parser.add_argument("--topk", type=int, default=10,
                        help="Number of top documents to return")
    parser.add_argument("--calibration", action="store_true", default=False,
                        help="Enable null-query calibration")
    parser.add_argument("--no_calibration", action="store_true", default=False,
                        help="Disable calibration (default)")
    parser.add_argument("--use_tp", action="store_true", default=False,
                        help="Use tensor parallelism (requires torchrun)")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="CUDA device")
    parser.add_argument("--dtype", type=str, default="float16",
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--max_length", type=int, default=262144,
                        help="Max tokenized sequence length")

    # Demo mode
    parser.add_argument("--demo", action="store_true", default=False,
                        help="Run a quick demo with provided question and documents")
    parser.add_argument("--question", type=str, default=None,
                        help="Question for demo mode")
    parser.add_argument("--documents", nargs="+", default=None,
                        help="Documents for demo mode")

    args = parser.parse_args()

    calibration = args.calibration and not args.no_calibration

    # Initialize reranker
    reranker = QRReranker(
        model_path=args.model_path,
        qr_head_list=args.qr_head_list,
        calibration=calibration,
        use_tp=args.use_tp,
        device=args.device,
        dtype=args.dtype,
    )

    if args.demo:
        # Demo mode
        question = args.question or "What is the capital of France?"
        documents = args.documents or [
            "Paris is the capital and most populous city of France.",
            "Berlin is the capital of Germany.",
            "London is the capital of England and the United Kingdom.",
            "France is a country in Western Europe.",
            "The Eiffel Tower is located in Paris, France.",
        ]
        results = reranker.rerank(question, documents, topk=args.topk, max_length=args.max_length)
        print(f"\nQuestion: {question}")
        print(f"Top-{args.topk} results:")
        for rank, (idx, score) in enumerate(results, 1):
            print(f"  {rank}. [doc {idx}] score={score:.6f}: {documents[idx][:100]}")
        return

    # Batch mode from data file
    if args.data_path is None:
        parser.error("--data_path is required when not using --demo")

    # Load data
    data = []
    if args.data_path.endswith(".jsonl"):
        with open(args.data_path, "r", encoding="utf-8") as f:
            for line in f:
                data.append(json.loads(line.strip()))
    else:
        with open(args.data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

    print(f"Loaded {len(data)} samples from {args.data_path}")

    outputs = []
    from tqdm import tqdm

    for idx, item in enumerate(tqdm(data, desc="Reranking")):
        question = item.get("question", "").strip()
        if not question:
            continue

        # Extract documents from various possible formats
        paragraphs = item.get("paragraphs", [])
        if paragraphs:
            # MuSiQue / HotpotQA format
            documents = []
            doc_ids = []
            for p in paragraphs:
                title = p.get("title", "")
                text = p.get("paragraph_text", "")
                if title:
                    documents.append(f"{title}: {text}")
                else:
                    documents.append(text)
                doc_ids.append(p.get("idx", len(doc_ids)))
        else:
            # Simple format: list of document strings
            documents = item.get("documents", [])
            doc_ids = list(range(len(documents)))

        if not documents:
            continue

        # Rerank
        results = reranker.rerank(question, documents, topk=args.topk, max_length=args.max_length)

        # Map back to original IDs
        result_ids = [doc_ids[r[0]] for r in results]
        result_scores = [r[1] for r in results]

        # Collect gold IDs if available
        gold_ids = []
        if paragraphs:
            gold_ids = [p.get("idx", i) for i, p in enumerate(paragraphs) if p.get("is_supporting", False)]

        outputs.append({
            "id": item.get("id", str(idx)),
            "question": question,
            "answer": item.get("answer", ""),
            "gold_ids": gold_ids,
            "hits_id": result_ids,
            "score": result_scores,
        })

    # Compute recall if gold_ids available
    has_gold = any(o["gold_ids"] for o in outputs)
    if has_gold:
        ks = [1, 3, 5, 10, 20, 30, 50]
        recall_scores = {k: [] for k in ks}
        for o in outputs:
            gold = set(o["gold_ids"])
            if not gold:
                continue
            num_gold = len(gold)
            for k in ks:
                pred_k = set(o["hits_id"][:k])
                recall_scores[k].append(len(gold & pred_k) / num_gold)

        print("\nRecall Results:")
        for k in ks:
            if recall_scores[k]:
                avg = sum(recall_scores[k]) / len(recall_scores[k])
                print(f"  Recall@{k}: {avg * 100:.2f}%")

    # Save outputs
    os.makedirs(args.output_dir, exist_ok=True)
    model_short = args.model_path.split("/")[-1]
    calib_str = "calib" if calibration else "no_calib"
    output_file = os.path.join(args.output_dir, f"qr_rerank_{model_short}_{calib_str}.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
