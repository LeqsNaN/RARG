"""
Paragraph Splitter for QR Reranker.

Splits documents of varying formats (Wikipedia, news articles, PDF extracts,
list pages) into paragraphs of consistent length suitable for QR head scoring.

Includes a token-budget-aware truncation stage: when the total token count of
all documents exceeds a budget (default 40k), documents are truncated using a
water-filling algorithm that preserves each document's head and tail.

Usage:
    from paragraph_splitter import split_document_to_paragraphs, get_reranked_paragraphs
    from paragraph_splitter import truncate_documents

    paragraphs = split_document_to_paragraphs(doc_text, doc_title="Some Title")
    # Each paragraph is 400-2400 chars (~100-600 tokens)
"""

import bisect
import os
import re
from pathlib import Path
from typing import List, Tuple, Optional, Union


# =============================================================================
# Document Truncation (Water-Filling Algorithm)
# =============================================================================

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_TOKENIZER_PATH = _REPO_ROOT / "models" / "Qwen3-4B-Instruct-2507"
_tokenizer = None
_tokenizer_source = None


def _resolve_tokenizer_path(tokenizer_path: Optional[str] = None) -> str:
    """Resolve the public tokenizer path without relying on internal paths."""
    return str(
        tokenizer_path
        or os.environ.get("PARAGRAPH_TOKENIZER_PATH")
        or os.environ.get("QR_MODEL_PATH")
        or _DEFAULT_TOKENIZER_PATH
    )


def _get_tokenizer(tokenizer_path: Optional[str] = None):
    """Lazy-load and cache the tokenizer selected for paragraph truncation."""
    global _tokenizer, _tokenizer_source
    resolved_path = _resolve_tokenizer_path(tokenizer_path)
    if _tokenizer is None or _tokenizer_source != resolved_path:
        from transformers import AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained(resolved_path, trust_remote_code=True)
        _tokenizer_source = resolved_path
    return _tokenizer


def _count_tokens(text: str, tokenizer) -> int:
    """Count tokens for a text using the tokenizer."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def _count_tokens_batch(texts: List[str], tokenizer) -> List[int]:
    """
    Count tokens for multiple texts using batch tokenization.
    Much faster than calling encode() one by one — leverages the fast tokenizer's
    Rust parallelism.
    """
    encoded = tokenizer(texts, add_special_tokens=False, return_attention_mask=False)
    return [len(ids) for ids in encoded["input_ids"]]


def _truncate_single_doc(
    text: str,
    budget_tokens: int,
    tokenizer,
    head_ratio: float = 0.7,
) -> str:
    """
    Truncate a single document to fit within budget_tokens.

    Strategy: keep head_ratio of budget from the beginning, (1-head_ratio) from
    the end. Cut at paragraph (\n\n) or sentence (. ) boundaries when possible.

    The head preserves the document's introduction/context.
    The tail preserves recent/concluding information.
    """
    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(tokens) <= budget_tokens:
        return text

    head_budget = int(budget_tokens * head_ratio)
    tail_budget = budget_tokens - head_budget

    # Decode head and tail portions
    head_text = tokenizer.decode(tokens[:head_budget], skip_special_tokens=True)
    tail_text = tokenizer.decode(tokens[-tail_budget:], skip_special_tokens=True)

    # Try to cut head at a clean boundary (paragraph > sentence > space)
    head_text = _snap_to_boundary(head_text, direction="backward")
    # Try to cut tail at a clean boundary from the start
    tail_text = _snap_to_boundary(tail_text, direction="forward")

    return head_text + "\n\n" + tail_text


def _snap_to_boundary(text: str, direction: str, margin: int = 200) -> str:
    """
    Snap text to a clean boundary (paragraph/sentence/space).

    direction="backward": trim from the end to a clean stop point.
    direction="forward": trim from the beginning to a clean start point.
    margin: how many chars from the edge to search for a boundary.
    """
    if not text:
        return text

    if direction == "backward":
        # Look for last \n\n in the final `margin` chars
        search_region = text[-(margin):]
        offset = len(text) - margin

        # Try paragraph boundary
        idx = search_region.rfind("\n\n")
        if idx != -1:
            return text[:offset + idx]

        # Try sentence boundary (. followed by space or end)
        for pat in [". ", ".\n", "! ", "? "]:
            idx = search_region.rfind(pat)
            if idx != -1:
                return text[:offset + idx + len(pat) - 1]

        # Try last space
        idx = search_region.rfind(" ")
        if idx != -1:
            return text[:offset + idx]

        return text  # no good boundary found, return as-is

    else:  # direction == "forward"
        search_region = text[:margin]

        # Try paragraph boundary
        idx = search_region.find("\n\n")
        if idx != -1:
            return text[idx + 2:]

        # Try sentence boundary
        for pat in [". ", ".\n", "! ", "? "]:
            idx = search_region.find(pat)
            if idx != -1:
                return text[idx + len(pat):]

        # Try first space
        idx = search_region.find(" ")
        if idx != -1:
            return text[idx + 1:]

        return text


def truncate_documents(
    documents: List[Tuple[str, str]],
    max_total_tokens: int = 40000,
    tokenizer_path: Optional[str] = None,
    min_tokens_per_doc: int = 500,
    head_ratio: float = 0.7,
) -> List[Tuple[str, str]]:
    """
    Truncate a list of documents so their total token count fits within max_total_tokens.

    Uses a water-filling algorithm:
    1. Count tokens per document.
    2. If total <= budget, return documents unchanged.
    3. Otherwise, iteratively assign fair-share budgets:
       - Documents shorter than fair-share keep their full length.
       - The remaining budget is redistributed among longer documents.
    4. Each truncated document keeps head_ratio (70%) from the beginning and
       (1-head_ratio) (30%) from the end, cut at clean boundaries.

    Args:
        documents: List of (doc_text, doc_title) tuples
        max_total_tokens: Token budget for all documents combined
        tokenizer_path: Optional tokenizer path. If omitted, resolves from
            PARAGRAPH_TOKENIZER_PATH, QR_MODEL_PATH, or the repo-local model.
        min_tokens_per_doc: Minimum tokens each document gets (floor)
        head_ratio: Fraction of a truncated doc's budget for the head portion

    Returns:
        List of (truncated_doc_text, doc_title) tuples (same order as input)
    """
    if not documents:
        return documents

    tokenizer = _get_tokenizer(tokenizer_path)
    n = len(documents)

    # Step 1: Count tokens per document (batch for speed)
    doc_texts = [text for text, title in documents]
    doc_tokens = _count_tokens_batch(doc_texts, tokenizer)

    total_tokens = sum(doc_tokens)

    # Step 2: Check if truncation is needed
    if total_tokens <= max_total_tokens:
        return documents

    # Step 3: Water-filling budget allocation
    budgets = _water_fill_allocate(doc_tokens, max_total_tokens, min_tokens_per_doc)

    # Step 4: Truncate each document to its budget
    result = []
    for i, (text, title) in enumerate(documents):
        if doc_tokens[i] <= budgets[i]:
            # No truncation needed for this doc
            result.append((text, title))
        else:
            truncated = _truncate_single_doc(text, budgets[i], tokenizer, head_ratio)
            result.append((truncated, title))

    return result


def _water_fill_allocate(
    doc_tokens: List[int],
    total_budget: int,
    min_per_doc: int,
) -> List[int]:
    """
    Water-filling budget allocation.

    Iteratively:
    - Compute fair_share = remaining_budget / remaining_docs
    - Documents shorter than fair_share keep their full length (they're "frozen")
    - Remaining budget is redistributed among unfrozen docs

    Guarantees:
    - Each doc gets at least min(min_per_doc, its_actual_length)
    - Total of all budgets <= total_budget
    """
    n = len(doc_tokens)
    budgets = [0] * n
    frozen = [False] * n
    remaining_budget = total_budget

    while True:
        unfrozen_count = sum(1 for i in range(n) if not frozen[i])
        if unfrozen_count == 0:
            break

        fair_share = remaining_budget / unfrozen_count
        newly_frozen = False

        for i in range(n):
            if frozen[i]:
                continue

            if doc_tokens[i] <= fair_share:
                # This doc is shorter than fair share — freeze it at full length
                budgets[i] = doc_tokens[i]
                remaining_budget -= doc_tokens[i]
                frozen[i] = True
                newly_frozen = True

        if not newly_frozen:
            # All remaining docs are longer than fair_share
            # Assign fair_share to each, respecting min_per_doc
            for i in range(n):
                if not frozen[i]:
                    budgets[i] = max(int(fair_share), min(min_per_doc, doc_tokens[i]))
                    frozen[i] = True
            break

    # Final adjustment: ensure total doesn't exceed budget due to rounding
    total_assigned = sum(budgets)
    if total_assigned > total_budget:
        # Trim proportionally from the longest docs
        excess = total_assigned - total_budget
        long_indices = sorted(
            [i for i in range(n) if budgets[i] > min_per_doc],
            key=lambda i: budgets[i],
            reverse=True
        )
        for i in long_indices:
            trim = min(excess, budgets[i] - min_per_doc)
            budgets[i] -= trim
            excess -= trim
            if excess <= 0:
                break

    return budgets


# =============================================================================
# Paragraph Splitting
# =============================================================================


def _strip_yaml_header(text: str) -> Tuple[str, str, int]:
    """
    Remove YAML front matter (---\n...\n---\n) and extract title if present.
    Returns (cleaned_text, title, body_start_offset).
    body_start_offset is the char index in `text` where the returned body starts.
    """
    if not text.startswith("---\n"):
        return text, "", 0

    end_idx = text.find("\n---\n", 4)
    if end_idx == -1:
        return text, "", 0

    header = text[4:end_idx]
    raw_body = text[end_idx + 5:]  # skip \n---\n
    body_offset = end_idx + 5

    # Extract title from header
    title = ""
    for line in header.split("\n"):
        if line.startswith("title:"):
            title = line[6:].strip().strip('"').strip("'")
            break

    # Strip leading whitespace from body — advance offset accordingly
    stripped = raw_body.lstrip()
    body_offset += len(raw_body) - len(stripped)
    body = stripped.rstrip()

    return body, title, body_offset


def _is_section_header(line: str) -> bool:
    """Check if a line looks like a section header."""
    line = line.strip()
    if not line:
        return False
    # Markdown headers
    if line.startswith("#"):
        return True
    # All-caps lines (at least 3 chars, no lowercase)
    if len(line) >= 3 and line == line.upper() and any(c.isalpha() for c in line):
        return True
    # Short lines that look like titles (< 80 chars, no period at end)
    if len(line) < 80 and not line.endswith(".") and not line.endswith(","):
        # Could be a section header if surrounded by blank lines
        # This is detected at block level, not here
        pass
    return False


def _mark_continued(chunks: List[str]) -> Tuple[List[str], List[bool]]:
    """Given a list of split chunks, mark all but the last as continued=True."""
    if not chunks:
        return [], []
    flags = [True] * (len(chunks) - 1) + [False]
    return chunks, flags


def _split_long_block(text: str, max_chars: int, target_chars: int) -> Tuple[List[str], List[bool]]:
    """
    Split a block that exceeds max_chars into smaller pieces.
    Returns (chunks, continued_flags): continued_flags[i]=True means chunks[i+1]
    is a continuation of the same original paragraph.
    Strategy: try \n first, then sentence boundaries, then hard cut.
    """
    if len(text) <= max_chars:
        return [text], [False]

    # Try splitting by single newline first
    lines = text.split("\n")
    if len(lines) > 1:
        chunks = []
        current = ""
        for line in lines:
            candidate = current + "\n" + line if current else line
            if len(candidate) > max_chars and current:
                if len(current) > max_chars:
                    sub, _ = _split_long_block(current, max_chars, target_chars)
                    chunks.extend(sub)
                else:
                    chunks.append(current)
                current = line
            else:
                current = candidate
        if current:
            if len(current) > max_chars:
                sub, _ = _split_long_block(current, max_chars, target_chars)
                chunks.extend(sub)
            else:
                chunks.append(current)
        return _mark_continued(chunks)

    # No newlines — split by sentence boundaries
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    if len(sentences) > 1:
        chunks = []
        current = ""
        for sent in sentences:
            candidate = current + " " + sent if current else sent
            if len(candidate) > target_chars and current:
                chunks.append(current)
                current = sent
            else:
                current = candidate
        if current:
            chunks.append(current)
        result = []
        for chunk in chunks:
            if len(chunk) > max_chars:
                sub, _ = _split_long_block_hard(chunk, max_chars)
                result.extend(sub)
            else:
                result.append(chunk)
        return _mark_continued(result)

    # Fallback: hard cut at space boundaries
    chunks, _ = _split_long_block_hard(text, max_chars)
    return _mark_continued(chunks)


def _split_long_block_hard(text: str, max_chars: int) -> Tuple[List[str], List[bool]]:
    """Hard-cut text at max_chars, breaking at nearest space."""
    chunks = []
    while len(text) > max_chars:
        cut_pos = text.rfind(" ", 0, max_chars)
        if cut_pos == -1:
            cut_pos = max_chars
        chunks.append(text[:cut_pos])
        text = text[cut_pos:].lstrip()
    if text:
        chunks.append(text)
    return _mark_continued(chunks)


_PUNCT_CHARS = set(".!?:;,)\"'»")


def _ensure_ends_with_punct(text: str) -> str:
    """If text doesn't end with punctuation, append a period."""
    stripped = text.rstrip()
    if not stripped:
        return text
    if stripped[-1] not in _PUNCT_CHARS:
        return stripped + "."
    return stripped


def _clean_paragraph(text: str) -> str:
    """
    Collapse 2+ consecutive newlines into a single newline,
    keep single newlines as-is. Also collapse multiple spaces.
    """
    text = re.sub(r'\n{2,}', '\n', text)
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


def _merge_short_blocks(
    blocks: List[str],
    continued: List[bool],
    min_chars: int,
    max_chars: int,
    target_chars: int,
    line_ranges: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[List[str], List[bool], List[Tuple[int, int]]]:
    """
    Merge consecutive short blocks until they reach min_chars.
    Don't merge across section headers.
    Never produce a merged block exceeding max_chars.

    Args:
        blocks: list of paragraph text pieces
        continued: parallel bool list — True means the next item is a continuation
                   of the same original block (i.e., this piece was split)
        line_ranges: optional parallel list of (start_line, end_line) for each block

    Returns:
        (merged_blocks, merged_continued, merged_line_ranges) — same convention:
        merged_continued[i]=True → output[i+1] is continuation of the same paragraph
        merged_line_ranges[i] = (start_line, end_line) covering the merged block
    """
    if not blocks:
        return [], [], []

    # If line_ranges not provided, use dummy values
    if line_ranges is None:
        line_ranges = [(0, 0)] * len(blocks)

    merged = []
    merged_cont = []
    merged_ranges = []
    current = ""
    current_is_cont = False
    current_range = (0, 0)

    for block, is_cont, lr in zip(blocks, continued, line_ranges):
        block = block.strip()
        if not block:
            continue

        first_line = block.split("\n", 1)[0]
        is_header = _is_section_header(first_line)

        if is_header and current:
            # Flush before new section
            merged.append(current)
            merged_cont.append(current_is_cont)
            merged_ranges.append(current_range)
            current = block
            current_is_cont = is_cont
            current_range = lr
        elif not current:
            current = block
            current_is_cont = is_cont
            current_range = lr
        elif len(current) + len(block) + 1 > max_chars:
            # Hard cap: flush
            merged.append(current)
            merged_cont.append(current_is_cont)
            merged_ranges.append(current_range)
            current = block
            current_is_cont = is_cont
            current_range = lr
        elif len(current) + len(block) + 1 <= target_chars:
            # Merge: join with \n, adopt continuation status of incoming block
            current = _ensure_ends_with_punct(current) + "\n" + block.lstrip()
            current_is_cont = is_cont
            current_range = (current_range[0], lr[1])
        elif len(current) < min_chars:
            # Too short, merge anyway
            current = _ensure_ends_with_punct(current) + "\n" + block.lstrip()
            current_is_cont = is_cont
            current_range = (current_range[0], lr[1])
        else:
            merged.append(current)
            merged_cont.append(current_is_cont)
            merged_ranges.append(current_range)
            current = block
            current_is_cont = is_cont
            current_range = lr

    if current:
        merged.append(current)
        merged_cont.append(current_is_cont)
        merged_ranges.append(current_range)

    return merged, merged_cont, merged_ranges


def _compute_line_offsets(text: str) -> List[int]:
    """
    Precompute a list of character offsets where each line starts.
    line_offsets[i] = char position where line i+1 begins (0-indexed lines internally).
    Used to convert char positions to line numbers.
    """
    offsets = [0]
    for i, ch in enumerate(text):
        if ch == '\n':
            offsets.append(i + 1)
    return offsets


def _char_pos_to_line(char_pos: int, line_offsets: List[int]) -> int:
    """
    Convert a character position to a 1-based line number using binary search.
    """
    # bisect_right gives insertion point; line number = insertion_point
    idx = bisect.bisect_right(line_offsets, char_pos) - 1
    return idx + 1  # convert to 1-based


def split_document_to_paragraphs(
    text: str,
    doc_title: str = "",
    min_chars: int = 400,
    max_chars: int = 1200,
    target_chars: int = 790,
) -> List[Tuple[str, int, int]]:
    """
    Split a document into paragraphs suitable for QR Reranker scoring.

    Handles various document formats:
    - Wikipedia (YAML header + sections + natural paragraphs)
    - News articles (double-newline separated paragraphs)
    - List pages (many short entries)
    - PDF extracts (single long line, no newlines)

    Args:
        text: Raw document text
        doc_title: Document title (used as prefix context)
        min_chars: Minimum paragraph length (shorter ones get merged)
        max_chars: Maximum paragraph length (longer ones get split)
        target_chars: Ideal paragraph length for merging decisions

    Returns:
        List of (paragraph_text, start_line, end_line) tuples.
        start_line and end_line are 1-based line numbers in the original text.
        Each paragraph is:
        - Between min_chars and max_chars (except possibly the last one)
        - Trailing \\n marks a complete paragraph; no trailing \\n = split continuation
    """
    # 1. Strip YAML header — track the char offset where body starts
    body, yaml_title, body_start_offset = _strip_yaml_header(text)
    if not doc_title and yaml_title:
        doc_title = yaml_title

    # Precompute line offsets for the ORIGINAL text
    line_offsets = _compute_line_offsets(text)

    # 2. Initial split by double newline — track char positions
    # Use finditer to get positions of each block
    raw_blocks = []
    raw_block_ranges = []  # (start_char, end_char) in original text

    # Split body by \n\s*\n and track where each piece starts/ends
    parts = re.split(r'\n\s*\n', body)
    pos = 0
    for part in parts:
        # Find the actual position of this part in body
        idx = body.find(part, pos)
        if idx == -1:
            idx = pos
        start_in_orig = body_start_offset + idx
        end_in_orig = body_start_offset + idx + len(part)
        raw_blocks.append(part)
        raw_block_ranges.append((start_in_orig, end_in_orig))
        pos = idx + len(part)

    # If no double-newlines found (PDF-style single blob), split by sentences
    if len(raw_blocks) <= 1 and len(body) > max_chars:
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', body)
        if len(sentences) > 1:
            # Group sentences into target_chars blocks, tracking char positions
            raw_blocks = []
            raw_block_ranges = []
            current = ""
            current_start = body_start_offset
            sent_pos = 0
            for sent in sentences:
                s_idx = body.find(sent, sent_pos)
                if s_idx == -1:
                    s_idx = sent_pos
                candidate = current + " " + sent if current else sent
                if len(candidate) > target_chars and current:
                    raw_blocks.append(current)
                    raw_block_ranges.append((current_start, body_start_offset + s_idx))
                    current = sent
                    current_start = body_start_offset + s_idx
                else:
                    current = candidate
                sent_pos = s_idx + len(sent)
            if current:
                raw_blocks.append(current)
                raw_block_ranges.append((current_start, body_start_offset + len(body)))
        else:
            # Absolute fallback: hard split — distribute evenly
            chunks, _ = _split_long_block_hard(body, max_chars)
            raw_blocks = chunks
            raw_block_ranges = []
            chunk_pos = 0
            for chunk in chunks:
                c_start = body_start_offset + chunk_pos
                c_end = c_start + len(chunk)
                raw_block_ranges.append((c_start, c_end))
                chunk_pos += len(chunk)

    # 3. Clean blocks first (collapse \n{2+} → \n), then split long ones
    #    Line ranges are inherited from the raw block they came from.
    split_blocks = []
    split_continued = []
    split_line_ranges = []

    for block, (char_start, char_end) in zip(raw_blocks, raw_block_ranges):
        block = _clean_paragraph(block)
        if not block:
            continue
        # Convert char range to line range
        start_line = _char_pos_to_line(char_start, line_offsets)
        end_line = _char_pos_to_line(max(char_end - 1, char_start), line_offsets)

        if len(block) > max_chars:
            chunks, flags = _split_long_block(block, max_chars, target_chars)
            # Distribute lines proportionally among chunks
            total_chars = sum(len(c) for c in chunks)
            line_span = end_line - start_line + 1
            cur_line = start_line
            for i, chunk in enumerate(chunks):
                chunk_lines = max(1, int(line_span * len(chunk) / total_chars))
                chunk_start = min(cur_line, end_line)
                chunk_end = min(chunk_start + chunk_lines - 1, end_line)
                if i == len(chunks) - 1:
                    chunk_end = end_line  # last chunk gets all remaining
                split_blocks.append(chunk)
                split_continued.append(flags[i])
                split_line_ranges.append((chunk_start, chunk_end))
                cur_line = chunk_end + 1
        else:
            split_blocks.append(block)
            split_continued.append(False)
            split_line_ranges.append((start_line, end_line))

    # 4. Merge short blocks
    merged, merged_cont, merged_ranges = _merge_short_blocks(
        split_blocks, split_continued, min_chars, max_chars, target_chars,
        line_ranges=split_line_ranges,
    )

    # 5. Append trailing \n to complete paragraphs (not continued), leave split pieces bare
    paragraphs = []
    para_ranges = []
    for para, is_cont, lr in zip(merged, merged_cont, merged_ranges):
        para = para.strip()
        if not para:
            continue
        if not is_cont:
            para = para + "\n"
        paragraphs.append(para)
        para_ranges.append(lr)

    # 6. Merge short tail: if the last paragraph is < min_chars and stands alone
    #    (ends with \n, meaning it wasn't already merged), absorb it into the previous one.
    if len(paragraphs) >= 2:
        last = paragraphs[-1]
        last_text = last.rstrip("\n")
        if len(last_text) < min_chars and last.endswith("\n"):
            prev = paragraphs[-2]
            prev_text = prev.rstrip("\n")
            combined = _ensure_ends_with_punct(prev_text) + "\n" + last_text
            combined_range = (para_ranges[-2][0], para_ranges[-1][1])
            if len(combined) > max_chars:
                # Re-split the combined text
                chunks, flags = _split_long_block(combined, max_chars, target_chars)
                new_paras = []
                new_ranges = []
                total_chars = sum(len(c) for c in chunks)
                line_span = combined_range[1] - combined_range[0] + 1
                cur_line = combined_range[0]
                for i, (chunk, is_c) in enumerate(zip(chunks, flags)):
                    new_paras.append(chunk if is_c else chunk + "\n")
                    chunk_lines = max(1, int(line_span * len(chunk) / total_chars))
                    chunk_start = min(cur_line, combined_range[1])
                    chunk_end = min(chunk_start + chunk_lines - 1, combined_range[1])
                    if i == len(chunks) - 1:
                        chunk_end = combined_range[1]
                    new_ranges.append((chunk_start, chunk_end))
                    cur_line = chunk_end + 1
                paragraphs[-2:] = new_paras
                para_ranges[-2:] = new_ranges
            else:
                paragraphs[-2:] = [combined + "\n"]
                para_ranges[-2:] = [combined_range]

    # Handle edge case: no paragraphs produced
    if not paragraphs and body.strip():
        paragraphs.append(body.strip()[:max_chars] + "\n")
        para_ranges.append((1, text.count('\n') + 1))

    # Return as list of (text, start_line, end_line)
    return [(para, lr[0], lr[1]) for para, lr in zip(paragraphs, para_ranges)]


def split_documents_to_paragraphs(
    documents: List[Tuple[str, str]],
    min_chars: int = 400,
    max_chars: int = 1200,
    target_chars: int = 600,
) -> List[Tuple[str, int, int, int]]:
    """
    Split multiple documents into paragraphs.

    Args:
        documents: List of (doc_text, doc_title) tuples
        min_chars, max_chars, target_chars: splitting parameters

    Returns:
        List of (paragraph_text, doc_index, start_line, end_line) tuples
    """
    all_paragraphs = []
    for doc_idx, (text, title) in enumerate(documents):
        paras = split_document_to_paragraphs(
            text, doc_title=title,
            min_chars=min_chars, max_chars=max_chars, target_chars=target_chars
        )
        for para, start_line, end_line in paras:
            all_paragraphs.append((para, doc_idx, start_line, end_line))
    return all_paragraphs


# =============================================================================
# Integration with QRReranker
# =============================================================================

def get_reranked_paragraphs(
    question: str,
    documents: List[Tuple[str, str]],
    topk_paragraphs: int = 5,
    reranker=None,
    max_total_tokens: int = 40000,
    min_chars: int = 400,
    max_chars: int = 1200,
    target_chars: int = 600,
) -> List[Tuple[str, int, int, int]]:
    """
    Truncate documents → split into paragraphs → rerank with QR heads → return top-N.

    For paragraphs that are continuations of a split (no trailing \\n), no separator
    is inserted between them during reranking. Complete paragraphs (ending with \\n)
    are separated by "\\n\\n".

    Args:
        question: The query
        documents: List of (doc_text, doc_title) tuples
        topk_paragraphs: Number of top paragraphs to return
        reranker: QRReranker instance (if None, returns un-ranked paragraphs)
        max_total_tokens: Token budget for all docs combined (truncation threshold)
        min_chars, max_chars, target_chars: paragraph splitting params

    Returns:
        List of top-N (paragraph_text, doc_index, start_line, end_line) tuples
        (sorted by relevance score descending)
    """
    # 0. Truncate documents to fit within token budget
    documents = truncate_documents(documents, max_total_tokens=max_total_tokens)

    # 1. Split all documents
    para_with_info = split_documents_to_paragraphs(
        documents, min_chars=min_chars, max_chars=max_chars, target_chars=target_chars
    )

    if not para_with_info:
        return []

    all_paragraphs = [p for p, _, _, _ in para_with_info]

    # 2. Rerank if reranker is provided
    if reranker is not None:
        # Build separators: "\n\n" after complete paragraphs, "" after continuations
        separators = [""]  # first has no preceding separator
        for i in range(1, len(all_paragraphs)):
            if all_paragraphs[i - 1].endswith("\n"):
                separators.append("\n\n")
            else:
                separators.append("")

        # Strip trailing \n before scoring (it's a metadata marker)
        stripped = [p.rstrip("\n") for p in all_paragraphs]
        results = reranker.rerank(question, stripped, topk=topk_paragraphs, separators=separators)
        return [para_with_info[idx] for idx, _ in results]
    else:
        # No reranker: return first topk paragraphs
        return para_with_info[:topk_paragraphs]


# =============================================================================
# CLI for testing
# =============================================================================

if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Test paragraph splitting on corpus documents")
    parser.add_argument("--doc_path", type=str, default=None,
                        help="Path to a single document text file")
    parser.add_argument("--doc_paths", type=str, nargs="+", default=None,
                        help="Paths to multiple document text files (tests truncation)")
    parser.add_argument("--min_chars", type=int, default=400)
    parser.add_argument("--max_chars", type=int, default=1200)
    parser.add_argument("--target_chars", type=int, default=750)
    parser.add_argument("--max_total_tokens", type=int, default=40000,
                        help="Token budget for truncation (only with --doc_paths)")
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help=(
            "Tokenizer path. Defaults to PARAGRAPH_TOKENIZER_PATH, then "
            "QR_MODEL_PATH, then models/Qwen3-4B-Instruct-2507."
        ),
    )
    args = parser.parse_args()

    if args.doc_paths:
        # Multi-document mode: test truncation + splitting
        documents = []
        for path in args.doc_paths:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            title = os.path.basename(path).replace(".txt", "")
            documents.append((text, title))

        tokenizer = _get_tokenizer(args.tokenizer_path)

        # Show pre-truncation stats
        print(f"{'='*60}")
        print(f"BEFORE TRUNCATION")
        print(f"{'='*60}")
        total_tokens = 0
        for i, (text, title) in enumerate(documents):
            t = _count_tokens(text, tokenizer)
            total_tokens += t
            print(f"  Doc {i}: {title} — {len(text)} chars, {t} tokens")
        print(f"  TOTAL: {total_tokens} tokens (budget: {args.max_total_tokens})")
        print()

        # Truncate
        truncated_docs = truncate_documents(
            documents,
            max_total_tokens=args.max_total_tokens,
            tokenizer_path=args.tokenizer_path,
        )

        # Show post-truncation stats
        print(f"{'='*60}")
        print(f"AFTER TRUNCATION")
        print(f"{'='*60}")
        total_tokens_after = 0
        for i, (text, title) in enumerate(truncated_docs):
            t = _count_tokens(text, tokenizer)
            total_tokens_after += t
            was_truncated = "[TRUNCATED]" if len(text) < len(documents[i][0]) else ""
            print(f"  Doc {i}: {title} — {len(text)} chars, {t} tokens {was_truncated}")
        print(f"  TOTAL: {total_tokens_after} tokens")
        print()

        # Split into paragraphs
        all_paras = split_documents_to_paragraphs(
            truncated_docs,
            min_chars=args.min_chars, max_chars=args.max_chars, target_chars=args.target_chars
        )

        print(f"{'='*60}")
        print(f"PARAGRAPHS: {len(all_paras)} total")
        print(f"{'='*60}")
        for i, (para, doc_idx, start_line, end_line) in enumerate(all_paras):
            print(f"\n--- Paragraph {i+1} (doc={doc_idx}, lines {start_line}-{end_line}, {len(para)} chars) ---")
            print(para)

    elif args.doc_path:
        # Single-document mode (no truncation)
        with open(args.doc_path, "r", encoding="utf-8") as f:
            text = f.read()

        title = os.path.basename(args.doc_path).replace(".txt", "")
        paragraphs = split_document_to_paragraphs(
            text, doc_title=title,
            min_chars=args.min_chars, max_chars=args.max_chars, target_chars=args.target_chars
        )

        print(f"Document: {args.doc_path}")
        print(f"Total chars: {len(text)}")
        print(f"Paragraphs: {len(paragraphs)}")
        print(f"{'='*60}")

        for i, (para, start_line, end_line) in enumerate(paragraphs):
            print(f"\n--- Paragraph {i+1} (lines {start_line}-{end_line}, {len(para)} chars) ---")
            print(para)

        # Stats
        lengths = [len(p) for p, _, _ in paragraphs]
        if lengths:
            print(f"\n{'='*60}")
            print(f"Stats: min={min(lengths)}, max={max(lengths)}, "
                  f"avg={sum(lengths)//len(lengths)}, total={len(paragraphs)} paragraphs")
            under_min = sum(1 for l in lengths if l < args.min_chars)
            over_max = sum(1 for l in lengths if l > args.max_chars)
            if under_min:
                print(f"  WARNING: {under_min} paragraphs under min_chars={args.min_chars}")
            if over_max:
                print(f"  WARNING: {over_max} paragraphs over max_chars={args.max_chars}")
    else:
        parser.print_help()
