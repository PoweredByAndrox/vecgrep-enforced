"""Chunk ranges of PROC/FUNC script source (.sc, .sch).

Fork addition: the script language has no tree-sitter grammar, so these files went
through the sliding window of chunker.py (50 lines, step 25): every line was embedded twice and a chunk cut routines
at random places. Here a chunk follows
the routines (PROC, FUNC, SCRIPT, STRUCT, ENUM blocks): small neighbours are packed together up to max_chars, a routine
past max_chars is cut into windows of `window` lines without overlap, and every line with text lands in exactly one
range. Pure functions over a list of lines, no other vecgrep import, so a test can load this file by path.
"""

from __future__ import annotations

import re

_START = re.compile(r"^\s*(?:DEBUGONLY\s+)?(PROC|FUNC|SCRIPT|STRUCT|ENUM)\b")
_END = re.compile(r"^\s*(ENDPROC|ENDFUNC|ENDSCRIPT|ENDSTRUCT|ENDENUM)\b")


def routine_ranges(lines: list[str]) -> list[tuple[int, int]]:
    """1-based inclusive line ranges of the PROC, FUNC, SCRIPT, STRUCT and ENUM blocks.

    A block starts at a line whose first word is the keyword (DEBUGONLY may come first), so NATIVE, FORWARD and
    TYPEDEF declarations and calls such as ENUM_TO_INT() start none. It ends at its END keyword; a block still open at
    the next start ends on the line before it, and one open at the end of the file ends on the last line.
    """
    ranges: list[tuple[int, int]] = []
    open_kind = ""
    open_start = 0
    for number, line in enumerate(lines, 1):
        start = _START.match(line)
        if start:
            if open_kind:
                ranges.append((open_start, number - 1))
            open_kind, open_start = start.group(1), number
            continue
        end = _END.match(line)
        if open_kind and end and end.group(1) == "END" + open_kind:
            ranges.append((open_start, number))
            open_kind = ""
    if open_kind:
        ranges.append((open_start, len(lines)))
    return ranges


def _has_text(line: str) -> bool:
    return any(ch.isalnum() for ch in line)


def _is_comment(line: str) -> bool:
    return line.lstrip().startswith("//")


def sc_ranges(lines: list[str], max_chars: int = 1800, window: int = 50) -> list[tuple[int, int]]:
    """1-based inclusive chunk ranges that hold every line with text exactly once, in file order."""
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line) + 1)

    def chars(start: int, end: int) -> int:
        return offsets[end] - offsets[start - 1] - 1

    # The file cut into consecutive pieces: each routine (with the comment lines right above it) and the gaps between.
    pieces: list[tuple[int, int]] = []
    cursor = 1
    for start, end in routine_ranges(lines):
        while start - 1 >= cursor and _is_comment(lines[start - 2]):
            start -= 1
        if start > cursor:
            pieces.append((cursor, start - 1))
        pieces.append((start, end))
        cursor = end + 1
    if cursor <= len(lines):
        pieces.append((cursor, len(lines)))

    # A piece past max_chars is cut into the fewest windows of at most `window` lines, all of about the same length, so
    # no window is a tail of one or two lines (a 52-line PROC gave a chunk that held ENDPROC alone).
    split: list[tuple[int, int]] = []
    for start, end in pieces:
        if chars(start, end) > max_chars:
            count = -(-(end - start + 1) // window)
            size, extra = divmod(end - start + 1, count)
            first = start
            for i in range(count):
                last = first + size + (1 if i < extra else 0) - 1
                split.append((first, last))
                first = last + 1
        else:
            split.append((start, end))

    packed: list[tuple[int, int]] = []
    for start, end in split:
        if packed and chars(packed[-1][0], end) <= max_chars:
            packed[-1] = (packed[-1][0], end)
        else:
            packed.append((start, end))

    out: list[tuple[int, int]] = []
    for start, end in packed:
        while start <= end and not _has_text(lines[start - 1]):
            start += 1
        while end >= start and not _has_text(lines[end - 1]):
            end -= 1
        if start <= end:
            out.append((start, end))
    return out
