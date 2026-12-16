"""Engine-agnostic reading order for OCR text lines (recursive XY-cut).

Paddle returns lines sorted top-to-bottom over the whole page, which interleaves columns.
Here a region is cut into columns when there is a vertical white gap and every column is
"text-like" (its widest line >= MIN_COL_FRAC of the region width; columns made only of narrow
table cells are not split so tables stay row-major, like the GT). Otherwise it is cut into horizontal bands; full-width
bands act as separators and the bands in between are regrouped and cut again (so two columns
below a full-width title are still read column by column).
"""
from typing import List, Sequence, Tuple

import numpy as np

MIN_COL_FRAC = 0.15    # min width of a column's widest line, relative to region width
SPAN_FRAC = 0.6        # a band at least this wide (relative to region) with no column split = separator
COL_GAP_FRAC = 0.5     # min vertical gutter, relative to median line height
ROW_ALIGN_FRAC = 0.8   # columns whose lines are this aligned row-by-row ...
FILL_FRAC = 0.7        # ... and not justified (median line width < this of column width) = table


def _gaps_split(ids: List[int], b: np.ndarray, lo: int, hi: int, min_gap: float) -> List[List[int]]:
    """Split ids into groups separated by empty intervals (> min_gap) on one axis."""
    order = sorted(ids, key=lambda i: b[i, lo])
    groups, cur, end = [], [order[0]], b[order[0], hi]
    for i in order[1:]:
        if b[i, lo] - end > min_gap:
            groups.append(cur)
            cur = []
        cur.append(i)
        end = max(end, b[i, hi])
    groups.append(cur)
    return groups


def _width(ids, b):
    return b[ids, 2].max() - b[ids, 0].min()


def _col_split(ids, b, h_med):
    cols = _gaps_split(ids, b, 0, 2, COL_GAP_FRAC * h_med)
    if len(cols) < 2:
        return None
    region_w = _width(ids, b)
    widths = [(b[c, 2] - b[c, 0]).max() for c in cols]
    if min(widths) < MIN_COL_FRAC * region_w:
        return None
    if all(_is_table_pair(cols[k], cols[k + 1], b, h_med) for k in range(len(cols) - 1)):
        return None
    return cols


def _is_table_pair(a, c, b, h_med):
    """Two columns are table cells (read row-major) when their lines sit on the same rows
    and the text is ragged. Paper columns are justified, so they still get split."""
    small, big = (a, c) if len(a) <= len(c) else (c, a)
    yc = (b[:, 1] + b[:, 3]) / 2
    aligned = np.mean([np.abs(yc[big] - yc[i]).min() < 0.3 * h_med for i in small])
    if aligned < ROW_ALIGN_FRAC:
        return False
    fill = [np.median(b[g, 2] - b[g, 0]) / _width(g, b) for g in (a, c)]
    return max(fill) < FILL_FRAC


def _leaf_order(ids, b, h_med):
    """Inside a block: rows top-to-bottom (lines whose centers are close = same row), then left-to-right."""
    yc = (b[:, 1] + b[:, 3]) / 2
    out, rest = [], sorted(ids, key=lambda i: yc[i])
    while rest:
        row = [i for i in rest if yc[i] - yc[rest[0]] < 0.5 * h_med]
        out += sorted(row, key=lambda i: b[i, 0])
        rest = [i for i in rest if i not in row]
    return out


def reading_order(boxes: Sequence[Sequence[float]]) -> List[Tuple[int, int]]:
    """boxes: [x0, y0, x1, y1] per line. Returns [(line_index, block_id)] in reading order."""
    if len(boxes) == 0:
        return []
    b = np.asarray(boxes, dtype=float)
    h_med = float(np.median(b[:, 3] - b[:, 1])) or 1.0
    blocks: List[List[int]] = []

    def cut(ids):
        cols = _col_split(ids, b, h_med)
        if cols:
            for c in cols:
                cut(c)
            return
        bands = _gaps_split(ids, b, 1, 3, 0)
        if len(bands) == 1:
            blocks.append(_leaf_order(ids, b, h_med))
            return
        region_w = _width(ids, b)
        groups, cur = [], []
        for band in bands:
            # separator = wide band with no vertical gutter inside (a real full-width line)
            if (_width(band, b) >= SPAN_FRAC * region_w
                    and len(_gaps_split(band, b, 0, 2, COL_GAP_FRAC * h_med)) == 1):
                if cur:
                    groups.append(cur)
                    cur = []
                groups.append(band)
            else:
                cur += band
        if cur:
            groups.append(cur)
        if len(groups) == 1:  # no separator found: read band by band (each band may still split into columns)
            groups = bands
        for g in groups:
            cut(g)

    cut(list(range(len(b))))
    return [(i, bid) for bid, blk in enumerate(blocks) for i in blk]
