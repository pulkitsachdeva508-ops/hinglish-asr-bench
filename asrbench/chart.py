"""A dependency-free SVG chart: WER per provider as horizontal bars, RTF as a label.
Plain SVG renders on GitHub, so the chart can sit in the README next to the table."""

from __future__ import annotations

import math
from html import escape
from typing import Sequence

from .runner import ProviderSummary


def wer_chart(summaries: Sequence[ProviderSummary], title: str = "Word error rate (lower is better)") -> str:
    rows = sorted(summaries, key=lambda s: s.wer)
    # label column sized to the longest provider name (about 7.5 px per character at 13 px)
    label_w = max(160, int(max((len(s.provider) for s in rows), default=10) * 7.5) + 32)
    bar_w, row_h, top = 360, 34, 48
    width = label_w + bar_w + 170
    height = top + row_h * len(rows) + 24
    scale = max([s.wer for s in rows] + [0.01])
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="system-ui, sans-serif" font-size="13">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="16" y="28" font-size="15" font-weight="600" fill="#1b1d2a">{escape(title)}</text>',
    ]
    for i, s in enumerate(rows):
        y = top + i * row_h
        w = 0 if math.isinf(s.wer) else bar_w * s.wer / scale
        rtf = "n/a" if math.isnan(s.rtf) else f"RTF {s.rtf:.3f}"
        out += [
            f'<text x="16" y="{y + 20}" fill="#1b1d2a">{escape(s.provider)}</text>',
            f'<rect x="{label_w}" y="{y + 6}" width="{w:.1f}" height="20" rx="3" fill="#3a4fd9"/>',
            f'<text x="{label_w + w + 8:.1f}" y="{y + 20}" fill="#1b1d2a">{s.wer * 100:.1f}%  '
            f'<tspan fill="#5d6178">{rtf}</tspan></text>',
        ]
    out.append("</svg>")
    return "\n".join(out) + "\n"
