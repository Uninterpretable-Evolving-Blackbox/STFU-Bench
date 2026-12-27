import math
from html import escape


def _pp(val):
    f = None if val is None else float(val)
    return f * 100.0 if f is not None and math.isfinite(f) else None


def _fmt(val):
    return f"{0.0 if abs(val) < 1e-12 else round(val, 6):g}"


def interval_plot(rows, *, compact=False):
    rows = list(rows)
    n, row_h, pad_l, pad_r, pad_t, pad_b, plot_w = len(rows), 26, 280, 28, 32, 46, 420
    if compact:
        row_h, pad_l, pad_r, plot_w = 44, 14, 16, 314
    plot_h = max(1, n) * row_h
    w, h, y_bot = pad_l + plot_w + pad_r, pad_t + plot_h + pad_b, pad_t + plot_h
    parsed, vals = [], [0.0]
    for r in rows:
        item = (
            str(r.get("label", "")),
            _pp(r.get("L")),
            _pp(r.get("E")),
            _pp(r.get("U")),
            _pp(r.get("delta")),
        )
        parsed.append(item)
        vals.extend(v for v in item[1:] if v is not None)
    vmin, vmax = min(vals), max(vals)
    span = (vmax - vmin) or 2.0
    lo_raw, hi_raw = vmin - 0.06 * span, vmax + 0.06 * span
    raw_step = (hi_raw - lo_raw) / 5.0
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    step = mag * (1.0 if norm <= 1.5 else 2.0 if norm <= 3.0 else 5.0 if norm <= 7.0 else 10.0)
    k_min, k_max = math.floor(lo_raw / step), math.ceil(hi_raw / step)
    xmin, xmax = k_min * step, k_max * step
    ticks = [k * step for k in range(k_min, k_max + 1)]

    def sx(v):
        return pad_l + (v - xmin) / (xmax - xmin) * plot_w

    blue, ink = "#1d5fa7", "#111"
    out = [
        f'<svg class="{"compact" if compact else "wide"}" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="Interval estimates in percentage points" '
        f'style="font-family:system-ui,-apple-system,sans-serif;max-width:100%;height:auto">',
        "<title>Interval estimates in percentage points</title>",
        f"<desc>Horizontal blue intervals with point estimates and black threshold ticks for {n} items.</desc>",
        f'<rect width="{w}" height="{h}" fill="#fff"/>',
        f'<g font-size="11" fill="{ink}"><line x1="{pad_l}" y1="15" x2="{pad_l + 22}" y2="15" stroke="{blue}" stroke-width="2.2"/>'
        f'<circle cx="{pad_l + 11}" cy="15" r="3.4" fill="{blue}"/><text x="{pad_l + 28}" y="19">Difference and 90% interval</text>'
        f'<line x1="{pad_l + 200}" y1="9" x2="{pad_l + 200}" y2="21" stroke="#000" stroke-width="2"/><text x="{pad_l + 208}" y="19">Threshold</text></g>',
    ]
    for t in ticks:
        xt, z = sx(t), abs(t) < 1e-12
        dash = ' stroke-dasharray="3,3"' if z else ""
        out.append(
            f'<line x1="{xt:.2f}" y1="{pad_t}" x2="{xt:.2f}" y2="{y_bot}" stroke="{"#666" if z else "#e6e8ec"}"{dash}/>'
            f'<line x1="{xt:.2f}" y1="{y_bot}" x2="{xt:.2f}" y2="{y_bot + 5}" stroke="{ink}"/>'
            f'<text x="{xt:.2f}" y="{y_bot + 17}" text-anchor="middle" font-size="11" fill="{ink}">{_fmt(t)}</text>'
        )
    out.append(
        f'<line x1="{pad_l}" y1="{y_bot}" x2="{pad_l + plot_w}" y2="{y_bot}" stroke="{ink}"/>'
        f'<text x="{pad_l + plot_w / 2:.2f}" y="{h - 10}" text-anchor="middle" font-size="11" fill="{ink}">Percentage points (pp)</text>'
    )
    for i, (label, lo, est, hi, delta) in enumerate(parsed):
        cy, elabel = pad_t + (i + 0.5) * row_h, escape(label, quote=True)
        label_x, label_y = pad_l - 10, cy
        if compact:
            label_x = pad_l
            label_y = cy - 10
            cy += 8
        parts = [f"Difference {_fmt(est)} pp" if est is not None else "No measurement"]
        if lo is not None and hi is not None:
            parts.append(f"[{_fmt(lo)}, {_fmt(hi)}] pp")
        if delta is not None:
            parts.append(f"threshold {_fmt(delta)} pp")
        tip = escape(f"{label}: " + ", ".join(parts), quote=True)
        g = [
            f'<g><title>{tip}</title><rect x="0" y="{pad_t + i * row_h}" width="{w}" height="{row_h}" fill="transparent"/>'
            f'<line x1="{pad_l}" y1="{cy:.2f}" x2="{pad_l + plot_w}" y2="{cy:.2f}" stroke="#f1f3f5"/>'
            f'<text x="{label_x}" y="{label_y:.2f}" text-anchor="{"start" if compact else "end"}" dominant-baseline="central" font-size="12" paint-order="stroke" stroke="white" stroke-width="3" fill="{ink}">{elabel}</text>'
        ]
        if lo is not None and hi is not None:
            x1, x2 = sx(min(lo, hi)), sx(max(lo, hi))
            if abs(x2 - x1) < 1e-6:
                g.append(
                    f'<line x1="{x1:.2f}" y1="{cy - 4:.2f}" x2="{x1:.2f}" y2="{cy + 4:.2f}" stroke="{blue}" stroke-width="2.2"/>'
                )
            else:
                g.append(
                    f'<line x1="{x1:.2f}" y1="{cy:.2f}" x2="{x2:.2f}" y2="{cy:.2f}" stroke="{blue}" stroke-width="2.2" stroke-linecap="round"/>'
                )
        if est is not None:
            g.append(
                f'<circle cx="{sx(est):.2f}" cy="{cy:.2f}" r="3.6" fill="{blue}" stroke="#fff" stroke-width="0.8"/>'
            )
        elif lo is None and hi is None:
            g.append(
                f'<text x="{pad_l + 6}" y="{cy:.2f}" dominant-baseline="central" font-size="10" fill="#666" font-style="italic">Missing</text>'
            )
        if delta is not None:
            xd = sx(delta)
            g.append(
                f'<line x1="{xd:.2f}" y1="{cy - 7:.2f}" x2="{xd:.2f}" y2="{cy + 7:.2f}" stroke="#000" stroke-width="2"/>'
            )
        out.append("".join(g) + "</g>")
    return "\n".join(out) + "\n</svg>"
