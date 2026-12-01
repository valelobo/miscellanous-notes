"""Shared drawing helpers for the chapter figure scripts.

Palette, SVG building blocks, a small data-to-pixel Axes class and a function
that wraps an SVG and its captions into a step-by-step animation page
(assets/stepper). Used by _scripts/ch*_figures.py.
"""
import math

import numpy as np

INK, MUTED, GRID, AXIS = "#1b2333", "#5c6577", "#e3e7ee", "#6b7487"
TEAL, BLUE, PURPLE, AMBER, RED = "#2a8c7d", "#3d68a8", "#6c4fb0", "#b9822c", "#b4495a"
POINT = "#8d95a5"
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"


# ---------------------------------------------------------------- SVG helpers

def svg(width, height, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'font-family="{FONT}">\n'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>\n{body}</svg>\n'
    )


_STOP = set(" =/+·,;)(]}−²³|")
_UNI_SUB = dict(zip("0123456789aeoxhklmnpstijruv+−()", "₀₁₂₃₄₅₆₇₈₉ₐₑₒₓₕₖₗₘₙₚₛₜᵢⱼᵣᵤᵥ₊₋₍₎"))


def _tokens(s):
    """Split 'T_n = 2π/ω_n' / 'e^(−t)' / 'u_(i−1)' into text and (kind, content)."""
    out, buf, i = [], "", 0
    while i < len(s):
        c = s[i]
        if c in "_^" and i > 0 and s[i - 1] != " " and i + 1 < len(s) and s[i + 1] != " ":
            if buf:
                out.append(buf)
                buf = ""
            j = i + 1
            if s[j] == "(":
                depth, k = 0, j
                while k < len(s):
                    depth += s[k] == "("
                    depth -= s[k] == ")"
                    if depth == 0:
                        break
                    k += 1
                content, i = s[j + 1:k], k + 1
            else:
                k = j
                while k < len(s) and s[k] not in _STOP:
                    k += 1
                content, i = s[j:k], k
            if c == "^":  # flatten subscripts inside a superscript
                content = "".join(t if isinstance(t, str) else "".join(_UNI_SUB.get(ch, ch) for ch in t[1])
                                  for t in _tokens(content))
            out.append(("sub" if c == "_" else "sup", content))
            continue
        buf += c
        i += 1
    if buf:
        out.append(buf)
    return out


def rich_svg(s, size):
    """Turn _x / ^(x) markers into SVG tspans (dy shifts work in every browser)."""
    if "<" in s or ("_" not in s and "^" not in s):
        return s
    out, shift = "", 0.0
    for t in _tokens(s):
        if isinstance(t, str):
            out += f'<tspan dy="{-shift:.1f}">{t}</tspan>' if shift else t
            shift = 0.0
        else:
            d = 0.28 * size if t[0] == "sub" else -0.42 * size
            out += f'<tspan dy="{d - shift:.1f}" font-size="{0.72 * size:.1f}">{t[1]}</tspan>'
            shift = d
    return out


def rich_html(s):
    out = ""
    for t in _tokens(s):
        out += t if isinstance(t, str) else f"<{t[0]}>{t[1]}</{t[0]}>"
    return out


def text(x, y, s, size=14, fill=INK, anchor="start", weight=400, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}" {extra}>{rich_svg(s, size)}</text>\n')


class Axes:
    """Maps data coordinates in [x0, x1] x [y0, y1] onto a pixel box."""

    def __init__(self, left, top, width, height, xlim=(0, 1), ylim=(0, 1), xlog=False):
        self.l, self.t, self.w, self.h = left, top, width, height
        self.xlim, self.ylim, self.xlog = xlim, ylim, xlog

    def px(self, x, y):
        (x0, x1), (y0, y1) = self.xlim, self.ylim
        if self.xlog:
            x, x0, x1 = math.log10(x), math.log10(x0), math.log10(x1)
        return (self.l + (x - x0) / (x1 - x0) * self.w,
                self.t + self.h - (y - y0) / (y1 - y0) * self.h)

    def polyline(self, xs, ys):
        pts = [self.px(x, y) for x, y in zip(xs, ys)]
        return "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in pts)

    def path(self, f, n=120):
        xs = np.linspace(self.xlim[0], self.xlim[1], n + 1)
        try:  # vectorised functions (numpy) first, scalar functions otherwise
            ys = np.asarray(f(xs), dtype=float)
            assert ys.shape == xs.shape
        except (TypeError, AssertionError):
            ys = [f(x) for x in xs]
        return self.polyline(xs, ys)

    def frame(self, xlabel, ylabel, lowhigh=True):
        l, t, w, h = self.l, self.t, self.w, self.h
        out = (f'<path d="M{l} {t} V{t + h} H{l + w}" fill="none" stroke="{AXIS}" stroke-width="1.5"/>\n'
               + text(l + w / 2, t + h + 36, xlabel, 15, MUTED, "middle", 600)
               + f'<text transform="translate({l - 44} {t + h / 2}) rotate(-90)" text-anchor="middle" '
                 f'font-size="15" font-weight="600" fill="{MUTED}">{rich_svg(ylabel, 15)}</text>\n')
        if lowhigh:
            out += text(l, t + h + 18, "Baixa", 13, MUTED) + text(l + w, t + h + 18, "Alta", 13, MUTED, "end")
        return out

    def ticks(self, xticks=(), yticks=(), xfmt="{:g}", yfmt="{:g}"):
        out = ""
        for v in xticks:
            x, _ = self.px(v, self.ylim[0])
            out += (f'<line x1="{x:.1f}" y1="{self.t + self.h}" x2="{x:.1f}" y2="{self.t + self.h + 5}" stroke="{AXIS}"/>\n'
                    + text(x, self.t + self.h + 19, xfmt.format(v), 12, MUTED, "middle"))
        for v in yticks:
            _, y = self.px(self.xlim[0], v)
            out += (f'<line x1="{self.l - 5}" y1="{y:.1f}" x2="{self.l}" y2="{y:.1f}" stroke="{AXIS}"/>\n'
                    + text(self.l - 9, y + 4, yfmt.format(v), 12, MUTED, "end"))
        return out


def points(ax, x, y, fill=POINT, r=4.5, opacity=0.9):
    return "".join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{r}" fill="{fill}" fill-opacity="{opacity}"/>\n'
                   for a, b in (ax.px(u, v) for u, v in zip(x, y)))


def step(n, inner, until=None):
    """Wrap SVG content so it appears at step n of an animation."""
    u = f' data-until="{until}"' if until else ""
    return f'<g data-step="{n}"{u}>\n{inner}</g>\n'


def stepper_page(path, title, viewbox, body, steps, aria, css="", interval=3200, generator="", root="../.."):
    """Write a standalone animation page (svg body + one caption per step)."""
    captions = "\n".join(f"      <li><h3>{rich_html(t)}</h3><p>{rich_html(p)}</p></li>" for t, p in steps)
    note = f"<!-- GENERATED by {generator}. Edit the script, not this file. -->\n" if generator else ""
    html = f"""<!doctype html>
{note}<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap">
  <link rel="stylesheet" href="{root}/assets/stepper/stepper.css">
  <style>
{css}
  </style>
</head>
<body>
  <div class="stepper" data-interval="{interval}">
    <div class="st-stage">
      <svg viewBox="{viewbox}" font-family="{FONT}" role="img" aria-label="{aria}">
{body}      </svg>
    </div>
    <ol class="st-steps">
{captions}
    </ol>
  </div>
  <script src="{root}/assets/stepper/stepper.js"></script>
</body>
</html>
"""
    path.write_text(html)
