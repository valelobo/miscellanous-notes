"""Figures and animations for "Dinâmica estrutural de 1 grau de liberdade".

Run from the repo root:  python3 _scripts/dinamica_figures.py

Writes SVG figures into dinamica-estrutural-1gl/figures/ and step-by-step
animations into dinamica-estrutural-1gl/animations/ (generated: edit this
script, not those files). Every curve is computed from the closed-form
solutions derived in the slides (notation of Soriano: ω_n, ω_a, ξ, r, u_o, v_o).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figlib import *  # noqa: E402,F403  palette, svg(), text(), Axes, step(), stepper_page()

NOTE = Path("dinamica-estrutural-1gl")
OUT = NOTE / "figures"
ANIM = NOTE / "animations"
for d in (OUT, ANIM):
    d.mkdir(parents=True, exist_ok=True)
GEN = "_scripts/dinamica_figures.py"
PI = math.pi


def curve(ax, x, y, colour, width=3, dash=None, extra=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="{ax.polyline(x, y)}" fill="none" stroke="{colour}" stroke-width="{width}" '
            f'stroke-linejoin="round"{d} {extra}/>\n')


def hline(ax, y, colour=AXIS, dash="6 5", width=1.4):
    _, py = ax.px(ax.xlim[0], y)
    return f'<line x1="{ax.l}" y1="{py:.1f}" x2="{ax.l + ax.w}" y2="{py:.1f}" stroke="{colour}" stroke-width="{width}" stroke-dasharray="{dash}"/>\n'


def vline(ax, x, colour=AXIS, dash="6 5", width=1.4):
    px, _ = ax.px(x, ax.ylim[0])
    return f'<line x1="{px:.1f}" y1="{ax.t}" x2="{px:.1f}" y2="{ax.t + ax.h}" stroke="{colour}" stroke-width="{width}" stroke-dasharray="{dash}"/>\n'


def zero_axes(ax, xlabel, ylabel, xticks=(), yticks=(), xfmt="{:g}", yfmt="{:g}"):
    """Time-history axes: vertical axis on the left, horizontal axis at u = 0."""
    l, t, w, h = ax.l, ax.t, ax.w, ax.h
    _, z = ax.px(0, 0)
    out = (f'<line x1="{l}" y1="{t}" x2="{l}" y2="{t + h}" stroke="{AXIS}" stroke-width="1.5"/>\n'
           f'<line x1="{l}" y1="{z:.1f}" x2="{l + w}" y2="{z:.1f}" stroke="{AXIS}" stroke-width="1.5"/>\n'
           + text(l + w, t + h + 36, xlabel, 15, MUTED, "end", 600)
           + text(l - 10, t - 10, ylabel, 15, MUTED, "start", 600))
    for v in xticks:
        x, _ = ax.px(v, 0)
        out += f'<line x1="{x:.1f}" y1="{z - 4:.1f}" x2="{x:.1f}" y2="{z + 4:.1f}" stroke="{AXIS}"/>\n'
        out += text(x, t + h + 18, xfmt.format(v) if not isinstance(v, str) else v, 12, MUTED, "middle")
    for v in yticks:
        _, y = ax.px(0, v)
        out += f'<line x1="{l - 4}" y1="{y:.1f}" x2="{l}" y2="{y:.1f}" stroke="{AXIS}"/>\n'
        out += text(l - 8, y + 4, yfmt.format(v), 12, MUTED, "end")
    return out


def legend(items, x, y, dy=22):
    out = ""
    for k, (label, colour, dash) in enumerate(items):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        out += (f'<line x1="{x}" y1="{y + k * dy}" x2="{x + 30}" y2="{y + k * dy}" stroke="{colour}" stroke-width="3"{d}/>\n'
                + text(x + 38, y + k * dy + 5, label, 14, INK))
    return out


def write(name, w, h, body):
    (OUT / f"{name}.svg").write_text(svg(w, h, body))


# ---------------------------------------------------------- closed forms

def free_damped(t, wn, xi, uo, vo):
    if xi == 0:
        return uo * np.cos(wn * t) + vo / wn * np.sin(wn * t)
    if xi < 1:
        wa = wn * math.sqrt(1 - xi ** 2)
        return np.exp(-xi * wn * t) * (uo * np.cos(wa * t) + (uo * xi * wn + vo) / wa * np.sin(wa * t))
    if xi == 1:
        return np.exp(-wn * t) * (uo + (vo + wn * uo) * t)
    ws = wn * math.sqrt(xi ** 2 - 1)
    return np.exp(-xi * wn * t) * (uo * np.cosh(ws * t) + (xi * wn * uo + vo) / ws * np.sinh(ws * t))


def amp(r, xi):
    return 1 / np.sqrt((1 - r ** 2) ** 2 + (2 * r * xi) ** 2)


def phase(r, xi):
    return np.degrees(np.arctan2(2 * r * xi, 1 - r ** 2))


# --------------------------------------------------------------- schematics

def spring(x1, y, x2, coils=7, hgt=12):
    """Horizontal zig-zag spring from x1 to x2 at height y."""
    lead = 14
    pts = [(x1, y), (x1 + lead, y)]
    n = coils * 2
    for i in range(1, n):
        pts.append((x1 + lead + (x2 - x1 - 2 * lead) * i / n, y + (hgt if i % 2 else -hgt)))
    pts += [(x2 - lead, y), (x2, y)]
    return "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in pts)


def oscillator(x0, y0, damped=False, force=True, label_u=True):
    """Wall + spring (+ dashpot) + mass on rollers, mass at x0+250."""
    out = (f'<rect x="{x0}" y="{y0 - 60}" width="14" height="120" fill="#c9ced8"/>\n'
           f'<line x1="{x0 + 14}" y1="{y0 + 50}" x2="{x0 + 420}" y2="{y0 + 50}" stroke="{AXIS}" stroke-width="2"/>\n')
    for i in range(0, 400, 16):
        out += f'<line x1="{x0 + 20 + i}" y1="{y0 + 50}" x2="{x0 + 10 + i}" y2="{y0 + 60}" stroke="{AXIS}"/>\n'
    ys = y0 - 18 if damped else y0
    out += f'<path d="{spring(x0 + 14, ys, x0 + 220)}" fill="none" stroke="{BLUE}" stroke-width="2.5"/>\n'
    out += text(x0 + 117, ys - 22, "k", 18, BLUE, "middle", 700)
    if damped:
        yd = y0 + 20
        out += (f'<path d="M{x0 + 14} {yd} H{x0 + 100} M{x0 + 100} {yd - 14} V{yd + 14} M{x0 + 85} {yd - 18} H{x0 + 140} M{x0 + 85} {yd + 18} H{x0 + 140} '
                f'M{x0 + 140} {yd - 18} V{yd + 18}" fill="none" stroke="{AMBER}" stroke-width="2.5"/>\n'
                f'<path d="M{x0 + 100} {yd} H{x0 + 220}" stroke="{AMBER}" stroke-width="2.5"/>\n'
                + text(x0 + 152, yd - 5, "c", 18, AMBER, "start", 700))
    out += (f'<rect x="{x0 + 220}" y="{y0 - 40}" width="90" height="80" rx="6" fill="{PURPLE}" fill-opacity="0.15" stroke="{PURPLE}" stroke-width="2.5"/>\n'
            + text(x0 + 265, y0 + 8, "m", 24, PURPLE, "middle", 700)
            + f'<circle cx="{x0 + 242}" cy="{y0 + 45}" r="5" fill="#fff" stroke="{AXIS}" stroke-width="2"/>'
            + f'<circle cx="{x0 + 288}" cy="{y0 + 45}" r="5" fill="#fff" stroke="{AXIS}" stroke-width="2"/>\n')
    if force:
        out += (f'<path d="M{x0 + 312} {y0} H{x0 + 380}" stroke="{RED}" stroke-width="3" marker-end="url(#ar)"/>\n'
                + text(x0 + 395, y0 + 6, "f(t)", 18, RED, "start", 700))
    if label_u:
        out += (f'<path d="M{x0 + 265} {y0 - 62} V{y0 - 50} M{x0 + 265} {y0 - 56} H{x0 + 330}" stroke="{INK}" stroke-width="2" marker-end="url(#ar)" fill="none"/>\n'
                + text(x0 + 338, y0 - 50, "u(t)", 18, INK, "start", 700))
    return out


ARROW = (f'<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
         f'<path d="M0 0L10 5L0 10z" fill="context-stroke"/></marker></defs>\n')


def model_figures():
    body = ARROW + oscillator(30, 110, damped=False) + text(250, 210, "m ü + k u = f(t)", 18, INK, "middle", 700)
    body += oscillator(520, 110, damped=True)
    body += text(740, 210, "m ü + c u̇ + k u = f(t)", 18, INK, "middle", 700)
    write("modelos", 1000, 230, body)

    # free-body diagram of the mass
    cx, cy = 260, 130
    b = ARROW + (f'<rect x="{cx - 45}" y="{cy - 40}" width="90" height="80" rx="6" fill="{PURPLE}" fill-opacity="0.15" stroke="{PURPLE}" stroke-width="2.5"/>\n'
                 + text(cx, cy + 8, "m", 24, PURPLE, "middle", 700))
    for dy, lab, col in [(-14, "k u(t)", BLUE), (14, "c u̇(t)", AMBER)]:
        b += f'<path d="M{cx - 47} {cy + dy} H{cx - 150}" stroke="{col}" stroke-width="3" marker-end="url(#ar)"/>\n'
        b += text(cx - 158, cy + dy + 5, lab, 16, col, "end", 700)
    b += f'<path d="M{cx + 47} {cy} H{cx + 140}" stroke="{RED}" stroke-width="3" marker-end="url(#ar)"/>\n'
    b += text(cx + 148, cy + 6, "f(t)", 16, RED, "start", 700)
    b += f'<path d="M{cx} {cy - 70} H{cx + 70}" stroke="{INK}" stroke-width="2" marker-end="url(#ar)"/>' + text(cx + 78, cy - 64, "u, u̇, ü positivos", 14, INK)
    b += text(cx, cy + 82, "forças horizontais sobre a massa", 14, MUTED, "middle")
    write("dcl", 560, 230, b)


# ---------------------------------------------------- part 1: free undamped

def free_undamped():
    wn, uo, vo = 2 * PI, 0.6, 2.6
    a = math.hypot(uo, vo / wn)
    phi = math.atan2(vo / wn, uo)
    t = np.linspace(0, 2.2, 600)
    u = uo * np.cos(wn * t) + vo / wn * np.sin(wn * t)
    ax = Axes(90, 40, 620, 280, xlim=(0, 2.2), ylim=(-1.35, 1.35))
    b = zero_axes(ax, "t", "u(t)")
    b += hline(ax, a) + hline(ax, -a) + text(ax.l + ax.w, ax.px(0, a)[1] - 8, "+a", 14, MUTED, "end", 700) + text(ax.l + ax.w, ax.px(0, -a)[1] + 18, "−a", 14, MUTED, "end", 700)
    b += curve(ax, t, u, BLUE, 3.5)
    x0, y0 = ax.px(0, uo)
    b += f'<circle cx="{x0:.1f}" cy="{y0:.1f}" r="6" fill="{RED}"/>' + text(x0 + 10, y0 + 22, "u(0) = u_o", 14, RED, weight=700)
    # slope v_o
    dt = 0.09
    x1, y1 = ax.px(-0.0, uo)
    x2, y2 = ax.px(dt, uo + vo * dt)
    b += f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2 + 25:.1f}" y2="{y2 - 25 * (y1 - y2) / (x2 - x1):.1f}" stroke="{RED}" stroke-width="2" stroke-dasharray="5 4"/>'
    b += text(x0 + 10, y0 + 42, "inclinação = v_o", 14, RED, weight=700)
    tp = phi / wn
    b += vline(ax, tp, PURPLE) + text(ax.px(tp, 0)[0] + 6, ax.px(0, -0.95)[1], "φ/ω_n", 14, PURPLE, weight=700)
    p1, p2 = ax.px(tp, 1.22)[0], ax.px(tp + 1, 1.22)[0]
    yb = ax.px(0, 1.22)[1]
    b += f'<path d="M{p1:.1f} {yb:.1f} H{p2:.1f}" stroke="{TEAL}" stroke-width="2" marker-start="url(#ar)" marker-end="url(#ar)"/>'
    b += text((p1 + p2) / 2, yb - 8, "T_n = 2π/ω_n", 14, TEAL, "middle", 700)
    write("livre-nao-amortecida", 800, 360, ARROW + b)


def normalized_derivatives():
    t = np.linspace(0, 2 * PI, 400)
    ax = Axes(90, 30, 620, 260, xlim=(0, 2 * PI), ylim=(-1.15, 1.15))
    b = zero_axes(ax, "ω_n t", "", xticks=[PI / 2, PI, 3 * PI / 2, 2 * PI], yticks=[-1, 1])
    for v, lab in [(PI / 2, "π/2"), (PI, "π"), (3 * PI / 2, "3π/2"), (2 * PI, "2π")]:
        pass
    b = b.replace(">1.5708<", ">π/2<").replace(">3.14159<", ">π<").replace(">4.71239<", ">3π/2<").replace(">6.28319<", ">2π<")
    b += curve(ax, t, np.cos(t), BLUE, 3.5) + curve(ax, t, -np.sin(t), AMBER, 3, "8 5") + curve(ax, t, -np.cos(t), RED, 3, "3 4")
    b += legend([("u(t) / a", BLUE, None), ("u̇(t) / (a ω_n)", AMBER, "8 5"), ("ü(t) / (a ω_n²)", RED, "3 4")], 740, 70)
    write("derivadas", 960, 330, b)
    # same plot with the key instants marked: where one quantity is zero, another is extreme
    m = b
    for v in (0, PI / 2, PI, 3 * PI / 2):
        if v:
            m += vline(ax, v, MUTED, "3 4", 1.2)
        for f, col in ((np.cos, BLUE), (lambda x: -np.sin(x), AMBER), (lambda x: -np.cos(x), RED)):
            x, y = ax.px(v, float(f(v)))
            m += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{col}" stroke="#fff" stroke-width="1.5"/>'
    write("derivadas-instantes", 960, 330, m)


def phasor_animation():
    """Rotating vector of radius a whose projection draws u(t) = a cos(ω_n t − φ)."""
    a, phi = 1.0, PI / 5
    cx, cy, R = 200, 200, 120
    ax = Axes(400, 80, 560, 240, xlim=(0, 2.25 * PI), ylim=(-1.2, 1.2))
    angles = [0, PI / 3, 2 * PI / 3, PI, 3 * PI / 2, 2 * PI]
    base = (f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{GRID}" stroke-width="2"/>\n'
            f'<line x1="{cx - R - 20}" y1="{cy}" x2="{cx + R + 20}" y2="{cy}" stroke="{AXIS}"/>'
            f'<line x1="{cx}" y1="{cy - R - 20}" x2="{cx}" y2="{cy + R + 20}" stroke="{AXIS}"/>\n'
            + text(cx + R + 26, cy + 5, "u", 15, MUTED, weight=700)
            + zero_axes(ax, "ω_n t", "u(t)"))
    # in this drawing u points to the right on the circle and up on the plot
    tt = np.linspace(0, 2.25 * PI, 500)
    body = step(1, base)
    for k, th in enumerate(angles):
        ang = th - phi
        px, py = cx + R * math.cos(ang), cy - R * math.sin(ang)
        uu = a * math.cos(ang)
        mask = tt <= th + 1e-9
        inner = (f'<line x1="{cx}" y1="{cy}" x2="{px:.1f}" y2="{py:.1f}" stroke="{PURPLE}" stroke-width="3"/>'
                 f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7" fill="{PURPLE}"/>'
                 + text(px + 10, py - 10, "P", 16, PURPLE, weight=700)
                 + f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{cy}" stroke="{PURPLE}" stroke-dasharray="4 4"/>'
                 + f'<circle cx="{px:.1f}" cy="{cy}" r="6" fill="{RED}"/>\n')
        if mask.sum() > 1:
            inner += curve(ax, tt[mask], a * np.cos(tt[mask] - phi), BLUE, 3.5)
        qx, qy = ax.px(th, uu)
        inner += f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="6" fill="{RED}"/>\n'
        body += step(k + 2, inner, until=k + 2 if k < len(angles) - 1 else None)
    body += step(len(angles) + 1, text(cx, cy + R + 50, "raio = a, ângulo = ω_n t − φ", 15, PURPLE, "middle", 700)
                 + text(ax.l + ax.w / 2, ax.t - 30, "u(t) = a cos(ω_n t − φ)", 17, BLUE, "middle", 700))
    steps = [
        ("Um vetor girante", "Um ponto P percorre uma circunferência de raio a com velocidade angular constante ω_n."),
        ("t = 0", "Em t = 0 o vetor faz o ângulo −φ: sua projeção é u_o = a cos φ."),
        ("ω_n t = π/3", "A projeção de P sobre o eixo horizontal é o deslocamento u(t)."),
        ("ω_n t = 2π/3", "Enquanto P gira, a projeção desenha a curva no tempo."),
        ("ω_n t = π", "Meio ciclo: a projeção vai de um extremo ao outro."),
        ("ω_n t = 3π/2", "O movimento se repete a cada volta completa."),
        ("Um ciclo: T_n = 2π/ω_n", "Movimento harmônico simples: u(t) = a cos(ω_n t − φ), com amplitude a e ângulo de fase φ."),
    ]
    stepper_page(ANIM / "fasor.html", "Vetor girante e movimento harmônico simples", "0 0 1000 400", ARROW + body, steps,
                 "Vetor girante de raio a cuja projeção desenha a resposta harmônica u(t) = a cos(ω_n t − φ)", generator=GEN)


# ------------------------------------------ part 2: forced, undamped

def composition_undamped():
    wn, w, ust = 2 * PI, 2 * PI * 0.45, 1.0
    r = w / wn
    t = np.linspace(0, 4, 900)
    uo = 0.0
    a1 = uo - ust / (1 - r ** 2)
    part = ust / (1 - r ** 2) * np.cos(w * t)
    comp = a1 * np.cos(wn * t)
    ax = Axes(90, 30, 640, 280, xlim=(0, 4), ylim=(-2.8, 2.8))
    b = zero_axes(ax, "t", "u(t)")
    b += curve(ax, t, part, AMBER, 2.5, "8 5") + curve(ax, t, comp, TEAL, 2.5, "3 4") + curve(ax, t, part + comp, BLUE, 3.5)
    b += legend([("solução particular (ω)", AMBER, "8 5"), ("solução complementar (ω_n)", TEAL, "3 4"), ("solução completa", BLUE, None)], 760, 60)
    b += text(760, 150, "u_o = v_o = 0,  r = 0,45", 14, MUTED)
    write("composicao-nao-amortecida", 1000, 340, b)


def amplification_undamped():
    r = np.linspace(0, 2, 801)
    ax = Axes(90, 30, 560, 300, xlim=(0, 2), ylim=(0, 5))
    b = ax.frame("r = ω / ω_n", "A_d", lowhigh=False) + ax.ticks([0, 0.5, 1, 1.5, 2], [0, 1, 2, 3, 4, 5])
    for seg in (r < 0.999, r > 1.001):
        y = np.minimum(np.abs(1 / (1 - r[seg] ** 2)), 5.2)
        b += f'<path clip-path="url(#c1)" d="{ax.polyline(r[seg], y)}" fill="none" stroke="{BLUE}" stroke-width="3.5"/>\n'
    b += vline(ax, 1, RED) + text(ax.px(1, 0)[0] + 6, ax.t + 16, "ressonância (r = 1)", 14, RED, weight=700)
    b += hline(ax, 1) + vline(ax, math.sqrt(2)) + text(ax.px(math.sqrt(2), 0)[0] + 6, ax.px(0, 1)[1] - 8, "r = √2: A_d = 1", 13, MUTED)
    b += text(ax.l + 40, ax.px(0, 3.2)[1], "A_d = |1 / (1 − r²)|", 17, BLUE, weight=700)
    defs = f'<defs><clipPath id="c1"><rect x="{ax.l}" y="{ax.t}" width="{ax.w}" height="{ax.h}"/></clipPath></defs>'
    write("amplificacao-nao-amortecida", 700, 380, defs + b)


def beating():
    wn, r, ust = 9.6, 1.087, 0.0075
    w = r * wn
    t = np.linspace(0, 15, 3000)
    u = ust / (1 - r ** 2) * (np.cos(w * t) - np.cos(wn * t))
    env = 2 * ust / abs(1 - r ** 2) * np.abs(np.sin((w - wn) / 2 * t))
    ax = Axes(90, 30, 720, 270, xlim=(0, 15), ylim=(-0.1, 0.1))
    b = zero_axes(ax, "t (s)", "u(t)", xticks=[5, 10, 15])
    b += curve(ax, t, u, BLUE, 1.6) + curve(ax, t, env, RED, 2.5, "8 5") + curve(ax, t, -env, RED, 2.5, "8 5")
    b += text(ax.l + 20, ax.t + 10, "envoltória ± 2 u_est/(1 − r²) · sin((ω − ω_n) t / 2)", 15, RED, weight=700)
    b += text(ax.l + ax.w, ax.t + ax.h + 34, "u_est = 0,0075; ω_n = 9,6 rad/s; r = 1,087 (dados da figura do livro)", 13, MUTED, "end")
    write("batimento", 900, 360, b)


def resonance_undamped():
    wn = 2 * PI
    t = np.linspace(0, 5, 1500)
    u = 0.5 * wn * t * np.sin(wn * t)
    ax = Axes(90, 30, 640, 280, xlim=(0, 5), ylim=(-17, 17))
    b = zero_axes(ax, "t / T_n", "u(t) / u_est", xticks=[1, 2, 3, 4, 5])
    b += curve(ax, t, u, BLUE, 2.5) + curve(ax, t, 0.5 * wn * t, RED, 2.5, "8 5") + curve(ax, t, -0.5 * wn * t, RED, 2.5, "8 5")
    b += text(ax.l + 20, ax.t + 10, "u(t) = (u_est/2) ω_n t sin(ω_n t)", 16, BLUE, weight=700)
    b += text(ax.l + 20, ax.t + 32, "envoltória ± (u_est/2) ω_n t: cresce sem limite", 14, RED, weight=700)
    write("ressonancia-nao-amortecida", 820, 340, b)


# ----------------------------------------------- part 3: free, damped

def damping_cases():
    wn = 2 * PI
    t = np.linspace(0, 2.2, 800)
    ax = Axes(90, 30, 640, 280, xlim=(0, 2.2), ylim=(-1.05, 1.1))
    b = zero_axes(ax, "t / T_a", "u(t) / u_o", xticks=[1, 2])
    b += curve(ax, t, free_damped(t, wn, 2.0, 1, 0), AMBER, 3, "8 5")
    b += curve(ax, t, free_damped(t, wn, 1.0, 1, 0), TEAL, 3, "3 4")
    b += curve(ax, t, free_damped(t, wn, 0.05, 1, 0), BLUE, 3.5)
    b += legend([("c &gt; c_crit (superamortecido, ξ = 2)", AMBER, "8 5"), ("c = c_crit (criticamente amortecido)", TEAL, "3 4"),
                 ("c &lt; c_crit (subamortecido, ξ = 0,05)", BLUE, None)], 770, 60)
    write("casos-amortecimento", 1080, 340, b)


def underdamped_envelope():
    wn, xi, uo, vo = 2 * PI, 0.06, 0.6, 3.0
    wa = wn * math.sqrt(1 - xi ** 2)
    a = math.hypot(uo, (uo * xi * wn + vo) / wa)
    t = np.linspace(0, 5, 1500)
    u = free_damped(t, wn, xi, uo, vo)
    ax = Axes(90, 30, 680, 280, xlim=(0, 5), ylim=(-1.05, 1.05))
    b = zero_axes(ax, "t", "u(t)")
    env = a * np.exp(-xi * wn * t)
    b += curve(ax, t, env, RED, 2.5, "8 5") + curve(ax, t, -env, RED, 2.5, "8 5") + curve(ax, t, u, BLUE, 3.5)
    b += text(ax.px(1.3, 0)[0], ax.px(0, 0.75)[1], "± a e^(−ξω_n t)", 16, RED, weight=700)
    # T_a between two peaks
    tp = np.array([tt for tt in t[1:-1]])
    du = np.diff(u)
    peaks = t[1:-1][(du[:-1] > 0) & (du[1:] <= 0)]
    p1, p2 = peaks[1], peaks[2]
    y = ax.px(0, -0.85)[1]
    x1, x2 = ax.px(p1, 0)[0], ax.px(p2, 0)[0]
    b += vline(ax, p1, TEAL, "3 4") + vline(ax, p2, TEAL, "3 4")
    b += f'<path d="M{x1:.1f} {y:.1f} H{x2:.1f}" stroke="{TEAL}" stroke-width="2" marker-start="url(#ar)" marker-end="url(#ar)"/>'
    b += text((x1 + x2) / 2, y - 8, "T_a = 2π/ω_a", 14, TEAL, "middle", 700)
    write("subamortecido", 840, 340, ARROW + b)


def log_decrement():
    wn, xi = 2 * PI, 0.04
    t = np.linspace(0, 7.5, 2500)
    u = free_damped(t, wn, xi, 1, 0)
    ax = Axes(90, 30, 700, 280, xlim=(0, 7.5), ylim=(-1.05, 1.1))
    b = zero_axes(ax, "t", "u(t)")
    b += curve(ax, t, np.exp(-xi * wn * t), RED, 2, "8 5") + curve(ax, t, u, BLUE, 3)
    du = np.diff(u)
    peaks = t[1:-1][(du[:-1] > 0) & (du[1:] <= 0)]
    k1, kj = 0, 5
    for k, lab in [(k1, "u_1"), (k1 + 1, "u_2"), (kj, "u_(1+j)")]:
        tp = peaks[k]
        up = float(np.interp(tp, t, u))
        x, y = ax.px(tp, up)
        b += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{PURPLE}"/>' + text(x + 8, y - 10, lab, 15, PURPLE, weight=700)
    y = ax.px(0, -0.9)[1]
    x1, x2 = ax.px(peaks[k1], 0)[0], ax.px(peaks[kj], 0)[0]
    b += f'<path d="M{x1:.1f} {y:.1f} H{x2:.1f}" stroke="{TEAL}" stroke-width="2" marker-start="url(#ar)" marker-end="url(#ar)"/>'
    b += text((x1 + x2) / 2, y - 8, "j T_a  (j = 5)", 14, TEAL, "middle", 700)
    b += text(ax.l + ax.w, ax.t + 10, "δ = ln(u_1/u_2) = 2πξ / √(1 − ξ²)", 16, PURPLE, "end", 700)
    write("decremento", 860, 340, ARROW + b)


def decay_xi():
    wn = 2 * PI
    t = np.linspace(0, 10, 3000)
    ax = Axes(90, 30, 700, 260, xlim=(0, 10), ylim=(-1.05, 1.05))
    b = zero_axes(ax, "t / T_n", "u(t) / u_o", xticks=[2, 4, 6, 8, 10])
    for xi, col, dash in [(0.01, BLUE, None), (0.03, TEAL, "3 4"), (0.05, AMBER, "8 5")]:
        b += curve(ax, t, free_damped(t, wn, xi, 1, 0), col, 2, dash)
    b += legend([("ξ = 0,01", BLUE, None), ("ξ = 0,03", TEAL, "3 4"), ("ξ = 0,05", AMBER, "8 5")], 820, 60)
    write("decaimento-xi", 960, 320, b)


# ------------------------------------------- part 4: forced, damped

def composition_damped():
    wn, xi, r = 2 * PI, 0.08, 0.6
    w = r * wn
    wa = wn * math.sqrt(1 - xi ** 2)
    A = amp(r, xi)
    ph = math.atan2(2 * r * xi, 1 - r ** 2)
    a1 = -A * math.cos(ph)
    a2 = (a1 * xi * wn - A * w * math.sin(ph)) / wa
    t = np.linspace(0, 8, 2400)
    comp = np.exp(-xi * wn * t) * (a1 * np.cos(wa * t) + a2 * np.sin(wa * t))
    part = A * np.cos(w * t - ph)
    ax = Axes(90, 40, 680, 270, xlim=(0, 8), ylim=(-2.6, 2.6))
    b = zero_axes(ax, "t / T_n", "u(t) / u_est", xticks=[2, 4, 6, 8])
    b += curve(ax, t, part, AMBER, 2.5, "8 5") + curve(ax, t, comp, TEAL, 2.5, "3 4") + curve(ax, t, comp + part, BLUE, 3.5)
    xm = ax.px(4.2, 0)[0]
    b += f'<line x1="{xm:.1f}" y1="{ax.t - 10}" x2="{xm:.1f}" y2="{ax.t + ax.h}" stroke="{MUTED}" stroke-dasharray="3 4"/>'
    b += text((ax.l + xm) / 2, ax.t - 14, "regime transiente", 14, MUTED, "middle", 700)
    b += text((xm + ax.l + ax.w) / 2, ax.t - 14, "regime permanente", 14, MUTED, "middle", 700)
    b += legend([("particular", AMBER, "8 5"), ("complementar", TEAL, "3 4"), ("completa", BLUE, None)], 820, 80)
    b += text(820, 170, "ξ = 0,08; r = 0,6", 13, MUTED)
    write("composicao-amortecida", 980, 340, b)


def resonance_damped():
    wn, xi = 2 * PI, 0.03
    t = np.linspace(0, 20, 6000)
    wa = wn * math.sqrt(1 - xi ** 2)
    u = 1 / (2 * xi) * (-np.exp(-xi * wn * t) * np.sin(wa * t) / math.sqrt(1 - xi ** 2) + np.sin(wn * t))
    env = 1 / (2 * xi) * (1 - np.exp(-xi * wn * t))
    ax = Axes(90, 30, 700, 280, xlim=(0, 20), ylim=(-19, 19))
    b = zero_axes(ax, "t / T_n", "u k / f_o", xticks=[5, 10, 15, 20], yticks=[-16.7, 16.7], yfmt="{:g}")
    b += hline(ax, 1 / (2 * xi), RED) + hline(ax, -1 / (2 * xi), RED)
    b += curve(ax, t, u, BLUE, 1.5) + curve(ax, t, env, RED, 2.5, "3 4") + curve(ax, t, -env, RED, 2.5, "3 4")
    b += text(ax.l + ax.w, ax.px(0, 1 / (2 * xi))[1] - 8, "1/(2ξ) ≈ 16,7", 14, RED, "end", 700)
    b += text(ax.l + 10, ax.t + ax.h + 30, "ω = ω_n, ξ = 0,03, condições iniciais nulas", 13, MUTED)
    write("ressonancia-amortecida", 880, 350, b)


def amplification_damped():
    r = np.linspace(0, 3, 900)
    ax = Axes(90, 30, 560, 300, xlim=(0, 3), ylim=(0, 5))
    b = ax.frame("r = ω / ω_n", "A_d", lowhigh=False) + ax.ticks([0, 0.5, 1, 1.5, 2, 2.5, 3], [0, 1, 2, 3, 4, 5])
    cols = [BLUE, TEAL, AMBER, PURPLE, RED, INK]
    xis = [0.1, 0.15, 0.2, 0.3, 0.5, 1.0]
    for xi, col in zip(xis, cols):
        b += f'<path clip-path="url(#c2)" d="{ax.polyline(r, np.minimum(amp(r, xi), 5.3))}" fill="none" stroke="{col}" stroke-width="2.6"/>\n'
    for seg in (r < 0.999, r > 1.001):
        b += f'<path clip-path="url(#c2)" d="{ax.polyline(r[seg], np.minimum(amp(r[seg], 0), 5.3))}" fill="none" stroke="{MUTED}" stroke-width="2" stroke-dasharray="6 5"/>\n'
    b += legend([("ξ = 0", MUTED, "6 5")] + [(f"ξ = {str(x).replace('.', ',')}", c, None) for x, c in zip(xis, cols)], 690, 50)
    defs = f'<defs><clipPath id="c2"><rect x="{ax.l}" y="{ax.t}" width="{ax.w}" height="{ax.h}"/></clipPath></defs>'
    write("amplificacao", 860, 380, defs + b)

    ax = Axes(90, 30, 560, 300, xlim=(0, 3), ylim=(0, 180))
    b = ax.frame("r = ω / ω_n", "φ (graus)", lowhigh=False) + ax.ticks([0, 0.5, 1, 1.5, 2, 2.5, 3], [0, 45, 90, 135, 180])
    xis2 = [0.01, 0.05, 0.25, 0.5, 1.0, 3.0]
    for xi, col in zip(xis2, cols):
        b += curve(ax, r, phase(r, xi), col, 2.6)
    b += hline(ax, 90)
    b += legend([(f"ξ = {str(x).replace('.', ',')}", c, None) for x, c in zip(xis2, cols)], 690, 50)
    write("fase", 860, 380, b)


def bandwidth():
    xi = 0.06
    r = np.linspace(0.6, 1.4, 800)
    A = amp(r, xi)
    Am = A.max()
    ax = Axes(90, 30, 600, 280, xlim=(0.6, 1.4), ylim=(0, Am * 1.12))
    b = ax.frame("ω", "a_p", lowhigh=False)
    b += curve(ax, r, A, BLUE, 3.5)
    lvl = Am / math.sqrt(2)
    b += hline(ax, lvl, RED)
    idx = np.where(np.diff(np.sign(A - lvl)))[0]
    for i, lab in zip(idx, ["ω_1", "ω_2"]):
        x = r[i]
        b += vline(ax, x, TEAL, "3 4") + text(ax.px(x, 0)[0], ax.t + ax.h + 20, lab, 15, TEAL, "middle", 700)
    b += vline(ax, 1, MUTED, "2 4") + text(ax.px(1, 0)[0], ax.t + ax.h + 20, "ω_n", 15, MUTED, "middle", 700)
    b += text(ax.px(1.06, 0)[0], ax.px(0, Am)[1] + 4, "a_(p,máx)", 15, BLUE, weight=700)
    b += text(ax.px(1.18, 0)[0], ax.px(0, lvl)[1] - 8, "a_(p,máx) / √2", 15, RED, weight=700)
    b += text(ax.l + ax.w, ax.t + ax.h + 50, "ξ ≅ (ω_2 − ω_1) / (2 ω_n)", 17, PURPLE, "end", 700)
    write("meia-potencia", 760, 400, b)


def damping_force_loop():
    """Damping force versus displacement in steady state: an ellipse of area π c ω a_p²."""
    th = np.linspace(0, 2 * PI, 400)
    u = np.cos(th)
    fa = -np.sin(th)
    ax = Axes(240, 40, 320, 280, xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
    b = zero_axes(ax, "u / a_p", "f_a / (c ω a_p)")
    b += f'<path d="{ax.polyline(u, fa)}" fill="{BLUE}" fill-opacity="0.15" stroke="{BLUE}" stroke-width="3"/>'
    b += text(ax.l + ax.w + 20, ax.t + 60, "área = π c ω a_p²", 17, BLUE, weight=700)
    b += text(ax.l + ax.w + 20, ax.t + 84, "= energia dissipada por ciclo", 15, BLUE)
    write("laco-amortecimento", 860, 370, b)


def fourier_square():
    T = 1.0
    t = np.linspace(-0.5, 1.5, 2000)
    sq = np.where((t % T) < T / 2, 1.0, -1.0)
    ax = Axes(90, 30, 620, 260, xlim=(-0.5, 1.5), ylim=(-1.5, 1.5))

    def approx(n):
        s = np.zeros_like(t)
        for q in range(1, n + 1, 2):
            s += 4 / (PI * q) * np.sin(2 * PI * q * t / T)
        return s

    base = zero_axes(ax, "t / T_o", "f / f_o", xticks=[0.5, 1], yticks=[-1, 1]) + curve(ax, t, sq, MUTED, 2, "6 5")
    body = step(1, base)
    terms = [(1, "1 termo"), (3, "2 termos"), (7, "4 termos"), (23, "12 termos"), (99, "50 termos")]
    for k, (n, lab) in enumerate(terms):
        inner = curve(ax, t, approx(n), BLUE, 3) + text(ax.l + ax.w, ax.t + 12, lab + " (q ímpar até " + str(n) + ")", 15, BLUE, "end", 700)
        body += step(k + 2, inner, until=k + 2 if k < len(terms) - 1 else None)
    # spectrum
    sp = Axes(790, 60, 180, 230, xlim=(0, 12), ylim=(0, 1.4))
    spec = sp.frame("q", "b_q / f_o", lowhigh=False)
    for q in range(1, 12, 2):
        x, y = sp.px(q, 4 / (PI * q))
        _, y0 = sp.px(q, 0)
        spec += f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y:.1f}" stroke="{PURPLE}" stroke-width="6"/>'
        spec += text(x, y0 + 16, str(q), 11, MUTED, "middle")
    spec += text(sp.l, sp.t - 18, "espectro de amplitudes", 14, PURPLE, weight=700)
    body += step(len(terms) + 2, spec)
    steps = [
        ("Uma força periódica", "Onda quadrada de período T_o: alterna entre +f_o e −f_o. É ímpar, então só aparecem senos."),
        ("1º harmônico", "b_1 sin(ω_o t), com b_q = 4f_o/(πq) para q ímpar."),
        ("Somando harmônicos", "Cada termo acrescenta uma frequência q ω_o, múltipla da fundamental."),
        ("Mais termos", "A soma se aproxima da força; os coeficientes decrescem com q."),
        ("Fenômeno de Gibbs", "Nas descontinuidades, um sobressinal persiste; a série converge para o valor médio."),
        ("Quase a força original", "Com muitos termos, a série reproduz a onda quadrada."),
        ("Espectro de amplitudes", "c_q contra q ω_o: o conteúdo de frequência da força. A ressonância importa se algum q ω_o ≈ ω_n."),
    ]
    stepper_page(ANIM / "fourier.html", "Série de Fourier de uma onda quadrada", "0 0 1000 340", body, steps,
                 "Aproximações sucessivas de uma onda quadrada pela série de Fourier e seu espectro de amplitudes", generator=GEN)


def duhamel_animation():
    """Force as a train of impulses; each impulse gives a damped free response; the sum is u(t)."""
    wn, xi = 2 * PI, 0.05
    wa = wn * math.sqrt(1 - xi ** 2)
    tf = np.linspace(0, 3, 1500)

    def force(t):
        return np.where(t < 1.2, np.sin(PI * t / 1.2), 0.0)

    taus = np.arange(0.05, 1.2, 0.1)
    dtau = 0.1
    top = Axes(90, 30, 640, 110, xlim=(0, 3), ylim=(-0.1, 1.15))
    bot = Axes(90, 200, 640, 170, xlim=(0, 3), ylim=(-0.12, 0.12))

    def h(t, tau):
        return np.where(t >= tau, np.exp(-xi * wn * (t - tau)) * np.sin(wa * (t - tau)) / wa, 0.0)

    base = (zero_axes(top, "t", "f(t)") + curve(top, tf, force(tf), RED, 3)
            + zero_axes(bot, "t", "u(t)"))
    body = step(1, base)
    # step 2: one impulse and its response
    t1 = taus[3]
    bars = ""
    for k, tau in enumerate(taus):
        x0, y0 = top.px(tau - dtau / 2, float(force(np.array([tau]))[0]))
        x1, _ = top.px(tau + dtau / 2, 0)
        _, yb = top.px(0, 0)
        bars += f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0 - 1:.1f}" height="{yb - y0:.1f}" fill="{AMBER}" fill-opacity="{0.9 if k == 3 else 0.35}"/>'
    one = curve(bot, tf, float(force(np.array([t1]))[0]) * dtau * h(tf, t1) * 1.0, AMBER, 2.5)
    xt, _ = top.px(t1, 0)
    body += step(2, bars + one + text(xt + 10, top.t + 14, "impulso f(τ) dτ", 14, AMBER, weight=700), until=2)
    # step 3: all impulse responses
    many = "".join(curve(bot, tf, float(force(np.array([tau]))[0]) * dtau * h(tf, tau), AMBER, 1.3, extra='stroke-opacity="0.55"') for tau in taus)
    body += step(3, bars.replace('fill-opacity="0.9"', 'fill-opacity="0.35"') + many, until=3)
    # step 4: sum
    total = sum(float(force(np.array([tau]))[0]) * dtau * h(tf, tau) for tau in taus)
    body += step(4, bars.replace('fill-opacity="0.9"', 'fill-opacity="0.35"') + many + curve(bot, tf, total, BLUE, 3.5))
    # step 5: free vibration after the force ends
    xe, _ = bot.px(1.2, 0)
    body += step(5, f'<line x1="{xe:.1f}" y1="{top.t}" x2="{xe:.1f}" y2="{bot.t + bot.h}" stroke="{MUTED}" stroke-dasharray="3 4"/>'
                 + text(xe + 8, bot.t + bot.h - 6, "fim da força: vibração livre amortecida", 13, MUTED))
    steps = [
        ("Uma força qualquer", "f(t) arbitrária no tempo, aplicada ao oscilador em repouso (u_o = v_o = 0)."),
        ("Um impulso", "No instante τ, f(τ)dτ altera a velocidade em f(τ)dτ/m: a resposta é uma vibração livre amortecida que começa em τ."),
        ("Todos os impulsos", "A força é uma sucessão de impulsos; cada um gera a sua resposta, deslocada no tempo."),
        ("Superposição", "Como o sistema é linear, as respostas se somam: u(t) = (1/(mω_a)) ∫₀ᵗ f(τ) e^(−ξω_n(t−τ)) sin(ω_a(t−τ)) dτ."),
        ("Depois da força", "Quando a força cessa, o oscilador segue em vibração livre amortecida."),
    ]
    stepper_page(ANIM / "duhamel.html", "Integral de Duhamel", "0 0 1000 400", body, steps,
                 "Uma força aperiódica decomposta em impulsos; cada impulso gera uma resposta livre amortecida e a soma é a integral de Duhamel",
                 generator=GEN)


def step_response():
    wn = 1.0
    t = np.linspace(0, 30, 2000)
    ax = Axes(90, 30, 680, 260, xlim=(0, 30), ylim=(0, 2.15))
    b = ax.frame("ω_n t", "u k / f_o", lowhigh=False) + ax.ticks([0, 10, 20, 30], [0, 1, 2])
    for xi, col, dash in [(0.0, MUTED, "6 5"), (0.05, BLUE, None), (0.1, AMBER, None)]:
        if xi == 0:
            u = 1 - np.cos(t)
        else:
            wa = wn * math.sqrt(1 - xi ** 2)
            u = 1 - np.exp(-xi * t) * (np.cos(wa * t) + xi / math.sqrt(1 - xi ** 2) * np.sin(wa * t))
        b += curve(ax, t, u, col, 2.6, dash)
    b += hline(ax, 1)
    b += legend([("ξ = 0: máximo = 2 f_o/k", MUTED, "6 5"), ("ξ = 0,05", BLUE, None), ("ξ = 0,1", AMBER, None)], 800, 60)
    write("degrau", 1000, 340, b)


def linear_segments():
    t = np.linspace(0, 10, 400)
    f = 0.6 + 0.35 * np.sin(0.9 * t) + 0.2 * np.sin(2.3 * t + 1)
    ti = np.arange(0, 10.01, 1.0)
    fi = 0.6 + 0.35 * np.sin(0.9 * ti) + 0.2 * np.sin(2.3 * ti + 1)
    ax = Axes(80, 30, 640, 240, xlim=(0, 10), ylim=(0, 1.3))
    b = ax.frame("t", "f(t)", lowhigh=False)
    i = 5
    xs = [ti[i - 1], ti[i], ti[i], ti[i - 1]]
    ys = [fi[i - 1], fi[i], 0, 0]
    b += f'<polygon points="{" ".join(f"{ax.px(x, y)[0]:.1f},{ax.px(x, y)[1]:.1f}" for x, y in zip(xs, ys))}" fill="{AMBER}" fill-opacity="0.25"/>'
    b += curve(ax, t, f, INK, 2.5) + curve(ax, ti, fi, RED, 2.5, "6 4")
    for x, y in zip(ti, fi):
        px, py = ax.px(x, y)
        b += f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{RED}"/>'
    for x, lab in [(ti[i - 1], "t_(i−1)"), (ti[i], "t_i")]:
        b += text(ax.px(x, 0)[0], ax.t + ax.h + 18, lab, 13, MUTED, "middle", 700)
    b += text(ax.px(ti[i - 1], fi[i - 1])[0] - 8, ax.px(0, fi[i - 1])[1] - 10, "f_(i−1)", 14, RED, "end", 700)
    b += text(ax.px(ti[i], fi[i])[0] + 8, ax.px(0, fi[i])[1] - 10, "f_i", 14, RED, "start", 700)
    b += text(ax.px((ti[i - 1] + ti[i]) / 2, 0)[0], ax.px(0, 0.12)[1], "Δt", 14, INK, "middle", 700)
    write("segmentos-lineares", 800, 320, b)


def transmissibility():
    r = np.linspace(0, 3, 900)
    cols = [BLUE, TEAL, AMBER, PURPLE, RED]
    xis = [0.1, 0.2, 0.3, 0.5, 1.0]
    for name, f, ylab, note in [
            ("transmissibilidade", lambda r, x: amp(r, x) * np.sqrt(1 + (2 * r * x) ** 2), "TR = u_máx/u_bo",
             "todas as curvas passam por 1 em r = √2"),
            ("deslocamento-relativo", lambda r, x: amp(r, x) * r ** 2, "w_máx / u_bo", "r ≫ 1: w ≈ u_b (a massa fica parada)")]:
        ax = Axes(90, 30, 560, 300, xlim=(0, 3), ylim=(0, 5))
        b = ax.frame("r = ω / ω_n", ylab, lowhigh=False) + ax.ticks([0, 0.5, 1, 1.5, 2, 2.5, 3], [0, 1, 2, 3, 4, 5])
        for x, c in zip(xis, cols):
            b += f'<path clip-path="url(#c3)" d="{ax.polyline(r, np.minimum(f(r, x), 5.3))}" fill="none" stroke="{c}" stroke-width="2.6"/>\n'
        b += hline(ax, 1)
        if name == "transmissibilidade":
            b += vline(ax, math.sqrt(2)) + text(ax.px(math.sqrt(2), 0)[0] + 6, ax.t + 16, "r = √2", 14, MUTED, weight=700)
        b += legend([(f"ξ = {str(x).replace('.', ',')}", c, None) for x, c in zip(xis, cols)], 690, 50)
        b += text(ax.l + ax.w, ax.t + ax.h + 50, note, 14, MUTED, "end")
        defs = f'<defs><clipPath id="c3"><rect x="{ax.l}" y="{ax.t}" width="{ax.w}" height="{ax.h}"/></clipPath></defs>'
        write(name, 860, 400, defs + b)


def numeric_compare():
    """Central difference and Newmark (average acceleration) against the exact
    response, under a harmonic force, for two time steps."""
    m, k, xi = 1.0, (2 * PI) ** 2, 0.05
    wn = math.sqrt(k / m)
    c = 2 * xi * m * wn
    w = 0.8 * wn
    T = 3.0
    tt = np.linspace(0, T, 1500)
    wa = wn * math.sqrt(1 - xi ** 2)
    r = w / wn
    A, ph = amp(r, xi), math.atan2(2 * r * xi, 1 - r ** 2)
    ust = 1 / k
    a1 = -ust * A * math.cos(ph)
    a2 = (a1 * xi * wn - ust * A * w * math.sin(ph)) / wa
    exact = np.exp(-xi * wn * tt) * (a1 * np.cos(wa * tt) + a2 * np.sin(wa * tt)) + ust * A * np.cos(w * tt - ph)

    def cd(dt):
        n = int(T / dt) + 1
        t = np.arange(n) * dt
        f = np.cos(w * t)
        u = np.zeros(n)
        a0 = f[0] / m
        um1 = 0 + 0 + a0 * dt ** 2 / 2
        mp = m / dt ** 2 + c / (2 * dt)
        prev = um1
        for i in range(n - 1):
            fp = f[i] - (k - 2 * m / dt ** 2) * u[i] - (m / dt ** 2 - c / (2 * dt)) * prev
            prev = u[i]
            u[i + 1] = fp / mp
        return t, u

    def nm(dt):
        n = int(T / dt) + 1
        t = np.arange(n) * dt
        f = np.cos(w * t)
        u, v, a = np.zeros(n), np.zeros(n), np.zeros(n)
        a[0] = f[0] / m
        kp = k + 4 * m / dt ** 2 + 2 * c / dt
        for i in range(1, n):
            fp = f[i] + m * (a[i - 1] + 4 * v[i - 1] / dt + 4 * u[i - 1] / dt ** 2) + c * (v[i - 1] + 2 * u[i - 1] / dt)
            u[i] = fp / kp
            v[i] = -v[i - 1] + 2 / dt * (u[i] - u[i - 1])
            a[i] = -a[i - 1] + 4 / dt ** 2 * (u[i] - u[i - 1] - v[i - 1] * dt)
        return t, u

    body = ""
    ymax = np.abs(exact).max() * 1.3
    for j, dt in enumerate((0.2, 0.02)):
        ax = Axes(90 + j * 470, 50, 380, 250, xlim=(0, T), ylim=(-ymax, ymax))
        body += text(ax.l, 26, f"Δt = {str(dt).replace('.', ',')} s  (T_n = 1 s)", 16, INK, weight=700)
        body += zero_axes(ax, "t", "u")
        body += curve(ax, tt, exact, INK, 2.5)
        t1, u1 = cd(dt)
        t2, u2 = nm(dt)
        body += curve(ax, t1, u1, RED, 2.2, "7 5") + curve(ax, t2, u2, BLUE, 2.2, "2 4")
    body += legend([("solução exata", INK, None), ("diferença finita central", RED, "7 5"), ("Newmark (aceleração média)", BLUE, "2 4")], 90, 350)
    write("integracao-numerica", 960, 420, body)


def dashpot(x1, y1, x2, y2, colour):
    """Viscous damper between two points (cylinder + piston), any direction."""
    ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
    L = math.hypot(x2 - x1, y2 - y1)
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    h = L / 2
    return (f'<g transform="translate({mx:.1f} {my:.1f}) rotate({ang:.1f})" fill="none" stroke="{colour}" stroke-width="2.5">'
            f'<path d="M{-h:.1f} 0 H-14 M-14 -11 V11 M-22 -15 H22 M-22 15 H22 M22 -15 V15 M6 0 H{h:.1f} M6 -10 V10"/></g>\n')


def frame_animation():
    """Classical portal frame (rigid beam with mass m, two columns k/2, rotor,
    viscous brace) turned into the mass-spring-damper oscillator."""
    gy, top, xl, xr, D = 370, 170, 130, 370, 44

    def column(x0, sway):
        ys = np.linspace(gy, top, 40)
        sv = (gy - ys) / (gy - top)
        xs = x0 + sway * (3 * sv ** 2 - 2 * sv ** 3)
        return "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in zip(xs, ys))

    ground = (f'<line x1="70" y1="{gy}" x2="430" y2="{gy}" stroke="{AXIS}" stroke-width="2"/>'
              + "".join(f'<line x1="{x}" y1="{gy}" x2="{x - 10}" y2="{gy + 10}" stroke="{AXIS}"/>' for x in range(80, 431, 14)))
    rotor = (f'<circle cx="250" cy="122" r="24" fill="#fff" stroke="{INK}" stroke-width="2.5"/>'
             f'<line x1="250" y1="122" x2="267" y2="105" stroke="{INK}" stroke-width="2"/>'
             f'<circle cx="267" cy="105" r="6" fill="{RED}"/>'
             f'<path d="M226 146 H274" stroke="{INK}" stroke-width="3"/>\n')
    beam = (f'<rect x="{xl - 14}" y="{top - 22}" width="{xr - xl + 28}" height="24" rx="3" fill="{PURPLE}" fill-opacity="0.18" stroke="{PURPLE}" stroke-width="2.5"/>'
            + text(xl + 4, top + 24, "viga rígida, massa m", 15, PURPLE, weight=700))
    cols = (f'<path d="{column(xl, 0)}" stroke="{BLUE}" stroke-width="5" fill="none"/>'
            f'<path d="{column(xr, 0)}" stroke="{BLUE}" stroke-width="5" fill="none"/>')
    body = step(1, ground + cols + beam + rotor, until=1)
    deformed = (ground
                + f'<path d="{column(xl, 0)}" stroke="{GRID}" stroke-width="4" fill="none" stroke-dasharray="6 5"/>'
                + f'<path d="{column(xr, 0)}" stroke="{GRID}" stroke-width="4" fill="none" stroke-dasharray="6 5"/>'
                + f'<path d="{column(xl, D)}" stroke="{BLUE}" stroke-width="5" fill="none"/>'
                + f'<path d="{column(xr, D)}" stroke="{BLUE}" stroke-width="5" fill="none"/>'
                + f'<g transform="translate({D} 0)">{beam.replace(text(xl + 4, top + 24, "viga rígida, massa m", 15, PURPLE, weight=700), "")}{rotor}</g>'
                + f'<path d="M{xr + 18 + D} {top - 10} H{xr + 58 + D}" stroke="{INK}" stroke-width="2.5" marker-end="url(#ar)" fill="none"/>'
                + text(xr + 18 + D, top + 18, "u(t)", 17, INK, weight=700))
    body += step(2, deformed)
    body += step(3, text(xl - 12, 290, "k/2", 18, BLUE, "end", 800) + text(xr + D + 16, 290, "k/2", 18, BLUE, "start", 800)
                 + text(250, 405, "coluna biengastada: k/2 = 12EI/h³", 15, BLUE, "middle", 700))
    body += step(4, dashpot(xl + 12, gy - 8, xr + D - 12, top + 6, AMBER) + text(246, 238, "c", 18, AMBER, "middle", 800))
    body += step(5, f'<path d="M{250 + D + 26} 122 H{250 + D + 92}" stroke="{RED}" stroke-width="3" marker-end="url(#ar)"/>'
                 + text(250 + D + 98, 128, "f(t)", 17, RED, weight=700)
                 + text(250 + D, 78, "rotor excêntrico", 14, RED, "middle", 700))
    eq = (f'<path d="M478 262 H538" stroke="{MUTED}" stroke-width="3" marker-end="url(#ar)"/>'
          + text(508, 250, "≡", 22, MUTED, "middle", 700)
          + oscillator(555, 215, damped=True)
          + text(785, 330, "k = k/2 + k/2 (molas em paralelo)", 15, BLUE, "middle", 700))
    body += step(6, eq)
    steps = [
        ("Um pórtico", "Viga rígida (massa m) sobre duas colunas de massa desprezível, com um equipamento rotativo apoiado na viga."),
        ("Um grau de liberdade", "Com a viga rígida e as colunas inextensíveis, só há um movimento possível: o deslocamento lateral u(t) da viga."),
        ("Rigidez das colunas", "Cada coluna biengastada resiste ao deslocamento com k/2 = 12EI/h³. As duas trabalham juntas: k = k/2 + k/2."),
        ("Amortecimento", "A dissipação de energia (material, ligações, contraventamento) é representada por um amortecedor viscoso c."),
        ("Excitação", "O rotor desbalanceado aplica à viga uma força horizontal f(t) = m′ω²r_e cos(ωt)."),
        ("O oscilador simples", "O pórtico equivale a uma massa m ligada a uma mola k e a um amortecedor c, sob a força f(t)."),
    ]
    stepper_page(ANIM / "portico.html", "Do pórtico ao oscilador simples", "0 0 1000 420", ARROW + body, steps,
                 "Pórtico com viga rígida de massa m, colunas de rigidez k/2, amortecedor e rotor, transformado num sistema massa-mola-amortecedor",
                 generator=GEN)


def free_response_animation():
    """u(t) = a cos(ω_n t − φ) built element by element, with the rotating vector."""
    uo = 0.6
    phi = math.acos(uo)            # a = 1, v_o/ω_n = sin φ = 0.8
    ax = Axes(370, 50, 560, 320, xlim=(0, 2.45 * PI), ylim=(-1.6, 1.25))
    cx, cy = 175, ax.px(0, 0)[1]
    R = ax.px(0, 0)[1] - ax.px(0, 1)[1]      # circle radius = amplitude, same scale
    th = np.linspace(0, 2.45 * PI, 600)
    u = np.cos(th - phi)

    def P(t):
        q = t - phi
        return cx - R * math.sin(q), cy - R * math.cos(q)

    base = (f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{GRID}" stroke-width="2"/>'
            f'<line x1="{cx}" y1="{cy - R - 18}" x2="{cx}" y2="{cy + R + 18}" stroke="{AXIS}"/>'
            f'<line x1="{cx - R - 18}" y1="{cy}" x2="{cx + R + 18}" y2="{cy}" stroke="{AXIS}"/>'
            + text(cx + 8, cy - R - 22, "u", 15, MUTED, weight=700)
            + zero_axes(ax, "ω_n t", "u(t)", xticks=[PI / 2, PI, 3 * PI / 2, 2 * PI]))
    for v, lab in [(PI / 2, "π/2"), (PI, "π"), (3 * PI / 2, "3π/2"), (2 * PI, "2π")]:
        base = base.replace(f">{v:g}<", f">{lab}<")
    base += curve(ax, th, u, BLUE, 3.5)
    body = step(1, base)

    x0, y0 = ax.px(0, uo)
    px, py = P(0)
    vec0 = (f'<line x1="{cx}" y1="{cy}" x2="{px:.1f}" y2="{py:.1f}" stroke="{PURPLE}" stroke-width="3"/>'
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{PURPLE}"/>'
            f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{x0:.1f}" y2="{y0:.1f}" stroke="{RED}" stroke-dasharray="4 4"/>')
    body += step(2, vec0 + f'<circle cx="{x0:.1f}" cy="{y0:.1f}" r="7" fill="{RED}"/>'
                 + text(ax.l - 10, y0 + 5, "u_o", 16, RED, "end", 800))
    # tangent with slope v_o at t = 0 (in plot units: du/d(ω_n t) = sin φ)
    t2 = 0.5
    xa, ya = ax.px(0, uo)
    xb, yb = ax.px(t2, uo + math.sin(phi) * t2)
    body += step(3, f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" stroke="{AMBER}" stroke-width="3"/>'
                 + text(ax.px(0.12, 0)[0], ax.px(0, -0.35)[1], "inclinação em t = 0:", 15, AMBER, weight=700)
                 + text(ax.px(0.12, 0)[0], ax.px(0, -0.35)[1] + 20, "u̇(0) = v_o", 15, AMBER, weight=700))
    amp_ = (hline(ax, 1, TEAL) + hline(ax, -1, TEAL)
            + text(ax.l - 10, ax.px(0, 1)[1] + 5, "+a", 16, TEAL, "end", 800)
            + text(ax.l - 10, ax.px(0, -1)[1] + 5, "−a", 16, TEAL, "end", 800)
            + text(cx - R / 2 - 6, cy + 22, "a", 17, TEAL, "middle", 800)
            + f'<line x1="{cx}" y1="{cy}" x2="{cx - R}" y2="{cy}" stroke="{TEAL}" stroke-width="3"/>')
    body += step(4, amp_)
    # phase: first peak at ω_n t = φ; angle φ on the circle between the vertical and the vector
    arc = []
    for q in np.linspace(0, phi, 20):
        arc.append((cx + 46 * math.sin(q), cy - 46 * math.cos(q)))
    arcd = "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in arc)
    xp, _ = ax.px(phi, 0)
    body += step(5, f'<path d="{arcd}" fill="none" stroke="{RED}" stroke-width="2.5"/>'
                 + text(cx + 22, cy - 56, "φ", 17, RED, "middle", 800)
                 + f'<line x1="{xp:.1f}" y1="{ax.px(0, 0)[1]:.1f}" x2="{xp:.1f}" y2="{ax.px(0, 1)[1]:.1f}" stroke="{RED}" stroke-width="1.6" stroke-dasharray="6 5"/>'
                 + text(xp, ax.px(0, 0)[1] + 20, "φ", 16, RED, "middle", 800)
                 + text(xp + 8, ax.px(0, 1.12)[1], "pico em ω_n t = φ", 14, RED, weight=700))
    x1p, x2p = ax.px(phi, 0)[0], ax.px(phi + 2 * PI, 0)[0]
    yT = ax.px(0, -1.22)[1]
    body += step(6, f'<line x1="{x2p:.1f}" y1="{ax.px(0, 1)[1]:.1f}" x2="{x2p:.1f}" y2="{yT:.1f}" stroke="{PURPLE}" stroke-width="1.4" stroke-dasharray="3 4"/>'
                 + f'<line x1="{x1p:.1f}" y1="{ax.px(0, -1)[1]:.1f}" x2="{x1p:.1f}" y2="{yT:.1f}" stroke="{PURPLE}" stroke-width="1.4" stroke-dasharray="3 4"/>'
                 + f'<path d="M{x1p:.1f} {yT:.1f} H{x2p:.1f}" stroke="{PURPLE}" stroke-width="2.2" marker-start="url(#ar)" marker-end="url(#ar)"/>'
                 + text((x1p + x2p) / 2, yT + 22, "um ciclo: ω_n T_n = 2π", 15, PURPLE, "middle", 800))
    q = 1.15 * PI
    px, py = P(q)
    qx, qy = ax.px(q, math.cos(q - phi))
    body += step(7, f'<line x1="{cx}" y1="{cy}" x2="{px:.1f}" y2="{py:.1f}" stroke="{INK}" stroke-width="3"/>'
                 f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{INK}"/>'
                 f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{qx:.1f}" y2="{qy:.1f}" stroke="{INK}" stroke-dasharray="4 4"/>'
                 f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="7" fill="{INK}"/>'
                 + text(cx, cy + R + 44, "ângulo do vetor: ω_n t − φ", 15, INK, "middle", 700))
    steps = [
        ("A resposta livre", "u(t) = u_o cos(ω_n t) + (v_o/ω_n) sin(ω_n t) = a cos(ω_n t − φ). A seguir, identifica-se cada elemento."),
        ("Deslocamento inicial u_o", "Em t = 0 a curva parte de u_o: a projeção vertical do vetor girante no instante inicial."),
        ("Velocidade inicial v_o", "A inclinação da curva em t = 0 é a velocidade inicial: u̇(0) = v_o."),
        ("Amplitude a", "O raio do círculo é a amplitude: a = √(u_o² + (v_o/ω_n)²). A resposta oscila entre −a e +a."),
        ("Ângulo de fase φ", "φ = arctg(v_o/(u_o ω_n)) é o ângulo inicial do vetor. O primeiro pico ocorre em ω_n t = φ: a resposta está atrasada de φ em relação a cos(ω_n t)."),
        ("Período natural T_n", "O vetor gira com velocidade angular ω_n: um ciclo completo leva T_n = 2π/ω_n."),
        ("O vetor girante", "Em cada instante, u(t) é a projeção vertical de um vetor de módulo a que gira com ω_n: movimento harmônico simples."),
    ]
    stepper_page(ANIM / "resposta-livre.html", "Resposta livre não amortecida", "0 0 1000 420", ARROW + body, steps,
                 "Resposta livre a cos(ω_n t − φ) com u_o, v_o, amplitude, ângulo de fase e período identificados, e o vetor girante", generator=GEN)


def part2_animations():
    """Composition of the complete solution, sweep of r, and resonance growth."""
    D = 'class="draw"'
    # 1) complete solution = particular + complementary
    wn, r = 2 * PI, 0.45
    w = r * wn
    t = np.linspace(0, 4, 900)
    part = 1 / (1 - r ** 2) * np.cos(w * t)
    comp = -1 / (1 - r ** 2) * np.cos(wn * t)
    ax = Axes(90, 40, 820, 300, xlim=(0, 4), ylim=(-2.8, 4.0))
    body = step(1, zero_axes(ax, "t / T_n", "u(t) / u_est", xticks=[1, 2, 3, 4]))
    body += step(2, curve(ax, t, part, AMBER, 3, "8 5", D) + text(ax.l + 120, ax.t + 6, "particular: frequência ω da força", 15, AMBER, weight=700))
    body += step(3, curve(ax, t, comp, TEAL, 3, "3 4", D) + text(ax.l + 120, ax.t + 26, "complementar: frequência ω_n do sistema", 15, TEAL, weight=700))
    body += step(4, curve(ax, t, part + comp, BLUE, 4, None, D) + text(ax.l + 120, ax.t + 46, "completa = particular + complementar", 15, BLUE, weight=700))
    steps = [
        ("Condições iniciais nulas", "u_o = v_o = 0 e r = ω/ω_n = 0,45. A resposta é a soma de duas parcelas."),
        ("Solução particular", "u_p = u_est cos(ωt)/(1 − r²): oscila com a frequência da força, com amplitude constante."),
        ("Solução complementar", "a_1 cos(ω_n t), com a_1 = −u_est/(1 − r²) para anular u(0): oscila com a frequência natural."),
        ("Solução completa", "A soma das duas: sem amortecimento, a parcela livre nunca desaparece e a resposta não é periódica simples."),
    ]
    stepper_page(ANIM / "composicao.html", "Solução completa sob força harmônica", "0 0 1000 400", body, steps,
                 "Solução particular, complementar e completa sob força harmônica sem amortecimento", generator=GEN)

    # 2) sweep of the frequency ratio
    left = Axes(80, 50, 340, 290, xlim=(0, 2.5), ylim=(0, 8))
    right = Axes(560, 50, 380, 290, xlim=(0, 3), ylim=(-8, 8))
    rr = np.linspace(0, 2.5, 800)
    base = left.frame("r = ω / ω_n", "A_d", lowhigh=False) + left.ticks([0, 0.5, 1, 1.5, 2, 2.5], [0, 2, 4, 6, 8])
    for seg in (rr < 0.995, rr > 1.005):
        base += f'<path clip-path="url(#cl)" d="{left.polyline(rr[seg], np.minimum(np.abs(1 / (1 - rr[seg] ** 2)), 9))}" fill="none" stroke="{MUTED}" stroke-width="2.5"/>'
    base += hline(left, 1) + vline(left, 1, RED)
    x = np.linspace(0, 3, 600)
    base += zero_axes(right, "ω t / 2π (ciclos da força)", "", xticks=[1, 2, 3], yticks=[-8, -4, 4, 8])
    base += curve(right, x, np.cos(2 * PI * x), INK, 2, "6 5")
    base += text(right.l, right.t + right.h + 56, "— — força f/f_o    —— resposta u_p/u_est", 14, MUTED, weight=600)
    body = f'<defs><clipPath id="cl"><rect x="{left.l}" y="{left.t}" width="{left.w}" height="{left.h}"/></clipPath></defs>' + step(1, base)
    rs = [0.3, 0.8, 0.93, 1.2, 2.0]
    for k, rv in enumerate(rs):
        A = 1 / (1 - rv ** 2)
        mx, my = left.px(rv, min(abs(A), 7.9))
        inner = (f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="8" fill="{BLUE}" stroke="#fff" stroke-width="2"/>'
                 + text(mx + (-12 if rv < 1 else 12), my - 10, f"r = {str(rv).replace('.', ',')}", 15, BLUE, "end" if rv < 1 else "start", 700)
                 + curve(right, x, A * np.cos(2 * PI * x), BLUE, 3.5, None, D)
                 + text(right.l + right.w, right.t - 18, f"A_d = {abs(A):.2f}".replace(".", ","), 16, BLUE, "end", 800))
        body += step(k + 2, inner, until=k + 2 if k < len(rs) - 1 else None)
    body += step(len(rs) + 2, text(left.px(0.35, 0)[0], left.px(0, 1.6)[1], "quase estático", 13, TEAL, "middle", 700)
                 + text(left.px(1, 0)[0] + 6, left.t + 14, "ressonância", 13, RED, "start", 700)
                 + text(left.px(2.05, 0)[0], left.px(0, 1.6)[1], "oposição de fase", 13, PURPLE, "middle", 700))
    steps = [
        ("Variando a frequência da força", "À esquerda, A_d = 1/|1 − r²|; à direita, a força e a resposta em regime, normalizadas."),
        ("r = 0,3: força lenta", "A_d ≈ 1,1: a resposta acompanha a força, em fase, quase como um carregamento estático."),
        ("r = 0,8", "A amplificação cresce: A_d ≈ 2,8, ainda em fase com a força."),
        ("r = 0,93: perto da ressonância", "A_d ≈ 7,4: pequenas forças produzem grandes deslocamentos."),
        ("r = 1,2: acima da ressonância", "A resposta inverte de sinal: está em oposição de fase com a força (1 − r² &lt; 0)."),
        ("r = 2: força rápida", "A_d ≈ 0,33: a massa não consegue acompanhar a força; os deslocamentos são pequenos."),
        ("Três regimes", "Abaixo, perto e acima de ω_n: quase estático, ressonância e oposição de fase."),
    ]
    stepper_page(ANIM / "varredura-r.html", "Fator de amplificação dinâmica", "0 0 1000 400", body, steps,
                 "Fator de amplificação versus razão de frequências com marcador móvel e a resposta correspondente comparada à força", generator=GEN)

    # 3) resonance growth
    t = np.linspace(0, 5, 1500)
    u = 0.5 * wn * t * np.sin(wn * t)
    ax = Axes(90, 40, 820, 300, xlim=(0, 5), ylim=(-17, 21))
    body = step(1, zero_axes(ax, "t / T_n", "u(t) / u_est", xticks=[1, 2, 3, 4, 5], yticks=[-15, 15]))
    for k, T in enumerate((1, 2, 3, 5)):
        msk = t <= T
        body += step(k + 2, curve(ax, t[msk], u[msk], BLUE, 2.8, None, D), until=k + 2 if T < 5 else None)
    body += step(6, curve(ax, t, 0.5 * wn * t, RED, 2.5, "8 5", D) + curve(ax, t, -0.5 * wn * t, RED, 2.5, "8 5", D)
                 + text(ax.l + 120, ax.t + 6, "envoltória ± (u_est/2) ω_n t", 16, RED, weight=700))
    steps = [
        ("Força na frequência natural", "ω = ω_n, condições iniciais nulas: u_p = (u_est/2) ω_n t sin(ω_n t)."),
        ("1º ciclo", "A amplitude já supera o deslocamento estático."),
        ("2 ciclos", "A cada ciclo, a força injeta energia no momento certo: a amplitude cresce."),
        ("3 ciclos", "O crescimento é linear no tempo: cerca de π u_est por ciclo."),
        ("5 ciclos", "Sem amortecimento, nada limita esse crescimento."),
        ("Envoltória linear", "A envoltória ± (u_est/2) ω_n t cresce sem limite. Na Parte 4, o amortecimento a limita em u_est/(2ξ)."),
    ]
    stepper_page(ANIM / "ressonancia.html", "Ressonância sem amortecimento", "0 0 1000 400", body, steps,
                 "Resposta ressonante sem amortecimento crescendo ciclo a ciclo com envoltória linear", generator=GEN)


def part3_animations():
    D = 'class="draw"'
    # 1) the free response as ξ grows
    tr = Axes(90, 70, 820, 270, xlim=(0, 20), ylim=(-1.05, 1.1))
    body = step(1, zero_axes(tr, "ω_n t", "u(t) / u_o", xticks=[5, 10, 15, 20], yticks=[-1, 1]))
    tt = np.linspace(0, 20, 900)
    cases = [(0.0, MUTED, "ξ = 0"), (0.1, BLUE, "ξ = 0,1"), (0.4, TEAL, "ξ = 0,4"), (1.0, AMBER, "ξ = 1 (crítico)"), (2.0, RED, "ξ = 2")]
    allc = ""
    for k, (xi, col, lab) in enumerate(cases):
        uu = free_damped(tt, 1.0, xi, 1, 0)
        allc += curve(tr, tt, uu, col, 2.4)
        body += step(k + 2, curve(tr, tt, uu, col, 3.2, None, D) + text(tr.l + tr.w, tr.t - 14, lab, 16, col, "end", 800), until=k + 2)
    row = "".join(f'<line x1="{tr.l + 150 * k}" y1="{tr.t - 44}" x2="{tr.l + 150 * k + 26}" y2="{tr.t - 44}" stroke="{col}" stroke-width="3"/>'
                  + text(tr.l + 150 * k + 32, tr.t - 39, lab, 14, INK) for k, (_, col, lab) in enumerate(cases))
    body += step(len(cases) + 2, allc + row)
    steps = [
        ("O efeito de ξ", "Resposta livre com u_o ≠ 0 e v_o = 0 para valores crescentes da razão de amortecimento."),
        ("ξ = 0", "Sem amortecimento: oscilação harmônica que não decai (Parte 1)."),
        ("ξ = 0,1: subcrítico", "Raízes complexas: a resposta oscila (com ω_a) e decai (com e^(−ξω_n t))."),
        ("ξ = 0,4", "Decaimento bem mais rápido; a oscilação quase some após dois ciclos."),
        ("ξ = 1: crítico", "Raiz dupla: o menor amortecimento que retorna à posição neutra sem oscilar."),
        ("ξ = 2: supercrítico", "Raízes reais: também não oscila, mas retorna mais lentamente que no caso crítico."),
        ("Comparação", "Estruturas têm ξ ≈ 0,01 a 0,1: estão sempre no caso subcrítico."),
    ]
    stepper_page(ANIM / "raizes.html", "Os três casos de amortecimento", "0 0 1000 400", body, steps,
                 "Resposta livre para ξ de 0 a 2: subcrítico, crítico e supercrítico", generator=GEN)

    # 2) underdamped response built piece by piece
    wn, xi, uo, vo = 2 * PI, 0.06, 0.6, 3.0
    wa = wn * math.sqrt(1 - xi ** 2)
    a = math.hypot(uo, (uo * xi * wn + vo) / wa)
    t = np.linspace(0, 5, 1500)
    u = free_damped(t, wn, xi, uo, vo)
    ax = Axes(90, 40, 820, 300, xlim=(0, 5), ylim=(-1.15, 1.85))
    body = step(1, zero_axes(ax, "t / T_n", "u(t)", xticks=[1, 2, 3, 4, 5]))
    und = uo * np.cos(wn * t) + vo / wn * np.sin(wn * t)
    body += step(2, curve(ax, t, und, MUTED, 2, "6 5", D) + text(ax.l + 120, ax.t + 6, "sem amortecimento (amplitude a constante)", 15, MUTED, weight=700))
    env = a * np.exp(-xi * wn * t)
    body += step(3, curve(ax, t, env, RED, 2.5, "8 5", D) + curve(ax, t, -env, RED, 2.5, "8 5", D)
                 + text(ax.l + 120, ax.t + 26, "envoltória ± a e^(−ξω_n t)", 15, RED, weight=700))
    body += step(4, curve(ax, t, u, BLUE, 3.5, None, D) + text(ax.l + 120, ax.t + 46, "u(t) = a e^(−ξω_n t) cos(ω_a t − φ)", 15, BLUE, weight=700))
    du = np.diff(u)
    peaks = t[1:-1][(du[:-1] > 0) & (du[1:] <= 0)]
    p1, p2 = peaks[0], peaks[1]
    y = ax.px(0, -1.05)[1]
    x1, x2 = ax.px(p1, 0)[0], ax.px(p2, 0)[0]
    body += step(5, vline(ax, p1, TEAL, "3 4") + vline(ax, p2, TEAL, "3 4")
                 + f'<path d="M{x1:.1f} {y:.1f} H{x2:.1f}" stroke="{TEAL}" stroke-width="2" marker-start="url(#ar)" marker-end="url(#ar)"/>'
                 + text((x1 + x2) / 2, y - 8, "T_a = T_n/√(1 − ξ²)", 14, TEAL, "middle", 700))
    pk = ""
    for k in range(4):
        tp = peaks[k]
        up = float(np.interp(tp, t, u))
        X, Y = ax.px(tp, up)
        pk += f'<circle cx="{X:.1f}" cy="{Y:.1f}" r="6" fill="{PURPLE}" stroke="#fff" stroke-width="1.5"/>'
    body += step(6, pk + text(ax.l + 120, ax.t + 66, "picos sucessivos: razão constante e^(ξω_n T_a)", 15, PURPLE, weight=700))
    steps = [
        ("Vibração livre subamortecida", "Mesmas condições iniciais u_o e v_o, agora com ξ = 0,06."),
        ("Referência sem amortecimento", "Com ξ = 0, a resposta oscilaria com amplitude a constante (Parte 1)."),
        ("A envoltória", "O fator e^(−ξω_n t) faz a amplitude decair exponencialmente."),
        ("A resposta", "A oscilação fica contida na envoltória: u(t) = a e^(−ξω_n t) cos(ω_a t − φ)."),
        ("Período amortecido", "Os picos se repetem a cada T_a = 2π/ω_a, ligeiramente maior que T_n."),
        ("Decaimento constante", "A cada ciclo, a amplitude é dividida pelo mesmo fator e^(ξω_n T_a) ≈ e^(2πξ)."),
    ]
    stepper_page(ANIM / "subamortecido.html", "Resposta livre subamortecida", "0 0 1000 400", ARROW + body, steps,
                 "Resposta livre subamortecida construída: referência sem amortecimento, envoltória exponencial, resposta, período amortecido e picos", generator=GEN)

    # 3) small damping ratios, one at a time
    t = np.linspace(0, 10, 3000)
    ax = Axes(90, 40, 820, 300, xlim=(0, 10), ylim=(-1.05, 1.2))
    body = step(1, zero_axes(ax, "t / T_n", "u(t) / u_o", xticks=[2, 4, 6, 8, 10], yticks=[-1, 1]))
    for k, (xi, col) in enumerate([(0.01, BLUE), (0.03, TEAL), (0.05, AMBER)]):
        body += step(k + 2, curve(ax, t, free_damped(t, 2 * PI, xi, 1, 0), col, 2.2, None, D)
                     + text(ax.l + 120 + 160 * k, ax.t + 6, f"ξ = {str(xi).replace('.', ',')}", 16, col, weight=800))
    steps = [
        ("Amortecimentos usuais", "u_o ≠ 0 e v_o = 0, ao longo de 10 períodos."),
        ("ξ = 0,01", "Após 10 ciclos, a amplitude ainda é cerca de 53% da inicial (e^(−2π·0,01·10))."),
        ("ξ = 0,03", "Cerca de 15% após 10 ciclos."),
        ("ξ = 0,05", "Cerca de 4% após 10 ciclos. O período quase não muda: ω_a ≥ 0,995ω_n para ξ ≤ 0,1."),
    ]
    stepper_page(ANIM / "pequenos-xi.html", "Efeito de pequenos amortecimentos", "0 0 1000 400", body, steps,
                 "Vibração livre para ξ = 0,01, 0,03 e 0,05 desenhadas uma a uma", generator=GEN)


def _cd(m, c, k, f, dt, n):
    u = np.zeros(n)
    a0 = f[0] / m
    prev = a0 * dt ** 2 / 2
    mp = m / dt ** 2 + c / (2 * dt)
    for i in range(n - 1):
        fp = f[i] - (k - 2 * m / dt ** 2) * u[i] - (m / dt ** 2 - c / (2 * dt)) * prev
        prev = u[i]
        u[i + 1] = fp / mp
    return u


def _nm(m, c, k, f, dt, n):
    u, v, a = np.zeros(n), np.zeros(n), np.zeros(n)
    a[0] = f[0] / m
    kp = k + 4 * m / dt ** 2 + 2 * c / dt
    for i in range(1, n):
        fp = f[i] + m * (a[i - 1] + 4 * v[i - 1] / dt + 4 * u[i - 1] / dt ** 2) + c * (v[i - 1] + 2 * u[i - 1] / dt)
        u[i] = fp / kp
        v[i] = -v[i - 1] + 2 / dt * (u[i] - u[i - 1])
        a[i] = -a[i - 1] + 4 / dt ** 2 * (u[i] - u[i - 1] - v[i - 1] * dt)
    return u


def part4_animations():
    D = 'class="draw"'
    wn = 2 * PI

    # A) transient and steady state
    xi, r = 0.08, 0.6
    w, wa = r * wn, wn * math.sqrt(1 - xi ** 2)
    A, ph = amp(r, xi), math.atan2(2 * r * xi, 1 - r ** 2)
    a1 = -A * math.cos(ph)
    a2 = (a1 * xi * wn - A * w * math.sin(ph)) / wa
    t = np.linspace(0, 8, 2400)
    comp = np.exp(-xi * wn * t) * (a1 * np.cos(wa * t) + a2 * np.sin(wa * t))
    part = A * np.cos(w * t - ph)
    ax = Axes(90, 40, 820, 300, xlim=(0, 8), ylim=(-2.6, 3.8))
    body = step(1, zero_axes(ax, "t / T_n", "u(t) / u_est", xticks=[2, 4, 6, 8]))
    body += step(2, curve(ax, t, part, AMBER, 3, "8 5", D) + text(ax.l + 120, ax.t + 6, "particular: frequência ω, amplitude constante", 15, AMBER, weight=700))
    body += step(3, curve(ax, t, comp, TEAL, 3, "3 4", D) + text(ax.l + 120, ax.t + 26, "complementar: decai com e^(−ξω_n t)", 15, TEAL, weight=700))
    body += step(4, curve(ax, t, comp + part, BLUE, 4, None, D) + text(ax.l + 120, ax.t + 46, "completa = particular + complementar", 15, BLUE, weight=700))
    xm = ax.px(4.2, 0)[0]
    body += step(5, f'<rect x="{ax.l}" y="{ax.t + 60}" width="{xm - ax.l:.1f}" height="{ax.h - 60}" fill="{TEAL}" fill-opacity="0.07"/>'
                 + f'<line x1="{xm:.1f}" y1="{ax.t + 60}" x2="{xm:.1f}" y2="{ax.t + ax.h}" stroke="{MUTED}" stroke-dasharray="3 4"/>'
                 + text((ax.l + xm) / 2, ax.t + ax.h - 8, "regime transiente", 15, TEAL, "middle", 800)
                 + text((xm + ax.l + ax.w) / 2, ax.t + ax.h - 8, "regime permanente", 15, AMBER, "middle", 800))
    steps = [
        ("Força harmônica com amortecimento", "Condições iniciais nulas, ξ = 0,08 e r = 0,6."),
        ("Solução particular", "u_p = u_est A_d cos(ωt − φ): mesma frequência da força, defasada de φ."),
        ("Solução complementar", "A vibração livre amortecida, com as constantes que anulam u(0) e u̇(0): decai com e^(−ξω_n t)."),
        ("Solução completa", "No início, as duas parcelas se somam; com o tempo, só a particular sobrevive."),
        ("Transiente e permanente", "Enquanto a complementar existe: regime transiente. Depois: regime permanente, o que interessa na prática."),
    ]
    stepper_page(ANIM / "transiente.html", "Regime transiente e permanente", "0 0 1000 400", body, steps,
                 "Solução particular, complementar e completa com amortecimento, com os regimes transiente e permanente", generator=GEN)

    # B) damped resonance
    xi = 0.05
    t = np.linspace(0, 15, 5000)
    wa = wn * math.sqrt(1 - xi ** 2)
    u = 1 / (2 * xi) * (np.sin(wn * t) - np.exp(-xi * wn * t) * np.sin(wa * t) / math.sqrt(1 - xi ** 2))
    env = 1 / (2 * xi) * (1 - np.exp(-xi * wn * t))
    ax = Axes(90, 40, 820, 300, xlim=(0, 15), ylim=(-12.5, 15))
    ytop, ybot = ax.px(0, 11.5)[1], ax.px(0, -12.5)[1]
    clip = f'<defs><clipPath id="cr"><rect x="{ax.l}" y="{ytop:.1f}" width="{ax.w}" height="{ybot - ytop:.1f}"/></clipPath></defs>'
    body = clip + step(1, zero_axes(ax, "t / T_n", "u k / f_o", xticks=[5, 10, 15], yticks=[-10, 10]))
    for k, T in enumerate((1, 3, 6, 15)):
        msk = t <= T
        body += step(k + 2, curve(ax, t[msk], u[msk], BLUE, 2, None, D), until=k + 2 if T < 15 else None)
    body += step(6, curve(ax, t, 0.5 * wn * t, MUTED, 2, "6 5", 'clip-path="url(#cr)"') + curve(ax, t, -0.5 * wn * t, MUTED, 2, "6 5", 'clip-path="url(#cr)"')
                 + text(ax.l + 120, ax.t + 6, "sem amortecimento: cresce sem limite", 15, MUTED, weight=700))
    body += step(7, curve(ax, t, env, RED, 2.6, "3 4") + curve(ax, t, -env, RED, 2.6, "3 4")
                 + hline(ax, 10, RED) + text(ax.l + 120, ax.t + 26, "com ξ = 0,05: limitada a 1/(2ξ) = 10", 15, RED, weight=700))
    steps = [
        ("Força na frequência natural", "ω = ω_n, ξ = 0,05 e condições iniciais nulas: u(t) = (u_est/2ξ)(sin(ω_n t) − e^(−ξω_n t) sin(ω_a t)/√(1 − ξ²))."),
        ("1º ciclo", "No início, o crescimento é quase o mesmo do caso sem amortecimento."),
        ("3 ciclos", "A amplitude continua crescendo, mas cada vez mais devagar."),
        ("6 ciclos", "A energia dissipada por ciclo se aproxima da energia fornecida pela força."),
        ("15 ciclos", "A amplitude se estabiliza: regime permanente ressonante."),
        ("Comparação", "Sem amortecimento, a envoltória cresceria linearmente sem limite (Parte 2)."),
        ("O limite", "Com amortecimento, a envoltória (u_est/2ξ)(1 − e^(−ξω_n t)) tende a u_est/(2ξ): o amortecimento controla a ressonância."),
    ]
    stepper_page(ANIM / "ressonancia-amortecida.html", "Ressonância com amortecimento", "0 0 1000 400", body, steps,
                 "Resposta ressonante amortecida crescendo até o patamar 1/(2ξ), comparada com o crescimento linear sem amortecimento", generator=GEN)

    # C) sweep of r with damping: amplitude and phase lag
    xi = 0.15
    left = Axes(80, 50, 340, 290, xlim=(0, 2.5), ylim=(0, 4))
    right = Axes(560, 50, 380, 290, xlim=(0, 3), ylim=(-4, 4))
    rr = np.linspace(0, 2.5, 800)
    base = (left.frame("r = ω / ω_n", "A_d", lowhigh=False) + left.ticks([0, 0.5, 1, 1.5, 2, 2.5], [0, 1, 2, 3, 4])
            + curve(left, rr, amp(rr, xi), MUTED, 2.5) + hline(left, 1) + vline(left, 1, RED))
    x = np.linspace(0, 3, 600)
    base += zero_axes(right, "ω t / 2π (ciclos da força)", "", xticks=[1, 2, 3], yticks=[-4, -2, 2, 4])
    base += curve(right, x, np.cos(2 * PI * x), INK, 2, "6 5")
    base += text(right.l, right.t + right.h + 56, "— — força f/f_o    —— resposta u/u_est", 14, MUTED, weight=600)
    body = step(1, base + text(left.l + 10, left.t - 14, "ξ = 0,15", 15, INK, weight=700))
    rs = [0.3, 0.8, 1.0, 1.5, 2.5]
    for k, rv in enumerate(rs):
        Av, phv = float(amp(rv, xi)), math.atan2(2 * rv * xi, 1 - rv ** 2)
        mx, my = left.px(rv, Av)
        inner = (f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="8" fill="{BLUE}" stroke="#fff" stroke-width="2"/>'
                 + text(mx + (-12 if rv < 1 else 12), my - 12, f"r = {str(rv).replace('.', ',')}", 15, BLUE, "end" if rv < 1 else "start", 700)
                 + curve(right, x, Av * np.cos(2 * PI * x - phv), BLUE, 3.5, None, D)
                 + text(right.l + right.w, right.t - 18, f"A_d = {Av:.2f}   φ = {math.degrees(phv):.0f}°".replace(".", ","), 16, BLUE, "end", 800))
        body += step(k + 2, inner, until=k + 2 if k < len(rs) - 1 else None)
    body += step(len(rs) + 2, text(left.px(0.35, 0)[0], left.px(0, 1.4)[1], "rigidez", 14, TEAL, "middle", 800)
                 + text(left.px(1, 0)[0] + 6, left.t + 14, "amortecimento", 14, RED, "start", 800)
                 + text(left.px(2.1, 0)[0], left.px(0, 1.4)[1], "massa", 14, PURPLE, "middle", 800))
    steps = [
        ("Amplitude e atraso", "Com ξ = 0,15: à esquerda, A_d(r); à direita, a força e a resposta em regime permanente."),
        ("r = 0,3", "Quase estático: A_d ≈ 1 e a resposta quase em fase com a força (φ ≈ 5°)."),
        ("r = 0,8", "A amplitude cresce e o atraso aumenta."),
        ("r = 1: ressonância", "A_d ≈ 1/(2ξ) e φ = 90°: a resposta é máxima quando a força passa por zero."),
        ("r = 1,5", "Acima da ressonância: amplitude menor e atraso perto de 180°."),
        ("r = 2,5", "Força rápida: A_d ≈ 0,2 e resposta praticamente em oposição à força."),
        ("Quem controla a resposta", "r ≪ 1: a rigidez; r ≈ 1: o amortecimento; r ≫ 1: a massa."),
    ]
    stepper_page(ANIM / "varredura-amortecida.html", "Amplitude e fase com amortecimento", "0 0 1000 400", body, steps,
                 "Fator de amplificação com ξ = 0,15 com marcador móvel e a resposta atrasada de φ em relação à força", generator=GEN)

    # D) periodic force: response to each harmonic and their sum
    xi, wo, wnn = 0.05, 1.0, 3.1
    t = np.linspace(0, 4 * PI, 2000)
    sq = np.where((t % (2 * PI)) < PI, 1.0, -1.0)

    def harm(q):
        rq = q * wo / wnn
        Aq, pq = float(amp(rq, xi)), math.atan2(2 * rq * xi, 1 - rq ** 2)
        return 4 / (PI * q) * Aq * np.sin(q * wo * t - pq), Aq

    ax = Axes(90, 50, 820, 290, xlim=(0, 4 * PI), ylim=(-5, 9.5))
    body = step(1, zero_axes(ax, "t / T_o", "u k / f_o", xticks=[2 * PI, 4 * PI], yticks=[-4, 4]).replace(">6.28319<", ">1<").replace(">12.5664<", ">2<")
                + curve(ax, t, sq, MUTED, 2, "6 5") + text(ax.l + 120, ax.t + 6, "força: onda quadrada (só harmônicos ímpares)", 15, MUTED, weight=700))
    total = sum(harm(q)[0] for q in range(1, 60, 2))
    for k, (q, col) in enumerate([(1, AMBER), (3, RED), (5, TEAL)]):
        uq, Aq = harm(q)
        body += step(k + 2, curve(ax, t, uq, col, 2.4, None, D)
                     + text(ax.l + 120, ax.t + 26 + 20 * k, f"q = {q}: r_q = {q * wo / wnn:.2f}, A_d = {Aq:.2f}".replace(".", ","), 15, col, weight=700))
    body += step(5, curve(ax, t, total, BLUE, 3.5, None, D) + text(ax.l + 120, ax.t + 86, "resposta total (soma dos harmônicos)", 15, BLUE, weight=800))
    steps = [
        ("Uma força periódica", "Onda quadrada de frequência ω_o; o oscilador tem ω_n = 3,1 ω_o e ξ = 0,05."),
        ("Harmônico q = 1", "r_1 = 0,32: resposta quase estática ao primeiro harmônico."),
        ("Harmônico q = 3", "r_3 = 0,97: perto da ressonância! Mesmo com coeficiente menor (b_3 = b_1/3), é muito amplificado."),
        ("Harmônico q = 5", "r_5 = 1,61: acima da ressonância, pouca resposta."),
        ("Superposição", "A resposta total é dominada pelo 3º harmônico: oscila com frequência ≈ 3ω_o ≈ ω_n."),
    ]
    stepper_page(ANIM / "periodica.html", "Resposta a uma força periódica", "0 0 1000 400", body, steps,
                 "Resposta de regime permanente a uma onda quadrada como soma das respostas a cada harmônico, com o terceiro harmônico em ressonância", generator=GEN)

    # E) step load
    t = np.linspace(0, 30, 2000)
    ax = Axes(90, 50, 820, 290, xlim=(0, 30), ylim=(0, 2.4))
    body = step(1, ax.frame("ω_n t", "u k / f_o", lowhigh=False) + ax.ticks([0, 10, 20, 30], [0, 1, 2]))
    body += step(2, hline(ax, 1, INK) + text(ax.l + ax.w, ax.t - 14, "- - - estático: f_o/k", 15, INK, "end", 700))
    for k, (xi, col, dash) in enumerate([(0.0, MUTED, "6 5"), (0.05, BLUE, None), (0.1, AMBER, None)]):
        if xi == 0:
            uu = 1 - np.cos(t)
        else:
            wa = math.sqrt(1 - xi ** 2)
            uu = 1 - np.exp(-xi * t) * (np.cos(wa * t) + xi / math.sqrt(1 - xi ** 2) * np.sin(wa * t))
        body += step(k + 3, curve(ax, t, uu, col, 2.8, dash, D) + text(ax.l + 120 + 170 * k, ax.t - 14, f"ξ = {str(xi).replace('.', ',')}", 16, col, weight=800))
    steps = [
        ("Força em degrau", "f(t) = f_o aplicada subitamente em t = 0, oscilador em repouso."),
        ("Referência estática", "Se aplicada lentamente, a força causaria u = f_o/k."),
        ("ξ = 0", "u = (f_o/k)(1 − cos ω_n t): oscila entre 0 e 2 f_o/k. O dobro do estático!"),
        ("ξ = 0,05", "O primeiro pico ainda é quase o dobro; depois a oscilação decai em torno de f_o/k."),
        ("ξ = 0,1", "Pico um pouco menor e decaimento mais rápido. O máximo ocorre logo no início, antes de o amortecimento agir."),
    ]
    stepper_page(ANIM / "degrau.html", "Resposta à força em degrau", "0 0 1000 400", body, steps,
                 "Resposta normalizada à força em degrau para ξ = 0, 0,05 e 0,1 comparada ao deslocamento estático", generator=GEN)

    # F) accuracy of numerical integration
    m, k_, xi = 1.0, wn ** 2, 0.05
    c = 2 * xi * m * wn
    w = 0.8 * wn
    T = 3.0
    tt = np.linspace(0, T, 1500)
    wa = wn * math.sqrt(1 - xi ** 2)
    rr_ = w / wn
    A, ph = float(amp(rr_, xi)), math.atan2(2 * rr_ * xi, 1 - rr_ ** 2)
    ust = 1 / k_
    a1 = -ust * A * math.cos(ph)
    a2 = (a1 * xi * wn - ust * A * w * math.sin(ph)) / wa
    exact = np.exp(-xi * wn * tt) * (a1 * np.cos(wa * tt) + a2 * np.sin(wa * tt)) + ust * A * np.cos(w * tt - ph)
    ymax = np.abs(exact).max() * 1.5
    ax = Axes(90, 50, 820, 290, xlim=(0, T), ylim=(-ymax, ymax))
    body = step(1, zero_axes(ax, "t / T_n", "u(t)", xticks=[1, 2, 3]) + curve(ax, tt, exact, INK, 3) + text(ax.l + 120, ax.t + 6, "solução exata", 15, INK, weight=800))
    for k, dt in enumerate((0.2, 0.02)):
        n = int(T / dt) + 1
        tg = np.arange(n) * dt
        f = np.cos(w * tg)
        ucd, unm = _cd(m, c, k_, f, dt, n), _nm(m, c, k_, f, dt, n)
        lab = f"Δt = {str(dt).replace('.', ',')} T_n"
        until = 3 if k == 0 else None
        body += step(2 + 2 * k, curve(ax, tg, ucd, RED, 2.6, "7 5", D) + text(ax.l + 120, ax.t + 26, f"diferença finita central, {lab}", 15, RED, weight=700), until=until)
        body += step(3 + 2 * k, curve(ax, tg, unm, BLUE, 2.6, "2 4", D) + text(ax.l + 120, ax.t + 46, f"Newmark, {lab}", 15, BLUE, weight=700), until=until)
    steps = [
        ("Solução exata", "Força harmônica com r = 0,8 e ξ = 0,05, condições iniciais nulas."),
        ("Diferença central, Δt = 0,2 T_n", "Passo grande: erros visíveis de amplitude e de período."),
        ("Newmark, Δt = 0,2 T_n", "Estável, mas com alongamento de período: a resposta se atrasa."),
        ("Diferença central, Δt = 0,02 T_n", "Com Δt ≤ T_n/10, a solução numérica coincide com a exata."),
        ("Newmark, Δt = 0,02 T_n", "Os dois métodos convergem: a precisão depende de Δt."),
    ]
    stepper_page(ANIM / "precisao.html", "Precisão da integração numérica", "0 0 1000 400", body, steps,
                 "Diferença finita central e Newmark comparados com a solução exata para Δt grande e pequeno", generator=GEN)


if __name__ == "__main__":
    model_figures()
    frame_animation()
    free_response_animation()
    normalized_derivatives()
    part2_animations()
    part3_animations()
    part4_animations()
    amplification_damped()
    fourier_square()
    duhamel_animation()
    linear_segments()
    print("ok")
