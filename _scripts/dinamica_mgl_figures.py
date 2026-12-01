"""Figures and animations for "Dinâmica estrutural de vários graus de liberdade".

Run from the repo root:  python3 _scripts/dinamica_mgl_figures.py

Running example: a planar frame of three storeys idealized as a shear building
(rigid floors with mass m_i, columns of storey stiffness k_i), analysed by
modal superposition. Writes into dinamica-estrutural-mgl/figures/ and
.../animations/ (generated: edit this script, not those files).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figlib import *  # noqa: E402,F403
from dinamica_figures import ARROW, curve, hline, vline, zero_axes  # noqa: E402

NOTE = Path("dinamica-estrutural-mgl")
OUT = NOTE / "figures"
ANIM = NOTE / "animations"
for d in (OUT, ANIM):
    d.mkdir(parents=True, exist_ok=True)
GEN = "_scripts/dinamica_mgl_figures.py"
PI = math.pi
D = 'class="draw"'

# shear building with equal storeys (in units of m and k)
K = np.array([[2.0, -1, 0], [-1, 2, -1], [0, -1, 1]])
M = np.eye(3)
lam, PHI = np.linalg.eigh(K)              # M = I: ω² = λ k/m, Φ normalized to M
PHI = PHI * np.sign(PHI[2])               # top floor positive
W = np.sqrt(lam)                          # ω_i in units of √(k/m)
MODE_COL = [BLUE, AMBER, RED]


def write(name, w, h, body):
    (OUT / f"{name}.svg").write_text(svg(w, h, body))


def br(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


# ------------------------------------------------------------------ drawing

def building(x0, y0, sway, H=80, B=150, col=BLUE, beam=PURPLE, labels=False, extra=""):
    """Three-storey frame; sway[i] = horizontal displacement (px) of floor i+1.
    Columns are drawn with the double-curvature shape of a fixed-fixed column."""
    xs = [0.0] + list(sway)
    out = ""
    for i in range(3):
        yb, yt = y0 - i * H, y0 - (i + 1) * H
        for xc in (x0, x0 + B):
            s = np.linspace(0, 1, 24)
            dx = xs[i] + (xs[i + 1] - xs[i]) * (3 * s ** 2 - 2 * s ** 3)
            pts = " L".join(f"{xc + a:.1f} {yb - (yb - yt) * b:.1f}" for a, b in zip(dx, s))
            out += f'<path d="M{pts}" fill="none" stroke="{col}" stroke-width="4" {extra}/>'
        out += (f'<rect x="{x0 - 10 + xs[i + 1]:.1f}" y="{yt - 9}" width="{B + 20}" height="18" rx="3" '
                f'fill="{beam}" fill-opacity="0.18" stroke="{beam}" stroke-width="2.2"/>')
        if labels:
            out += text(x0 + B + 18 + xs[i + 1], yt + 5, f"m_{i + 1}", 15, beam, weight=800)
    out += (f'<line x1="{x0 - 40}" y1="{y0}" x2="{x0 + B + 40}" y2="{y0}" stroke="{AXIS}" stroke-width="2"/>'
            + "".join(f'<line x1="{x}" y1="{y0}" x2="{x - 9}" y2="{y0 + 9}" stroke="{AXIS}"/>' for x in range(x0 - 36, x0 + B + 41, 12)))
    return out


def animated_building(x0, y0, shape, amp_px, dur, H=80, B=150, col=BLUE):
    """Frame oscillating in a given shape, using SVG <animate> on every path."""
    plus = building(x0, y0, amp_px * shape, H, B, col)
    minus = building(x0, y0, -amp_px * shape, H, B, col)
    zero = building(x0, y0, 0 * shape, H, B, col)
    import re
    tags_p, tags_m, tags_z = (re.findall(r"<(path|rect)([^>]*)/>", s) for s in (plus, minus, zero))
    out = ""
    for (tg, ap), (_, am), (_, az) in zip(tags_p, tags_m, tags_z):
        if tg == "path":
            dp, dm, dz = (re.search(r' d="([^"]+)"', a).group(1) for a in (ap, am, az))
            out += (f'<path{az.replace(" d=", " data-d=")}>'
                    f'<animate attributeName="d" dur="{dur}s" repeatCount="indefinite" values="{dz};{dp};{dz};{dm};{dz}"/></path>')
        else:
            xp, xm, xz = (re.search(r' x="([^"]+)"', a).group(1) for a in (ap, am, az))
            out += (f'<rect{az}><animate attributeName="x" dur="{dur}s" repeatCount="indefinite" values="{xz};{xp};{xz};{xm};{xz}"/></rect>')
    out = out.replace(" data-d=", " d=")
    out += "".join(f"<{t}{a}/>" for t, a in re.findall(r"<(line)([^>]*)/>", zero))
    return out


def spring_v(x, y1, y2, coils=6, w=10):
    """Vertical zig-zag spring from y1 (top) to y2 (bottom)."""
    lead = 10
    pts = [(x, y1), (x, y1 + lead)]
    n = coils * 2
    for i in range(1, n):
        pts.append((x + (w if i % 2 else -w), y1 + lead + (y2 - y1 - 2 * lead) * i / n))
    pts += [(x, y2 - lead), (x, y2)]
    return "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in pts)


def spring_h(x1, x2, y, coils=6, hgt=10):
    lead = 10
    pts = [(x1, y), (x1 + lead, y)]
    n = coils * 2
    for i in range(1, n):
        pts.append((x1 + lead + (x2 - x1 - 2 * lead) * i / n, y + (hgt if i % 2 else -hgt)))
    pts += [(x2 - lead, y), (x2, y)]
    return "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in pts)


# --------------------------------------------------------------- animations

def frame_to_model():
    x0, y0 = 90, 360
    sway = np.array([22.0, 40, 52])
    body = step(1, building(x0, y0, 0 * sway, labels=True), until=1)
    dfm = building(x0, y0, sway, labels=True) + building(x0, y0, 0 * sway, col=GRID, beam=GRID)
    arrows = ""
    for i in range(3):
        yt = y0 - (i + 1) * 80
        xe = x0 + 150 + 22 + sway[i]
        arrows += (f'<path d="M{xe + 26:.1f} {yt} H{xe + 70:.1f}" stroke="{INK}" stroke-width="2.4" marker-end="url(#ar)" fill="none"/>'
                   + text(xe + 76, yt + 5, f"u_{i + 1}(t)", 16, INK, weight=800))
    body += step(2, dfm + arrows)
    body += step(3, "".join(text(x0 - 14, y0 - i * 80 - 34, f"k_{i + 1}", 16, BLUE, "end", 800) for i in range(3))
                 + text(x0 + 75, y0 + 34, "rigidez do andar: k_i = Σ 12EI/h³", 14, BLUE, "middle", 700))
    # equivalent chain model on the right
    cx, yc, mw = 560, y0 - 140, 56
    ch = f'<rect x="{cx - 14}" y="{yc - 70}" width="14" height="110" fill="#c9ced8"/>'
    lefts = [640, 752, 864]
    prev = cx
    for i in range(3):
        b = lefts[i]
        ch += f'<path d="{spring_h(prev, b, yc)}" fill="none" stroke="{BLUE}" stroke-width="2.4"/>'
        ch += text((prev + b) / 2, yc - 20, f"k_{i + 1}", 15, BLUE, "middle", 800)
        ch += (f'<rect x="{b}" y="{yc - 28}" width="{mw}" height="56" rx="5" fill="{PURPLE}" fill-opacity="0.15" stroke="{PURPLE}" stroke-width="2.2"/>'
               + text(b + mw / 2, yc + 6, f"m_{i + 1}", 16, PURPLE, "middle", 800)
               + f'<path d="M{b + 10} {yc - 44} H{b + 46}" stroke="{INK}" stroke-width="2" marker-end="url(#ar)"/>'
               + text(b + 28, yc - 52, f"u_{i + 1}", 14, INK, "middle", 700))
        prev = b + mw
    ch += f'<line x1="{cx}" y1="{yc + 34}" x2="{lefts[2] + mw + 10}" y2="{yc + 34}" stroke="{AXIS}" stroke-width="2"/>'
    body += step(4, f'<path d="M440 {y0 - 140} H530" stroke="{MUTED}" stroke-width="3" marker-end="url(#ar)"/>'
                 + text(485, y0 - 152, "≡", 22, MUTED, "middle", 700) + ch)
    steps = [
        ("Um pórtico plano de três andares", "Vigas (lajes) rígidas concentram as massas m_1, m_2, m_3; colunas sem massa e inextensíveis."),
        ("Três graus de liberdade", "Com as vigas rígidas, cada andar só se desloca lateralmente: u_1, u_2, u_3."),
        ("Rigidez de cada andar", "As colunas de um andar trabalham em paralelo: k_i = Σ 12EI/h³ (colunas biengastadas)."),
        ("O modelo de vários graus de liberdade", "Massas em série ligadas por molas: cada mola k_i liga o andar i ao andar de baixo."),
    ]
    stepper_page(ANIM / "portico.html", "Do pórtico ao modelo de 3 graus de liberdade", "0 0 1000 420", ARROW + body, steps,
                 "Pórtico plano de três andares idealizado como edifício de cisalhamento e transformado em massas e molas em série", generator=GEN)


def assembly():
    x0, y0 = 70, 360
    cells = {}
    gx, gy, cw, chh = 480, 140, 150, 62

    def matrix(entries, hl=()):
        out = (f'<path d="M{gx + 8} {gy - 10} H{gx} V{gy + 3 * chh + 10} H{gx + 8}" fill="none" stroke="{INK}" stroke-width="2.5"/>'
               f'<path d="M{gx + 3 * cw - 8} {gy - 10} H{gx + 3 * cw} V{gy + 3 * chh + 10} H{gx + 3 * cw - 8}" fill="none" stroke="{INK}" stroke-width="2.5"/>'
               + text(gx - 18, gy + 1.5 * chh + 7, "K =", 22, INK, "end", 800))
        for i in range(3):
            for j in range(3):
                cx, cy = gx + j * cw + cw / 2, gy + i * chh + chh / 2
                if (i, j) in hl:
                    out += f'<rect x="{cx - cw / 2 + 6:.1f}" y="{cy - chh / 2 + 6:.1f}" width="{cw - 12}" height="{chh - 12}" rx="6" fill="{AMBER}" fill-opacity="0.18"/>'
                out += text(cx, cy + 7, entries.get((i, j), "0"), 20, INK, "middle", 600)
        return out

    def highlight_story(i):
        yb, yt = y0 - i * 80, y0 - (i + 1) * 80
        return f'<rect x="{x0 - 30}" y="{yt}" width="210" height="{yb - yt}" fill="{AMBER}" fill-opacity="0.16"/>'

    base = building(x0, y0, np.zeros(3), labels=True) + "".join(text(x0 - 14, y0 - i * 80 - 34, f"k_{i + 1}", 16, BLUE, "end", 800) for i in range(3))
    body = step(1, base) + step(1, matrix({}), until=1)
    e = {}
    stages = [
        (0, {(0, 0): "k_1"}, [(0, 0)]),
        (1, {(0, 0): "k_1 + k_2", (0, 1): "−k_2", (1, 0): "−k_2", (1, 1): "k_2"}, [(0, 0), (0, 1), (1, 0), (1, 1)]),
        (2, {(1, 1): "k_2 + k_3", (1, 2): "−k_3", (2, 1): "−k_3", (2, 2): "k_3"}, [(1, 1), (1, 2), (2, 1), (2, 2)]),
    ]
    for k, (i, add, hl) in enumerate(stages):
        e = {**e, **add}
        body += step(k + 2, highlight_story(i) + matrix(dict(e), hl), until=k + 2 if k < 2 else None)
    body += step(5, text(gx + 1.5 * cw, gy + 3 * chh + 50, "simétrica, banda tridiagonal", 16, PURPLE, "middle", 700))
    steps = [
        ("Matriz de rigidez", "k_ij = força no andar i quando só o andar j se desloca de 1. K é montada andar por andar."),
        ("Andar 1", "A mola k_1 liga o andar 1 à base (fixa): contribui só com k_1 na posição (1,1)."),
        ("Andar 2", "A mola k_2 liga os andares 1 e 2: contribui com [k_2 −k_2; −k_2 k_2] nas linhas e colunas 1 e 2."),
        ("Andar 3", "A mola k_3 liga os andares 2 e 3: mesma contribuição nas linhas e colunas 2 e 3."),
        ("Resultado", "K é simétrica (k_ij = k_ji) e só acopla andares vizinhos. A massa, concentrada nas lajes, dá M diagonal."),
    ]
    stepper_page(ANIM / "montagem.html", "Montagem da matriz de rigidez", "0 0 1000 420", body, steps,
                 "Montagem da matriz de rigidez do edifício de cisalhamento andar por andar", generator=GEN)


def modes_animation():
    body = ""
    xs = [80, 400, 720]
    for i in range(3):
        sh = PHI[:, i] / np.abs(PHI[:, i]).max()
        osc = animated_building(xs[i], 360, sh, 46, f"{2.4 / W[i] * W[0]:.2f}", col=MODE_COL[i])
        info = (text(xs[i] + 75, 50, f"Modo {i + 1}", 20, MODE_COL[i], "middle", 800)
                + text(xs[i] + 75, 76, f"ω_{i + 1} = {br(W[i], 3)} √(k/m)", 15, INK, "middle", 700)
                + text(xs[i] + 75, 400, "φ = (" + "; ".join(br(v, 2) for v in sh) + ")", 14, MUTED, "middle", 600))
        body += step(i + 1, osc + info)
    steps = [
        ("Modo 1 (fundamental)", "Todos os andares se movem no mesmo sentido, com amplitude crescente para cima. É o modo de menor frequência."),
        ("Modo 2", "Um ponto de inflexão: os andares de baixo e de cima se movem em sentidos opostos. Frequência ≈ 2,8 ω_1."),
        ("Modo 3", "Dois pontos de inflexão, andares alternando de sentido. Frequência ≈ 4,0 ω_1."),
    ]
    stepper_page(ANIM / "modos.html", "Modos naturais de vibração", "0 0 1000 420", body, steps,
                 "Os três modos naturais de vibração do pórtico de três andares, oscilando", interval=4200, generator=GEN)


def superposition_animation():
    """Free vibration from an initial deformed shape: top-floor response as the
    sum of the modal contributions (ξ = 0,03 in every mode)."""
    xi = 0.03
    u0 = np.array([0.35, 0.7, 1.0])          # e.g. shape under a lateral load
    q0 = PHI.T @ M @ u0                       # modal initial conditions
    T1 = 2 * PI / W[0]
    t = np.linspace(0, 3 * T1, 2500)
    contrib = []
    for i in range(3):
        wa = W[i] * math.sqrt(1 - xi ** 2)
        qi = q0[i] * np.exp(-xi * W[i] * t) * (np.cos(wa * t) + xi / math.sqrt(1 - xi ** 2) * np.sin(wa * t))
        contrib.append(PHI[2, i] * qi)
    ax = Axes(90, 60, 820, 280, xlim=(0, 3 * T1), ylim=(-1.15, 1.6))
    body = step(1, zero_axes(ax, "t / T_1", "u_3(t) / u_3(0)", xticks=[T1, 2 * T1, 3 * T1], yticks=[-1, 1])
                .replace(f">{T1:g}<", ">1<").replace(f">{2 * T1:g}<", ">2<").replace(f">{3 * T1:g}<", ">3<"))
    for i in range(3):
        body += step(i + 2, curve(ax, t, contrib[i], MODE_COL[i], 2.4, None, D)
                     + text(ax.l + 170 + 210 * i, ax.t - 22, f"modo {i + 1}: φ_(3{i + 1}) ũ_{i + 1}(t)", 15, MODE_COL[i], weight=800))
    body += step(5, curve(ax, t, sum(contrib), INK, 3.6, None, D) + text(ax.l + ax.w, ax.t + 6, "soma = u_3(t)", 16, INK, "end", 800))
    shares = ", ".join(f"{100 * abs(PHI[2, i] * q0[i]) / sum(abs(PHI[2, j] * q0[j]) for j in range(3)):.0f}%" for i in range(3))
    steps = [
        ("Vibração livre a partir de uma deformada", "Condição inicial u(0) = (0,35; 0,70; 1,00) u_3(0) e velocidade nula; ξ = 0,03 em todos os modos."),
        ("Modo 1", "Cada coordenada modal ũ_j(t) é a resposta de um oscilador de 1 grau de liberdade (Parte 3 da apresentação anterior)."),
        ("Modo 2", "Frequência maior e contribuição bem menor: a deformada inicial se parece pouco com o modo 2."),
        ("Modo 3", "Contribuição muito pequena e decaimento mais rápido (mesmo ξ, ω maior)."),
        ("Superposição", f"u_3(t) = Σ φ_(3j) ũ_j(t). Participação inicial no topo: {shares} — poucos modos bastam."),
    ]
    stepper_page(ANIM / "superposicao.html", "Superposição modal", "0 0 1000 400", body, steps,
                 "Resposta do último andar como soma das contribuições dos três modos", generator=GEN)


def rayleigh_figure():
    xi = 0.05
    w1, w3 = W[0], W[2]
    A = np.array([[1 / (2 * w1), w1 / 2], [1 / (2 * w3), w3 / 2]])
    a0, a1 = np.linalg.solve(A, [xi, xi])
    w = np.linspace(0.12, 2.2, 600)
    ax = Axes(90, 50, 820, 290, xlim=(0, 2.2), ylim=(0, 0.20))
    base = ax.frame("ω √(m/k)", "ξ", lowhigh=False) + ax.ticks([0, 0.5, 1, 1.5, 2], [0, 0.05, 0.1, 0.15], "{:g}", "{:.2f}")
    for j in range(3):
        base += vline(ax, W[j], MODE_COL[j], "3 4", 1.2) + text(ax.px(W[j], 0)[0], ax.t - 8, f"ω_{j + 1}", 14, MODE_COL[j], "middle", 800)
    clip = f'<defs><clipPath id="cl"><rect x="{ax.l}" y="{ax.t}" width="{ax.w}" height="{ax.h}"/></clipPath></defs>'
    body = clip + step(1, base)
    cl = 'clip-path="url(#cl)"'
    body += step(2, hline(ax, xi, INK) + text(ax.l + ax.w, ax.t + 100, "- - - ξ desejado = 0,05 nos modos 1 e 3", 14, INK, "end", 700, extra='paint-order="stroke" stroke="#fff" stroke-width="5"')
                 + "".join(f'<circle cx="{ax.px(W[j], xi)[0]:.1f}" cy="{ax.px(0, xi)[1]:.1f}" r="7" fill="none" stroke="{MODE_COL[j]}" stroke-width="2.5"/>' for j in (0, 2)))
    body += step(3, curve(ax, w, a0 / (2 * w), AMBER, 2.6, "8 5", f"{D} {cl}") + text(ax.l + ax.w - 4, ax.t + 30, "α/(2ω): parcela de M, amortece os modos baixos", 15, AMBER, "end", 700, extra='paint-order="stroke" stroke="#fff" stroke-width="5"'))
    body += step(4, curve(ax, w, a1 * w / 2, TEAL, 2.6, "3 4", D) + text(ax.l + ax.w, ax.t + 50, "βω/2: parcela de K, amortece os modos altos", 15, TEAL, "end", 700, extra='paint-order="stroke" stroke="#fff" stroke-width="5"'))
    body += step(5, curve(ax, w, a0 / (2 * w) + a1 * w / 2, BLUE, 3.6, None, f"{D} {cl}") + text(ax.l + ax.w, ax.t + 70, "ξ(ω) = α/(2ω) + βω/2", 15, BLUE, "end", 800, extra='paint-order="stroke" stroke="#fff" stroke-width="5"'))
    pts = ""
    for j in range(3):
        xj = a0 / (2 * W[j]) + a1 * W[j] / 2
        x, y = ax.px(W[j], xj)
        pts += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{MODE_COL[j]}" stroke="#fff" stroke-width="2"/>' + text(x + 10, y - 12, f"ξ_{j + 1} = {br(xj, 3)}", 14, MODE_COL[j], weight=800, extra='paint-order="stroke" stroke="#fff" stroke-width="5"')
    body += step(6, pts)
    steps = [
        ("ξ em função da frequência", "Com C = αM + βK, cada modo tem ξ_j = α/(2ω_j) + βω_j/2. Pórtico de 3 andares: ω_1, ω_2, ω_3."),
        ("Duas condições", "Fixa-se ξ = 0,05 no 1º e no 3º modo: duas equações para α e β."),
        ("Parcela de massa", "α/(2ω) decresce com a frequência: o termo αM amortece sobretudo os modos baixos."),
        ("Parcela de rigidez", "βω/2 cresce com a frequência: o termo βK amortece sobretudo os modos altos."),
        ("A soma", "A curva total passa exatamente pelos dois valores fixados."),
        ("Os três modos", "Entre os modos fixados, ξ fica menor (ξ_2 &lt; 0,05); acima deles, cresceria. Por isso fixa-se ξ no 1º e no mais alto modo relevante."),
    ]
    stepper_page(ANIM / "rayleigh.html", "Amortecimento de Rayleigh", "0 0 1000 400", body, steps,
                 "Razão de amortecimento de Rayleigh em função da frequência: parcela de massa, parcela de rigidez, soma e valores nos três modos", generator=GEN)
    return a0, a1

def frequency_response_animation():
    """Amplitude of the top floor under f_o cos(ωt) at the top, built mode by mode."""
    xi = 0.05
    w = np.linspace(0.02, 2.2, 1500)
    H = [PHI[2, j] ** 2 / (W[j] ** 2 - w ** 2 + 2j * xi * W[j] * w) for j in range(3)]
    ax = Axes(90, 60, 820, 280, xlim=(0, 2.2), ylim=(-1.6, 1.75))   # y = log10(|d_3| k / f_o)
    lg = lambda v: np.log10(np.maximum(np.abs(v), 1e-3))
    base = ax.frame("ω √(m/k)", "|u_3| k / f_o", lowhigh=False) + ax.ticks([0, 0.5, 1, 1.5, 2], [])
    for v, lab in [(-1, "0,1"), (0, "1"), (1, "10")]:
        _, y = ax.px(0, v)
        base += f'<line x1="{ax.l - 5}" y1="{y:.1f}" x2="{ax.l + ax.w}" y2="{y:.1f}" stroke="{GRID}"/>' + text(ax.l - 9, y + 4, lab, 12, MUTED, "end")
    for j in range(3):
        base += vline(ax, W[j], MODE_COL[j], "3 4", 1.2) + text(ax.px(W[j], 0)[0], ax.t - 8, f"ω_{j + 1}", 14, MODE_COL[j], "middle", 800)
    body = step(1, base)
    for j in range(3):
        body += step(j + 2, curve(ax, w, lg(H[j]), MODE_COL[j], 2.4, "7 5", D))
    tot = H[0] + H[1] + H[2]
    body += step(5, curve(ax, w, lg(tot), INK, 3.5, None, D) + text(ax.l + ax.w, ax.t + 16, "soma dos modos", 15, INK, "end", 800))
    _, y0 = ax.px(0, math.log10(3))
    body += step(6, f'<circle cx="{ax.l}" cy="{y0:.1f}" r="6" fill="{INK}"/>' + text(ax.l, ax.t + ax.h + 54, "• em ω → 0: deslocamento estático 3 f_o/k", 14, INK, weight=700))
    steps = [
        ("Força harmônica no topo", "f = f_o cos(ωt) no 3º andar, ξ = 0,05 em todos os modos. Amplitude do topo em regime permanente, em escala logarítmica."),
        ("Contribuição do modo 1", "φ_31² / (ω_1² − ω² + 2iξω_1ω): um oscilador de 1 grau de liberdade com pico em ω_1."),
        ("Contribuição do modo 2", "Pico em ω_2, bem menor: o fator de participação φ_32 f_o e a rigidez modal ω_2² são diferentes."),
        ("Contribuição do modo 3", "Pico em ω_3, ainda menor."),
        ("Resposta total", "A soma das contribuições modais: três ressonâncias, uma em cada frequência natural."),
        ("Limite estático", "Para ω → 0 a soma recupera K⁻¹f_o: u_3 = 3 f_o/k (as três molas em série)."),
    ]
    stepper_page(ANIM / "resposta-frequencia.html", "Resposta em frequência por superposição modal", "0 0 1000 400", body, steps,
                 "Amplitude do último andar sob força harmônica no topo em função da frequência, como soma das contribuições modais", generator=GEN)


def equilibrium_animation():
    """Newton's second law floor by floor, building each row of M ü + K u = f."""
    yc, mw = 95, 64
    wall = 160
    lefts = [300, 500, 700]
    top = f'<rect x="{wall - 14}" y="{yc - 45}" width="14" height="90" fill="#c9ced8"/>'
    prev = wall
    for i in range(3):
        b = lefts[i]
        top += f'<path d="{spring_h(prev, b, yc)}" fill="none" stroke="{BLUE}" stroke-width="2.4"/>'
        top += text((prev + b) / 2, yc - 22, f"k_{i + 1}", 16, BLUE, "middle", 800)
        top += (f'<rect id="m{i}" x="{b}" y="{yc - 30}" width="{mw}" height="60" rx="5" fill="{PURPLE}" fill-opacity="0.15" stroke="{PURPLE}" stroke-width="2.2"/>'
                + text(b + mw / 2, yc + 6, f"m_{i + 1}", 17, PURPLE, "middle", 800)
                + f'<path d="M{b + 14} {yc - 46} H{b + 52}" stroke="{INK}" stroke-width="2" marker-end="url(#ar)"/>'
                + text(b + 32, yc - 54, f"u_{i + 1}", 15, INK, "middle", 700)
                + f'<path d="M{b + mw / 2} {yc + 40} V{yc + 66}" stroke="{RED}" stroke-width="0"/>')
        prev = b + mw
    top += f'<line x1="{wall}" y1="{yc + 34}" x2="{lefts[2] + mw + 30}" y2="{yc + 34}" stroke="{AXIS}" stroke-width="2"/>'
    for i in range(3):
        top += (f'<path d="M{lefts[i] + mw + 4} {yc} H{lefts[i] + mw + 2}" stroke="none"/>')
    body = step(1, top)

    # free-body diagram area
    cx, cy = 500, 225

    def fbd(i):
        left_lab = "k_1 u_1" if i == 0 else f"k_{i + 1} (u_{i + 1} − u_{i})"
        right_lab = None if i == 2 else f"k_{i + 2} (u_{i + 2} − u_{i + 1})"
        hl = (f'<rect x="{lefts[i] - 10}" y="{yc - 70}" width="{mw + 20}" height="112" rx="8" fill="{AMBER}" fill-opacity="0.18"/>'
              + f'<path d="M{lefts[i] + mw / 2} {yc + 44} L{cx} {cy - 44}" stroke="{AMBER}" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#ar)"/>')
        g = (f'<rect x="{cx - 36}" y="{cy - 30}" width="72" height="60" rx="5" fill="{PURPLE}" fill-opacity="0.15" stroke="{PURPLE}" stroke-width="2.2"/>'
             + text(cx, cy + 6, f"m_{i + 1}", 17, PURPLE, "middle", 800)
             + f'<path d="M{cx - 38} {cy - 10} H{cx - 150}" stroke="{BLUE}" stroke-width="3" marker-end="url(#ar)"/>'
             + text(cx - 156, cy - 4, left_lab, 16, BLUE, "end", 800)
             + f'<path d="M{cx - 14} {cy - 34} V{cy - 34} M{cx - 18} {cy + 46} H{cx + 40}" stroke="{RED}" stroke-width="3" marker-end="url(#ar)"/>'
             + text(cx + 46, cy + 52, f"f_{i + 1}(t)", 16, RED, "start", 800))
        if right_lab:
            g += (f'<path d="M{cx + 38} {cy - 10} H{cx + 150}" stroke="{TEAL}" stroke-width="3" marker-end="url(#ar)"/>'
                  + text(cx + 156, cy - 4, right_lab, 16, TEAL, "start", 800))
        return hl + g

    rows = [
        "m_1 ü_1 + (k_1 + k_2) u_1 − k_2 u_2 = f_1(t)",
        "m_2 ü_2 − k_2 u_1 + (k_2 + k_3) u_2 − k_3 u_3 = f_2(t)",
        "m_3 ü_3 − k_3 u_2 + k_3 u_3 = f_3(t)",
    ]
    newton = [
        "m_1 ü_1 = f_1 − k_1 u_1 + k_2 (u_2 − u_1)",
        "m_2 ü_2 = f_2 − k_2 (u_2 − u_1) + k_3 (u_3 − u_2)",
        "m_3 ü_3 = f_3 − k_3 (u_3 − u_2)",
    ]
    for i in range(3):
        y = 336 + 26 * i
        cur = (fbd(i)
               + text(500, 312, "Σ F = m ü:   " + newton[i], 16, INK, "middle", 700))
        body += step(i + 2, cur, until=i + 2)
        body += step(i + 2, text(500, y + 20, rows[i], 17, [BLUE, AMBER, RED][i], "middle", 800))
    body += step(5, f'<rect x="250" y="{cx - 470 + 90}" width="0" height="0"/>'
                 + text(500, 250, "M ü + K u = f(t)", 26, INK, "middle", 800)
                 + text(500, 282, "M = diag(m_1, m_2, m_3)   ·   K tridiagonal (montada no slide seguinte)", 15, MUTED, "middle", 600))
    steps = [
        ("O modelo", "Três massas ligadas por molas. Cada mola k_i liga o andar i ao andar de baixo (k_1 liga o 1º andar à base)."),
        ("Andar 1", "A mola k_1 se alonga u_1 e puxa a massa para trás; a mola k_2 se alonga u_2 − u_1 e puxa para frente. Isolando os termos em u: 1ª linha."),
        ("Andar 2", "Mola de baixo: k_2 (u_2 − u_1) para trás. Mola de cima: k_3 (u_3 − u_2) para frente. 2ª linha: u_1, u_2 e u_3 aparecem juntos."),
        ("Andar 3", "Só há a mola de baixo, k_3 (u_3 − u_2), puxando para trás. 3ª linha."),
        ("Forma matricial", "As três linhas formam M ü + K u = f(t). As equações estão acopladas pelos termos −k_i fora da diagonal."),
    ]
    stepper_page(ANIM / "equilibrio.html", "Equilíbrio de cada andar", "0 0 1000 420", ARROW + body, steps,
                 "Diagrama de corpo livre de cada andar e a linha correspondente da equação de movimento", interval=4200, generator=GEN)


if __name__ == "__main__":
    frame_to_model()
    equilibrium_animation()
    assembly()
    modes_animation()
    superposition_animation()
    rayleigh_figure()
    frequency_response_animation()
    print("ω/√(k/m) =", np.round(W, 4), "\nΦ =", np.round(PHI, 4))
