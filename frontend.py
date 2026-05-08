from __future__ import annotations
import json
import re
from typing import Any, Dict, List, Set, Tuple, Iterator

import streamlit as st
import streamlit.components.v1 as components

# ── Backend import ─────────────────────────────────────────────────────────────
from backend import app          # CRAG compiled workflow


# ═════════════════════════════════════════════════════════════════════════════
# CRAG graph topology
# ═════════════════════════════════════════════════════════════════════════════
CRAG_NODES: List[str] = [
    "__start__", "retrieve", "eval_each_doc",
    "query_rewrite", "web_search",
    "refine", "generate", "__end__",
]
CRAG_EDGES: List[Tuple[str, str]] = [
    ("__start__",     "retrieve"),
    ("retrieve",      "eval_each_doc"),
    ("eval_each_doc", "refine"),           # CORRECT path
    ("eval_each_doc", "query_rewrite"),    # INCORRECT / AMBIGUOUS
    ("query_rewrite", "web_search"),
    ("web_search",    "refine"),
    ("refine",        "generate"),
    ("generate",      "__end__"),
]

# ── Fixed pixel positions inside a 390 × 750 canvas ──────────────────────────
_POS: Dict[str, Tuple[int, int]] = {
    "__start__":     (195, 46),
    "retrieve":      (195, 130),
    "eval_each_doc": (195, 228),
    "query_rewrite": (318, 358),
    "web_search":    (318, 464),
    "refine":        (195, 568),
    "generate":      (195, 642),
    "__end__":       (195, 712),
}
_NW: Dict[str, int] = {       # node widths
    "__start__": 112, "retrieve": 112, "eval_each_doc": 162,
    "query_rewrite": 150, "web_search": 124,
    "refine": 104, "generate": 112, "__end__": 104,
}
_NH = 38   # node height (px)

# Pre-computed SVG path strings (from bottom-centre of src → top-centre of dst)
_PATHS: Dict[Tuple[str, str], str] = {
    ("__start__",     "retrieve"):      "M 195 65 L 195 111",
    ("retrieve",      "eval_each_doc"): "M 195 149 L 195 209",
    ("eval_each_doc", "refine"):        "M 195 247 C 60 390 60 450 195 549",
    ("eval_each_doc", "query_rewrite"): "M 195 247 C 268 295 292 322 318 339",
    ("query_rewrite", "web_search"):    "M 318 377 L 318 445",
    ("web_search",    "refine"):        "M 318 483 C 318 528 258 542 195 549",
    ("refine",        "generate"):      "M 195 587 L 195 623",
    ("generate",      "__end__"):       "M 195 661 L 195 693",
}


# ═════════════════════════════════════════════════════════════════════════════
# 3-D holographic graph HTML builder
# ═════════════════════════════════════════════════════════════════════════════
def _node_palette(node: str, visited: Set[str], current: str, done: bool):
    """Returns (fill, border, font_color, box_shadow)."""
    if done and node == "__end__":
        return "#00200F", "#00FF88", "#00FF88", \
               "0 0 16px #00FF88,0 0 32px #00FF8866,3px 3px 0 #020508"
    if node == current:
        return "#1C0040", "#FF006E", "#FF99CC", \
               "0 0 20px #FF006E,0 0 44px #FF006EAA,3px 3px 0 #020508"
    if node in visited:
        return "#001C3A", "#00B4D8", "#00E5FF", \
               "0 0 10px #00B4D855,3px 3px 0 #020508"
    return "#0C0C22", "#1C1C50", "#383872", "3px 3px 0 #020508"


def build_crag_graph_html(
    visited:   Set[str]              = None,
    current:   str                   = None,
    traversed: Set[Tuple[str, str]]  = None,
    done:      bool                  = False,
) -> str:
    visited   = visited   or set()
    traversed = traversed or set()

    # ── arrowhead markers ─────────────────────────────────────────────────────
    def _marker_col(edge: Tuple[str, str]) -> str:
        s, d = edge
        if edge in traversed:
            return "#00FF88" if (s == "eval_each_doc" and d == "refine") else "#00E5FF"
        if s == "eval_each_doc" and d == "refine":    return "#00FF8860"
        if s == "eval_each_doc" and d == "query_rewrite": return "#FF6B6B60"
        return "#2A2A6060"

    markers = "".join(
        f'<marker id="a_{s}_{d}" markerWidth="7" markerHeight="7" '
        f'refX="5" refY="3.5" orient="auto">'
        f'<path d="M0 0 L7 3.5 L0 7z" fill="{_marker_col((s,d))}"/>'
        f'</marker>'
        for s, d in CRAG_EDGES
    )

    # ── edges ─────────────────────────────────────────────────────────────────
    edges_svg = ""
    for s, d in CRAG_EDGES:
        trav    = (s, d) in traversed
        correct = s == "eval_each_doc" and d == "refine"
        wrong   = s == "eval_each_doc" and d == "query_rewrite"

        if trav:
            col, sw, op, dash = ("#00FF88" if correct else "#00E5FF"), 2.6, 1.0, "none"
        elif correct:
            col, sw, op, dash = "#00FF8860", 1.6, 0.85, "8,5"
        elif wrong:
            col, sw, op, dash = "#FF6B6B60", 1.6, 0.85, "8,5"
        else:
            col, sw, op, dash = "#1A1A52", 1.4, 0.8, "none"

        da = f'stroke-dasharray="{dash}"' if dash != "none" else ""

        # Flowing animation on traversed edges
        flow = ""
        if trav:
            flow_col = "#00FF88AA" if correct else "#00E5FFAA"
            flow = (
                f'<path d="{_PATHS[(s,d)]}" stroke="{flow_col}" stroke-width="4" '
                f'fill="none" opacity="0.6" stroke-dasharray="12 60" '
                f'style="animation:flow 1.4s linear infinite;"/>'
            )

        edges_svg += (
            f'<path d="{_PATHS[(s,d)]}" stroke="{col}" stroke-width="{sw}" '
            f'fill="none" opacity="{op}" {da} '
            f'marker-end="url(#a_{s}_{d})"/>\n'
            + flow
        )

        # CORRECT / INCORRECT labels
        if s == "eval_each_doc":
            lbl = "CORRECT" if d == "refine" else "INCORRECT"
            lc  = "#00FF88" if d == "refine" else "#FF6B6B"
            lx, ly = (44, 385) if d == "refine" else (262, 305)
            edges_svg += (
                f'<text x="{lx}" y="{ly}" fill="{lc}" opacity="0.9" '
                f'font-size="8" font-family="Courier New,monospace" '
            f'font-weight="bold" text-anchor="middle">{lbl}</text>\n'
        )

    # ── background grid (depth cue) ───────────────────────────────────────────
    grid = "".join(
        f'<line x1="0" y1="{i*50}" x2="390" y2="{i*50}" '
        f'stroke="#12124A" stroke-width="0.8"/>'
        for i in range(16)
    ) + "".join(
        f'<line x1="{i*50}" y1="0" x2="{i*50}" y2="750" '
        f'stroke="#12124A" stroke-width="0.8"/>'
        for i in range(8)
    )

    # ── corner accent lines ───────────────────────────────────────────────────
    accents = (
        '<line x1="0" y1="0" x2="30" y2="0" stroke="#00E5FF" stroke-width="2"/>'
        '<line x1="0" y1="0" x2="0" y2="30" stroke="#00E5FF" stroke-width="2"/>'
        '<line x1="390" y1="0" x2="360" y2="0" stroke="#FF006E" stroke-width="2"/>'
        '<line x1="390" y1="0" x2="390" y2="30" stroke="#FF006E" stroke-width="2"/>'
        '<line x1="0" y1="750" x2="30" y2="750" stroke="#00E5FF" stroke-width="2"/>'
        '<line x1="0" y1="750" x2="0" y2="720" stroke="#00E5FF" stroke-width="2"/>'
        '<line x1="390" y1="750" x2="360" y2="750" stroke="#FF006E" stroke-width="2"/>'
        '<line x1="390" y1="750" x2="390" y2="720" stroke="#FF006E" stroke-width="2"/>'
    )

    # ── node divs ─────────────────────────────────────────────────────────────
    nodes_html = ""
    for n in CRAG_NODES:
        cx, cy = _POS[n]
        w  = _NW[n]
        lf = cx - w // 2
        tp = cy - _NH // 2
        fill, border, fc, shadow = _node_palette(n, visited, current, done)
        anim = "animation:pulse 0.85s ease-in-out infinite alternate;" if n == current else ""

        # 3-D depth: extruded bottom/right shadow layers
        nodes_html += (
            f'<div style="position:absolute;left:{lf}px;top:{tp}px;'
            f'width:{w}px;height:{_NH}px;'
            f'background:{fill};border:1.5px solid {border};border-radius:7px;'
            f'box-shadow:{shadow};'
            f'display:flex;align-items:center;justify-content:center;'
            f'z-index:10;{anim}">'
            f'<span style="color:{fc};font-family:\'Courier New\',monospace;'
            f'font-size:12.5px;font-weight:800;letter-spacing:0.6px;'
            f'text-shadow:0 0 10px {border};">'
            f'{n}</span></div>\n'
        )

    # ── assemble full HTML ────────────────────────────────────────────────────
    return f"""
<style>
@keyframes pulse {{
  from {{ box-shadow: 0 0 20px #FF006E, 0 0 44px #FF006EAA, 3px 3px 0 #020508; }}
  to   {{ box-shadow: 0 0 36px #FF006E, 0 0 72px #FF006ECC, 3px 3px 0 #020508; }}
}}
@keyframes flow {{
  from {{ stroke-dashoffset: 0; }}
  to   {{ stroke-dashoffset: -72; }}
}}
</style>
<div style="perspective:1200px;perspective-origin:50% -20%;
            width:480px;margin:0 auto;padding-bottom:12px;
            transform: scale(1.15); transform-origin: top center;">
  <div style="
    position:relative;width:390px;height:750px;
    transform:rotateX(6deg);transform-style:preserve-3d;
    background:linear-gradient(168deg,#07071E 0%,#0B0B2E 55%,#06060F 100%);
    border-radius:18px;
    border:1px solid #1A1A58;
    box-shadow:0 50px 100px #00000099,
               inset 0 0 80px #00000044,
               0 0 0 1px #0D0D38;
    overflow:hidden;
  ">
    <!-- grid -->
    <svg style="position:absolute;top:0;left:0;width:100%;height:100%;z-index:0;">
      {grid}
    </svg>
    <!-- edges + accents -->
    <svg style="position:absolute;top:0;left:0;
                width:390px;height:750px;z-index:1;overflow:visible;">
      <defs>{markers}</defs>
      {edges_svg}
      {accents}
    </svg>
    <!-- nodes -->
    {nodes_html}
  </div>
</div>
"""


# ═════════════════════════════════════════════════════════════════════════════
# Streaming helpers (identical pattern to reference)
# ═════════════════════════════════════════════════════════════════════════════
def try_stream(graph_app, inputs: Dict[str, Any]) -> Iterator[Tuple[str, Any]]:
    try:
        for step in graph_app.stream(inputs, stream_mode="updates"):
            yield ("updates", step)
        out = graph_app.invoke(inputs)
        yield ("final", out)
        return
    except Exception:
        pass
    try:
        for step in graph_app.stream(inputs, stream_mode="values"):
            yield ("values", step)
        out = graph_app.invoke(inputs)
        yield ("final", out)
        return
    except Exception:
        pass
    out = graph_app.invoke(inputs)
    yield ("final", out)


def extract_state(cur: Dict[str, Any], payload: Any) -> Dict[str, Any]:
    if isinstance(payload, dict):
        if len(payload) == 1 and isinstance(next(iter(payload.values())), dict):
            cur.update(next(iter(payload.values())))
        else:
            cur.update(payload)
    return cur


# ═════════════════════════════════════════════════════════════════════════════
# Page config
# ═════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="CRAG — Corrective RAG",
    layout="wide",
    page_icon="⚡",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

/* ── page background ─────────────────────────────────────── */
.stApp { background:#07071E; }
html, body, [class*="css"] { font-family:'Space Grotesk',sans-serif; color:#C8C8F0; font-size: 1.1rem; }

/* ── hide sidebar toggle ─────────────────────────────────── */
[data-testid="collapsedControl"] { display:none !important; }

/* ── text inputs ─────────────────────────────────────────── */
.stTextInput > div > div > input {
    background:#0D0D2A !important;
    border:2px solid #2A2A70 !important;
    border-radius:12px !important;
    color:#E0E0FF !important;
    font-family:'Space Mono',monospace !important;
    font-size:1.1rem !important;
    padding:0.9rem 1.2rem !important;
    transition:border-color .2s,box-shadow .2s;
}
.stTextInput > div > div > input:focus {
    border-color:#00E5FF !important;
    box-shadow:0 0 0 4px #00E5FF22 !important;
}

/* ── buttons ─────────────────────────────────────────────── */
.stButton > button {
    background:linear-gradient(135deg,#00B4D8,#0077B6) !important;
    color:#000 !important; font-weight:800 !important;
    border:none !important; border-radius:12px !important;
    padding:0.8rem 1.8rem !important; font-size:1.15rem !important;
    letter-spacing:0.05em !important;
    box-shadow:0 0 25px #00B4D855 !important;
    transition:box-shadow .2s,transform .1s !important;
    height: auto !important;
}
.stButton > button:hover {
    box-shadow:0 0 45px #00B4D888 !important;
    transform:translateY(-2px) !important;
}

/* ── tabs ────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background:#0D0D2A; border-radius:12px; padding:6px;
    border:1px solid #1A1A50; gap:8px;
}
.stTabs [data-baseweb="tab"] {
    font-family:'Space Grotesk',sans-serif; font-weight:600;
    color:#6060AA; border-radius:8px; padding:0.6rem 1.4rem;
    font-size:1.05rem;
}
.stTabs [aria-selected="true"] {
    background:#00B4D825 !important;
    color:#00E5FF !important;
    border:1px solid #00B4D866 !important;
}

/* ── expanders ───────────────────────────────────────────── */
.streamlit-expanderHeader {
    background:#0D0D2A !important; border-radius:10px !important;
    color:#8888CC !important; font-size:1.0rem !important;
    padding: 0.8rem 1rem !important;
}

/* ── metric cards ────────────────────────────────────────── */
[data-testid="stMetric"] {
    background:#0D0D2A; border-radius:12px;
    border:1px solid #1A1A50; padding:1rem 1.2rem;
}
[data-testid="stMetricLabel"] { color:#6060AA !important; font-size:0.85rem !important; text-transform:uppercase; letter-spacing:0.08em; }
[data-testid="stMetricValue"] { color:#00E5FF !important; font-size:1.8rem !important; font-weight:800 !important; }
[data-testid="stMetric"] * { color:#00E5FF !important; }

/* ── dividers ─────────────────────────────────────────────── */
hr { border-color:#1A1A50 !important; }

/* ── info / warning / success ────────────────────────────── */
.stAlert { border-radius:12px !important; font-size: 1.05rem !important; }

/* ── scrollbar ────────────────────────────────────────────── */
::-webkit-scrollbar { width:8px; }
::-webkit-scrollbar-track { background:#07071E; }
::-webkit-scrollbar-thumb { background:#2A2A70; border-radius:4px; }

/* ── code blocks ──────────────────────────────────────────── */
code { background:#0D0D2A !important; color:#00E5FF !important; border-radius:6px !important; font-size: 0.95rem !important; }

/* ── answer card ────────────────────────────────────────── */
.answer-card {
    background: #0D0D2A;
    border: 1px solid #1A1A50;
    border-radius: 14px;
    padding: 1.5rem 1.8rem;
    margin-top: 1rem;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.15rem;
    color: #C8C8F0;
    line-height: 1.8;
}
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# Session state
# ═════════════════════════════════════════════════════════════════════════════
for k, v in [
    ("last_out",       None),
    ("visited",        set()),
    ("traversed",      set()),
    ("current_node",   None),
    ("node_sequence",  []),
    ("run_done",       False),
    ("logs",           []),
    ("running",        False),
]:
    if k not in st.session_state:
        st.session_state[k] = v


# ═════════════════════════════════════════════════════════════════════════════
# Header
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="
  background:linear-gradient(90deg,#07071E 0%,#0E0E35 40%,#0A0A28 70%,#07071E 100%);
  border:2px solid #1A1A58;
  border-radius:18px;
  padding:1.5rem 2.5rem;
  margin-bottom:2rem;
  display:flex; align-items:center; gap:1.5rem;
  box-shadow:0 6px 50px #00000077, inset 0 1px 0 #2A2A6044;
">
  <span style="font-size:2.8rem;">⚡</span>
  <div>
    <div style="font-family:'Space Mono',monospace;font-size:2rem;
                font-weight:800;color:#00E5FF;letter-spacing:0.08em;
                text-shadow:0 0 30px #00E5FF88;">CRAG</div>
    <div style="font-family:'Space Grotesk',sans-serif;font-size:1rem;
                color:#5050A0;letter-spacing:0.15em;text-transform:uppercase;
                margin-top:2px;">
      Corrective Retrieval-Augmented Generation
    </div>
  </div>
  <div style="flex:1;"></div>
  <div style="display:flex;gap:24px;align-items:center;">
    <div style="text-align:center;">
      <div style="font-size:0.8rem;color:#3A3A80;text-transform:uppercase;letter-spacing:0.12em;">Thresholds</div>
      <div style="font-family:'Space Mono',monospace;font-size:1rem;color:#7070C0;">
        ✓ &gt;0.7 &nbsp;|&nbsp; ✗ &lt;0.3
      </div>
    </div>
    <div style="width:2px;height:45px;background:#1A1A58;"></div>
    <div style="text-align:center;">
      <div style="font-size:0.8rem;color:#3A3A80;text-transform:uppercase;letter-spacing:0.12em;">Sources</div>
      <div style="font-family:'Space Mono',monospace;font-size:1rem;color:#7070C0;">PDF + Web</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# Query bar  (no sidebar — full width, horizontal)
# ═════════════════════════════════════════════════════════════════════════════
qcol, bcol = st.columns([6, 1])
with qcol:
    query_input = st.text_input(
        "question",
        placeholder="Ask anything — CRAG will retrieve, evaluate, correct, and answer…",
        label_visibility="collapsed",
    )
with bcol:
    run_btn = st.button("⚡ Analyze", use_container_width=True)

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

# Status strip
status_strip = st.empty()


# ═════════════════════════════════════════════════════════════════════════════
# Main split: [graph 43%] | [results 57%]
# ═════════════════════════════════════════════════════════════════════════════
col_graph, col_results = st.columns([43, 57], gap="large")

# Define placeholders that need to be updated live
with col_graph:
    st.markdown("""
    <div style="font-family:'Space Mono',monospace;font-size:0.85rem;
                color:#2A2A70;letter-spacing:0.15em;text-transform:uppercase;
                margin-bottom:12px;">
      ▸ execution graph
    </div>
    """, unsafe_allow_html=True)
    graph_placeholder = st.empty()
    seq_placeholder = st.empty()

with col_results:
    verdict_placeholder = st.empty()
    answer_placeholder  = st.empty()


# ── Verdict renderer ─────────────────────────────────────────────────────────
def render_verdict(verdict: str | None, reason: str = ""):
    if not verdict:
        verdict_placeholder.markdown(
            "<div style='height:70px;background:#0D0D2A;border-radius:12px;"
            "border:1px solid #1A1A50;display:flex;align-items:center;"
            "justify-content:center;color:#2A2A70;font-size:1rem;"
            "font-family:\"Space Mono\",monospace;letter-spacing:0.15em;'>"
            "VERDICT PENDING</div>",
            unsafe_allow_html=True,
        )
        return
    palette = {
        "CORRECT":   ("#001C0F", "#00FF88", "#00FF88", "✓"),
        "INCORRECT": ("#200005", "#FF006E", "#FF6699", "✗"),
        "AMBIGUOUS": ("#1A1200", "#FFB700", "#FFD060", "~"),
    }
    bg, border, fc, icon = palette.get(verdict, ("#0D0D2A", "#5050A0", "#8080CC", "?"))
    verdict_placeholder.markdown(
        f'<div style="background:{bg};border:2px solid {border};border-radius:14px;'
        f'padding:1rem 1.5rem;display:flex;align-items:center;gap:16px;'
        f'box-shadow:0 0 30px {border}44;">'
        f'<span style="font-size:2.2rem;line-height:1;">{icon}</span>'
        f'<div>'
        f'<div style="font-family:\'Space Mono\',monospace;font-size:1.2rem;'
        f'font-weight:800;color:{fc};letter-spacing:0.1em;">{verdict}</div>'
        f'<div style="font-size:0.9rem;color:{fc}99;margin-top:2px;">{reason}</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


# ── Graph renderer ───────────────────────────────────────────────────────────
def _update_graph(visited, current, traversed, done=False):
    with graph_placeholder:
        components.html(
            build_crag_graph_html(visited=visited, current=current,
                                   traversed=traversed, done=done),
            height=900,
        )

def _update_seq(seq):
    if seq:
        seq_placeholder.markdown(
            "<div style='font-family:\"Space Mono\",monospace;font-size:0.8rem;"
            "color:#2A2A70;margin-top:10px;line-height:1.8;word-break:break-all;'>"
            + " → ".join(seq)
            + "</div>",
            unsafe_allow_html=True,
        )

def _status(msg: str, kind: str = "info"):
    colours = {"info": "#0D0D2A/#1A1A50/#6060A0",
                "ok":   "#001A10/#00FF8844/#00CC66",
                "run":  "#0A0030/#8800FF44/#7744FF"}
    bg, border, fc = colours.get(kind, colours["info"]).split("/")
    status_strip.markdown(
        f'<div style="background:{bg};border:2px solid {border};border-radius:12px;'
        f'padding:0.6rem 1.4rem;margin-bottom:8px;'
        f'font-family:\'Space Mono\',monospace;font-size:1rem;color:{fc};">'
        f'{msg}</div>',
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
# Run Logic (Must be BEFORE rendering tabs to ensure state is fresh)
# ═════════════════════════════════════════════════════════════════════════════
if run_btn:
    if not query_input.strip():
        _status("⚠  Please enter a question first.", "info")
    else:
        # ── reset state ──
        st.session_state.update({
            "last_out": None, "visited": set(), "traversed": set(),
            "current_node": None, "node_sequence": [], "run_done": False, "logs": [],
        })

        visited:   Set[str]             = {"__start__"}
        traversed: Set[Tuple[str, str]] = set()
        seq:       List[str]            = ["__start__"]
        prev       = "__start__"

        _update_graph(visited, "retrieve", traversed)
        _status("⚡  Initialising CRAG pipeline…", "run")
        render_verdict(None)
        answer_placeholder.empty()

        inputs = {"question": query_input.strip()}
        cur_state: Dict[str, Any] = {}

        for kind, payload in try_stream(app, inputs):
            if kind in ("updates", "values"):
                node_name = None
                if (isinstance(payload, dict) and len(payload) == 1
                        and isinstance(next(iter(payload.values())), dict)):
                    node_name = next(iter(payload.keys()))

                if node_name and node_name in CRAG_NODES:
                    visited.add(node_name)
                    seq.append(node_name)
                    if (prev, node_name) in CRAG_EDGES:
                        traversed.add((prev, node_name))
                    prev = node_name

                    _update_graph(visited, node_name, traversed)
                    _update_seq(seq)
                    _status(f"⚙  Running node: <b>{node_name}</b>", "run")

                cur_state = extract_state(cur_state, payload)
                st.session_state["logs"].append(
                    f"[{kind}] {json.dumps(payload, default=str)[:600]}"
                )

            elif kind == "final":
                out = payload
                st.session_state["last_out"] = out

                visited.add("__end__")
                if (prev, "__end__") in CRAG_EDGES:
                    traversed.add((prev, "__end__"))
                seq.append("__end__")

                _update_graph(visited, "__end__", traversed, done=True)
                _update_seq(seq)

                st.session_state.update({
                    "visited": visited, "traversed": traversed,
                    "node_sequence": seq, "current_node": "__end__", "run_done": True,
                })

                verdict = out.get("verdict") or ""
                reason  = out.get("reason") or ""
                render_verdict(verdict, reason)

                _status(f"✓  Done  ·  Verdict: {verdict}", "ok")
                st.session_state["logs"].append("[final] pipeline complete")

                # Final Answer
                answer = out.get("answer") or ""
                answer_placeholder.markdown(
                    f'<div class="answer-card">\n\n{answer}\n\n</div>',
                    unsafe_allow_html=True,
                )


# ═════════════════════════════════════════════════════════════════════════════
# Static Display (Using latest session state)
# ═════════════════════════════════════════════════════════════════════════════

# 1. Initial/Current Graph state
if not run_btn:
    _update_graph(
        st.session_state["visited"],
        st.session_state["current_node"],
        st.session_state["traversed"],
        st.session_state["run_done"]
    )
    _update_seq(st.session_state["node_sequence"])

# 2. Results (Verdict & Answer)
out = st.session_state.get("last_out")
if out and not run_btn: # Already rendered during run_btn loop
    render_verdict(out.get("verdict"), out.get("reason"))
    answer_placeholder.markdown(
        f'<div class="answer-card">\n\n{out.get("answer") or ""}\n\n</div>',
        unsafe_allow_html=True,
    )
elif not out and not run_btn:
    render_verdict(None)

# 3. Tabs (This now always uses the FRESH session_state["last_out"])
with col_results:
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    tab_docs, tab_web, tab_pipe, tab_logs = st.tabs(
        ["📄 PDF Chunks", "🌐 Web Sources", "🔬 Pipeline", "🧾 Logs"]
    )

    with tab_docs:
        if out:
            docs = out.get("docs") or []
            good = out.get("good_docs") or []
            good_set = {d.page_content[:80] for d in good if d.page_content}
            if docs:
                st.markdown(
                    f"<div style='color:#5050A0;font-size:0.9rem;font-family:\"Space Mono\",monospace;"
                    f"margin-bottom:12px;'>{len(docs)} retrieved · {len(good)} passed eval</div>",
                    unsafe_allow_html=True,
                )
                for i, doc in enumerate(docs):
                    if not doc or not doc.page_content:
                        continue
                    is_good = doc.page_content[:80] in good_set
                    badge = (
                        '<span style="background:#00200F;color:#00FF88;border:1.5px solid #00FF8855;'
                        'border-radius:6px;padding:2px 8px;font-size:0.8rem;margin-left:8px;">✓ kept</span>'
                    ) if is_good else (
                        '<span style="background:#200005;color:#FF006E;border:1.5px solid #FF006E55;'
                        'border-radius:6px;padding:2px 8px;font-size:0.8rem;margin-left:8px;">✗ dropped</span>'
                    )
                    with st.expander(f"Chunk {i+1}"):
                        st.markdown(badge, unsafe_allow_html=True)
                        st.write(doc.page_content)
                        if doc.metadata:
                            st.caption(str(doc.metadata))
            else:
                st.info("No PDF chunks retrieved.")
        else:
            st.markdown(
                "<div style='color:#2A2A70;font-size:1rem;padding:1.5rem 0;'>Run a query to see retrieved chunks.</div>",
                unsafe_allow_html=True,
            )

    with tab_web:
        if out:
            web_docs = out.get("web_docs") or []
            wq = out.get("web_query") or ""
            if wq:
                st.markdown(
                    f'<div style="background:#0D0D2A;border:2px solid #1A1A50;border-radius:12px;'
                    f'padding:0.7rem 1.2rem;margin-bottom:12px;font-family:\'Space Mono\',monospace;'
                    f'font-size:0.95rem;color:#7070C0;">'
                    f'🔍 <span style="color:#00E5FF;">{wq}</span></div>',
                    unsafe_allow_html=True,
                )
            if web_docs:
                for i, doc in enumerate(web_docs):
                    url   = doc.metadata.get("url") or ""
                    title = doc.metadata.get("title") or f"Result {i+1}"
                    with st.expander(f"🌐  {title[:60]}"):
                        if url:
                            st.markdown(f"[{url}]({url})")
                        st.write(doc.page_content[:1000] + ("…" if len(doc.page_content) > 1000 else ""))
            elif out.get("verdict") == "CORRECT":
                st.info("Verdict was CORRECT — web search was skipped.")
            else:
                st.warning("No web results returned.")
        else:
            st.markdown(
                "<div style='color:#2A2A70;font-size:1rem;padding:1.5rem 0;'>Run a query to see web results.</div>",
                unsafe_allow_html=True,
            )

    with tab_pipe:
        if out:
            m1, m2, m3 = st.columns(3)
            m1.metric("Verdict",  out.get("verdict") or "—")
            m2.metric("PDF chunks",  len(out.get("docs") or []))
            m3.metric("Kept strips", len(out.get("kept_strips") or []))

            verdict_val = out.get("verdict") or "—"
            reason_val  = out.get("reason") or "—"
            st.markdown(
                f'<div style="background:#0D0D2A;border:2px solid #1A1A50;border-radius:14px;'
                f'padding:1.2rem 1.5rem;margin-top:12px;">'
                f'<div style="font-size:0.85rem;color:#3A3A80;text-transform:uppercase;letter-spacing:0.12em;">Eval reason</div>'
                f'<div style="color:#9090D0;font-size:1.05rem;margin-top:6px;">{reason_val}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            seq = st.session_state.get("node_sequence", [])
            if seq:
                st.markdown(
                    "<div style='margin-top:15px;font-size:0.85rem;color:#3A3A80;"
                    "text-transform:uppercase;letter-spacing:0.12em;'>Execution path</div>",
                    unsafe_allow_html=True,
                )
                path_html = " → ".join(
                    f'<code style="background:#0D0D2A;color:#00E5FF;padding:4px 10px;'
                    f'border-radius:6px;font-size:0.9rem;">{n}</code>'
                    for n in seq
                )
                st.markdown(path_html, unsafe_allow_html=True)

            rc = out.get("refined_context", "")
            if rc:
                with st.expander("Refined context sent to generator"):
                    st.text(rc[:2000] + ("…" if len(rc) > 2000 else ""))
        else:
            st.markdown(
                "<div style='color:#2A2A70;font-size:1rem;padding:1.5rem 0;'>Run a query to see pipeline details.</div>",
                unsafe_allow_html=True,
            )

    with tab_logs:
        logs = st.session_state.get("logs", [])
        if logs:
            st.text_area(
                "log",
                value="\n\n".join(logs[-100:]),
                height=500,
                label_visibility="collapsed",
            )
        else:
            st.markdown(
                "<div style='color:#2A2A70;font-size:1rem;padding:1.5rem 0;'>Logs appear here during a run.</div>",
                unsafe_allow_html=True,
            )
