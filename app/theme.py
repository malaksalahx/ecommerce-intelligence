"""Purple + black visual identity: CSS, Plotly template and small UI helpers."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PURPLE = "#A855F7"
VIOLET = "#7C3AED"
LAVENDER = "#C4B5FD"
MAGENTA = "#D946EF"
INDIGO = "#6366F1"
PINK = "#F472B6"
BLACK = "#07060B"
PANEL = "#140F22"
LINE = "#2A2140"
TEXT = "#EDE9FE"
MUTED = "#A599C7"
GOOD = "#34D399"
WARN = "#FBBF24"
BAD = "#F87171"
SEQ = [PURPLE, MAGENTA, LAVENDER, INDIGO, PINK, VIOLET, "#E9D5FF", "#818CF8", "#F0ABFC", "#4C1D95"]
SCALE = [[0, "#1B1033"], [0.25, "#4C1D95"], [0.5, "#7C3AED"], [0.75, "#C084FC"], [1, "#F5D0FE"]]

_template = go.layout.Template()
_template.layout = go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,15,34,0.55)",
    font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif"),
    colorway=SEQ, colorscale=dict(sequential=SCALE),
    xaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE),
    yaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE),
    legend=dict(bgcolor="rgba(0,0,0,0)"), margin=dict(l=40, r=20, t=60, b=40),
    title=dict(font=dict(size=16)), hoverlabel=dict(bgcolor=PANEL, font_color=TEXT),
)
pio.templates["purple_black"] = _template
pio.templates.default = "purple_black"

CSS = f"""
<style>
.stApp {{ background: radial-gradient(1200px 600px at 10% -10%, #1d1233 0%, {BLACK} 55%); }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #0d0817 0%, #130c24 100%); border-right: 1px solid {LINE}; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
h1 {{ background: linear-gradient(90deg, {LAVENDER}, {PURPLE} 55%, {MAGENTA}); -webkit-background-clip: text;
      -webkit-text-fill-color: transparent; font-weight: 800; }}
.kpi {{ background: linear-gradient(145deg, #1a1230, #0f0a1c); border: 1px solid {LINE}; border-radius: 16px;
        padding: 16px 18px; height: 100%; box-shadow: 0 0 0 1px rgba(168,85,247,.05), 0 8px 24px rgba(0,0,0,.35); }}
.kpi .l {{ color: {MUTED}; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }}
.kpi .v {{ font-size: 1.9rem; font-weight: 800; color: {TEXT}; line-height: 1.15; }}
.kpi .s {{ color: {LAVENDER}; font-size: .82rem; margin-top: 2px; }}
.card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 16px; padding: 18px 20px; }}
.pill {{ display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem; font-weight: 600;
         background: rgba(168,85,247,.16); color: {LAVENDER}; border: 1px solid rgba(168,85,247,.35); margin-right: 6px; }}
.pill.good {{ background: rgba(52,211,153,.12); color: {GOOD}; border-color: rgba(52,211,153,.4); }}
.pill.warn {{ background: rgba(251,191,36,.12); color: {WARN}; border-color: rgba(251,191,36,.4); }}
.pill.bad  {{ background: rgba(248,113,113,.12); color: {BAD}; border-color: rgba(248,113,113,.4); }}
.big {{ font-size: 3rem; font-weight: 800; line-height: 1; background: linear-gradient(90deg,{LAVENDER},{MAGENTA});
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
    background: linear-gradient(90deg, {VIOLET}, {PURPLE}); color: white; border: 0; border-radius: 12px; font-weight: 700; }}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {{ filter: brightness(1.12); box-shadow: 0 0 18px rgba(168,85,247,.45); }}
[data-baseweb="tab-list"] {{ gap: 6px; }}
[data-baseweb="tab"] {{ background: {PANEL}; border-radius: 10px 10px 0 0; padding: 8px 16px; }}
[data-testid="stMetric"] {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 14px; padding: 10px 14px; }}
.stDataFrame {{ border: 1px solid {LINE}; border-radius: 12px; }}
hr {{ border-color: {LINE}; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def kpi(label, value, sub=""):
    st.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def pill(text, kind=""):
    return f'<span class="pill {kind}">{text}</span>'


def style_fig(fig, height=420, title=None):
    fig.update_layout(height=height, template="purple_black")
    if title:
        fig.update_layout(title=title)
    return fig
