"""Look of the Food Explorer: palette, fonts, page CSS, header and a shared Plotly template.

Change the colors here (and in .streamlit/config.toml, which colors the widgets) to restyle the whole app.
"""
import base64

import plotly.graph_objects as go
import plotly.io as pio

INK = "#1F2A2E"        # text
MUTED = "#5E6B70"      # secondary text
PRIMARY = "#2F6B5E"    # verdigris: selected tab, key figures, links
RULE = "#DDE3DF"       # hairlines and grid
WASH = "#F2F5F2"       # sidebar
COLORWAY = ["#2F6B5E", "#34447A", "#B07D2B", "#7A3E5C", "#5E8C9A", "#8A8F3C", "#A4553A", "#4F7A3A"]

SERIF = "Spectral, Georgia, 'Times New Roman', serif"
SANS = "'Source Sans 3', 'Source Sans Pro', 'Helvetica Neue', Arial, sans-serif"
FONTS_URL = ("https://fonts.googleapis.com/css2?family=Spectral:ital,wght@0,400;0,500;0,600;1,400"
             "&family=Source+Sans+3:wght@400;600&display=swap")

LOGO_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml",
             ".webp": "image/webp", ".gif": "image/gif"}

CSS = f"""
<style>
@import url('{FONTS_URL}');
h1, h2, h3, h4, .fe-title {{ font-family: {SERIF} !important; color: {INK}; letter-spacing: 0; }}
h4 {{ font-weight: 600 !important; margin-top: 1.4rem; }}
.block-container {{ padding-top: 2rem; }}
[data-testid="stSidebar"] {{ background: {WASH}; border-right: 1px solid {RULE}; }}
button[data-baseweb="tab"] p {{ font-size: 0.98rem; }}
button[data-baseweb="tab"][aria-selected="true"] p {{ color: {PRIMARY}; font-weight: 600; }}
[data-baseweb="tab-highlight"] {{ background-color: {PRIMARY} !important; }}
[data-testid="stMetric"] {{ border-left: 3px solid {PRIMARY}; padding: 0.15rem 0 0.15rem 0.8rem; }}
[data-testid="stMetricValue"] {{ font-family: {SERIF}; font-weight: 500; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; }}
[data-testid="stCaptionContainer"] {{ max-width: 110ch; }}
.fe-header {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 2rem; flex-wrap: wrap;
              border-bottom: 1px solid {RULE}; padding-bottom: 1rem; margin-bottom: 0.5rem; }}
.fe-title {{ font-size: 2.7rem; line-height: 1.05; font-weight: 600; margin: 0; }}
.fe-sub {{ color: {MUTED}; font-size: 1.08rem; line-height: 1.45; margin: 0.45rem 0 0; max-width: 90ch; }}
.fe-logos {{ display: flex; align-items: center; gap: 28px; flex-wrap: wrap; }}
@media (max-width: 700px) {{ .fe-title {{ font-size: 2rem; }} }}
</style>
"""


def header_html(subtitle, logos, logo_height):
    """title, one line on the corpus, logos on the right."""
    imgs = "".join(
        f'<img src="data:{LOGO_MIME[p.suffix.lower()]};base64,{base64.b64encode(p.read_bytes()).decode()}" '
        f'style="height:{logo_height}px;width:auto" alt="{p.stem}">' for p in logos)
    sub = f'<p class="fe-sub">{subtitle}</p>' if subtitle else ""
    return (f'<div class="fe-header"><div><p class="fe-title">Food Explorer</p>{sub}</div>'
            f'<div class="fe-logos">{imgs}</div></div>')


def register_plotly_template():
    """one look for every chart: fonts, hairline grid, transparent background, left-aligned serif titles."""
    axis = dict(gridcolor=RULE, linecolor=RULE, zeroline=False, ticks="outside", tickcolor=RULE,
                title=dict(font=dict(color=MUTED, size=12)))
    pio.templates["food_explorer"] = go.layout.Template(layout=dict(
        font=dict(family=SANS, size=13, color=INK),
        title=dict(font=dict(family=SERIF, size=17, color=INK), x=0, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=COLORWAY, xaxis=axis, yaxis=axis,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="white", bordercolor=RULE, font=dict(family=SANS, color=INK)),
        coloraxis=dict(colorbar=dict(outlinewidth=0, thickness=12)),
    ))
    pio.templates.default = "plotly_white+food_explorer"


# Plotly toolbar: keep only what is useful (download as PNG, zoom reset), no Plotly logo
PLOTLY_CONFIG = {"displaylogo": False,
                 "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
                 "toImageButtonOptions": {"format": "png", "scale": 2}}
