import os
from math import sqrt
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

axis_style = dict(
    showline=True,
    mirror=True,
    linewidth=0.8,
    linecolor="#333333",
    ticks="outside",
    ticklen=3,
    tickwidth=0.8,
    tickcolor="#333333",
    gridcolor="#D9D9D9",
    gridwidth=0.5,
    zeroline=False,
    automargin=True,
    title_standoff=6,
)

pio.templates["thesis"] = go.layout.Template(
    layout=dict(
        width=480,
        height=300,
        margin=dict(l=52, r=12, t=28, b=44),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(
            family="Latin Modern Sans, CMU Sans Serif, Computer Modern Sans Serif, sans-serif",
            size=11,
            color="#111111",
        ),
        title=dict(
            font_size=12,
            x=0,
            xanchor="left",
        ),
        colorway=[
            "#0072B2",  # blue
            "#D55E00",  # vermilion
            "#009E73",  # green
            "#CC79A7",  # purple
            "#E69F00",  # orange
            "#56B4E9",  # sky blue
            "#000000",
        ],
        xaxis=axis_style,
        yaxis=axis_style,
        legend=dict(
            orientation="h",
            x=0,
            xanchor="left",
            y=1.02,
            yanchor="bottom",
            bgcolor="rgba(255,255,255,0)",
            font_size=10,
        ),
    )
)

pio.templates.default = "thesis"

GOLDEN_RATIO = (1 + sqrt(5)) / 2
CSS_PX_PER_INCH = 96
TEX_POINTS_PER_INCH = 72.27
FULL_WIDTH = 443.86305
HALF_WIDTH = 0.48 * FULL_WIDTH
THIRD_WIDTH = 0.31 * FULL_WIDTH

if not os.environ.get("BROWSER_PATH"):
***REMOVED***
    os.environ["BROWSER_PATH"] = str(Path("~/.local/share/choreographer/deps/chrome-linux64/chrome").expanduser())


def plot_theme_values():
    """Resolve colors from the active template, with Plotly defaults for missing fields."""
    theme = pio.templates[pio.templates.default].layout
    fallback = pio.templates["plotly"].layout
    return {
        "palette": list(theme.colorway or fallback.colorway),
        "foreground": theme.font.color or fallback.font.color,
        "neutral": theme.xaxis.gridcolor or fallback.xaxis.gridcolor,
        "background": theme.plot_bgcolor or fallback.plot_bgcolor,
    }


def thesis_size(
    fig,
    width_pt: float,
    *,
    fraction: float = 1.0,
    aspect_ratio: float = GOLDEN_RATIO,
):
    width_px = width_pt * fraction / TEX_POINTS_PER_INCH * CSS_PX_PER_INCH
    height_px = width_px / aspect_ratio

    fig.update_layout(width=round(width_px), height=round(height_px))
    return fig


def match_horizontal_bar_height(
    fig,
    reference,
    *,
    bar_width: float,
    reference_bar_width: float | None = None,
):
    """Match bar thickness after sizing, using explicit numeric y ranges and margins."""
    reference_bar_width = bar_width if reference_bar_width is None else reference_bar_width
    if bar_width <= 0 or reference_bar_width <= 0:
        raise ValueError("Bar widths must be positive.")
    if fig.layout.yaxis.range is None or reference.layout.yaxis.range is None:
        raise ValueError("Both figures need explicit numeric y-axis ranges.")

    def axis_span(chart):
        bounds = chart.layout.yaxis.range
        span = abs(bounds[1] - bounds[0])
        if span == 0:
            raise ValueError("Y-axis ranges must have a nonzero span.")
        return span

    def domain_span(chart):
        domain = chart.layout.yaxis.domain or (0, 1)
        return domain[1] - domain[0]

    reference_plot_height = reference.layout.height - reference.layout.margin.t - reference.layout.margin.b
    bar_height = reference_bar_width * reference_plot_height * domain_span(reference) / axis_span(reference)
    plot_height = bar_height * axis_span(fig) / (bar_width * domain_span(fig))
    fig.update_layout(height=round(plot_height + fig.layout.margin.t + fig.layout.margin.b))
    return fig


def export_thesis_figure(
    fig,
    path: str | Path,
    *,
    scale: float = 1.0,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    suffix = path.suffix.lower()

    kwargs = {}

    if suffix == ".png":
        kwargs["scale"] = scale

    fig.write_image(path, **kwargs)

    return path
