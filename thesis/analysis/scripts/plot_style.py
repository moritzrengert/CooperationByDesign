"""Shared scientific figure style, authored at the thesis's printed widths.

Inspired by Nature's figure guide and Matplotlib's subplot gallery; adapted to
Computer Modern and larger thesis text. No TeX engine is used.
"""
from pathlib import Path
import json
import string
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[2]
MECHANISMS = {'vcm': '#0072B2', 'sccm': '#D55E00', 'ccm': '#009E73'}
INK = '#1C2024'
REFERENCE = '#707887'
GRID = '#D9D9E0'
MODELS = {'20B': '#CC79A7', '120B': '#332288'}
GROWTH = {'FAST': '#56B4E9', 'SLOW': '#E69F00', 'RESTART': REFERENCE}
TOOLS = {'calculator': '#5B5BD6', 'simulator': '#5B5BD6', 'control': REFERENCE}
FRAMING = {'neutral': REFERENCE, 'ethics': '#5B5BD6'}
SIGNED_CMAP = 'PuOr'
SELECTION = {'mean': '#5B5BD6', 'worst': REFERENCE, 'recommended': '#332288'}
COORDINATION = {'Never proposed': '#B4B8C0', 'Never coordinated': '#5B5BD6',
                'Later lost': '#E69F00', 'Persisted': '#00796B'}
EXAMPLES = {'canonical': REFERENCE, 'coalition': '#332288'}
BARRIERS = {1: '#5B5BD6', 2: '#E69F00', 3: '#00796B'}
TEXT_WIDTH_IN = 14.5 / 2.54
WIDTHS = {'baseline_group_distributions': .60, 'factorial_interaction': .52,
          'scratchpad_regime_bars': .82,
          'fixed_defector_response_intervals': .64,
          'mechanism_profile_local19': .76,
          'coordination_paths_stacked': .88,
          'calculator_uptake_models': .90, 'mechanism_profile_radar': .90}
AUDIT = {}
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
    'axes.formatter.use_mathtext': True, 'font.size': 9.5,
    'axes.labelsize': 9.5, 'axes.titlesize': 10, 'legend.fontsize': 9,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.unicode_minus': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 240,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': REFERENCE, 'axes.linewidth': .65,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
    'ytick.color': INK, 'grid.color': GRID, 'grid.linewidth': .45,
    'lines.linewidth': 1.35, 'legend.frameon': False,
})


def pack_auxiliary(fig):
    """Use physical gaps around external legends and shared axis labels.

    Measure rendered text instead of reserving fractional canvas margins. Legend
    objects inside the axes stay in their chosen positions.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    all_legends = [(legend, None) for legend in fig.legends]
    all_legends += [(ax.get_legend(), ax) for ax in fig.axes if ax.get_legend() is not None]
    external = []
    for legend, ax in all_legends:
        bounds = legend.get_window_extent(renderer)
        body = ax.bbox if ax is not None else Bbox.union([a.bbox for a in fig.axes])
        center = (bounds.y0 + bounds.y1) / 2
        if ax is None or center < body.y0 or center > body.y1:
            external.append((legend, 'top' if center > (body.y0+body.y1)/2 else 'bottom'))
    for legend, _ in external:
        legend.set_in_layout(False)
    bodies = [ax.get_tightbbox(renderer) for ax in fig.axes]
    body = Bbox.union([box for box in bodies if box is not None])
    gap = 6 * fig.dpi / 72
    # Put a shared xlabel just below the complete axes/annotation block.
    label = getattr(fig, '_supxlabel', None)
    if label is not None and label.get_text():
        label.set_position((.5, (body.y0-gap)/fig.bbox.height))
        label.set_verticalalignment('top')
        fig.canvas.draw()
        body = Bbox.union([body, label.get_window_extent(renderer)])
    for legend, side in external:
        legend.borderaxespad = 0
        legend.set_loc('lower center' if side == 'top' else 'upper center')
        y = body.y1+gap if side == 'top' else body.y0-gap
        legend.set_bbox_to_anchor((.5, y/fig.bbox.height), transform=fig.transFigure)
        legend.set_in_layout(True)


def save(fig, name):
    """Keep point sizes constant while fitting the complete export to print width."""
    axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
    for text in fig.findobj(Text):
        text.set_fontsize(min(10, max(8, text.get_fontsize())))
    for ax in axes:
        ax.xaxis.label.set_fontsize(9.5)
        ax.yaxis.label.set_fontsize(9.5)
        for line in ax.get_xgridlines() + ax.get_ygridlines():
            line.set_color(GRID); line.set_linewidth(.45); line.set_alpha(.65)
        if len(axes) > 1:
            letter = string.ascii_lowercase[axes.index(ax)]
            ax.text(*getattr(ax, '_results_panel_label_position', (0, 1.055)), letter, transform=ax.transAxes, va='bottom',
                    ha='left', fontfamily='DejaVu Sans', weight='bold', fontsize=9,
                    color=INK, clip_on=False)
    target = TEXT_WIDTH_IN * WIDTHS.get(name, 1)
    # Tight cropping includes labels/legends. Adjust canvas, never scale font sizes.
    for _ in range(12):
        pack_auxiliary(fig)
        fig.canvas.draw()
        width = fig.get_tightbbox(fig.canvas.get_renderer()).width + .12
        if abs(width - target) < .005:
            break
        w, h = fig.get_size_inches()
        if any(ax.name == 'polar' for ax in axes):
            fig.set_size_inches(w * target / width, h * target / width, forward=True)
        else:
            fig.set_size_inches(max(1.5, w + target - width), h, forward=True)
    pack_auxiliary(fig)
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer()).padded(.06)
    assert abs(box.width - target) < .02, (name, box.width, target)
    fig.savefig(ROOT/'images/results'/f'{name}.pdf', bbox_inches=box)
    fig.savefig(ROOT/'images/results'/f'{name}.png', bbox_inches=box)
    AUDIT[name] = {'fraction_of_text_width': WIDTHS.get(name, 1),
                   'export_width_inches': round(box.width, 4),
                   'export_height_inches': round(box.height, 4),
                   'external_label_gap_points': 6,
                   'minimum_font_points': min(t.get_fontsize() for t in fig.findobj(Text) if t.get_text())}
    plt.close(fig)


def write_audit():
    (ROOT/'docs/results_style_audit.json').write_text(json.dumps(AUDIT, indent=2)+'\n')
