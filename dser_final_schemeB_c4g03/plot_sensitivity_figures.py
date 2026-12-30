"""Generate ICML/NeurIPS publication-grade hyperparameter sensitivity figures for DSER.

Outputs (both vector PDF and 300-DPI PNG):
  1. fig_hyperparam_sensitivity_6panel.{pdf,png}  -- Full 2x3 overview (M1 K, M2 W, M2 Loss Pareto, M3 gamma/beta/rr)
  2. fig_m3_sensitivity_3panel.{pdf,png}          -- Compact 1x3 M3-only sensitivity strip (gamma, beta, rr)
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent

# Classic ICML / NeurIPS / Okabe-Ito publication styling
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'mathtext.fontset': 'stixsans',
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.0,
    'axes.linewidth': 0.9,
    'grid.linewidth': 0.6,
    'lines.linewidth': 1.9,
    'lines.markersize': 5.5,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

C_NAVY = '#1B4F72'
C_ORANGE = '#D95F02'
C_GREEN = '#1B9E77'
C_PURPLE = '#7570B3'
C_GRAY = '#666666'
C_BAR = '#B0C4DE'
C_GOLD = '#E6AB02'
C_RED = '#C0392B'


def read_csv(path: Path):
    with path.open('r', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.35, color='#888888', zorder=0)
    ax.set_axisbelow(True)


def plot_m1_k(ax):
    rows = [r for r in read_csv(ROOT / 'icml_v6_mechanism_suite/exp4_m1_topk_sensitivity.csv') if r['cell'] == 'MEAN_3CELL']
    ks = [int(r['K']) for r in rows]
    x = np.arange(len(ks))
    m1_map = [float(r['m1_mAP']) for r in rows]
    core_map = [float(r['core_mAP']) for r in rows]
    knn_map = [float(r['knn_mAP']) for r in rows]

    style_ax(ax)
    ax.axvspan(2.65, 3.35, color='#FFF3CD', alpha=0.7, zorder=1)
    ax.axvline(3, color=C_GOLD, linestyle=':', linewidth=1.2, zorder=2)

    ax.plot(x, m1_map, '-o', color=C_NAVY, label='M1 Fused mAP', zorder=4)
    ax.plot(x, core_map, '--s', color=C_GREEN, label='Core Recon mAP', zorder=4)
    ax.plot(x, knn_map, ':^', color=C_ORANGE, label='kNN Vote mAP', zorder=4)
    ax.scatter([3], [m1_map[3]], s=95, marker='*', color=C_RED, zorder=6, label='Default ($K=16$)')

    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel('M1 Retrieval Neighbors $K$')
    ax.set_ylabel('mAP (%)')
    ax.set_ylim(22.0, 36.8)
    ax.set_title('(a) M1 Top-$K$ Donor Sensitivity')
    ax.legend(loc='lower right', frameon=True, framealpha=0.9, edgecolor='#DDDDDD', ncol=1)


def plot_m2_window(ax):
    rows = [r for r in read_csv(ROOT / 'icml_v6_mechanism_suite/exp3_window_sensitivity_summary.csv') if r['scope'] == 'ALL-9']
    order = ['K0', 'K1', 'K2', 'K4', 'K8', 'KAll']
    labels = ['0', '1', '2', '4', '8', 'All']
    by_v = {r['variant']: r for r in rows}
    x = np.arange(len(order))

    # Plot Delta vs K0 (no history) so all three metrics share one clean axis
    mi0 = float(by_v['K0']['Micro'])
    ma0 = float(by_v['K0']['Macro'])
    ap0 = float(by_v['K0']['mAP'])
    fp0 = float(by_v['K0']['FalsePairs'])

    dmi = [float(by_v[v]['Micro']) - mi0 for v in order]
    dma = [float(by_v[v]['Macro']) - ma0 for v in order]
    dap = [float(by_v[v]['mAP']) - ap0 for v in order]
    dfp_pct = [100.0 * (float(by_v[v]['FalsePairs']) - fp0) / fp0 for v in order]

    style_ax(ax)
    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    ax2.bar(x, dfp_pct, width=0.45, color=C_BAR, alpha=0.45, zorder=1, label='$\\Delta$FalsePairs (%)')
    ax2.set_ylabel('$\\Delta$FalsePairs (%)', color='#5C768D')
    ax2.tick_params(axis='y', colors='#5C768D')
    ax2.set_ylim(-4.5, 8.5)
    ax2.axhline(0.0, color='#AAAAAA', linewidth=0.7, linestyle='-', zorder=1)

    ax.axvspan(1.65, 2.35, color='#FFF3CD', alpha=0.65, zorder=0)
    ax.axvline(2, color=C_GOLD, linestyle=':', linewidth=1.2, zorder=2)

    l1, = ax.plot(x, dmi, '-o', color=C_NAVY, label='$\\Delta$Micro-F1', zorder=5)
    l2, = ax.plot(x, dma, '-s', color=C_ORANGE, label='$\\Delta$Macro-F1', zorder=5)
    l3, = ax.plot(x, dap, '-^', color=C_GREEN, label='$\\Delta$mAP', zorder=5)
    ax.scatter([2], [dap[2]], s=95, marker='*', color=C_RED, zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel('M2 Causal History Window $W$')
    ax.set_ylabel('Gain over $W=0$ (pt)')
    ax.set_ylim(-0.15, 1.45)
    ax.set_title('(b) M2 History Window $W$ (ALL-9)')
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.legend(handles=[l1, l2, l3], loc='upper left', frameon=True, framealpha=0.9, edgecolor='#DDDDDD')


def plot_m2_loss_pareto(ax):
    # Data directly from dser_loss_search_20261230/positive_m2/REPORT.md (ALL-9 Valid CV vs B10 0.10/0.10)
    pts = [
        ('0.10/0.10\n(B10)',     0.00,  0.000,  0.000, 'b10'),
        ('0.05/0.10',           -0.36,  0.053,  0.075, 'other'),
        ('0.125/0.075',          2.05,  0.008,  0.217, 'other'),
        ('0.10/0.075',           2.59,  0.009,  0.161, 'other'),
        ('0.05/0.05',            4.79,  0.072,  0.325, 'other'),
        ('0.10/0.05',            4.96,  0.021,  0.239, 'other'),
        ('0.075/0.05',           5.28,  0.017,  0.275, 'other'),
        ('0.20/0.05',            6.10, -0.061,  0.442, 'other'),
        ('0.05/0.025\n(Scheme B)', 7.28, 0.086, 0.454, 'selected'),
        ('0.025/0.025',          8.18,  0.102,  0.574, 'other'),
    ]
    style_ax(ax)
    ax.axvline(0.0, color='#BBBBBB', linewidth=0.8, linestyle='--')
    ax.axhline(0.0, color='#BBBBBB', linewidth=0.8, linestyle='--')

    # Pareto frontier in (dFP%, dMacro)
    pareto_idx = [1, 0, 2, 4, 7, 8, 9]
    px = [pts[i][1] for i in sorted(pareto_idx, key=lambda idx: pts[idx][1])]
    py = [pts[i][3] for i in sorted(pareto_idx, key=lambda idx: pts[idx][1])]
    ax.plot(px, py, '--', color='#AAAAAA', linewidth=1.2, zorder=2, label='Pareto Frontier')

    for name, dfp, dmi, dma, kind in pts:
        if kind == 'selected':
            ax.scatter([dfp], [dma], s=145, marker='*', color=C_RED, edgecolor='black', linewidth=0.6, zorder=6, label='Selected (0.05/0.025)')
            ax.annotate('0.05/0.025\n(Ours, +0.086 Mi)', (dfp, dma), xytext=(-46, -38),
                        textcoords='offset points', fontsize=7.8, fontweight='bold', color=C_RED,
                        arrowprops=dict(arrowstyle='->', color=C_RED, lw=0.9))
        elif kind == 'b10':
            ax.scatter([dfp], [dma], s=65, marker='D', color=C_NAVY, edgecolor='black', linewidth=0.5, zorder=5, label='Prev B10 (0.10/0.10)')
            ax.annotate('0.10/0.10 (B10)', (dfp, dma), xytext=(8, -6), textcoords='offset points', fontsize=7.5, color=C_NAVY)
        else:
            col = C_GREEN if dmi >= 0.05 else C_ORANGE if dmi >= 0.0 else C_GRAY
            ax.scatter([dfp], [dma], s=48, marker='o', color=col, alpha=0.85, edgecolor='white', linewidth=0.5, zorder=4)
            if name in ('0.05/0.05', '0.10/0.05', '0.025/0.025'):
                dx, dy = (-42, 7) if name == '0.025/0.025' else (5, -11) if name == '0.10/0.05' else (-48, 8)
                ax.annotate(name, (dfp, dma), xytext=(dx, dy), textcoords='offset points', fontsize=7.3, color='#444444')

    ax.set_xlabel('$\\Delta$FalsePairs vs. B10 (%)')
    ax.set_ylabel('$\\Delta$Macro-F1 vs. B10 (pt)')
    ax.set_xlim(-1.4, 9.6)
    ax.set_ylim(-0.08, 0.66)
    ax.set_title('(c) M2 Loss Weights ($\\lambda_{\\mathrm{rank}}/\\lambda_{\\mathrm{pair}}$)')
    ax.legend(loc='upper left', frameon=True, framealpha=0.9, edgecolor='#DDDDDD', fontsize=7.5)


def plot_m3_panel(ax, rows_all, param_name, default_val, xlabel, title, panel_idx):
    rr = [r for r in rows_all if r['param'] == param_name]
    vals = [float(r['value']) for r in rr]
    dmi = [float(r['dMicro']) for r in rr]
    dma = [float(r['dMacro']) for r in rr]
    dmu = [float(r['dMulti']) for r in rr]
    dfp = [float(r['dFalsePairsPct']) for r in rr]
    x = np.arange(len(vals))
    def_i = int(np.argmin([abs(v - default_val) for v in vals]))

    style_ax(ax)
    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    # Align y=0 on both left [-0.36, +0.90] and right [-12.0, +30.0] (both have 0 at 28.57% height!)
    b_handle = ax2.bar(x, dfp, width=0.46, color=C_BAR, alpha=0.50, zorder=1, label='$\\Delta$FalsePairs (%)')
    ax2.set_ylabel('$\\Delta$FalsePairs (%)', color='#5C768D')
    ax2.tick_params(axis='y', colors='#5C768D')
    ax2.set_ylim(-12.0, 30.0)
    ax2.set_yticks([-10, -5, 0, 5, 10])

    ax.axvspan(def_i - 0.35, def_i + 0.35, color='#FFF3CD', alpha=0.7, zorder=0)
    ax.axvline(def_i, color=C_GOLD, linestyle=':', linewidth=1.2, zorder=2)
    ax.axhline(0.0, color='#555555', linewidth=0.9, linestyle='--', alpha=0.75, zorder=2)

    l1, = ax.plot(x, dmi, '-o', color=C_NAVY, label='$\\Delta$Micro-F1', zorder=5)
    l2, = ax.plot(x, dma, '-s', color=C_ORANGE, label='$\\Delta$Macro-F1', zorder=5)
    l3, = ax.plot(x, dmu, '-^', color=C_GREEN, label='$\\Delta$Multi-F1', zorder=5)
    s_handle = ax.scatter([def_i], [dma[def_i]], s=110, marker='*', color=C_RED, zorder=6, label='Default')

    ax.set_xticks(x)
    ax.set_xticklabels([f'{v:.2f}' if param_name != 'gamma' else f'{v:.1f}' for v in vals])
    ax.set_xlabel(xlabel)
    ax.set_ylabel('$\\Delta$ Score vs. w/o M3 (pt)')
    ax.set_ylim(-0.36, 0.90)
    ax.set_title(title)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    if panel_idx == 0:
        ax.legend(handles=[l1, l2, l3, b_handle, s_handle], loc='upper left', frameon=True, framealpha=0.92, edgecolor='#DDDDDD', fontsize=7.6)


def main():
    m3_rows = read_csv(DIR / 'm3_sensitivity_valid_cv_summary.csv')

    # 1. Full 2x3 publication figure
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 6.8), dpi=300)
    plot_m1_k(axes[0, 0])
    plot_m2_window(axes[0, 1])
    plot_m2_loss_pareto(axes[0, 2])
    plot_m3_panel(axes[1, 0], m3_rows, 'gamma', 0.30, 'M3 Prior Calibration $\\gamma$', '(d) M3 Sensitivity to $\\gamma$ (Valid CV)', 0)
    plot_m3_panel(axes[1, 1], m3_rows, 'beta', 0.10, 'M3 Confidence Centering $\\beta$', '(e) M3 Sensitivity to $\\beta$ (Valid CV)', 1)
    plot_m3_panel(axes[1, 2], m3_rows, 'rr', 0.20, 'M3 Prior Reranking $\\mathrm{rr}$', '(f) M3 Sensitivity to $\\mathrm{rr}$ (Valid CV)', 2)

    fig.tight_layout(w_pad=2.2, h_pad=2.4)
    for ext in ('pdf', 'png'):
        fig.savefig(DIR / f'fig_hyperparam_sensitivity_6panel.{ext}', bbox_inches='tight', dpi=300)
    plt.close(fig)

    # 2. Compact 1x3 M3-only strip figure
    fig2, axes2 = plt.subplots(1, 3, figsize=(12.8, 3.45), dpi=300)
    plot_m3_panel(axes2[0], m3_rows, 'gamma', 0.30, 'Prior Calibration $\\gamma$', '(a) Sensitivity to $\\gamma$ ($\\beta=0.10, \\mathrm{rr}=0.20$)', 0)
    plot_m3_panel(axes2[1], m3_rows, 'beta', 0.10, 'Confidence Centering $\\beta$', '(b) Sensitivity to $\\beta$ ($\\gamma=0.30, \\mathrm{rr}=0.20$)', 1)
    plot_m3_panel(axes2[2], m3_rows, 'rr', 0.20, 'Prior Reranking $\\mathrm{rr}$', '(c) Sensitivity to $\\mathrm{rr}$ ($\\gamma=0.30, \\beta=0.10$)', 2)

    fig2.tight_layout(w_pad=2.2)
    for ext in ('pdf', 'png'):
        fig2.savefig(DIR / f'fig_m3_sensitivity_3panel.{ext}', bbox_inches='tight', dpi=300)
    plt.close(fig2)

    print('Saved figures successfully to', DIR)


if __name__ == '__main__':
    main()
