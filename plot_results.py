"""Render the two measured quantities separately; never join unlike reward scales."""
from csv import DictReader
from pathlib import Path
from statistics import mean
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

def plot(folder):
    with (folder / 'metrics.csv').open() as f:
        metrics = list(DictReader(f))
    curves = {r["name"]: [] for r in metrics}
    with (folder / 'curves.csv').open() as f:
        for r in DictReader(f):
            curves[r['name']].append((int(r['iteration'])+1, float(r['mean_reward'])))
    def title(row):
        name, n = row['name'], row['iterations']
        if name.startswith(('baseline', 'control_')):
            return f'Контроль · {n}'
        if name.startswith(('short_', 'max_iters_')):
            return f'Масштаб · {n}'
        if name.startswith('box_target_strong'):
            return 'К цели ×5'
        if name.startswith('qpos_strong'):
            return 'Поза ×100'
        if name.startswith('box_target_half'):
            return 'К цели ×0,5'
        return name
    titles = [title(r) for r in metrics]
    colors = ['#124466','#a65f0b','#00796b','#b44459','#7053a1','#246b9e']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.right': False, 'axes.spines.top': False,
                         'axes.edgecolor': '#a5b1bc', 'axes.labelcolor':'#284157',
                         'text.color':'#122e47','xtick.color':'#435b6c','ytick.color':'#435b6c'})
    fig, grid = plt.subplots(2, 3, figsize=(13.2, 6.6), layout='constrained')
    for ax, title, row, color in zip(grid.flat, titles, metrics, colors):
        series = curves[row['name']]
        x, y = zip(*series)
        ax.plot(x, y, color=color, alpha=.34, linewidth=1)
        smoothed = [mean(y[max(i-9,0):i+1]) for i in range(len(x))]
        ax.plot(x, smoothed, color=color, linewidth=2)
        ax.scatter(x[-1], y[-1], color=color, s=22, zorder=4)
        ax.set_title(title, loc='left', fontweight='bold', color=color, pad=10)
        ax.set_title(f'{y[-1]:.2f}', loc='right', pad=10)
        ax.set_xlim(0, x[-1]*1.04)
        span = max(max(y)-min(y), 1.)
        ax.set_ylim(min(0, min(y)-.05*span), max(1, max(y)+.12*span))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis='y', color='#e3eaf0')
        ax.set_axisbelow(True)
    for ax in list(grid.flat)[len(metrics):]:
        ax.set_visible(False)
    fig.supxlabel('Обновления PPO', fontsize=12)
    fig.supylabel('Средняя награда за эпизод', fontsize=12)
    fig.savefig(folder/'training.png', dpi=145, facecolor='white')
    plt.close(fig)

if __name__ == '__main__':
    plot(Path(__file__).resolve().parent)
