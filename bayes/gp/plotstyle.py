"""shared plot settings"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HIER, NOPOOL, GRAY, MISS = '#3b6ea8', '#b0b0b0', '#7a7a7a', '#c0504d'
LIGHT, GRID = '#8fb0d6', '#e6e6e6'
CELL = {'high': '#4CAF50', 'medium': '#FFC107', 'zero': '#f44336'}  # task colours

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.frameon': False, 'savefig.dpi': 220})


def draw_tape(ax, y, row):
    for i, v in enumerate(y):
        color = CELL['zero'] if v == 0 else CELL['medium'] if v <= 5 else CELL['high']
        ax.add_patch(Rectangle((i, -row), 0.94, 0.9, facecolor=color, edgecolor='none'))
        ax.text(i + 0.47, -row + 0.45, str(v), ha='center', va='center', fontsize=6.5, color='white', fontweight='bold')
