"""
helper functions to plot data
"""

import numpy as np
import matplotlib.pyplot as plt
import uti.read_write_data as rw
from matplotlib.animation import FuncAnimation, PillowWriter

# set marker and color themes for consistent plotting
colors = ["green", "red", "blue"]
linestyles = ["-", "--", ":"]
markers = ["o", "x", "."]

def graph1D(x, y, label, data_output_directory):
    """
    Draw simple 1D graph.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(x, y, label=label, color=colors[0], linestyle=linestyles[0], marker=markers[0])

    #ax.set_title(label)
    ax.set_xlabel("x [m]")
    ax.set_ylabel(label)
    #ax.set_yscale("log")
    #ax.set_xlim(0, 10)
    #ax.set_ylim(0, 10)
    ax.grid(True, alpha=0.5)
    ax.legend()
    # ax.legend(["custom label"])
    fig.savefig(data_output_directory, dpi=300)
    plt.close(fig)


def animate(x, t, field, label, data_output_directory, ref=None, stride=10, fps=10):
    """
    Animate a space-time field [t, x] as a line plot and save as gif.
    """
    # take only a subsample of the entire time range
    frames = range(0, len(t), stride)
    # fix axis limits to avoid axis jumps
    vmax = np.max(np.abs(field))

    fig, ax = plt.subplots(figsize=(10, 4))

    (line,) = ax.plot(x, field[0], color="green", label="numerical")
    if ref is not None: # if analytic solution plotted
        (line_ref,) = ax.plot(x, ref[0], "r--", label="analytical")
    
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-1.1 * vmax, 1.1 * vmax) # 5% overhead margin to look nicer
    ax.set_xlabel("x [m]")
    ax.set_ylabel(label)
    ax.grid(True, alpha=0.5)
    title = ax.set_title(label)
    ax.legend()

    def update(n):
        line.set_ydata(field[n])
        if ref is not None: # if analytic solution plotted
            line_ref.set_ydata(ref[n])
        title.set_text(f"{label}, t = {t[n]*1e3:.1f} ms")
        return line, title

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(data_output_directory, writer=PillowWriter(fps=fps), dpi=150)
    plt.close(fig)