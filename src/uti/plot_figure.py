"""
helper functions to plot data
"""

import matplotlib.pyplot as plt
import uti.read_write_data as rw

def plot(x, y, graph_label, data_output_directory):
    """
    Create a figure from data.
    """
    colors = ["green", "red", "blue"]
    linestyles = ["-", "--", ":"]
    markers = ["o", "x", "."]

    fig, ax = plt.subplots()

    ax.plot(x, y, label=graph_label, color=colors[0], linestyle=linestyles[0], marker=markers[0])

    #ax.set_title(graph_label)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    #ax.set_yscale("log")
    #ax.set_xlim(0, 10)
    #ax.set_ylim(0, 10)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    # ax.legend(["custom label"])
    fig.savefig(rw.unique_path(data_output_directory + "/fig/" + "figure.png"))
    plt.close(fig)