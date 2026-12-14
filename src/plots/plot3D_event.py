import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 – needed for 3D support in some IDEs
from typing import Tuple, Optional


def plot3D_event(points: Tuple[np.ndarray, np.ndarray, np.ndarray],func: Optional[callable] = None,ax: Optional[plt.Axes] = None,**plot_kwargs) -> Tuple[plt.Figure, plt.Axes, plt.Artist]:
    """
    Create a 3D scatter plot of movement data.

    Parameters
    ----------
    points : tuple of np.ndarray
        A tuple of (x, y, z) position arrays.
    func : callable, optional
        A function that modifies the Axes object, e.g., formatting or styling.
    ax : matplotlib.axes._subplots.Axes3DSubplot, optional
        An existing 3D axis to plot on. If None, a new figure and axis are created.
    **plot_kwargs :
        Additional keyword arguments passed to `ax.scatter()`.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes._subplots.Axes3DSubplot
        The 3D axis object.
    scatter : Path3DCollection
        The resulting scatter object.
    """
    xs, ys, zs = points

    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    scatter = ax.scatter(xs, ys, zs, **plot_kwargs)

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_zlabel("Z Position (m)")
    
    # Optional function to modify the plot
    if func:
        func(ax)
    
    # Make axis ticks less crowded
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune="both"))
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune="both"))
    ax.zaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune="both"))

    return fig, ax, scatter

def add_to_plot3D_event(ax: plt.Axes,scatter: plt.Artist,points: Tuple[np.ndarray, np.ndarray, np.ndarray],**plot_kwargs) -> plt.Artist:
    """
    Add new points to an existing 3D scatter plot and rescale axes.

    Parameters
    ----------
    ax : matplotlib.axes._subplots.Axes3DSubplot
        The axis object to add to.
    scatter : Path3DCollection
        The original scatter object returned by `plot3D_event`.
    points : tuple of np.ndarray
        A tuple of (x, y, z) coordinates to add.
    **plot_kwargs :
        Additional keyword arguments passed to `ax.scatter()`.

    Returns
    -------
    new_scatter : Path3DCollection
        The new scatter object containing the added points.
    """
    xs_old, ys_old, zs_old = scatter._offsets3d
    xs_new, ys_new, zs_new = points

    # Concatenate old and new points to update axis limits
    xs_all = np.concatenate([np.asarray(xs_old), np.asarray(xs_new)])
    ys_all = np.concatenate([np.asarray(ys_old), np.asarray(ys_new)])
    zs_all = np.concatenate([np.asarray(zs_old), np.asarray(zs_new)])

    new_scatter = ax.scatter(xs_new, ys_new, zs_new, **plot_kwargs)

    # Rescale axes
    ax.set_xlim(xs_all.min(), xs_all.max())
    ax.set_ylim(ys_all.min(), ys_all.max())
    ax.set_zlim(zs_all.min(), zs_all.max())

    ax.figure.canvas.draw_idle()

    return new_scatter
