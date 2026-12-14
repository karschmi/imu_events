import matplotlib.pyplot as plt
import pandas as pd
from typing import Optional, Union, Tuple
import matplotlib.pyplot as plt
import random
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display
from IPython.display import clear_output
from mpl_toolkits.axes_grid1 import make_axes_locatable

def get_colormap(name: Optional[str] = None,fallback_palette: Optional[list] = None) -> plt.cm.ScalarMappable:
    """
    Generate a matplotlib colormap with optional fallback.

    Parameters
    ----------
    name : str, optional
        Explicit colormap name (e.g., 'Reds').
    fallback_palette : list of str, optional
        A list of colormap names to choose randomly from if `name` is not provided.

    Returns
    -------
    colormap : matplotlib colormap
        A matplotlib colormap instance.
    """
    if name:
        return plt.cm.get_cmap(name + '_r')
    elif fallback_palette:
        return plt.cm.get_cmap(random.choice(fallback_palette) + '_r')
    return plt.cm.get_cmap('viridis')

def plot2D_event(
    x: pd.Series,
    y: pd.Series,
    timestamp: pd.Series,
    sensor_id: Union[int, str],
    color: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    **scatter_kwargs
) -> Tuple[plt.Figure, plt.Axes, plt.Artist]:
    """
    Create a 2D scatter plot of positions colored by timestamp.

    Parameters
    ----------
    x : pd.Series
        X positions (in meters).
    y : pd.Series
        Y positions (in meters).
    timestamp : pd.Series
        Timestamp values used for color mapping.
    sensor_id : int or str
        Identifier of the sensor/player.
    color : str, optional
        Matplotlib colormap name.
    ax : plt.Axes, optional
        Axis object to plot on. Creates new one if not provided.
    **scatter_kwargs :
        Additional arguments passed to `ax.scatter()`.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The 2D axis used.
    scatter : PathCollection
        The scatter plot object.
    """
    norm = plt.Normalize(timestamp.min(), timestamp.max())
    cmap = get_colormap(color, fallback_palette=["viridis", "plasma", "cividis", "magma", "inferno"])

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure

    scatter = ax.scatter(x, y, c=timestamp, cmap=cmap, norm=norm, marker='o', **scatter_kwargs)

    ax.set_title(f"Sensor ID {sensor_id} Position")
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_xlim(-50, -38)
    ax.grid(True)

    cb = fig.colorbar(scatter, ax=ax)
    cb.set_label("Timestamp (ms)")

    fig.tight_layout()
    return fig, ax, scatter

def add_to_plot2D_event(
    ax: plt.Axes,
    x: pd.Series,
    y: pd.Series,
    timestamp: pd.Series,
    color: Optional[str] = None,
    label: str = "Other",
    **scatter_kwargs
) -> plt.Artist:
    """
    Add an additional layer of points to an existing 2D plot.

    Parameters
    ----------
    ax : plt.Axes
        Existing matplotlib axis to add to.
    x : pd.Series
        X coordinates.
    y : pd.Series
        Y coordinates.
    timestamp : pd.Series
        Timestamps for color mapping.
    color : str, optional
        Colormap name to use.
    label : str
        Legend label for the overlay.
    **scatter_kwargs :
        Additional arguments passed to `ax.scatter()`.

    Returns
    -------
    scatter : PathCollection
        The scatter plot of the overlay.
    """
    norm = plt.Normalize(timestamp.min(), timestamp.max())
    cmap = get_colormap(color, fallback_palette=["Blues", "Greens", "Reds", "Purples", "Oranges"])

    scatter = ax.scatter(x, y, c=timestamp, cmap=cmap, norm=norm, marker='o', label=label, **scatter_kwargs)
    return scatter




def plot2D_interactive(data, options = ["None",'acceleration_event',
            'deceleration_event',
            'sprint_event',
            'change_of_direction_event'], to_01 = ["acceleration_event", "deceleration_event", "sprint_event", "change_of_direction_event"]):

    # create a custom brown→black colormap
    brown_black = LinearSegmentedColormap.from_list(
        "brown_black",
        ["#5D3A1A", "#1F0E00", "#000000"]
    )
    darkblue_turquoise = LinearSegmentedColormap.from_list(
        "darkblue_turquoise",
        ["#00008B", "#40E0D0"]
    )
    df = data.copy()
    for col in to_01:
        if col in df.columns:
            df[col] = df[col].notna().astype(int)
    df = df[((df["x in m_inertial"].notna()) & (df["y in m_inertial"].notna())) | ((df["x in m_pos"].notna()) & (df["y in m_pos"].notna()))]
    # map each session → sorted list of player_ids 
    players_per_session = {
        sess: sorted(g['player_id'].unique())
        for sess, g in df.groupby('session', sort=True)
    }

    # map (session, player) → (min_ts, max_ts)
    time_bounds = {
        (sess, pid): (int(g['ts in ms'].min()), int(g['ts in ms'].max()))
        for (sess, pid), g in df.groupby(['session','player_id'], sort=False)
    }

    sess_w   = widgets.Dropdown(options= players_per_session.keys(), description='Session:')
    axes_w   = widgets.Dropdown(
        options=['intertial', 'positions', 'both'],
        description='Axes:')
    event_w = widgets.ToggleButtons(
        options=options,
        description='Event_type:',
        disabled=False)
    #Filled when session is selected
    player_w = widgets.Dropdown(description='Player:')
    time_w   = widgets.IntRangeSlider(description = "Time (ms):",min=0, max=1, value=(0,1),layout=widgets.Layout(width='80%'))

    def _on_session_change(change):
        session = change['new']
        # lightning‑fast lookup!
        player_w.options = players_per_session.get(session, [])
    def _on_player_change(change):
        session = sess_w.value
        player  = change['new']
        sub_min, sub_max = time_bounds.get((session, player), (0,0))

        # if you really want absolute ts slider:
        time_w.max   = sub_max 
        time_w.min   = sub_min
        time_w.value = (sub_min, sub_max)
    ui = widgets.VBox([sess_w, player_w, time_w, axes_w,event_w])
    


    sess_w.observe(_on_session_change, names="value")
    player_w.observe(_on_player_change, names="value")
    _on_session_change({'new': sess_w.value})

    def plot_traj(session, player, axes_sel, t_range, events):
        clear_output(wait=True)
        sub = df.query("session==@session & player_id==@player").copy()
        sub = sub[(sub['ts in ms'] >= t_range[0]) &
                (sub['ts in ms'] <= t_range[1])]
        # pick columns
        if axes_sel.startswith('intertial'):
            xcol, ycol = 'x in m_inertial', 'y in m_inertial'
        elif axes_sel.startswith('positions'):
            xcol, ycol = 'x in m_pos', 'y in m_pos'
        else:
            xcol, ycol = 'x in m_inertial', 'y in m_inertial'
        fig, ax = plt.subplots(figsize=(6, 6))
        sc = ax.scatter(
            sub[xcol], sub[ycol],
            c=sub['ts in ms'],
            cmap=darkblue_turquoise,
            s=8,
            alpha=0.9,
            edgecolors='none'
        )
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
        ax.set_ylim(15, 25)
        ax.set_title(f"Session {session} — Player {player}")
        # 5) colorbar
        # cb = fig.colorbar(sc, ax=ax, pad=0.02)
        # cb.set_label("Timestamp (ms)")
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4%", pad=0.05)
        cb = fig.colorbar(sc, cax=cax)
        cb.set_label("Timestamp (ms)")
        # 6) events
        if events == "prediction_event":
            label = "predicted event"
        else:
            label = events.replace("_", " ")
        if events != "None":
            sub_events = sub[sub[events] != 0]
            ax.scatter(
                sub_events[xcol], sub_events[ycol],
                c='red', s=20, alpha=0.5,
                label=f"{label}"
            )
            
        if axes_sel == 'both':
            #add points as scatter
            ax.scatter(
                sub['x in m_pos'], sub['y in m_pos'],
                c=sub['ts in ms'],
                cmap=brown_black,
                s=8,
                alpha=0.9,
                edgecolors='none'
            )
            if events != "None":
                sub_events = sub[sub[events] != 0]
                ax.scatter(
                    sub_events[xcol], sub_events[ycol],
                    c='red', s=20, alpha=0.5,
                    label=f"{label}"
                )
        #ax.legend(loc='upper right')
        plt.tight_layout()
        
    out = widgets.interactive_output(
        plot_traj,
        {'session':sess_w,
        'player': player_w,
        'axes_sel':axes_w,
        't_range':time_w,
        'events': event_w}
    )
    out.layout = widgets.Layout(width='600px', height='1200px')   # <- fix pixel size
    display(ui, out)

