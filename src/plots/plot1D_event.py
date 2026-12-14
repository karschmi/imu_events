
import ipywidgets as widgets
from IPython.display import display, clear_output
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap

import ipywidgets as widgets
from IPython.display import display, clear_output
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
from traitlets import TraitError

import ipywidgets as widgets
from IPython.display import display, clear_output
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
from traitlets import TraitError

def plot1D_interactive(
    data,
    col_map=None,
    event_options=None,
    time_col='ts in ms',
    session_col='session',
    player_col='player_id',
    figsize=(8,4)
):
    """
    Interactive 1-D plotter for multi-channel signals, with optional event markers.

    - Session → Player → Time window → Signal group → Event type  
    - Continuous line plot of each channel vs time  
    - If Event ≠ "None", red dots at each event timestamp on the x-axis baseline
    """
    df = data.copy()

    # ─── default signal‐groups ─────────────────────────────────────────────
    if col_map is None:
        col_map = {
            'accelerometer': ['accelerometer x', 'accelerometer y', 'accelerometer z'],
            'gyroscope':     ['gyroscope x', 'gyroscope y', 'gyroscope z'],
            'quaternion':    ['quaternion i', 'quaternion j', 'quaternion k', 'quaternion 1'],
            'speed':         ['speed in m/s'],
            'direction':     ['direction of movement in deg'],
            'acceleration':  ['acceleration in m/s2'],
            'inertial_position': ['x in m_inertial','y in m_inertial','z in m_inertial'],
            'position':        ['x in m_pos','y in m_pos','z in m_pos'],    # ← here!
        }

    # ─── default events ────────────────────────────────────────────────────
    if event_options is None:
        event_options = [
            "None", "prediction", "acceleration_event", "target",
            "sprint_event", "deceleration_event"
        ]

    # ─── build lookup tables ────────────────────────────────────────────────
    sessions = sorted(df[session_col].unique())
    players_per_session = {
        sess: sorted(df[df[session_col]==sess][player_col].unique())
        for sess in sessions
    }
    time_bounds = {
        (sess, pid): (int(g[time_col].min()), int(g[time_col].max()))
        for (sess, pid), g in df.groupby([session_col, player_col])
    }

    # ─── widgets ───────────────────────────────────────────────────────────
    sess_w   = widgets.Dropdown(options=sessions, description='Session:')
    player_w = widgets.Dropdown(description='Player:')
    time_w   = widgets.IntRangeSlider(
        description="Time (ms):",
        min=0, max=1, value=(0,1),
        layout=widgets.Layout(width='80%')
    )
    group_w  = widgets.Dropdown(options=list(col_map.keys()), description='Signals:')
    event_w  = widgets.Dropdown(options=event_options,       description='Event:')

    def _on_session_change(change):
        player_w.options = players_per_session.get(change['new'], [])

    def _on_player_change(change):
        sess = sess_w.value
        pid  = change['new']
        tmin, tmax = time_bounds.get((sess, pid), (0,0))
        # avoid transient min>max
        try:
            time_w.max = tmax
            time_w.min = tmin
        except TraitError:
            time_w.min = tmin
            time_w.max = tmax
        time_w.value = (tmin, tmax)

    sess_w.observe(_on_session_change, names='value')
    player_w.observe(_on_player_change, names='value')
    _on_session_change({'new': sess_w.value})

    ui = widgets.VBox([sess_w, player_w, time_w, group_w, event_w])

    # ─── plot callback ─────────────────────────────────────────────────────
    def _plot(sess, pid, t_range, group_key, event_key):
        clear_output(wait=True)
        sub = df.query(f"{session_col}==@sess & {player_col}==@pid")
        sub = sub[(sub[time_col]>=t_range[0]) & (sub[time_col]<=t_range[1])]

        channels = col_map[group_key]
        # drop rows where *all* chosen channels are NaN
        mask = sub[channels].notna().any(axis=1)
        sub = sub[mask]

        fig, ax = plt.subplots(figsize=figsize)
        cmap = get_cmap('tab10')

        # plot each channel
        for i, col in enumerate(channels):
            if col in sub:
                ax.plot(
                    sub[time_col], sub[col],
                    label=col.replace("_", " "), lw=1.5,
                    color=cmap(i % cmap.N)
                )

        # overlay event markers
        if event_key != "None" and event_key in sub.columns:
            if event_key == "prediction_event":
                label = "predicted event"
            else:
                label = event_key.replace("_", " ")
            ev = sub[sub[event_key].notna() & (sub[event_key] != 0)]
            if not ev.empty:
                y0 = ax.get_ylim()[0]
                ax.scatter(
                    ev[time_col], [y0]*len(ev),
                    c='red', s=30, marker='o',
                    label=f"{label}"
                )

        ax.set_xlabel("Timestamp (ms)")
        ax.set_ylabel(group_key.replace('_',' '))
        ax.set_title(f"{group_key} — Session {sess} · Player {pid}")
        ax.grid(alpha=0.2)
        #ax.legend(loc='upper right', fontsize='small')
        plt.tight_layout()

    out = widgets.interactive_output(
        _plot,
        {
            'sess'     : sess_w,
            'pid'      : player_w,
            't_range'  : time_w,
            'group_key': group_w,
            'event_key': event_w
        }
    )
    out.layout = widgets.Layout(
        width=f'{int(figsize[0]*100)}px',
        height=f'{int(figsize[1]*100)}px'
    )

    display(ui, out)






# #Install dependencies
# import matplotlib.pyplot as plt
# from matplotlib.colors import LinearSegmentedColormap
# import matplotlib.pyplot as plt
# import ipywidgets as widgets
# from IPython.display import display
# from IPython.display import clear_output


# def plot1D_interactive_p(
#     data: pd.DataFrame,
#     axes_options: list[str]  = None,
#     event_options: list[str] = None
# ):
#     """
#     Interactive time‐series plot for IMU data.

#     Parameters
#     ----------
#     data : DataFrame
#         Must contain columns 'session', 'player_id', 'ts in ms', plus any sensor or event cols.
#     axes_options : list of str, optional
#         Keys for the “Signal” dropdown.  Must match keys in the internal col_map.
#         Default: ['accelerometer_i','gyroscope_i','quaternion_i',
#                   'speed_l','direction_l','acceleration_l',
#                   'position_i','positions_l']
#     event_options : list of str, optional
#         Which event columns to include in the “Event” toggle.  Default:
#             ["None",
#              "acceleration_event",
#              "deceleration_event",
#              "sprint_event",
#              "change_of_direction_event"]
#     """
#     df = data.copy()

#     # 1) build lookup dicts
#     players_per_session = {
#         sess: sorted(g['player_id'].unique())
#         for sess, g in df.groupby('session', sort=True)
#     }
#     time_bounds = {
#         (sess, pid): (int(g['ts in ms'].min()), int(g['ts in ms'].max()))
#         for (sess, pid), g in df.groupby(['session','player_id'], sort=False)
#     }

#     # 2) default dropdown choices
#     default_axes  = [
#         'accelerometer_i','gyroscope_i','quaternion_i',
#         'speed_l','direction_l','acceleration_l',
#         'position_i','positions_l'
#     ]
#     default_events = [
#         "None",
#         "acceleration_event",
#         "deceleration_event",
#         "sprint_event",
#         "change_of_direction_event"
#     ]

#     axes_opts  = axes_options  or default_axes
#     event_opts = event_options or default_events

#     # 3) create widgets
#     sess_w   = widgets.Dropdown(options=list(players_per_session.keys()), description='Session:')
#     player_w = widgets.Dropdown(description='Player:')
#     time_w   = widgets.IntRangeSlider(description='Time (ms):', layout=widgets.Layout(width='80%'))
#     axes_w   = widgets.Dropdown(options=axes_opts,  description='Signal:')
#     event_w  = widgets.ToggleButtons(options=event_opts, description='Event:')

#     # 4) session → player update
#     def _on_session_change(change):
#         player_w.options = players_per_session.get(change['new'], [])
#     sess_w.observe(_on_session_change, names='value')

#     # 5) player → time slider update
#     def _on_player_change(change):
#         bounds = time_bounds.get((sess_w.value, change['new']), (0,0))
#         time_w.min, time_w.max = bounds
#         time_w.value = bounds
#     player_w.observe(_on_player_change, names='value')

#     # 6) initialize both so slider has correct range on first draw
#     _on_session_change({'new': sess_w.value})
#     _on_player_change({'new': player_w.value})

#     ui = widgets.VBox([sess_w, player_w, time_w, axes_w, event_w])

#     # 7) mapping dropdown key → actual DataFrame columns
#     col_map = {
#         'accelerometer_i': ['accelerometer x','accelerometer y','accelerometer z'],
#         'gyroscope_i':     ['gyroscope x','gyroscope y','gyroscope z'],
#         'quaternion_i':    ['quaternion i','quaternion j','quaternion k','quaternion w'],
#         'speed_l':         ['speed in m/s'],
#         'direction_l':     ['direction of movement in deg'],
#         'acceleration_l':  ['acceleration in m/s2'],
#         'position_i':      ['x in m_inertial','y in m_inertial','z in m_inertial'],
#         'positions_l':     ['x in m_pos','y in m_pos','z in m_pos'],
#     }

#     # 8) the plotting callback
#     def _plot(session, player, t_range, axes_sel, event_sel):
#         clear_output(wait=True)
#         sub = (
#             df[(df['session']==session) & (df['player_id']==player)]
#               .loc[lambda d: (d['ts in ms']>=t_range[0]) & (d['ts in ms']<=t_range[1])]
#               .sort_values('ts in ms')
#         )

#         plot_cols = [c for c in col_map.get(axes_sel, []) if c in sub.columns]
#         if not plot_cols:
#             print(f"No data found for signal {axes_sel!r}")
#             return

#         fig, ax = plt.subplots(figsize=(10, 4))
#         for c in plot_cols:
#             ax.plot(sub['ts in ms'], sub[c], label=c)

#         # overlay event‐points on each curve
#         if event_sel != "None" and event_sel in sub.columns:
#             ev = sub[sub[event_sel] != 0]
#             for i, c in enumerate(plot_cols):
#                 ax.scatter(
#                     ev['ts in ms'],
#                     ev[c],
#                     color='red',
#                     s=30,
#                     alpha=0.6,
#                     label=(f"{event_sel} event" if i==0 else None),
#                     clip_on=False
#                 )

#         ax.set_title(f"Session {session} — Player {player} ({axes_sel})")
#         ax.set_xlabel("Timestamp (ms)")
#         ax.set_ylabel("Value")
#         ax.legend(loc='upper right')
#         ax.grid(True, linestyle='--', alpha=0.3)
#         plt.tight_layout()
#         plt.show()

#     # 9) hook it all up
#     out = widgets.interactive_output(
#         _plot,
#         {
#             'session':  sess_w,
#             'player':   player_w,
#             't_range':  time_w,
#             'axes_sel': axes_w,
#             'event_sel':event_w
#         }
#     )

#     display(ui, out)

