# ══════════════════════════════════════════════════════════════════════════
# HISTORY
# ══════════════════════════════════════════════════════════════════════════

from datetime import datetime

import pandas as pd
import streamlit as st
from st_aggrid import AgGrid, GridOptionsBuilder

from core import ACTIVITY, OPERATORS, record, save_db
from ui import confirm_dialog, grid_theme, kpi_row, page_header

def history():
    me = st.session_state.operator
    admin = me['role'] == 'Administrator'
    page_header('History', 'Every action taken by operators on this system.' if admin else
                'Every action you have taken on this system.')
    rows = ACTIVITY if admin else [a for a in ACTIVITY if a['operator'] == me['id']]
    if not rows:
        st.info('No activity recorded yet.')
        return
    df = pd.DataFrame(rows[::-1]).reindex(columns=['time', 'operator', 'action', 'details'])
    df['name'] = df['operator'].map(lambda k: OPERATORS.get(k, {}).get('name', 'Removed account'))
    today = f'{datetime.now():%Y-%m-%d}'
    kpi_row([('Activities', len(df), f'since {df["time"].iloc[-1][:10]}', 'layers'),
             ('Today', int(df['time'].str.startswith(today).sum()), 'actions today', 'calendar'),
             ('Operators', df['operator'].nunique(), 'with recorded activity', 'shield'),
             ('Sign-ins', int((df['action'] == 'Signed in').sum()), 'successful', 'check')])
    st.write('')

    c1, c2, c3 = st.columns(3)
    ops = sorted(df['operator'].unique())
    who = c1.selectbox('Operator', ['All operators'] + ops, disabled=not admin,
                       format_func=lambda k: k if k == 'All operators' else f'{k} · {OPERATORS.get(k, {}).get("name", "removed")}')
    acts = c2.multiselect('Action', sorted(df['action'].unique()), placeholder='All actions')
    first, last = pd.to_datetime(df['time'].iloc[-1]).date(), pd.to_datetime(df['time'].iloc[0]).date()
    dates = c3.date_input('Date range', (first, last), min_value=first, max_value=last)

    view = df
    if who != 'All operators':
        view = view[view['operator'] == who]
    if acts:
        view = view[view['action'].isin(acts)]
    if isinstance(dates, (tuple, list)) and len(dates) == 2:
        day = view['time'].str[:10]
        view = view[(day >= f'{dates[0]}') & (day <= f'{dates[1]}')]

    table = view[['time', 'operator', 'name', 'action', 'details']].reset_index(drop=True)
    table.columns = ['Time', 'Operator ID', 'Name', 'Action', 'Details']
    # Select rows: click, Ctrl/Shift-click, checkboxes, header box = all. Only administrators can delete.
    gb = GridOptionsBuilder.from_dataframe(table)
    gb.configure_default_column(sortable=True, resizable=True)
    gb.configure_column('Details', flex=1, minWidth=320)
    gb.configure_grid_options(rowSelection={'mode': 'multiRow', 'checkboxes': True, 'headerCheckbox': True,
                                            'selectAll': 'filtered', 'enableClickSelection': True},
                              suppressCellFocus=True)
    grid = AgGrid(table, gridOptions=gb.build(), height=520, update_on=['selectionChanged'], theme=grid_theme(),
                  key=f'history_table_{st.session_state.get("history_grid_ver", 0)}', show_toolbar=False)
    sel = grid.selected_rows
    sel = [] if sel is None else (sel.to_dict('records') if isinstance(sel, pd.DataFrame) else list(sel))
    picked = [(r['Time'], r['Operator ID'], r['Action'], r['Details']) for r in sel]

    info, b1, b2 = st.columns([4, 1, 1], vertical_alignment='center')
    info.caption(f'Showing {len(view)} of {len(df)} activities · {len(picked)} selected')
    export = pd.DataFrame(sel).reindex(columns=table.columns) if picked else table      # selected rows, or all shown
    b1.download_button(f'Export selected ({len(picked)})' if picked else 'Export history (CSV)',
                       export.to_csv(index=False), 'operator_history.csv', 'text/csv', use_container_width=True)
    if admin and b2.button(f'Delete selected ({len(picked)})', key='danger_delete_history', use_container_width=True,
                           disabled=not picked):
        confirm_dialog(f'Delete **{len(picked)} history entr{"ies" if len(picked) > 1 else "y"}**?',
                       lambda: delete_history(picked), button='Delete')

def delete_history(picked):
    """Removes the selected entries (matched on time, operator, action and details) — administrators only."""
    if st.session_state.operator['role'] != 'Administrator':
        return
    gone = pd.Series(picked).value_counts().to_dict()
    keep = []
    for a in ACTIVITY:
        k = (a['time'], a['operator'], a['action'], a['details'])
        if gone.get(k, 0):
            gone[k] -= 1
        else:
            keep.append(a)
    removed = len(ACTIVITY) - len(keep)
    ACTIVITY[:] = keep
    record('Deleted history entries', f'{removed} entr{"ies" if removed != 1 else "y"}')
    save_db()
    st.session_state.history_grid_ver = st.session_state.get('history_grid_ver', 0) + 1
