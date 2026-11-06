# ══════════════════════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════════════════════

import pandas as pd
import streamlit as st
from st_aggrid import AgGrid, GridOptionsBuilder

from core import CATEGORIES, CONDITIONS, DB, FEATURE_NAMES, record, save_db, templates
from ui import COL, confirm_dialog, esc, grid_theme, kpi_row, kv_block, page_header, plot_s11

def database():
    page_header('Database', 'Antennas enrolled on this system and their fingerprint templates.')
    if not DB:
        st.info('No antennas enrolled yet. Go to Enroll Antenna.')
        return
    rows = [(n, DB[n]['category'], c, len(DB[n]['conditions'][c]['measurements']), *t)
            for n, c, t in templates()]
    df_db = pd.DataFrame(rows, columns=['Antenna', 'Category', 'Condition', 'Measurements', *FEATURE_NAMES])
    per_cat = pd.Series({n: a['category'] for n, a in DB.items()}).value_counts()
    kpi_row([('Antennas', len(DB), f'{len(per_cat)} categories', 'antenna'),
             ('Templates', len(df_db), 'antenna × condition', 'layers'),
             ('Measurements', int(df_db['Measurements'].sum()), 'used for training', 'wave'),
             ('Conditions', df_db['Condition'].nunique(), f'of {len(CONDITIONS)} measurement conditions', 'grid')])
    st.write('')
    c1, c2, c3 = st.columns(3)
    cat_f = c1.selectbox('Category', ['All'] + CATEGORIES)
    cond_f = c2.selectbox('Condition', ['All'] + CONDITIONS)
    search = c3.text_input('Search', placeholder='Antenna ID, category or condition')
    view = df_db
    if cat_f != 'All':
        view = view[view['Category'] == cat_f]
    if cond_f != 'All':
        view = view[view['Condition'] == cond_f]
    if search:
        text = view['Antenna'] + ' ' + view['Category'] + ' ' + view['Condition']
        view = view[text.str.contains(search.strip(), case=False, regex=False)]
    view = view.sort_values(['Antenna', 'Condition']).reset_index(drop=True)
    view[FEATURE_NAMES] = view[FEATURE_NAMES].round(4)
    # Click a row to select it; Ctrl/Shift-click or the checkboxes select a group; the header box selects all
    gb = GridOptionsBuilder.from_dataframe(view)
    gb.configure_default_column(sortable=True, resizable=True)
    gb.configure_grid_options(rowSelection={'mode': 'multiRow', 'checkboxes': True, 'headerCheckbox': True,
                                            'selectAll': 'filtered', 'enableClickSelection': True},
                              suppressCellFocus=True)
    grid = AgGrid(view, gridOptions=gb.build(), height=420, update_on=['selectionChanged'], theme=grid_theme(),
                  key=f'db_table_{st.session_state.get("db_grid_ver", 0)}', show_toolbar=False)

    sel = grid.selected_rows
    sel = [] if sel is None else (sel.to_dict('records') if isinstance(sel, pd.DataFrame) else list(sel))
    picked = [(r['Antenna'], r['Condition']) for r in sel
              if r['Condition'] in DB.get(r['Antenna'], {}).get('conditions', {})]

    # Selection toolbar
    info, b2 = st.columns([5, 1], vertical_alignment='center')
    info.caption(f'Showing {len(view)} of {len(df_db)} templates · {len(picked)} selected')
    if b2.button(f'Delete selected ({len(picked)})', key='danger_delete_selected', use_container_width=True,
                 disabled=not picked):
        confirm_delete(picked)

    if len(picked) == 1:
        show_template(*picked[0])
    elif len(picked) > 1:
        compare_templates(picked)

    with st.expander('Manage database'):
        confirm = st.checkbox('I understand this deletes all enrolled antennas')
        if st.button('Clear database', key='danger_clear_db', disabled=not confirm):
            confirm_dialog(f'Delete **all {len(DB)} enrolled antennas** and their templates?', clear_database,
                           button='Clear database')


def clear_database():
    record('Cleared database', f'{len(DB)} antennas · {len(templates())} templates')
    DB.clear()
    save_db()


@st.dialog('Delete templates')
def confirm_delete(picked):
    names = sorted({n for n, _ in picked})
    whole = [n for n in names if set(DB[n]['conditions']) <= {c for m, c in picked if m == n}]
    st.markdown(f'Delete **{len(picked)} template{"s" if len(picked) > 1 else ""}** from '
                f'**{len(names)} antenna{"s" if len(names) > 1 else ""}**?')
    if whole:
        st.caption(f'Every condition is selected for {", ".join(whole)}, so '
                   f'{"these antennas are" if len(whole) > 1 else "this antenna is"} removed completely.')
    st.dataframe(pd.DataFrame(picked, columns=['Antenna', 'Condition']), hide_index=True,
                 use_container_width=True, height=min(36 * len(picked) + 38, 260))
    st.caption('This cannot be undone.')
    c1, c2 = st.columns(2)
    if c1.button('Cancel', use_container_width=True):
        st.rerun()
    if c2.button('Delete', key='danger_confirm_templates', use_container_width=True):
        for n, c in picked:
            DB[n]['conditions'].pop(c, None)
            if not DB[n]['conditions']:
                del DB[n]
        record('Deleted templates', f'{len(picked)} template{"s" if len(picked) > 1 else ""}: '
               + ', '.join(f'{n} · {c}' for n, c in picked))
        save_db()
        st.session_state.db_grid_ver = st.session_state.get('db_grid_ver', 0) + 1   # reset the grid selection
        st.rerun()


def show_template(name, cond):
    """One selected row → S11 curve + fingerprint features of that antenna/condition."""
    entry = DB[name]['conditions'][cond]
    t = entry['template']
    st.write('')
    left, right = st.columns([2, 1])
    with left.container(border=True, key='panel_db_s11'):
        st.markdown(f'<div class="sec">S11 response · {esc(name)} ({esc(cond)})</div>', unsafe_allow_html=True)
        if entry.get('curve') is not None:
            plot_s11([(*entry['curve'], f'{name} · {cond}', COL['accent'])], None, size=(8, 3.4))
        else:
            st.info('No S11 curve stored for this template.')
    with right.container(border=True, key='panel_db_features'):
        st.markdown('<div class="sec">Fingerprint features</div>', unsafe_allow_html=True)
        kv_block([('Antenna ID', name), ('Category', DB[name]['category']), ('Condition', cond),
                  ('Measurements', len(entry['measurements'])),
                  ('Resonance frequency', f'{t[0]:.3f} GHz'), ('S11 minimum', f'{t[1]:.2f} dB'),
                  ('Bandwidth (−10 dB)', f'{t[2]:.3f} GHz'), ('Mean S11', f'{t[3]:.2f} dB'),
                  ('Std S11', f'{t[4]:.3f} dB'), ('S11 maximum', f'{t[5]:.2f} dB'),
                  ('Variance S11', f'{t[7]:.3f}'), ('Enrolled', DB[name]['enrolled'])])


COMPARE_COLORS = ['#2F7BFF', '#F5A524', '#22C55E', '#E5484D', '#A855F7',
                  '#14B8A6', '#EC4899', '#84CC16', '#F97316', '#94A3B8']
FEATURE_LABELS = {'f_res': 'Resonance frequency (GHz)', 'S11_min': 'S11 minimum (dB)', 'BW': 'Bandwidth −10 dB (GHz)',
                  'mean_s11': 'Mean S11 (dB)', 'std_s11': 'Std S11 (dB)', 'S11_max': 'S11 maximum (dB)',
                  'S11_min_val': 'S11 minimum value (dB)', 'var_s11': 'Variance S11'}


def compare_templates(picked):
    """Several selected rows → overlaid S11 curves and a side-by-side feature table."""
    st.write('')
    shown = picked[:len(COMPARE_COLORS)]
    with st.container(border=True, key='panel_cmp_s11'):
        st.markdown(f'<div class="sec">S11 response · {len(picked)} templates</div>', unsafe_allow_html=True)
        curves = [(*DB[n]['conditions'][c]['curve'], f'{n} · {c}', col)
                  for (n, c), col in zip(shown, COMPARE_COLORS) if DB[n]['conditions'][c].get('curve') is not None]
        if curves:
            plot_s11(curves, None, size=(11, 3.8))
        if len(picked) > len(shown):
            st.caption(f'Showing the first {len(shown)} curves; the feature table below lists all {len(picked)}.')

    with st.container(border=True, key='panel_cmp_features'):
        st.markdown('<div class="sec">Fingerprint features</div>', unsafe_allow_html=True)
        feats = pd.DataFrame({f'{n} · {c}': DB[n]['conditions'][c]['template'] for n, c in picked},
                             index=[FEATURE_LABELS[f] for f in FEATURE_NAMES])
        feats['Spread (max − min)'] = feats.max(axis=1) - feats.min(axis=1)
        st.dataframe(feats.style.format('{:.4f}'), use_container_width=True)
