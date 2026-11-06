# ══════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core import LOG, LOG_COLUMNS, record, save_db
from ui import COL, PANEL_H, bar_list, confirm_dialog, kpi_row, log_table, page_header

def recent_log_table(rows):
    df = pd.DataFrame(rows).reindex(columns=LOG_COLUMNS)
    df.loc[df['result'] == 'REJECTED', 'antenna'] = 'Unknown'
    df['operator'] = df['operator'].fillna('—').replace('', '—')
    df.columns = ['Time', 'File', 'Antenna', 'Category', 'Result', 'Operator']
    colors = {'ACCEPTED': f'color:{COL["ok"]};font-weight:600', 'REJECTED': f'color:{COL["bad"]};font-weight:600'}
    return df, df.style.map(lambda v: colors.get(v, ''), subset=['Result'])


def results():
    page_header('Results & Metrics', 'History of authentication decisions.')
    if not LOG:
        st.info('No authentications yet.')
        return
    df_log, styled = recent_log_table(LOG[::-1])
    accepts = int((df_log['Result'] == 'ACCEPTED').sum())
    kpi_row([('Authentications', len(df_log), f'since {df_log["Time"].iloc[-1][:10]}', 'shield'),
             ('Accepted', accepts, 'access granted', 'check'), ('Rejected', len(df_log) - accepts, 'access denied', 'x'),
             ('Acceptance rate', f'{accepts / len(df_log) * 100:.1f}%', 'all attempts', 'chart', accepts / len(df_log))])
    st.write('')
    counts = pd.crosstab(df_log['Category'], df_log['Result']).reindex(columns=['ACCEPTED', 'REJECTED'], fill_value=0)
    c1, c2 = st.columns(2)
    with c1.container(border=True, height=PANEL_H, key='panel_bycat'):
        st.markdown('<div class="sec">Results by category</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5.6, 2.6))
        counts.plot(kind='barh', ax=ax, color=[COL['ok'], COL['bad']], width=0.7)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set_xlabel('Attempts'); ax.set_ylabel(''); ax.grid(True, axis='x', alpha=0.6, lw=0.6)
        ax.legend(['Accepted', 'Rejected'], loc='lower right')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with c2.container(border=True, height=PANEL_H, key='panel_summary'):
        st.markdown('<div class="sec">Acceptance rate by category</div>', unsafe_allow_html=True)
        rate = counts['ACCEPTED'] / counts.sum(axis=1)
        bar_list([(f'{c} · {int(counts.loc[c].sum())} attempt{"s" if counts.loc[c].sum() != 1 else ""}', r, f'{r * 100:.0f}%')
                  for c, r in rate.sort_values(ascending=False).items()], all_accent=True)

    with st.container(border=True, key='panel_log'):
        st.markdown('<div class="sec">Authentication log</div>', unsafe_allow_html=True)
        log_table(LOG[::-1], max_height=520)

    c1, c2, _, _ = st.columns(4)
    c1.download_button('Export log (CSV)', df_log.to_csv(index=False), 'auth_log.csv', 'text/csv',
                       use_container_width=True)
    if st.session_state.operator['role'] == 'Administrator' and             c2.button('Clear log', key='danger_clear_log', use_container_width=True):     # administrators only
        confirm_dialog(f'Delete **all {len(LOG)} entries** in the authentication log?', clear_log, button='Clear log')


def clear_log():
    if st.session_state.operator['role'] != 'Administrator':
        return
    record('Cleared authentication log', f'{len(LOG)} entries')
    LOG.clear()
    save_db()
