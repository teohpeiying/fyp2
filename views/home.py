# ══════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════

from datetime import datetime

import streamlit as st

from core import DB, LOG, templates
from ui import PAGES, kpi_row, log_table, page_header

def home():
    h, act = st.columns([2, 1], vertical_alignment='center')
    with h:
        page_header('Overview', "Authenticate IoT devices using their antenna's S11 fingerprint.")
    with act:
        _, b1, b2 = st.columns([0.2, 1, 1.15])
        if b1.button('Enroll antenna', icon=':material/add:', use_container_width=True):
            st.switch_page(PAGES['enroll'])
        if b2.button('Authenticate device', icon=':material/verified_user:', type='primary', use_container_width=True):
            st.switch_page(PAGES['authenticate'])

    n_templates = len(templates()) if DB else 0
    accepts = sum(1 for r in LOG if r['result'] == 'ACCEPTED')
    rate = accepts / len(LOG) if LOG else None
    kpi_row([('Enrolled antennas', len(DB), f'{len(set(a["category"] for a in DB.values()))} categories · '
                                             f'{n_templates} templates', 'antenna'),
             ('Authentications', len(LOG), f'{accepts} accepted · {len(LOG) - accepts} rejected', 'shield'),
             ('Acceptance rate', f'{rate * 100:.1f}%' if LOG else '—', 'Across all attempts', 'chart', rate or 0)])

    st.markdown('<div class="sec" style="margin-top:26px">How it works</div>', unsafe_allow_html=True)
    steps = [('01', 'Enroll', 'Upload S11 measurements to create antenna fingerprints.', 'enroll', 'Enroll antenna'),
             ('02', 'Authenticate', 'Compare a device measurement against enrolled fingerprints.', 'authenticate',
              'Authenticate device'),
             ('03', 'Review', 'Inspect enrolled antennas and the history of authentication decisions.', 'results',
              'View results')]
    for col, (n, title, desc, page, link) in zip(st.columns(3), steps):
        with col.container(key=f'step_{n}'):
            st.markdown(f'<div class="step"><div class="num">{n}</div><div><div class="h">{title}</div>'
                        f'<div class="d">{desc}</div></div></div>', unsafe_allow_html=True)
            st.page_link(PAGES[page], label=f'{link} →')

    st.write('')
    with st.container(key='recent'):
        t, v = st.columns([4, 1], vertical_alignment='center')
        t.markdown(f'<div class="sec" style="margin:0">Recent authentications</div>'
                   f'<div class="subt" style="margin-top:2px">{datetime.now():%d %b %Y}</div>', unsafe_allow_html=True)
        with v.container(key='viewall'):
            st.page_link(PAGES['results'], label='View all →')
        if LOG:
            log_table(LOG[-6:][::-1], short_time=True)
        else:
            st.caption('No authentications yet. Enroll antennas, then authenticate a device.')
