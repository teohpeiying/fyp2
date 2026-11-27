# ── Antenna PUF Authentication System ──────────────────────────────────────
# Run with:  streamlit run app.py
# Keep the ".streamlit" folder (config.toml) next to this file for the console theme.
#
# This file only puts the app together. The code lives in:
#   core.py   settings, measurement files, the antenna database, the 3-layer authentication pipeline
#   ui.py     colours, page style, icons and shared widgets
#   views/    one file per page: home, enroll, authenticate, database, results, history, account, sign_in

from datetime import datetime

import pandas as pd
import streamlit as st

st.set_page_config(page_title='Antenna PUF Authentication', page_icon='📡', layout='wide')

from core import DB, LOG, OPERATORS, refresh_data, templates
from ui import COL, SB, apply_style, esc, icon, logo, theme
from views.account import account_page
from views.authenticate import authenticate_page
from views.database import database
from views.enroll import enroll
from views.history import history
from views.home import home
from views.results import results
from views.sign_in import SESSION_MINUTES, confirm_sign_out, login_page, sign_out

refresh_data()
apply_style()

# White name on the navy sidebar; when the sidebar is collapsed the logo sits on the page header,
# so that copy uses the page's text colour (dark in light mode).
st.logo(logo('#FFFFFF', 'sidebar'), size='large', icon_image=logo(COL['text'], theme()))


# Session checks: inactivity timeout, and the account must still exist in the shared operator list
if 'operator' in st.session_state:
    acct = OPERATORS.get(st.session_state.operator['id'])
    if acct is None:                                    # removed by an administrator
        sign_out(); st.session_state.signin_note = 'Your operator account was removed. Contact an administrator.'
    elif datetime.now() - st.session_state.get('last_active', datetime.now()) > pd.Timedelta(minutes=SESSION_MINUTES):
        sign_out(f'Automatic, after {SESSION_MINUTES} minutes of inactivity')
        st.session_state.signin_note = f'Signed out after {SESSION_MINUTES} minutes of inactivity.'
    else:
        st.session_state.operator.update(name=acct['name'], role=acct['role'])   # keep name / role in sync
        st.session_state.last_active = datetime.now()

if 'operator' not in st.session_state:
    st.navigation([st.Page(login_page, title='Sign in', icon=':material/lock:')], position='hidden').run()
    st.stop()

PAGES = st.session_state.pages = {
    'home':         st.Page(home,              title='Overview',            icon=':material/space_dashboard:', default=True),
    'enroll':       st.Page(enroll,            title='Enroll Antenna',      icon=':material/add_circle:'),
    'authenticate': st.Page(authenticate_page, title='Authenticate Device', icon=':material/verified_user:'),
    'database':     st.Page(database,          title='Database',            icon=':material/database:'),
    'results':      st.Page(results,           title='Results & Metrics',   icon=':material/monitoring:'),
    'history':      st.Page(history,           title='History',             icon=':material/history:'),
    'account':      st.Page(account_page,      title='Account',             icon=':material/manage_accounts:'),
}

pg = st.navigation(list(PAGES.values()))

# Header band: breadcrumb · date · operator account (menu with sign-out)
me = st.session_state.operator
initials = ''.join(w[0] for w in me['name'].split()[:2]).upper()
now = datetime.now()
with st.container(key='band'):
    c_crumb, c_date, c_acct, c_menu = st.columns([5, 2.1, 2.1, 0.45], vertical_alignment='center', gap='small')
    # Breadcrumb: "Dashboard" is a link back to Overview
    with c_crumb.container(key='crumb', horizontal=True, vertical_alignment='center', gap=None):
        st.page_link(PAGES['home'], label='Dashboard')
        st.markdown(f'<div class="crumb"><span>/</span><b>{esc(pg.title)}</b></div>', unsafe_allow_html=True)
    c_date.markdown(f'<div class="date">{icon("calendar", 20)}{now:%a, %d %b %Y} &nbsp;•&nbsp; {now:%H:%M}</div>',
                    unsafe_allow_html=True)
    c_acct.markdown(f'<div class="acct"><div class="av">{esc(initials)}</div><div class="who"><b>{esc(me["name"])}</b>'
                    f'<span>{esc(me["role"])} · {esc(me["id"])}</span></div></div>', unsafe_allow_html=True)
    with c_menu.popover(''):
        st.markdown(f'**{esc(me["name"])}**<br><span style="color:{COL["muted"]};font-size:14px">'
                    f'{esc(me["role"])} · {esc(me["id"])}</span>', unsafe_allow_html=True)
        if st.button('Manage account', icon=':material/manage_accounts:', key='manage_account',
                     use_container_width=True):
            st.switch_page(PAGES['account'])

pg.run()

# System status (drawn after the page so it reflects the latest authentication)
ready = len(DB) >= 2
last = LOG[-1] if LOG else None
st.sidebar.markdown(
    f'<div class="status"><details open><summary class="h" title="Show / hide system status" '
    f'style="color:{SB["ok"] if ready else "#FBBF24"}">'
    f'<i style="background:{SB["ok"] if ready else "#FBBF24"}"></i>'
    f'{"System ready" if ready else "Enrollment required"}<span class="chev">{icon("chev_right", 18)}</span></summary>'
    f'<div class="r">Antennas<b>{len(DB)}</b></div>'
    f'<div class="r">Templates<b>{len(templates()) if DB else 0}</b></div>'
    f'<div class="r">Last check<b>{last["time"][11:] if last else "—"}</b></div>'
    f'<div class="r">Last result<b style="color:{SB["ok"] if last and last["result"] == "ACCEPTED" else SB["bad"] if last else SB["text"]}">'
    f'{last["result"].title() if last else "—"}</b></div></details></div>', unsafe_allow_html=True)
if st.sidebar.button('Sign out', icon=':material/logout:', key='signout_sidebar', use_container_width=True):
    confirm_sign_out()
