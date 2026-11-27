# ── Shared look and feel: colours, page style, icons and the widgets every page uses ──

import html
import os
import tempfile

import matplotlib.pyplot as plt
import streamlit as st
from st_aggrid import StAggridTheme

from core import ADD_NEW, SessionValue

# ── Visual design ──────────────────────────────────────────────────────────
# Navy sidebar, vivid blue accent, rounded cards. Green / red are used only for decisions.
DESIGNS = {
    'dark': {'bg': '#0A1220', 'panel': '#0F1A2B', 'panel2': '#15233A', 'border': '#22324A', 'divider': '#1A273B',
             'text': '#F1F5FB', 'muted': '#A7B4C7', 'faint': '#6F8098', 'accent': '#2F7BFF', 'accent_soft': '#13284A',
             'accent_text': '#5B9BFF', 'ok': '#22C55E', 'ok_soft': '#0F2E21', 'bad': '#F05252', 'bad_soft': '#3A1518',
             'warn': '#F59E0B', 'on_status': '#FFFFFF', 'chip': '#18263C', 'curve2': '#C9D3E1',
             'shadow': '0 1px 2px rgba(0,0,0,.25)'},
    'light': {'bg': '#F4F6FA', 'panel': '#FFFFFF', 'panel2': '#F1F4F8', 'border': '#C3CDDA', 'divider': '#DCE3EC',
              'text': '#0F1B2D', 'muted': '#5A6A80', 'faint': '#8C99AB', 'accent': '#1463F3', 'accent_soft': '#E8F0FE',
              'accent_text': '#1463F3', 'ok': '#16A34A', 'ok_soft': '#DCFCE7', 'bad': '#DC2626', 'bad_soft': '#FEE2E2',
              'warn': '#D97706', 'on_status': '#FFFFFF', 'chip': '#EEF2F7', 'curve2': '#5A6A80',
              'shadow': '0 1px 2px rgba(16,24,40,.06), 0 2px 8px rgba(16,24,40,.06)'},
}
SIDEBAR = {'bg': '#0B1A33', 'bg2': '#0A1528', 'text': '#FFFFFF', 'muted': '#C3CEDE', 'faint': '#8091AB',
           'hover': 'rgba(255,255,255,.06)', 'active': '#1652D6', 'active_border': '#2E6BEA',
           'panel': 'rgba(255,255,255,.03)', 'border': '#22324D', 'ok': '#34D399', 'bad': '#F87171'}



def theme():
    """'light' or 'dark' — the theme of the current browser session."""
    return 'light' if getattr(getattr(st.context, 'theme', None), 'type', None) == 'light' else 'dark'


COL = SessionValue(lambda: DESIGNS[theme()])
SB = SIDEBAR
PAGES = SessionValue(lambda: st.session_state.pages)   # page objects, set by app.py (used for page links)


def apply_style():
    """Called by app.py on every run: page CSS and chart colours for the current theme."""
    _theme = theme()

    # Light mode: text boxes and dropdowns get a visible outline (Streamlit draws them as a grey fill only)
    LIGHT_INPUTS = (f'[data-testid="stTextInputRootElement"], [data-testid="stSelectbox"] [role="group"], '
                    f'[data-testid="stMultiSelect"] [role="group"], [data-testid="stDateInputField"], '
                    f'[data-baseweb="textarea"] {{ border: 1px solid {COL["border"]} !important; }}'
                    if _theme == 'light' else '')



    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');
    html, body, .stApp, .stApp p, .stApp label, .stApp button, .stApp input {{ font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }}
    .stApp {{ background: {COL['bg']}; }}
    .mono {{ font-family: 'IBM Plex Mono', Consolas, monospace; }}

    /* ── Page frame ── */
    .block-container {{ max-width: none; padding: 0 2.5rem 3rem 2.5rem; }}
    header[data-testid="stHeader"] {{ background: transparent; pointer-events: none; }}
    header[data-testid="stHeader"] * {{ pointer-events: none; }}
    header[data-testid="stHeader"] button, header[data-testid="stHeader"] button *, header[data-testid="stHeader"] a {{ pointer-events: auto; }}
    [data-testid="stAppDeployButton"] {{ display: none; }}

    /* ── Header band: breadcrumb · date · operator ── */
    .st-key-band {{ height: 72px !important; min-height: 72px; flex: 0 0 72px !important; box-sizing: border-box;
                    margin: -1rem -2.5rem 26px; width: calc(100% + 5rem) !important; max-width: none !important;
                    padding: 0 3rem 0 2.5rem !important; justify-content: center;
                    border-bottom: 1px solid {COL['border']}; background: {COL['panel'] if _theme == 'light' else COL['bg']}; }}
    /* one row, centred on one line: breadcrumb takes the free space, date · account · menu sit at the right end */
    .st-key-band [data-testid="stHorizontalBlock"] {{ align-items: center !important; flex-wrap: nowrap !important; gap: 18px !important; }}
    .st-key-band [data-testid="stColumn"] {{ flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }}
    .st-key-band [data-testid="stColumn"]:first-child {{ flex: 1 1 auto !important; }}
    .st-key-band [data-testid="stColumn"]:last-child {{ margin-left: -10px; }}
    .st-key-band [data-testid="stMarkdownContainer"] {{ margin-bottom: 0 !important; }}
    .st-key-band [data-testid="stColumn"] {{ margin-top: 0 !important; margin-bottom: 0 !important; }}
    .st-key-band .crumb, .st-key-band .date, .st-key-band .acct {{ height: 40px; display: flex; align-items: center; white-space: nowrap; }}
    header[data-testid="stHeader"] {{ height: 72px; min-height: 72px; }}
    .st-key-band [data-testid="stPopover"] button {{ border: none; background: transparent; box-shadow: none; min-height: 40px;
                                                   padding: 0 6px; color: {COL['muted']}; }}
    .st-key-band [data-testid="stPopover"] button:hover {{ background: {COL['panel2']}; color: {COL['text']}; }}
    .acct {{ display: flex; align-items: center; gap: 12px; }}
    section[data-testid="stSidebar"] .stButton button {{ background: transparent; border: 1px solid {SB['border']}; color: {SB['muted']};
                                                       margin: 14px 12px 0; width: calc(100% - 24px); }}
    section[data-testid="stSidebar"] .stButton button:hover {{ border-color: {SB['bad']}; color: {SB['bad']}; }}
    .band {{ display: flex; justify-content: space-between; align-items: center; height: 64px;
             margin: -1rem -2.5rem 26px; padding: 0 4.5rem 0 2.5rem; border-bottom: 1px solid {COL['border']};
             background: {COL['panel'] if _theme == 'light' else COL['bg']}; }}
    .crumb {{ font-size: 15px; color: {COL['muted']}; }}
    .crumb span {{ margin: 0 10px; color: {COL['faint']}; }}
    .crumb b {{ color: {COL['accent_text']}; font-weight: 600; }}
    .band .right {{ display: flex; align-items: center; gap: 20px; }}
    .date {{ display: flex; align-items: center; gap: 8px; color: {COL['muted']}; font-size: 14px;
                   padding-right: 20px; border-right: 1px solid {COL['border']}; height: 40px; white-space: nowrap; }}
    .date svg {{ color: {COL['muted']}; }}
    .acct {{ position: relative; }}
    .acct summary {{ list-style: none; display: flex; align-items: center; gap: 12px; cursor: pointer; }}
    .acct summary::-webkit-details-marker {{ display: none; }}
    .acct .av {{ width: 40px; height: 40px; border-radius: 50%; background: {COL['accent']}; color: #fff; font-weight: 700;
                 display: flex; align-items: center; justify-content: center; font-size: 16px; }}
    .acct .who b {{ display: block; font-size: 15px; color: {COL['text']}; line-height: 1.25; font-weight: 600; }}
    .acct .who span {{ font-size: 13px; color: {COL['muted']}; }}
    .acct .chev {{ color: {COL['muted']}; }}
    .acct .menu {{ position: absolute; right: 0; top: 50px; min-width: 200px; background: {COL['panel']};
                   border: 1px solid {COL['border']}; border-radius: 10px; box-shadow: 0 8px 24px rgba(0,0,0,.18);
                   padding: 6px; z-index: 1000; }}
    .acct .menu div {{ padding: 10px 12px; font-size: 13px; color: {COL['muted']}; border-bottom: 1px solid {COL['divider']}; }}
    .acct .menu a {{ display: flex; align-items: center; gap: 8px; padding: 10px 12px; border-radius: 8px;
                     color: {COL['bad']}; text-decoration: none; font-size: 14px; font-weight: 500; }}
    .acct .menu a:hover {{ background: {COL['bad_soft']}; }}

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {SB['bg']} 0%, {SB['bg2']} 100%);
                                         border-right: 1px solid {SB['border']}; }}
    section[data-testid="stSidebar"][aria-expanded="true"] {{ min-width: 336px !important; max-width: 336px !important; }}
    .stApp:has(section[data-testid="stSidebar"][aria-expanded="false"]) .st-key-band .crumb,
    .stApp:has(section[data-testid="stSidebar"][aria-expanded="false"]) .st-key-crumb {{ padding-left: 270px; }}
    /* Breadcrumb: Dashboard link · / · current page */
    .st-key-crumb {{ height: 40px; flex-wrap: nowrap !important; }}
    .st-key-crumb > div {{ width: auto !important; flex: 0 0 auto !important; }}
    .st-key-crumb [data-testid="stPageLink"] a {{ padding: 6px 4px 6px 8px !important; margin: 0 !important; border-radius: 8px; transition: background-color .2s ease; }}
    .st-key-crumb [data-testid="stPageLink"] a, .st-key-crumb [data-testid="stPageLink"] a * {{
        font-size: 15px !important; line-height: 1.4 !important; font-weight: 500 !important; }}
    .st-key-crumb [data-testid="stPageLink"] a p, .st-key-crumb [data-testid="stPageLink"] a span {{
        color: {COL['muted']} !important; transition: color .2s ease; }}
    .st-key-crumb .crumb, .st-key-crumb .crumb * {{ font-size: 15px !important; line-height: 1.4 !important;
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important; }}
    .st-key-crumb [data-testid="stPageLink"] a:hover {{ background: {COL['panel2']}; }}
    .st-key-crumb [data-testid="stPageLink"] a:hover p, .st-key-crumb [data-testid="stPageLink"] a:hover span {{ color: {COL['text']} !important; }}
    .st-key-crumb .crumb {{ padding-left: 0 !important; }}
    .st-key-crumb .crumb span {{ margin: 0 20px 0 0; }}
    .st-key-crumb {{ gap: 0 !important; }}
    .st-key-band .date svg {{ flex-shrink: 0; }}
    /* Account page: "My account" and "Change password" boxes share one height */
    .st-key-acct_me .kv, .st-key-acct_pw [data-testid="stForm"] {{ height: 372px; box-sizing: border-box; }}
    .st-key-acct_me .kv {{ display: flex; flex-direction: column; justify-content: space-between; }}
    .st-key-acct_me .kv > div {{ flex: 1; align-items: center; }}
    .st-key-acct_pw [data-testid="stForm"] {{ border: 1px solid {COL['border']}; border-radius: 12px; background: {COL['panel']}; }}
    /* Database page: S11 panel and feature panel stretch to the same height */
    [data-testid="stHorizontalBlock"]:has(.st-key-panel_db_s11) {{ align-items: stretch !important; }}
    [data-testid="stHorizontalBlock"]:has(.st-key-panel_db_s11) > [data-testid="stColumn"] {{ display: flex; flex-direction: column; }}
    [data-testid="stHorizontalBlock"]:has(.st-key-panel_db_s11) > [data-testid="stColumn"] div:has(> [class*="st-key-panel_db_"]),
    [data-testid="stHorizontalBlock"]:has(.st-key-panel_db_s11) [data-testid="stLayoutWrapper"]:has([class*="st-key-panel_db_"]) {{ flex: 1 1 auto; display: flex; flex-direction: column; }}
    .st-key-panel_db_s11, .st-key-panel_db_features {{ flex: 1 1 auto; justify-content: flex-start; }}
    .st-key-panel_db_features div:has(.kv) {{ flex: 1 1 auto; display: flex; flex-direction: column; }}
    .st-key-panel_db_features .kv {{ flex: 1 1 auto; height: auto; min-height: 362px; }}
    /* collapsed: give the whole width back to the page */
    section[data-testid="stSidebar"][aria-expanded="false"] {{ min-width: 0 !important; max-width: 0 !important; width: 0 !important;
                                                               border-right: none; overflow: hidden; }}
    section[data-testid="stSidebar"] > div {{ padding-top: 0; }}
    /* Sidebar does not scroll: everything fits, the empty space Streamlit adds at the bottom is removed */
    [data-testid="stSidebarContent"] {{ overflow: hidden !important; }}
    [data-testid="stSidebarUserContent"] {{ padding-bottom: 16px !important; }}
    [data-testid="stSidebarHeader"] {{ height: 72px; min-height: 72px; padding-top: 0 !important; padding-bottom: 0 !important;
                                       margin-bottom: 0.6rem; align-items: center; box-sizing: border-box; }}
    img[data-testid="stSidebarLogo"], img[data-testid="stLogo"] {{ height: 2.4rem; max-width: 100%; }}
    /* logo spans exactly the width of the navigation buttons below it (12px inset, 251px wide) */
    img[data-testid="stSidebarLogo"] {{ margin-left: 12px; width: 251px; height: auto; max-width: none; }}
    /* sidebar collapsed: the logo in the page header starts where the page content starts (40px) */
    img[data-testid="stHeaderLogo"] {{ margin-left: 24px; }}
    /* the « collapse-sidebar arrow is always shown, not only while hovering over the sidebar */
    [data-testid="stSidebarCollapseButton"] {{ visibility: visible !important; }}
    [data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] {{ color: {SB['muted']} !important; transition: color .2s ease; }}
    [data-testid="stSidebarCollapseButton"] button:hover [data-testid="stIconMaterial"] {{ color: {SB['text']} !important; }}
    [data-testid="stSidebarNavItems"] {{ padding: 14px 12px 0 12px; }}
    [data-testid="stSidebarNavItems"] li {{ margin-bottom: 8px; }}
    [data-testid="stSidebarNavLink"] {{ min-height: 54px; padding: 0 16px !important; gap: 14px; border-radius: 10px;
                                        border: 1px solid transparent; }}
    [data-testid="stSidebarNavLink"] p {{ font-size: 17px !important; font-weight: 500; color: {SB['muted']};
                                          white-space: nowrap; overflow: visible; text-overflow: clip; }}
    [data-testid="stSidebarNavLink"] span {{ overflow: visible !important; text-overflow: clip !important; max-width: none !important; }}
    [data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] {{ font-size: 25px !important; color: {SB['muted']}; }}
    [data-testid="stSidebarNavLink"]:hover {{ background: {SB['hover']}; }}
    [data-testid="stSidebarNavLink"]:hover p {{ color: {SB['text']}; }}
    [data-testid="stSidebarNavLink"][aria-current="page"] {{ background: linear-gradient(90deg, {SB['active']}, #1A5FE6);
        border-color: {SB['active_border']}; box-shadow: 0 4px 14px rgba(22,82,214,.35); }}
    [data-testid="stSidebarNavLink"][aria-current="page"] p {{ color: #FFFFFF; font-weight: 600; }}
    [data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {{ color: #FFFFFF; }}
    [data-testid="stSidebarNavSeparator"] {{ display: none; }}

    /* ── Smooth navigation ── */
    [data-testid="stSidebarNavLink"] {{ transition: background-color .25s ease, border-color .25s ease,
                                                    box-shadow .3s ease, transform .2s ease; }}
    [data-testid="stSidebarNavLink"] p,
    [data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] {{ transition: color .25s ease; }}
    [data-testid="stSidebarNavLink"]:hover {{ transform: translateX(3px); }}
    [data-testid="stSidebarNavLink"]:active {{ transform: scale(.98); }}
    [data-testid="stSidebarNavLink"][aria-current="page"] {{ animation: navActive .35s ease-out; }}
    @keyframes navActive {{ from {{ opacity: .5; transform: translateX(-6px); box-shadow: none; }}
                            to   {{ opacity: 1;  transform: none; }} }}
    /* New page content fades in; content waiting to be replaced dims gently instead of flashing grey */
    [data-testid="stMainBlockContainer"] [data-testid="stElementContainer"] {{ animation: pageIn .3s ease-out; }}
    @keyframes pageIn {{ from {{ opacity: 0; transform: translateY(6px); }} to {{ opacity: 1; transform: none; }} }}
    [data-testid="stMainBlockContainer"] [data-stale="true"] {{ opacity: .7 !important; transition: opacity .3s ease .15s; }}
    @media (prefers-reduced-motion: reduce) {{
        [data-testid="stSidebarNavLink"], [data-testid="stMainBlockContainer"] [data-testid="stElementContainer"] {{
            animation: none !important; transition: none !important; }}
        [data-testid="stSidebarNavLink"]:hover {{ transform: none; }}
    }}
    .status {{ margin: 18px 12px 0; padding: 16px 18px; border: 1px solid {SB['border']}; border-radius: 12px;
               background: {SB['panel']}; font-size: 14px; }}
    .status .h {{ display: flex; align-items: center; gap: 10px; margin-bottom: 12px; font-weight: 600; }}
    .status .h i {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
    .status summary {{ list-style: none; cursor: pointer; user-select: none; border-radius: 8px; }}
    .status summary::-webkit-details-marker {{ display: none; }}
    .status .h .chev {{ margin-left: auto; color: {SB['muted']}; display: inline-flex; transition: transform .15s ease; }}
    .status summary:hover .chev {{ color: {SB['text']}; }}
    .status details[open] .h .chev {{ transform: rotate(90deg); }}
    .status details:not([open]) .h {{ margin-bottom: 0; }}
    .status div.r {{ display: flex; justify-content: space-between; padding: 5px 0; color: {SB['muted']}; }}
    .status div.r b {{ font-family: 'IBM Plex Mono', monospace; font-weight: 500; color: {SB['text']}; font-size: 15px; }}

    /* ── Page header ── */
    .pg-head h1 {{ font-size: 38px; font-weight: 800; letter-spacing: -0.02em; margin: 0 0 6px; padding: 0; color: {COL['text']}; }}
    .pg-head p {{ color: {COL['muted']}; margin: 0 0 22px; font-size: 16px; }}
    .sec {{ font-size: 19px; font-weight: 700; color: {COL['text']}; margin: 10px 0 12px; height: 28px; }}

    /* ── Cards ── */
    .card, .kpi, .result, .kv, .info, [class*="st-key-panel_"], [class*="st-key-step_"], .st-key-recent {{
        background: {COL['panel']}; border: 1px solid {COL['border']} !important; border-radius: 12px; box-shadow: {COL['shadow']}; }}
    .kpi {{ display: flex; gap: 18px; align-items: flex-start; padding: 20px 22px; height: 140px; box-sizing: border-box; }}
    .badge {{ flex: 0 0 52px; width: 52px; height: 52px; border-radius: 50%; background: {COL['accent_soft']};
              color: {COL['accent_text']}; display: flex; align-items: center; justify-content: center; }}
    .badge.ok {{ background: {COL['ok_soft']}; color: {COL['ok']}; }} .badge.bad {{ background: {COL['bad_soft']}; color: {COL['bad']}; }}
    .kpi .body {{ flex: 1; min-width: 0; }}
    .kpi .l {{ color: {COL['text']}; font-size: 15px; font-weight: 500; }}
    .kpi .v {{ font-size: 34px; font-weight: 800; color: {COL['text']}; line-height: 1.2; margin: 4px 0 4px; letter-spacing: -0.02em; }}
    .kpi .s {{ color: {COL['muted']}; font-size: 14px; }}
    .kpi .prog {{ height: 8px; border-radius: 4px; background: {COL['panel2']}; margin: 6px 0 8px; overflow: hidden; }}
    .kpi .prog div {{ height: 8px; border-radius: 4px; background: {COL['accent']}; }}

    [class*="st-key-step_"] {{ padding: 22px 24px !important; height: 168px !important; flex: 0 0 168px !important;
                                box-sizing: border-box; gap: 6px !important; }}
    .step {{ display: flex; gap: 18px; }}
    .step .num {{ flex: 0 0 52px; width: 52px; height: 52px; border-radius: 50%; background: {COL['accent_soft']};
                  color: {COL['accent_text']}; font-weight: 700; font-size: 18px; display: flex; align-items: center; justify-content: center; }}
    .step .h {{ font-weight: 700; font-size: 17px; color: {COL['text']}; margin-bottom: 4px; }}
    .step .d {{ color: {COL['muted']}; font-size: 15px; line-height: 1.5; }}
    [class*="st-key-step_"] [data-testid="stPageLink"] {{ margin-left: 70px; margin-top: 4px; }}
    [data-testid="stPageLink-NavLink"] {{ gap: 0 !important; }}
    [data-testid="stPageLink-NavLink"] > span:first-child:not(:last-child) {{ display: none !important; }}
    [class*="st-key-step_"] [data-testid="stMarkdownContainer"], [class*="st-key-step_"] [data-testid="stMarkdown"] {{ margin-bottom: 0 !important; }}
    [data-testid="stPageLink"] [data-testid="stIconMaterial"], [data-testid="stPageLink"] [data-testid="stIconEmoji"] {{ display: none; }}
    [data-testid="stPageLink"] a {{ padding: 0 !important; background: transparent !important; }}
    [data-testid="stPageLink"] a p {{ color: {COL['accent_text']} !important; font-weight: 600; font-size: 15px !important; }}
    [data-testid="stPageLink"] a:hover p {{ text-decoration: underline; }}

    .st-key-recent {{ padding: 20px 22px !important; }}
    .st-key-viewall {{ align-items: flex-end !important; }}
    .subt {{ color: {COL['muted']}; font-size: 14px; margin-top: -6px; }}

    /* ── Tables, chips, pills ── */
    .tbl-wrap {{ border: 1px solid {COL['divider']}; border-radius: 10px; overflow: auto; }}
    table.tbl {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    table.tbl th {{ text-align: left; font-weight: 600; color: {COL['muted']}; background: {COL['panel2']}; padding: 12px 16px;
                    position: sticky; top: 0; }}
    table.tbl td {{ padding: 9px 16px; border-top: 1px solid {COL['divider']}; color: {COL['text']}; }}
    .chip {{ display: inline-block; padding: 3px 10px; border-radius: 6px; background: {COL['chip']};
             border: 1px solid {COL['border']}; font-size: 13px; font-weight: 500; color: {COL['text']}; }}
    .st-pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 12px 3px 6px; border-radius: 999px;
                font-size: 13px; font-weight: 500; }}
    .st-pill.ok {{ background: {COL['ok_soft']}; color: {COL['ok']}; }} .st-pill.bad {{ background: {COL['bad_soft']}; color: {COL['bad']}; }}
    .pill {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; color: {COL['on_status']}; }}

    /* ── Authenticate result ── */
    .result {{ overflow: hidden; height: 362px; box-sizing: border-box; display: flex; flex-direction: column; }}
    .result .band2 {{ padding: 16px 22px; font-size: 22px; font-weight: 800; letter-spacing: .04em; color: {COL['on_status']};
                      display: flex; align-items: center; gap: 12px; }}
    .result .body {{ padding: 18px 22px 20px; flex: 1; display: flex; flex-direction: column; }}
    .result .id {{ font-size: 34px; font-weight: 800; color: {COL['text']}; letter-spacing: -0.01em; }}
    .result .cat {{ color: {COL['muted']}; font-size: 15px; margin-top: 2px; }}
    .result .msg {{ margin-top: 16px; font-size: 15px; color: {COL['text']}; }}
    .result .row {{ display: flex; gap: 32px; margin-top: auto; padding-top: 14px; border-top: 1px solid {COL['divider']}; flex-wrap: wrap; }}
    .result .row span {{ display: block; color: {COL['muted']}; font-size: 12px; }}
    .result .row b {{ font-weight: 600; color: {COL['text']}; font-size: 15px; }}
    .kv {{ padding: 0 20px; height: 362px; box-sizing: border-box; display: flex; flex-direction: column; justify-content: space-evenly; }}
    .kv div {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; flex: 1;
               border-bottom: 1px solid {COL['divider']}; font-size: 14px; }}
    .kv div:last-child {{ border-bottom: 0; }}
    .kv span {{ color: {COL['muted']}; }}
    .kv b {{ font-weight: 600; color: {COL['text']}; text-align: right; }}
    .bars div.r {{ margin-bottom: 10px; }}
    .bars .t {{ display: flex; justify-content: space-between; font-size: 14px; margin-bottom: 5px; color: {COL['muted']}; }}
    .bars .t b {{ font-weight: 600; color: {COL['text']}; }}
    .bars .tr {{ height: 8px; background: {COL['panel2']}; border-radius: 4px; overflow: hidden; }}
    .bars .fi {{ height: 8px; border-radius: 4px; }}
    .info-label {{ font-size: 14px; color: {COL['text']}; height: 28px; line-height: 20px; }}
    .info {{ padding: 12px 18px; height: 128px; box-sizing: border-box; display: flex; align-items: center; }}
    .info ul {{ margin: 0; padding-left: 18px; color: {COL['muted']}; font-size: 14px; }}
    .info li {{ margin: 3px 0; }}
    [class*="st-key-panel_"] {{ padding: 18px 20px !important; }}

    /* ── Widgets ── */
    .stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {{ border-radius: 8px; min-height: 46px; font-weight: 600; }}
    .stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] {{
        background: {COL['accent']}; border-color: {COL['accent']}; color: #fff; }}
    .stButton button[kind="secondary"], .stDownloadButton button {{ background: {COL['panel']}; border: 1.5px solid {COL['accent']};
        color: {COL['accent_text']}; }}
    [data-testid="stDataFrame"] {{ border: 1px solid {COL['border']}; border-radius: 10px; }}
    {LIGHT_INPUTS}
    /* Delete / remove / clear buttons are red; key them 'danger_…' */
    [class*="st-key-danger_"] button {{ background: {COL['bad']} !important; border: 1px solid {COL['bad']} !important;
                                        color: #fff !important; }}
    [class*="st-key-danger_"] button:hover {{ filter: brightness(1.1); }}
    [class*="st-key-danger_"] button:disabled {{ opacity: .45; }}
    [class*="st-key-danger_"] button p {{ color: #fff !important; }}
    [data-testid="stExpander"] details {{ border: 1px solid {COL['border']} !important; border-radius: 12px; background: {COL['panel']}; }}
    [data-testid="stFileUploaderDropzone"] {{ border: 1.5px dashed {COL['border']} !important; background: {COL['panel']}; border-radius: 10px; }}
    [data-testid="stTabs"] [role="tablist"] {{ border-bottom: 1px solid {COL['border']}; gap: 6px; }}
    [data-testid="stTabs"] [role="tablist"] {{ gap: 28px !important; }}
    [data-testid="stTabs"] button[role="tab"] {{ padding: 10px 4px !important; }}
    [data-testid="stTabs"] button[role="tab"] p {{ font-size: 15px; font-weight: 600; }}

    </style>
    """, unsafe_allow_html=True)



    plt.rcParams.update({
        'figure.facecolor': 'none', 'axes.facecolor': 'none', 'savefig.facecolor': 'none', 'savefig.transparent': True,
        'axes.edgecolor': COL['border'], 'axes.labelcolor': COL['muted'], 'axes.titlecolor': COL['text'],
        'xtick.color': COL['muted'], 'ytick.color': COL['muted'], 'grid.color': COL['divider'],
        'text.color': COL['text'], 'legend.facecolor': COL['panel'], 'legend.edgecolor': COL['border'],
        'legend.labelcolor': COL['text'], 'font.size': 9, 'legend.fontsize': 8, 'axes.titlesize': 12, 'axes.titleweight': 'bold',
        'font.family': ['Inter', 'Segoe UI', 'DejaVu Sans'],
    })


import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)   # missing optional fonts are fine


# Line icons (stroke = current text colour)
_I = ('<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
      'stroke-linecap="round" stroke-linejoin="round">{p}</svg>')
ICONS = {
    'antenna': '<path d="M4.9 16.1C1 12.2 1 5.8 4.9 1.9"/><path d="M7.8 4.7a6.14 6.14 0 0 0-.8 7.5"/><circle cx="12" cy="9" r="2"/>'
               '<path d="M16.2 4.8c2 2 2.26 5.11.8 7.47"/><path d="M19.1 1.9a9.96 9.96 0 0 1 0 14.1"/><path d="M9.5 18h5"/><path d="m8 22 4-11 4 11"/>',
    'shield': '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    'chart': '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    'layers': '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    'wave': '<path d="M2 12h3l3-8 4 16 3-8h7"/>',
    'grid': '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/>'
            '<rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
    'check': '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    'x': '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
    'calendar': '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4"/><path d="M8 2v4"/><path d="M3 10h18"/>',
    'chev_down': '<path d="m6 9 6 6 6-6"/>', 'chev_right': '<path d="m9 18 6-6-6-6"/>',
    'logout': '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><path d="m16 17 5-5-5-5"/><path d="M21 12H9"/>',
}


def icon(name, size=22):
    return _I.format(s=size, p=ICONS[name])


def esc(x):
    return html.escape(str(x))


def page_header(title, subtitle):
    st.markdown(f'<div class="pg-head"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>', unsafe_allow_html=True)


def kpi_row(items):
    """items = list of (label, value, small_text[, icon_name[, progress 0..1]])"""
    for col, item in zip(st.columns(len(items)), items):
        label, value, small = item[:3]
        ic = item[3] if len(item) > 3 else 'chart'
        prog = item[4] if len(item) > 4 else None
        kind = ' ok' if ic == 'check' else ' bad' if ic == 'x' else ''
        bar = (f'<div class="prog"><div style="width:{max(0, min(1, prog)) * 100:.1f}%"></div></div>'
               if prog is not None else '')
        col.markdown(f'<div class="kpi"><div class="badge{kind}">{icon(ic, 24)}</div><div class="body">'
                     f'<div class="l">{esc(label)}</div><div class="v">{esc(value)}</div>{bar}'
                     f'<div class="s">{esc(small)}</div></div></div>', unsafe_allow_html=True)


def kv_block(pairs):
    rows = ''.join(f'<div><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in pairs)
    st.markdown(f'<div class="kv">{rows}</div>', unsafe_allow_html=True)


def bar_list(items, highlight_first=False, all_accent=False):
    """items = list of (label, value 0..1, right_text)"""
    out = []
    for i, (label, v, right) in enumerate(items):
        color = COL['accent'] if (all_accent or (highlight_first and i == 0)) else COL['faint']
        out.append(f'<div class="r"><div class="t"><span>{esc(label)}</span><b>{esc(right)}</b></div>'
                   f'<div class="tr"><div class="fi" style="width:{max(0.5, v * 100):.1f}%;background:{color}"></div></div></div>')
    st.markdown(f'<div class="bars">{"".join(out)}</div>', unsafe_allow_html=True)


def pill(text, kind):
    return f'<span class="pill" style="background:{COL[kind]}">{esc(text)}</span>'


def result_pill(result):
    ok = result == 'ACCEPTED'
    return (f'<span class="st-pill {"ok" if ok else "bad"}">{icon("check" if ok else "x", 16)}'
            f'{"Accepted" if ok else "Rejected"}</span>')


def log_table(rows, max_height=None, short_time=False):
    """Authentication log as a styled table. rows = LOG entries (newest first)."""
    body = []
    for r in rows:
        ok = r.get('result') == 'ACCEPTED'
        t = r.get('time', '')
        body.append(f'<tr><td>{esc(t[11:] if short_time else t)}</td><td>{esc(r.get("file", ""))}</td>'
                    f'<td>{esc(r.get("antenna") if ok else "Unknown")}</td>'
                    f'<td><span class="chip">{esc(r.get("category", ""))}</span></td>'
                    f'<td>{result_pill(r.get("result"))}</td><td>{esc(r.get("operator") or "—")}</td></tr>')
    style = f' style="max-height:{max_height}px"' if max_height else ''
    st.markdown(f'<div class="tbl-wrap"{style}><table class="tbl"><thead><tr><th>Time</th><th>File</th><th>Antenna</th>'
                f'<th>Category</th><th>Result</th><th>Operator</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>',
                unsafe_allow_html=True)


# Layout grid: every row is split into 1, 2, 3 or 4 EQUAL columns with the same gap,
# so the edges of boxes in different rows always line up.
PANEL_H = 300          # height (px) of side-by-side panels, so they line up


def grid_theme():
    """Colours of Streamlit's own tables (st.dataframe), so the selectable grid looks the same"""
    _theme = theme()

    _GRID = ({'bg': '#FFFFFF', 'text': '#31333F', 'muted': 'rgba(49,51,63,.6)', 'line': 'rgba(49,51,63,.2)'}
             if _theme == 'light' else
             {'bg': '#0E1117', 'text': '#FAFAFA', 'muted': 'rgba(250,250,250,.6)', 'line': 'rgba(250,250,250,.1)'})
    return StAggridTheme(base='quartz').withParams(
        backgroundColor=_GRID['bg'], foregroundColor=_GRID['text'], oddRowBackgroundColor=_GRID['bg'],
        headerBackgroundColor=_GRID['bg'], headerTextColor=_GRID['muted'], headerFontWeight=400,
        borderColor=_GRID['line'], wrapperBorderRadius=10, accentColor=COL['accent'],
        selectedRowBackgroundColor=COL['accent_soft'], rowHoverColor=_GRID['line'],
        fontFamily='"Source Sans Pro", "Source Sans 3", sans-serif', fontSize=14, headerFontSize=14,
        browserColorScheme='light' if _theme == 'light' else 'dark')


def plot_s11(curves, title, size=(7, 3.4)):
    """curves = list of (freq, s11, label, color)"""
    fig, ax = plt.subplots(figsize=size)
    for f, s, label, color in curves:
        ax.plot(f, s, color=color, lw=1.7, label=label)
    ax.axhline(-10, color=COL['faint'], linestyle='--', lw=1, label='−10 dB')
    ax.set_xlabel('Frequency (GHz)'); ax.set_ylabel('S11 (dB)')
    if title:
        ax.set_title(title, loc='left')
    ax.legend(loc='lower right'); ax.grid(True, alpha=0.8, lw=0.6)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def pick_or_add(col, label, options, key, index=0):
    """Selectbox of the saved options plus 'Add new…', which shows a box for typing the new name."""
    choice = col.selectbox(label, options + [ADD_NEW], index=index, key=key)
    if choice != ADD_NEW:
        return choice, False
    return col.text_input(f'New {label.lower()}', key=f'{key}_new', placeholder='Type a name').strip(), True


@st.dialog('Please confirm')
def confirm_dialog(message, action, button='Delete', note=None):
    """Pop-up that asks again before a destructive action; `action()` runs only on confirm."""
    st.markdown(message)
    st.caption('This cannot be undone.')
    c1, c2 = st.columns(2)
    if c1.button('Cancel', use_container_width=True):
        st.rerun()
    if c2.button(button, key='danger_confirm', use_container_width=True):
        action()
        if note:
            st.session_state[note[0]] = note[1]
        st.rerun()


# ── Sidebar: logo, navigation, system status ───────────────────────────────
def logo(text_color, tag):
    # viewBox is cropped to the drawing and the text has a fixed length, so the logo's ends are exact on any font
    path = os.path.join(tempfile.gettempdir(), f'antenna_puf_logo_v6_{tag}.svg')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('<svg xmlns="http://www.w3.org/2000/svg" width="220" height="36" viewBox="1 0 220 36" fill="none">'
                 '<g stroke="#3B82F6" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" '
                 'transform="translate(1 4) scale(1.15)"><path d="M4.9 16.1C1 12.2 1 5.8 4.9 1.9"/><path d="M7.8 4.7a6.14 6.14 0 0 0-.8 7.5"/>'
                 '<circle cx="12" cy="9" r="2"/><path d="M16.2 4.8c2 2 2.26 5.11.8 7.47"/>'
                 '<path d="M19.1 1.9a9.96 9.96 0 0 1 0 14.1"/><path d="M9.5 18h5"/><path d="m8 22 4-11 4 11"/></g>'
                 f'<text x="40" y="25" fill="{text_color}" font-family="Inter, Segoe UI, Arial, sans-serif" '
                 'font-size="19" font-weight="700" textLength="180" lengthAdjust="spacing">Antenna PUF Auth</text></svg>')
    return path
