# ── Antenna PUF Authentication System ──────────────────────────────────────
# Run with:  streamlit run app.py
# Keep the ".streamlit" folder (config.toml) next to this file for the console theme.

import hashlib
import hmac
import html
import secrets
import smtplib
from email.message import EmailMessage
import os
import pickle
import subprocess
import sys
import tempfile
from datetime import datetime
from io import StringIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from st_aggrid import AgGrid, GridOptionsBuilder, StAggridTheme
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ── Settings (from the notebook) ───────────────────────────────────────────
APP_DIR       = os.path.dirname(os.path.abspath(__file__))
DB_FILE       = os.path.join(APP_DIR, 'antenna_db.pkl')   # enrolled antennas are saved next to app.py
DEFAULT_CATEGORIES = ['Dipole', 'ESP32', 'NRF24L01', 'NRF52840', 'UWB']          # dataset folder names
DEFAULT_CONDITIONS = ['shielded_0', 'shielded_90', 'unshielded_0', 'unshielded_90']
FEATURE_NAMES = ['f_res', 'S11_min', 'BW', 'mean_s11', 'std_s11', 'S11_max', 'S11_min_val', 'var_s11']

# Backend decision limits (not shown to the user)
THETA      = 0.2209   # Layer 1: fallback θ; recalculated from the enrolled data at the equal error rate
MAX_HD     = 1        # Layer 2: fuzzy-extractor tolerance t = 1 bit of 8
MIN_PROB   = 0.60     # Layer 3: minimum Random Forest class probability
LOG_COLUMNS = ['time', 'file', 'antenna', 'category', 'result', 'operator']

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

_theme = getattr(getattr(st.context, 'theme', None), 'type', None) or 'dark'
COL = DESIGNS['light' if _theme == 'light' else 'dark']
SB = SIDEBAR

st.set_page_config(page_title='Antenna PUF Authentication', page_icon='📡', layout='wide')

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
.stApp:has(section[data-testid="stSidebar"][aria-expanded="false"]) .st-key-band .crumb {{ padding-left: 270px; }}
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


# Colours of Streamlit's own tables (st.dataframe), so the selectable grid looks the same
_GRID = ({'bg': '#FFFFFF', 'text': '#31333F', 'muted': 'rgba(49,51,63,.6)', 'line': 'rgba(49,51,63,.2)'}
         if _theme == 'light' else
         {'bg': '#0E1117', 'text': '#FAFAFA', 'muted': 'rgba(250,250,250,.6)', 'line': 'rgba(250,250,250,.1)'})
GRID_THEME = StAggridTheme(base='quartz').withParams(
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


# ── Feature extraction (same as notebook) ──────────────────────────────────
def load_csv(file):
    content = file.read() if hasattr(file, 'read') else open(file, 'rb').read()
    content = content.decode('utf-8', errors='replace') if isinstance(content, bytes) else content
    lines = content.splitlines()
    if lines[0].startswith('!'):                                  # Keysight format
        start = next((i + 1 for i, l in enumerate(lines) if l.strip() == 'BEGIN'), 0)
        body  = [l for l in lines[start:] if l.strip() and l.strip() != 'END']
        df = pd.read_csv(StringIO('\n'.join(body)), header=None, names=['Frequency', 'S11_LogMag_dB'])
    else:
        df = pd.read_csv(StringIO(content))
    freq = pd.to_numeric(df.iloc[:, 0], errors='coerce').values / 1e9
    s11  = pd.to_numeric(df.iloc[:, 1], errors='coerce').values
    mask = ~(np.isnan(freq) | np.isnan(s11))
    return freq[mask], s11[mask]


def extract_features(s11, freq):
    res_idx = np.argmin(s11)
    below   = s11 < -10
    bw      = (freq[below][-1] - freq[below][0]) if below.any() else 0.0
    return np.array([freq[res_idx], s11[res_idx], bw, np.mean(s11), np.std(s11),
                     np.max(s11), np.min(s11), np.var(s11)])


def find_dataset_root(path):
    """Accept the dataset folder, or any path inside it (e.g. ...\\Dipole\\Dipole_01\\shielded_0\\meas01.csv),
    and return the folder that contains the category subfolders (Dipole, ESP32, ...)."""
    p = os.path.normpath(os.path.expanduser(path.strip().strip('"').strip("'")))
    while True:
        if os.path.isdir(p) and any(os.path.isdir(os.path.join(p, c)) for c in DATASET_CATEGORIES):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            return None
        p = parent


def browse_for_folder():
    """Opens the operating system's folder window (the app runs on this computer) and puts the chosen
    folder into the 'Dataset folder' box. Runs in a separate process so it cannot freeze the app."""
    code = ("import tkinter as tk\nfrom tkinter import filedialog\nr = tk.Tk(); r.withdraw(); r.attributes('-topmost', True)\n"
            "print(filedialog.askdirectory(title='Select the dataset folder', parent=r) or '')")
    try:
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, encoding='utf-8', timeout=600,
                             env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        if out.returncode != 0:
            st.session_state.browse_note = True
        elif out.stdout.strip():
            st.session_state.bulk_folder = os.path.normpath(out.stdout.strip())
    except Exception:
        st.session_state.browse_note = True


def guess_category(name, options):
    return next((c for c in options if name.upper().startswith(c.upper())), None)


# ── Database: saved to disk so it survives a page refresh ──────────────────
# db = {antenna: {'category', 'enrolled', 'conditions': {condition: {'template', 'measurements', 'curve'}}}}
def load_db():
    if not os.path.exists(DB_FILE) and os.path.exists('antenna_db.pkl'):   # database from an older version,
        import shutil                                                         # saved in the start-up folder
        shutil.copy('antenna_db.pkl', DB_FILE)
    if os.path.exists(DB_FILE):
        with open(DB_FILE, 'rb') as fh:
            data = pickle.load(fh)
        for a in data['antennas'].values():          # upgrade databases saved by the older version
            if 'conditions' not in a:
                a['conditions'] = {a.pop('condition'): {k: a.pop(k) for k in ('template', 'measurements', 'curve')}}
        data.setdefault('operators', {})
        data.setdefault('activity', [])
        return data
    return {'antennas': {}, 'log': [], 'operators': {}, 'activity': []}


# ── Operator accounts (passwords stored as salted PBKDF2 hashes, never in plain text) ──
def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 200_000).hex()
    return f'{salt}${digest}'


def check_password(password, stored):
    salt, digest = stored.split('$')
    return hmac.compare_digest(hash_password(password, salt).split('$')[1], digest)


def _mtime():
    return os.path.getmtime(DB_FILE) if os.path.exists(DB_FILE) else None


def save_db():
    """Write the shared database atomically (temp file + rename), so a crash never leaves a broken file."""
    tmp = DB_FILE + '.tmp'
    with open(tmp, 'wb') as fh:
        pickle.dump(st.session_state.data, fh)
    os.replace(tmp, DB_FILE)
    st.session_state.db_mtime = _mtime()
    st.session_state.model = None          # database changed → retrain RF next time


# The database file is shared by every browser tab and operator. Re-read it whenever another
# session has saved a change, so new operators, antennas and log entries appear everywhere.
if 'data' not in st.session_state or st.session_state.get('db_mtime') != _mtime():
    st.session_state.data     = load_db()
    st.session_state.db_mtime = _mtime()
    st.session_state.model    = None
DB  = st.session_state.data['antennas']
LOG = st.session_state.data['log']
OPERATORS = st.session_state.data['operators']
ACTIVITY  = st.session_state.data.setdefault('activity', [])    # operator activity history (History page)


def record(action, details='', who=None):
    """Adds one entry to the operator activity history; it is written by the next save_db()."""
    ACTIVITY.append({'time': f'{datetime.now():%Y-%m-%d %H:%M:%S}',
                     'operator': who if who is not None else st.session_state.get('operator', {}).get('id', ''),
                     'action': action, 'details': details})


def _ordered(defaults, found):
    """Names in `found`, the usual ones first in their usual order, then any new ones."""
    return [d for d in defaults if d in found] + [f for f in dict.fromkeys(found) if f not in defaults]


# Categories / conditions that are actually enrolled — these are what the selections show
CATEGORIES = _ordered(DEFAULT_CATEGORIES, [a['category'] for a in DB.values()])
CONDITIONS = _ordered(DEFAULT_CONDITIONS, [c for a in DB.values() for c in a['conditions']])
# Folder names recognised when loading a dataset folder: the usual ones plus anything enrolled
DATASET_CATEGORIES = DEFAULT_CATEGORIES + [c for c in CATEGORIES if c not in DEFAULT_CATEGORIES]
DATASET_CONDITIONS = DEFAULT_CONDITIONS + [c for c in CONDITIONS if c not in DEFAULT_CONDITIONS]


# ── Antenna categories and measurement conditions (operators can add new ones) ──
ADD_NEW = '＋ Add new…'


def check_option_name(name, kind):
    """Error message for a bad category/condition name, or None."""
    if not name:
        return f'Enter a name for the new {kind}.'
    if len(name) > 40 or any(ch in name for ch in '/\\:*?"<>|'):
        return f'{kind.capitalize()} names must be at most 40 characters, without / \\ : * ? " < > |.'
    return None


def add_option(options, name):
    """A typed category/condition name; an enrolled name that differs only in case is reused."""
    return next((x for x in options if x.lower() == name.lower()), name)


def pick_or_add(col, label, options, key, index=0):
    """Selectbox of the saved options plus 'Add new…', which shows a box for typing the new name."""
    choice = col.selectbox(label, options + [ADD_NEW], index=index, key=key)
    if choice != ADD_NEW:
        return choice, False
    return col.text_input(f'New {label.lower()}', key=f'{key}_new', placeholder='Type a name').strip(), True


def enrol(name, category, condition, measurements, curve):
    """Adds (or replaces) this antenna's template for ONE condition; other conditions are kept."""
    ant = DB.setdefault(name, {'conditions': {}})
    ant['category'] = category
    ant['enrolled'] = datetime.now().strftime('%Y-%m-%d %H:%M')
    ant['conditions'][condition] = {'template': np.mean(measurements, axis=0),   # template = mean of measurements
                                    'measurements': np.array(measurements), 'curve': curve}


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


def templates():
    """Every (antenna, condition, template) stored in the database."""
    return [(n, c, e['template']) for n, a in DB.items() for c, e in a['conditions'].items()]


def all_measurements():
    X = [e['measurements'] for a in DB.values() for e in a['conditions'].values()]
    y = [[n] * len(e['measurements']) for n, a in DB.items() for e in a['conditions'].values()]
    return np.vstack(X), np.concatenate(y)


def global_median():
    return np.median(all_measurements()[0], axis=0)


def calibrate_theta():
    """Layer 1 threshold θ at the equal error rate, computed from the enrolled data (as in the notebook):
    genuine = each measurement vs its own antenna's template built from the OTHER measurements (leave-one-out),
    impostor = each measurement vs every other antenna's template in the same condition."""
    gen, imp = [], []
    for cond in CONDITIONS:
        ents = [(n, a['conditions'][cond]) for n, a in DB.items() if cond in a['conditions']]
        if len(ents) < 2:
            continue
        T = np.vstack([e['template'] for _, e in ents])
        for i, (n, e) in enumerate(ents):
            M = e['measurements']
            k = len(M)
            if k > 1:                                         # leave-one-out own template
                loo = (M.sum(axis=0) - M) / (k - 1)
                gen.extend(1 / (1 + np.linalg.norm(M - loo, axis=1)))
            d = np.linalg.norm(M[:, None, :] - np.delete(T, i, axis=0)[None, :, :], axis=2)
            imp.extend((1 / (1 + d)).ravel())
    if not gen or not imp:
        return THETA
    gen, imp = np.array(gen), np.array(imp)
    ths = np.linspace(0, 1, 1001)
    far = np.array([(imp >= t).mean() for t in ths])
    frr = np.array([(gen < t).mean() for t in ths])
    return float(ths[np.argmin(np.abs(far - frr))])


def get_model():
    """Layer 3: StandardScaler → PCA(95%) → Random Forest, trained on all stored measurements."""
    if st.session_state.model is None:
        X, y = all_measurements()
        st.session_state.model = make_pipeline(
            StandardScaler(), PCA(n_components=0.95),
            RandomForestClassifier(n_estimators=100, max_features='sqrt', random_state=42)).fit(X, y)
        st.session_state.theta = calibrate_theta()
    return st.session_state.model


# ── Backend: the 3-layer authentication pipeline ───────────────────────────
def authenticate(q_vec):
    """Layer 3 identifies the antenna; Layers 1 and 2 then verify the query against that antenna's
    own enrolled templates (as in the notebook). The device is accepted only if all three layers pass."""
    # Layer 3 — Random Forest classifier: which enrolled antenna is this?
    model = get_model()
    probs = dict(zip(model.classes_, model.predict_proba(q_vec.reshape(1, -1))[0]))
    name  = max(probs, key=probs.get)
    l3_pass = probs[name] >= MIN_PROB

    # Layer 1 — Euclidean similarity to that antenna's closest-condition template
    conds = DB[name]['conditions']
    cond  = min(conds, key=lambda c: np.linalg.norm(q_vec - conds[c]['template']))
    sim   = 1 / (1 + np.linalg.norm(q_vec - conds[cond]['template']))
    l1_pass = sim >= st.session_state.theta

    # Layer 2 — Hamming distance (fuzzy extractor) on the 8-bit binarised fingerprint
    med = global_median()
    hd  = int(np.sum((q_vec > med) != (conds[cond]['template'] > med)))
    l2_pass = hd <= MAX_HD

    accepted = l1_pass and l2_pass and l3_pass
    return {'accepted': accepted, 'antenna': name, 'condition': cond, 'probs': probs,
            'steps': [('Layer 1 · Euclidean distance', l1_pass, f'similarity to {name} ({cond}) {sim:.4f}'),
                      ('Layer 2 · Hamming distance',   l2_pass, f'{hd} of 8 bits differ'),
                      ('Layer 3 · Random Forest',      l3_pass, f'predicted {name}, probability {probs[name]:.2f}')]}


# ── Pages ──────────────────────────────────────────────────────────────────

def recent_log_table(rows):
    df = pd.DataFrame(rows).reindex(columns=LOG_COLUMNS)
    df.loc[df['result'] == 'REJECTED', 'antenna'] = 'Unknown'
    df['operator'] = df['operator'].fillna('—').replace('', '—')
    df.columns = ['Time', 'File', 'Antenna', 'Category', 'Result', 'Operator']
    colors = {'ACCEPTED': f'color:{COL["ok"]};font-weight:600', 'REJECTED': f'color:{COL["bad"]};font-weight:600'}
    return df, df.style.map(lambda v: colors.get(v, ''), subset=['Result'])


# ══════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════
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


# ══════════════════════════════════════════════════════════════════════════
# ENROLL
# ══════════════════════════════════════════════════════════════════════════
def enroll():
    page_header('Enroll Antenna', 'Register known antennas. Enrollment should be done in a trusted environment.')
    tab_upload, tab_folder = st.tabs(['Upload measurement files', 'Load dataset folder'])

    with tab_folder:
        st.caption('Enrolls every antenna in the dataset. Expected layout: '
                   '<folder> / <Category> / <Antenna> / <condition> / measNN.csv — all measurements are used.')
        c_path, c_browse = st.columns([5, 1], vertical_alignment='bottom')
        folder = c_path.text_input('Dataset folder', key='bulk_folder',
                                   placeholder=r'C:\Users\teohp\...\Antenna_PUF_Data')
        c_browse.button('Browse…', icon=':material/folder_open:', on_click=browse_for_folder, use_container_width=True,
                        help='Choose the dataset folder in a folder window instead of typing its path.')
        if st.session_state.pop('browse_note', None):
            st.warning('The folder window could not be opened on this computer. Type or paste the folder path instead.')
        root = find_dataset_root(folder) if folder else None
        if folder and root:
            n_ant = sum(len([a for a in os.listdir(os.path.join(root, c)) if os.path.isdir(os.path.join(root, c, a))])
                        for c in DATASET_CATEGORIES if os.path.isdir(os.path.join(root, c)))
            st.caption(f'Dataset found: {root} · {n_ant} antennas')
        picked = None
        c1, c2, _, _ = st.columns(4, vertical_alignment='bottom')
        cond = c1.selectbox('Condition', ['All conditions'] + DATASET_CONDITIONS, key='bulk_cond')
        if c2.button('Load folder', type='primary', use_container_width=True) and (picked or folder):
            conds = DATASET_CONDITIONS if cond == 'All conditions' else [cond]
            groups, skipped = {}, 0                      # (category, antenna, condition) -> measurement files
            if picked:                                   # uploaded folder: sort the files by their path
                for f in picked:
                    parts = [x for x in f.name.replace('\\', '/').split('/') if x]
                    if len(parts) < 3 or not parts[-1].lower().startswith('meas') or parts[-2] not in DATASET_CONDITIONS:
                        skipped += 1
                    elif parts[-2] in conds:
                        ant = parts[-3]
                        cat = (parts[-4] if len(parts) >= 4 and parts[-4] in DATASET_CATEGORIES else
                               guess_category(ant, DATASET_CATEGORIES) or DATASET_CATEGORIES[0])
                        groups.setdefault((cat, ant, parts[-2]), []).append(f)
            elif root is None:
                st.error(f'Could not find the dataset in "{folder}". Choose the folder that contains the '
                         f'category folders ({", ".join(DATASET_CATEGORIES)}).')
            else:
                for cat in [c for c in DATASET_CATEGORIES if os.path.isdir(os.path.join(root, c))]:
                    for ant in sorted(os.listdir(os.path.join(root, cat))):
                        for cd in conds:
                            d = os.path.join(root, cat, ant, cd)
                            files = sorted(os.path.join(d, f) for f in os.listdir(d)
                                           if f.lower().startswith('meas') and f.lower().endswith('.csv')) \
                                if os.path.isdir(d) else []
                            if files:
                                groups[(cat, ant, cd)] = files
            if groups:
                bar = st.progress(0.0, 'Reading measurements…')
                keys = sorted(groups)
                for i, (cat, ant, cd) in enumerate(keys):
                    files = sorted(groups[(cat, ant, cd)], key=lambda f: getattr(f, 'name', f))
                    curves = [load_csv(f) for f in files]
                    enrol(ant, cat, cd, [extract_features(s, f) for f, s in curves], curves[0])
                    bar.progress((i + 1) / len(keys), f'{ant} · {cd}')
                bar.empty()
                record('Loaded dataset folder', f'{len({k[1] for k in keys})} antennas · {len(keys)} templates · '
                       f'{", ".join(sorted({k[2] for k in keys}))}')
                save_db()
                st.success(f'{len({k[1] for k in keys})} antennas enrolled · {len(keys)} templates · '
                           f'{", ".join(sorted({k[2] for k in keys}))}')
                counts = [len(v) for v in groups.values()]
                short = sum(c < max(counts) for c in counts)
                if picked and short:                     # browsers can drop files when thousands are sent at once
                    st.warning(f'{short} of {len(keys)} templates have fewer than {max(counts)} measurements. Some files '
                               'may not have uploaded — upload one category folder at a time, or use Browse instead.')
                if skipped:
                    st.caption(f'{skipped} uploaded files were ignored (not measNN.csv inside a condition folder).')
            elif picked:
                st.error('No measurements found in the uploaded folder. Expected '
                         '<Category> / <Antenna> / <condition> / measNN.csv, with condition one of: '
                         + ', '.join(DATASET_CONDITIONS) + '.')

    with tab_upload:
        st.caption('Upload several S11 measurements of one antenna (all 10 recommended).')
        c1, c2, c3 = st.columns(3)
        antenna_name = c1.text_input('Antenna ID', placeholder='e.g. Dipole_01')
        guess = guess_category(antenna_name, CATEGORIES) if antenna_name else None
        category, new_cat = pick_or_add(c2, 'Category', CATEGORIES, f'up_cat_{guess}',   # follows the antenna ID
                                        index=CATEGORIES.index(guess) if guess else 0)
        condition, new_cond = pick_or_add(c3, 'Condition', CONDITIONS, 'up_cond')
        uploaded_files = st.file_uploader('S11 measurement files (.csv)', type=['csv'], accept_multiple_files=True)

        problem = ((new_cat and check_option_name(category, 'category')) or
                   (new_cond and check_option_name(condition, 'condition')))
        go = st.button('Enroll antenna', type='primary') and antenna_name and uploaded_files
        if go and problem:
            st.error(problem)
        elif go:
            category, condition = add_option(CATEGORIES, category), add_option(CONDITIONS, condition)
            vectors, first_curve = [], None
            for f in uploaded_files:
                try:
                    freq, s11 = load_csv(f)
                    vectors.append(extract_features(s11, freq))
                    first_curve = first_curve or (freq, s11)
                except Exception as e:
                    st.error(f'Could not read {f.name}: {e}')
            if vectors:
                replaced = antenna_name in DB and condition in DB[antenna_name]['conditions']
                enrol(antenna_name, category, condition, vectors, first_curve)
                record('Enrolled antenna', f'{antenna_name} ({category}) · {condition} · {len(vectors)} measurements'
                       + (' · replaced previous template' if replaced else ''))
                save_db()
                st.success(f'{antenna_name} ({category}) enrolled for {condition} — {len(vectors)} measurements'
                           + (' · previous template replaced' if replaced else ''))
                st.dataframe(pd.DataFrame([DB[antenna_name]['conditions'][condition]['template']],
                                          columns=FEATURE_NAMES, index=[antenna_name]), use_container_width=True)
                plot_s11([(*first_curve, antenna_name, COL['accent'])], f'S11 curve · {antenna_name}')


# ══════════════════════════════════════════════════════════════════════════
# AUTHENTICATE
# ══════════════════════════════════════════════════════════════════════════
def authenticate_page():
    page_header('Authenticate Device', 'Upload one S11 measurement from the device to verify its identity.')

    if len(DB) < 2:
        st.warning('At least 2 antennas must be enrolled first. Go to Enroll Antenna.')
        return

    up, note = st.columns(2)
    with up:
        query_file = st.file_uploader('S11 measurement of the device (.csv)', type=['csv'])
        run = st.columns(2)[0].button('Authenticate', type='primary', use_container_width=True,
                                      disabled=query_file is None)
    with note:
        st.markdown('<div class="info-label">Measurement checklist</div><div class="info"><ul>'
                    '<li>One S11 sweep exported from the VNA as .csv</li>'
                    '<li>Keysight export or columns Frequency, S11_LogMag_dB</li>'
                    '<li>Same fixture and setup as used during enrollment</li>'
                    '<li>Every check is recorded under your operator ID</li></ul></div>', unsafe_allow_html=True)
    if not (run and query_file):
        return

    freq, s11 = load_csv(query_file)
    with st.spinner('Authenticating…'):
        res = authenticate(extract_features(s11, freq))
    name, ok = res['antenna'], res['accepted']
    info  = DB[name]
    entry = info['conditions'][res['condition']]
    t     = entry['template']
    now   = datetime.now()
    family = sorted(n for n, a in DB.items() if a['category'] == info['category'])

    st.write('')
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="sec">Result</div>', unsafe_allow_html=True)
        band = (f'<div class="band2" style="background:{COL["ok"]}">{icon("check", 26)}AUTHENTICATED</div>' if ok else
                f'<div class="band2" style="background:{COL["bad"]}">{icon("x", 26)}ACCESS DENIED</div>')
        ident = (f'<div class="id">{esc(name)}</div><div class="cat">{esc(info["category"])} antenna</div>'
                 f'<div class="msg">Access granted. The device may join the network.</div>' if ok else
                 f'<div class="id">Unknown</div><div class="cat">No enrolled antenna matches this measurement</div>'
                 f'<div class="msg">Access blocked. This attempt has been logged.</div>')
        st.markdown(
            f'<div class="result">{band}<div class="body">{ident}<div class="row">'
            f'<div><span>Confidence</span><b>{res["probs"][name] * 100:.0f}%</b></div>'
            f'<div><span>Measurement</span><b>{esc(query_file.name)}</b></div>'
            f'<div><span>Checked</span><b>{now:%H:%M:%S}</b></div></div></div></div>', unsafe_allow_html=True)
    with right:
        st.markdown(f'<div class="sec">{"Antenna information" if ok else "Closest enrolled antenna"}</div>',
                    unsafe_allow_html=True)
        kv_block([('Antenna ID', name), ('Category', f'{info["category"]} · {len(family)} units enrolled'),
                  ('Matched condition', res['condition']),
                  ('Conditions enrolled', f'{len(info["conditions"])} of {len(CONDITIONS)}'),
                  ('Resonance frequency', f'{t[0]:.3f} GHz'), ('S11 minimum', f'{t[1]:.2f} dB'),
                  ('Bandwidth (−10 dB)', f'{t[2]:.3f} GHz'), ('Enrolled', info['enrolled'])])

    st.write('')
    c1, c2 = st.columns(2)
    with c1.container(border=True, height=PANEL_H, key='panel_likelihood'):
        cat = pd.Series({c: sum(p for n, p in res['probs'].items() if DB[n]['category'] == c)
                         for c in CATEGORIES}).sort_values(ascending=False)
        st.markdown('<div class="sec">Category likelihood</div>', unsafe_allow_html=True)
        bar_list([(c, p, f'{p * 100:.0f}%') for c, p in cat.items()], highlight_first=True)
    with c2.container(border=True, height=PANEL_H, key='panel_closest'):
        st.markdown('<div class="sec">Closest antennas</div>', unsafe_allow_html=True)
        top = sorted(res['probs'].items(), key=lambda kv: -kv[1])[:5]
        bar_list([(f'{n} · {DB[n]["category"]}', p, f'{p * 100:.0f}%') for n, p in top], highlight_first=ok)

    with st.container(border=True, key='panel_s11'):
        st.markdown('<div class="sec">S11 response: device vs enrolled antenna</div>', unsafe_allow_html=True)
        curves = [(freq, s11, f'Device · {query_file.name}', COL['accent'])]
        if entry.get('curve') is not None:
            curves.append((*entry['curve'], f'Enrolled · {name} ({res["condition"]})', COL['curve2']))
        plot_s11(curves, None, size=(11, 3.4))

    # Backend detail — collapsed; delete this block to hide it completely
    with st.expander('Technical details'):
        for step, passed, detail in res['steps']:
            st.markdown(f'{pill("PASS", "ok") if passed else pill("FAIL", "bad")} &nbsp; **{step}** — {esc(detail)}',
                        unsafe_allow_html=True)

    LOG.append({'time': now.strftime('%Y-%m-%d %H:%M:%S'), 'file': query_file.name,
                'operator': st.session_state.get('operator', {}).get('id', ''),
                'antenna': name if ok else 'Unknown', 'category': info['category'],
                'result': 'ACCEPTED' if ok else 'REJECTED'})
    record('Authenticated device', f'{query_file.name} → ' + (f'ACCEPTED as {name} ({res["probs"][name] * 100:.0f}%)'
                                                             if ok else 'REJECTED'))
    save_db()


# ══════════════════════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════════════════════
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
    grid = AgGrid(view, gridOptions=gb.build(), height=420, update_on=['selectionChanged'], theme=GRID_THEME,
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
    st.session_state.data = {'antennas': {}, 'log': LOG, 'operators': OPERATORS, 'activity': ACTIVITY}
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

# ══════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════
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



# ══════════════════════════════════════════════════════════════════════════
# HISTORY
# ══════════════════════════════════════════════════════════════════════════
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
    grid = AgGrid(table, gridOptions=gb.build(), height=520, update_on=['selectionChanged'], theme=GRID_THEME,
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


# ══════════════════════════════════════════════════════════════════════════
# SIGN IN
# ══════════════════════════════════════════════════════════════════════════
SESSION_MINUTES = 30      # automatic sign-out after this much inactivity
MAX_FAILS       = 5       # failed sign-ins before the form is locked for 60 s


RESET_MINUTES   = 15      # a password-reset code is valid for this long
RESET_TRIES     = 5       # wrong codes before the reset code is cancelled


# ── Password recovery by email ─────────────────────────────────────────────
# SMTP settings go in .streamlit/secrets.toml (see .streamlit/secrets.toml.example)
def smtp_config():
    """SMTP settings from .streamlit/secrets.toml, or None if missing or still the example placeholders."""
    try:
        cfg = dict(st.secrets['smtp'])
    except Exception:
        return None
    if not all(cfg.get(k) for k in ('host', 'user', 'password')) or             'your.address' in cfg['user'] or cfg['password'].startswith('xxxx'):
        return None
    return cfg


def send_email(to, subject, body):
    cfg = smtp_config()
    msg = EmailMessage()
    msg['From'], msg['To'], msg['Subject'] = cfg.get('sender', cfg['user']), to, subject
    msg.set_content(body)
    port = int(cfg.get('port', 587))
    if port == 465:
        server = smtplib.SMTP_SSL(cfg['host'], port, timeout=20)
    else:
        server = smtplib.SMTP(cfg['host'], port, timeout=20); server.starttls()
    with server:
        server.login(cfg['user'], cfg['password'])
        server.send_message(msg)


def find_operator(who):
    """Operator ID or recovery email → operator ID (or None)."""
    who = who.strip().lower()
    if who in OPERATORS:
        return who
    return next((k for k, v in OPERATORS.items() if who and v.get('email', '').lower() == who), None)


def _login_curves():
    """Decorative S11 sweeps for the sign-in panel: glowing blue enrolled curves + one amber device curve."""
    x = np.linspace(0, 1, 220)

    def path(c, d, w, d2=0.0, c2=0.0):
        y = 40 + d * np.exp(-((x - c) / w) ** 2) + d2 * np.exp(-((x - c2) / 0.025) ** 2) + 1.2 * np.sin(x * 12)
        return 'M' + ' L'.join(f'{xi * 420:.1f},{yi:.1f}' for xi, yi in zip(x, y))
    faint = ''.join(f'<path d="{path(c, 70 + 16 * (i % 3), 0.032 + 0.006 * (i % 2))}" stroke="#3B82F6" '
                    f'stroke-opacity="{0.45 + 0.08 * (i % 3):.2f}" stroke-width="1.4"/>'
                    for i, c in enumerate(np.linspace(0.28, 0.62, 9)))
    main = f'<path d="{path(0.53, 108, 0.03, 40, 0.45)}" stroke="#F5A524" stroke-width="2.6"/>'
    return ('<svg class="curves" viewBox="0 0 420 175" width="100%" fill="none" stroke-linejoin="round" '
            'stroke-linecap="round"><defs><filter id="glow" x="-10%" y="-40%" width="120%" height="180%">'
            '<feGaussianBlur stdDeviation="3.2" result="b"/><feMerge><feMergeNode in="b"/>'
            f'<feMergeNode in="SourceGraphic"/></feMerge></filter></defs><g filter="url(#glow)">{faint}{main}</g></svg>')


def _login_network():
    """Faint constellation pattern behind the sign-in panel (fixed seed, so it never changes)."""
    rng = np.random.default_rng(7)
    pts = rng.uniform([0, 0], [700, 1000], size=(70, 2))
    lines = ''.join(f'<line x1="{a[0]:.0f}" y1="{a[1]:.0f}" x2="{b[0]:.0f}" y2="{b[1]:.0f}"/>'
                    for i, a in enumerate(pts) for b in pts[i + 1:] if np.hypot(*(a - b)) < 120)
    dots = ''.join(f'<circle cx="{p[0]:.0f}" cy="{p[1]:.0f}" r="{1 + (i % 3) * 0.6:.1f}"/>' for i, p in enumerate(pts))
    return (f'<svg class="net" viewBox="0 0 700 1000" preserveAspectRatio="xMidYMid slice">'
            f'<g stroke="#60A5FA" stroke-opacity=".10" stroke-width="1">{lines}</g>'
            f'<g fill="#93C5FD" fill-opacity=".35">{dots}</g></svg>')


def login_page():
    mono = "'IBM Plex Mono', Consolas, monospace"
    # The sign-in page is always dark, whatever the app theme
    L = {'panel': '#151A24', 'panel2': '#181E2A', 'input': '#0E131D', 'line': '#2A3346', 'text': '#F1F5FB',
         'muted': '#A7B4C7', 'faint': '#6F8098', 'blue': '#3B82F6', 'blue_text': '#60A5FA', 'amber': '#F5A524'}
    st.markdown(f"""<style>
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"],
[data-testid="stHeaderLogo"], header img {{ display: none; }}
.stApp {{ background: {L['panel']}; }}
.block-container {{ padding: 0 !important; max-width: none !important; }}
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style) {{ display: none; }}   /* CSS-only blocks take no space */
[data-testid="stHorizontalBlock"]:has(.login-brand) {{ gap: 0 !important; min-height: 100vh; align-items: stretch; }}
[data-testid="stHorizontalBlock"]:has(.login-brand) > [data-testid="stColumn"]:last-child {{
    display: flex; flex-direction: column; justify-content: center;
    background: linear-gradient(180deg, {L['panel2']}, {L['panel']}); border-left: 1px solid #1F2737; }}
[data-testid="stHorizontalBlock"]:has(.login-brand) > [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlock"] {{
    justify-content: center; }}

/* left: brand panel */
:root {{ --login-box: 600px; }}   /* both halves use this height, centred, so their tops line up */
.login-brand {{ position: relative; overflow: hidden; min-height: 100vh; box-sizing: border-box; padding: 40px 64px;
                display: flex; flex-direction: column;
                background: radial-gradient(ellipse at 30% 75%, rgba(37,99,235,.28), transparent 55%),
                            radial-gradient(ellipse at 90% 15%, rgba(37,99,235,.18), transparent 50%),
                            linear-gradient(160deg, #0B1A36 0%, #081227 55%, #050B19 100%); }}
.login-brand .net {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
.login-brand > div {{ position: relative; }}
.login-brand .top {{ position: absolute !important; top: 40px; left: 64px; display: flex; align-items: center; gap: 12px;
                     color: {L['amber']}; font-weight: 700; font-size: 18px; letter-spacing: .02em; }}
.login-brand .top span {{ color: {L['muted']}; font-weight: 400; font-size: 15px; margin-left: 8px; letter-spacing: 0; }}
.login-brand .mid {{ margin: auto 0; max-width: 640px; min-height: var(--login-box); box-sizing: border-box; }}
.login-brand .eyebrow {{ font-family: {mono}; font-size: 15px; letter-spacing: .1em; color: {L['amber']}; text-transform: uppercase; }}
.login-brand .t {{ color: #fff; font-size: clamp(34px, 3vw, 54px); font-weight: 800; line-height: 1.12; margin: 18px 0 20px; letter-spacing: -0.02em; }}
.login-brand .d {{ color: {L['muted']}; font-size: 18px; line-height: 1.65; margin-bottom: 40px; }}
.login-brand .curves {{ overflow: visible; filter: drop-shadow(0 0 18px rgba(59,130,246,.35)); }}

/* right: form */
.st-key-login_form {{ max-width: 540px; width: 100%; margin: 0 auto; padding: 0 32px !important; box-sizing: border-box;
                      min-height: var(--login-box); justify-content: flex-start; }}
.st-key-login_form .eyebrow {{ font-family: {mono}; font-size: 15px; letter-spacing: .1em; color: {L['blue_text']};
                               text-transform: uppercase; }}
.st-key-login_form h2 {{ font-size: 42px; font-weight: 800; color: {L['text']}; margin: 14px 0 10px; padding: 0;
                         line-height: 1.12; letter-spacing: -0.02em; }}
.st-key-login_form .sub {{ color: {L['muted']}; font-size: 17px; line-height: 1.6; margin-bottom: 10px; }}
.st-key-login_form [data-testid="stWidgetLabel"] p {{ font-family: {mono}; font-size: 13px !important; letter-spacing: .1em;
                                                       text-transform: uppercase; color: #C9D3E1; font-weight: 500; }}
.st-key-login_form [data-testid="stTextInputRootElement"] {{ height: 52px; }}
.st-key-login_form [data-testid="stTextInputRootElement"] input {{ font-size: 16px; }}
.st-key-login_form [data-testid="stTextInputRootElement"] {{ background: {L['input']} !important;
    border: 1px solid {L['line']} !important; border-radius: 8px; transition: border-color .15s, box-shadow .15s; }}
.st-key-login_form [data-testid="stTextInputRootElement"]:focus-within {{ border-color: {L['blue']} !important;
    box-shadow: 0 0 0 1px {L['blue']}, 0 0 16px rgba(59,130,246,.45); }}
.st-key-login_form [data-testid="stTextInputRootElement"] * {{ background-color: transparent !important; border-color: transparent !important; }}
.st-key-login_form [data-testid="stTextInputRootElement"] input {{ font-family: {mono}; color: {L['text']};
    -webkit-text-fill-color: {L['text']}; caret-color: {L['blue']}; }}
.st-key-login_form [data-testid="stTextInputRootElement"] input:-webkit-autofill {{
    -webkit-box-shadow: 0 0 0 40px {L['input']} inset !important; }}
.st-key-login_form [data-testid="stTextInputRootElement"] button {{ color: {L['muted']} !important; }}
.st-key-login_form [data-testid="InputInstructions"] {{ color: {L['faint']}; }}
.st-key-login_form [data-testid="stFormSubmitButton"] button {{ background: linear-gradient(180deg, #4C8DFF, {L['blue']}) !important;
    border: 0 !important; color: #fff !important; min-height: 54px; font-size: 17px;
    box-shadow: 0 0 0 1px rgba(96,165,250,.35), 0 6px 22px rgba(59,130,246,.45); }}
.st-key-login_form [data-testid="stFormSubmitButton"] button:hover {{ filter: brightness(1.08); }}
.st-key-login_form [data-testid="stFormSubmitButton"] button p {{ color: #fff !important; font-weight: 600; }}
.st-key-login_form .stButton button[kind="tertiary"] {{ min-height: 0; padding: 0; background: transparent !important; border: 0; }}
.st-key-login_form .stButton button[kind="tertiary"] p {{ color: {L['blue_text']}; font-weight: 500; font-size: 16px; }}
.st-key-login_form .stButton button[kind="tertiary"]:hover p {{ text-decoration: underline; }}
.login-note {{ display: flex; gap: 12px; padding: 16px 18px; border-radius: 8px; background: rgba(37,99,235,.10);
               border: 1px solid rgba(59,130,246,.45); color: #DCE4F2; font-size: 15px; line-height: 1.55; }}
.login-note svg {{ flex: 0 0 18px; margin-top: 1px; }}
.login-foot {{ color: {L['faint']}; font-size: 14px; margin-top: 2px; }}
@media (max-height: 760px) {{ :root {{ --login-box: 0px; }} }}
@media (max-width: 640px) {{ .login-brand {{ min-height: auto; padding: 32px 24px; }}
                             .login-brand .top {{ position: static !important; margin-bottom: 24px; }} }}
</style>""", unsafe_allow_html=True)

    brand, form = st.columns([0.5, 0.5], gap=None)
    brand.markdown(
        f'<div class="login-brand">{_login_network()}<div class="top">'
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#F5A524" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M4.9 16.1C1 12.2 1 5.8 4.9 1.9"/>'
        '<path d="M7.8 4.7a6.14 6.14 0 0 0-.8 7.5"/><circle cx="12" cy="9" r="2"/>'
        '<path d="M16.2 4.8c2 2 2.26 5.11.8 7.47"/><path d="M19.1 1.9a9.96 9.96 0 0 1 0 14.1"/>'
        '<path d="M9.5 18h5"/><path d="m8 22 4-11 4 11"/></svg>ANTENNA PUF<span>S11 Authentication System</span></div>'
        '<div class="mid"><div class="eyebrow">Antenna-based physical unclonable function</div>'
        '<div class="t">The antenna is the credential.</div>'
        '<div class="d">IoT devices authenticate with the S11 return-loss fingerprint of their own antenna. '
        'No keys are stored on the device — templates live only on this system.</div>'
        f'{_login_curves()}</div></div>', unsafe_allow_html=True)

    view = st.session_state.setdefault('login_view', 'signin')
    with form.container(key='login_form'):
        if not OPERATORS:                                   # first run: create the administrator
            st.markdown('<div class="eyebrow">First-time setup</div><h2>Create administrator</h2>'
                        '<div class="sub">No operator accounts exist yet. The first account is the system '
                        'administrator.</div>', unsafe_allow_html=True)
            with st.form('setup', border=False):
                name  = st.text_input('Full name')
                uid   = st.text_input('Operator ID', placeholder='e.g. teoh.py')
                email = st.text_input('Recovery email', placeholder='used if you forget your password')
                pw    = st.text_input('Password', type='password', help='At least 8 characters')
                pw2   = st.text_input('Confirm password', type='password')
                if st.form_submit_button('Create account', type='primary', use_container_width=True):
                    uid = uid.strip().lower()
                    if not name.strip() or not uid:
                        st.error('Enter your full name and an operator ID.')
                    elif email.strip() and '@' not in email:
                        st.error('Enter a valid email address.')
                    elif len(pw) < 8:
                        st.error('Password must be at least 8 characters.')
                    elif pw != pw2:
                        st.error('Passwords do not match.')
                    else:
                        OPERATORS[uid] = {'name': name.strip(), 'role': 'Administrator', 'email': email.strip(),
                                          'password': hash_password(pw), 'created': f'{datetime.now():%Y-%m-%d %H:%M}'}
                        record('Created administrator', f'{uid} · {name.strip()}', who=uid)
                        save_db()
                        st.rerun()
            return

        if view == 'forgot':
            _forgot_password()
        elif view == 'reset':
            _reset_password()
        else:
            _sign_in()
        st.markdown(f'<div class="login-foot">{len(DB)} antennas enrolled · Random Forest, '
                    f'{len(FEATURE_NAMES)} features</div>', unsafe_allow_html=True)


def _go(view):
    st.session_state.login_view = view


def _sign_in():
    st.markdown('<div class="eyebrow">Operator console</div><h2>Sign in</h2>'
                '<div class="sub">Operator access is required to enrol antennas, authenticate devices '
                'and manage the database.</div>', unsafe_allow_html=True)
    if note := st.session_state.pop('signin_note', None):
        st.info(note)
    locked = st.session_state.get('locked_until', datetime.min) > datetime.now()
    with st.form('login', border=False):
        uid = st.text_input('Operator ID')
        pw  = st.text_input('Password', type='password')
        ok  = st.form_submit_button('Sign in', type='primary', use_container_width=True, disabled=locked)
    st.button('Forgot password?', type='tertiary', on_click=_go, args=('forgot',))
    if locked:
        st.error('Too many failed attempts. Try again in a minute.')
    elif ok:
        uid = uid.strip().lower()
        acct = OPERATORS.get(uid)
        if acct and check_password(pw, acct['password']):
            acct['last_login'] = f'{datetime.now():%Y-%m-%d %H:%M}'
            record('Signed in', who=uid)
            save_db()
            st.session_state.operator = {'id': uid, 'name': acct['name'], 'role': acct['role']}
            st.session_state.last_active = datetime.now()
            st.session_state.pop('fails', None)
            st.rerun()
        else:
            st.session_state.fails = st.session_state.get('fails', 0) + 1
            if st.session_state.fails >= MAX_FAILS:
                st.session_state.locked_until = datetime.now() + pd.Timedelta(seconds=60)
                st.session_state.fails = 0
            if uid in OPERATORS:                         # failed attempts on a real account are kept in its history
                record('Sign-in failed', 'Wrong password', who=uid); save_db()
            st.error('Operator ID or password is incorrect.')
    st.markdown('<div class="login-note"><svg width="18" height="18" viewBox="0 0 24 24" fill="#3B82F6">'
                '<circle cx="12" cy="12" r="11"/><rect x="11" y="10" width="2" height="7" rx="1" fill="#fff"/>'
                '<circle cx="12" cy="7" r="1.3" fill="#fff"/></svg><div>Enrolment sessions must run in the trusted lab environment '
                'with the VNA attached. Device verification is automatic.</div></div>', unsafe_allow_html=True)


def _forgot_password():
    st.markdown('<div class="eyebrow">Account recovery</div><h2>Forgot password</h2>'
                '<div class="sub">Enter your operator ID or recovery email. We will email you a 6-digit code '
                'to reset your password.</div>', unsafe_allow_html=True)
    with st.form('forgot', border=False):
        who = st.text_input('Operator ID or email')
        sent = st.form_submit_button('Send reset code', type='primary', use_container_width=True)
    st.button('← Back to sign in', type='tertiary', on_click=_go, args=('signin',))
    if not sent:
        return
    if smtp_config() is None:
        st.error('Email recovery is not set up on this system. Ask an administrator to reset your password.')
        return
    uid = find_operator(who)
    acct = OPERATORS.get(uid) if uid else None
    if acct and acct.get('email'):
        code = f'{secrets.randbelow(10 ** 6):06d}'
        try:
            send_email(acct['email'], 'Antenna PUF · password reset code',
                       f'Hello {acct["name"]},\n\nYour password reset code is: {code}\n\n'
                       f'It expires in {RESET_MINUTES} minutes. If you did not ask for this, ignore this email.')
        except Exception as e:
            st.error(f'Could not send the email ({type(e).__name__}). Check the SMTP settings or try again later.')
            return
        acct['reset'] = {'code': hash_password(code), 'tries': 0,
                         'expires': (datetime.now() + pd.Timedelta(minutes=RESET_MINUTES)).isoformat()}
        record('Requested password reset', 'Reset code emailed', who=uid)
        save_db()
    # Same answer whether or not the account exists, so the form cannot be used to discover operator IDs
    st.session_state.reset_uid = uid
    st.session_state.reset_note = ('If that account has a recovery email, a 6-digit code has been sent to it. '
                                   f'The code expires in {RESET_MINUTES} minutes.')
    _go('reset')
    st.rerun()


def _reset_password():
    st.markdown('<div class="eyebrow">Account recovery</div><h2>Reset password</h2>'
                '<div class="sub">Enter the code from the email and choose a new password.</div>',
                unsafe_allow_html=True)
    if note := st.session_state.pop('reset_note', None):
        st.info(note)
    with st.form('reset', border=False):
        code = st.text_input('Reset code', max_chars=6)
        new  = st.text_input('New password', type='password', help='At least 8 characters')
        new2 = st.text_input('Confirm new password', type='password')
        ok   = st.form_submit_button('Reset password', type='primary', use_container_width=True)
    c1, c2 = st.columns(2)
    c1.button('← Back to sign in', type='tertiary', on_click=_go, args=('signin',))
    c2.button('Send a new code', type='tertiary', on_click=_go, args=('forgot',))
    if not ok:
        return
    acct = OPERATORS.get(st.session_state.get('reset_uid') or '')
    req = acct.get('reset') if acct else None
    if not req or datetime.fromisoformat(req['expires']) < datetime.now():
        st.error('This code is invalid or has expired. Request a new code.')
    elif not check_password(code.strip(), req['code']):
        req['tries'] += 1
        if req['tries'] >= RESET_TRIES:
            acct.pop('reset')
            st.error('Too many wrong codes. Request a new code.')
        else:
            st.error('The code is incorrect.')
        save_db()
    elif len(new) < 8:
        st.error('New password must be at least 8 characters.')
    elif new != new2:
        st.error('New passwords do not match.')
    else:
        acct['password'] = hash_password(new); acct.pop('reset')
        record('Reset password', 'With an emailed code', who=st.session_state.get('reset_uid')); save_db()
        st.session_state.pop('reset_uid', None)
        st.session_state.signin_note = 'Password reset. Sign in with your new password.'
        _go('signin'); st.rerun()


def account_page():
    """Account — your own operator account, and (administrators) the accounts that can sign in."""
    me = st.session_state.operator
    mine = OPERATORS[me['id']]
    page_header('Account', 'Your operator account and the accounts that can sign in to this system.')
    if note := st.session_state.pop('account_note', None):
        st.success(note)

    left, right = st.columns(2, gap='large')
    with left.container(key='acct_me'):
        st.markdown('<div class="sec">My account</div>', unsafe_allow_html=True)
        kv_block([('Name', mine['name']), ('Operator ID', me['id']), ('Role', mine['role']),
                  ('Recovery email', mine.get('email') or 'Not set'),
                  ('Created', mine.get('created', '—')), ('Last sign-in', mine.get('last_login', '—'))])
    with right.container(key='acct_pw'):
        st.markdown('<div class="sec">Change password</div>', unsafe_allow_html=True)
        pw_msg = None
        with st.form('change_pw', clear_on_submit=True):
            cur = st.text_input('Current password', type='password')
            new = st.text_input('New password', type='password', help='At least 8 characters')
            new2 = st.text_input('Confirm new password', type='password')
            if st.form_submit_button('Update password', type='primary'):
                if not check_password(cur, mine['password']):
                    pw_msg = ('error', 'Current password is incorrect.')
                elif len(new) < 8:
                    pw_msg = ('error', 'New password must be at least 8 characters.')
                elif new != new2:
                    pw_msg = ('error', 'New passwords do not match.')
                else:
                    mine['password'] = hash_password(new); record('Changed password'); save_db()
                    pw_msg = ('success', 'Password updated.')
        if pw_msg:                       # outside the fixed-height form box, so it never overflows it
            getattr(st, pw_msg[0])(pw_msg[1])

    with st.expander('Recovery email' + ('' if mine.get('email') else ' · not set, needed for "Forgot password"')):
        with st.form('my_email', border=False):
            email = st.text_input('Email used to reset your password', value=mine.get('email', ''))
            if st.form_submit_button('Save email'):
                if email.strip() and '@' not in email:
                    st.error('Enter a valid email address.')
                else:
                    mine['email'] = email.strip(); record('Updated recovery email'); save_db()
                    st.session_state.account_note = 'Recovery email saved.'
                    st.rerun()

    st.markdown('<div class="sec" style="margin-top:26px">Operator accounts</div>', unsafe_allow_html=True)
    st.caption('Every account listed here can sign in with its operator ID and password.')
    rows = [{'Operator ID': k, 'Name': v['name'], 'Role': v['role'], 'Email': v.get('email') or '—',
             'Created': v.get('created', '—'),
             'Last sign-in': v.get('last_login', '—')} for k, v in OPERATORS.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if mine['role'] != 'Administrator':
        st.caption('Only administrators can add, change or remove operator accounts.')
        return

    c1, c2 = st.columns(2, gap='large')
    with c1, st.form('add_op', clear_on_submit=True):
        st.markdown('**Add operator**')
        name = st.text_input('Full name')
        uid  = st.text_input('Operator ID', help='Used to sign in. Not case-sensitive.')
        email = st.text_input('Recovery email', help='Used for "Forgot password" on the sign-in page')
        pw   = st.text_input('Initial password', type='password', help='At least 8 characters')
        role = st.selectbox('Role', ['Operator', 'Administrator'])
        if st.form_submit_button('Add operator', type='primary'):
            uid = uid.strip().lower()
            if not name.strip() or not uid or len(pw) < 8:
                st.error('Enter a name, an ID and a password of at least 8 characters.')
            elif uid in OPERATORS:
                st.error(f'{uid} already exists.')
            elif email.strip() and '@' not in email:
                st.error('Enter a valid email address.')
            else:
                OPERATORS[uid] = {'name': name.strip(), 'role': role, 'email': email.strip(), 'password': hash_password(pw),
                                  'created': f'{datetime.now():%Y-%m-%d %H:%M}'}
                record('Added operator', f'{uid} · {name.strip()} · {role}')
                save_db()
                st.session_state.account_note = f'{uid} added. This account can now sign in.'
                st.rerun()
    with c2, st.container(border=True):
        st.markdown('**Manage an operator**')
        others = [k for k in OPERATORS if k != me['id']]
        if not others:
            st.caption('No other operators yet.')
        else:
            who = st.selectbox('Operator', others, format_func=lambda k: f'{k} · {OPERATORS[k]["name"]}')
            new_role = st.selectbox('Role', ['Operator', 'Administrator'],
                                    index=['Operator', 'Administrator'].index(OPERATORS[who]['role']), key=f'role_{who}')
            new_email = st.text_input('Recovery email', value=OPERATORS[who].get('email', ''), key=f'email_{who}')
            new_pw = st.text_input('Reset password (leave empty to keep it)', type='password', key=f'pw_{who}')
            b1, b2 = st.columns(2)
            if b1.button('Save changes', use_container_width=True):
                if new_pw and len(new_pw) < 8:
                    st.error('Password must be at least 8 characters.')
                else:
                    changes = [f'role {OPERATORS[who]["role"]} → {new_role}'] if new_role != OPERATORS[who]['role'] else []
                    changes += ['recovery email changed'] if new_email.strip() != OPERATORS[who].get('email', '') else []
                    changes += ['password reset'] if new_pw else []
                    OPERATORS[who]['role'] = new_role
                    OPERATORS[who]['email'] = new_email.strip()
                    if new_pw:
                        OPERATORS[who]['password'] = hash_password(new_pw)
                    record('Updated operator', f'{who} · ' + (', '.join(changes) or 'no changes'))
                    save_db()
                    st.session_state.account_note = f'{who} updated.'
                    st.rerun()
            if b2.button('Remove operator', key='danger_remove_op', use_container_width=True):
                confirm_dialog(f'Remove operator **{esc(who)} · {esc(OPERATORS[who]["name"])}**? '
                               'This account will no longer be able to sign in.',
                               lambda: (record('Removed operator', f'{who} · {OPERATORS[who]["name"]}'),
                                        OPERATORS.pop(who), save_db()), button='Remove operator',
                               note=('account_note', f'{who} removed.'))


# ── Sidebar: logo, navigation, system status ───────────────────────────────
def _logo(text_color, tag):
    path = os.path.join(tempfile.gettempdir(), f'antenna_puf_logo_v3_{tag}.svg')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('<svg xmlns="http://www.w3.org/2000/svg" width="250" height="36" viewBox="0 0 250 36" fill="none">'
                 '<g stroke="#3B82F6" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" '
                 'transform="translate(1 4) scale(1.15)"><path d="M4.9 16.1C1 12.2 1 5.8 4.9 1.9"/><path d="M7.8 4.7a6.14 6.14 0 0 0-.8 7.5"/>'
                 '<circle cx="12" cy="9" r="2"/><path d="M16.2 4.8c2 2 2.26 5.11.8 7.47"/>'
                 '<path d="M19.1 1.9a9.96 9.96 0 0 1 0 14.1"/><path d="M9.5 18h5"/><path d="m8 22 4-11 4 11"/></g>'
                 f'<text x="40" y="25" fill="{text_color}" font-family="Inter, Segoe UI, Arial, sans-serif" '
                 'font-size="20" font-weight="700">Antenna PUF Auth</text></svg>')
    return path

# White name on the navy sidebar; when the sidebar is collapsed the logo sits on the page header,
# so that copy uses the page's text colour (dark in light mode).
st.logo(_logo('#FFFFFF', 'sidebar'), size='large', icon_image=_logo(COL['text'], _theme))

def sign_out(reason=None):
    if 'operator' in st.session_state and st.session_state.operator['id'] in OPERATORS:
        record('Signed out', reason or ''); save_db()
    st.session_state.pop('operator', None)


@st.dialog('Sign out')
def confirm_sign_out():
    st.markdown(f'Sign out of **{esc(st.session_state.operator["name"])} · {esc(st.session_state.operator["id"])}**?')
    st.caption('You will need your operator ID and password to sign in again.')
    c1, c2 = st.columns(2)
    if c1.button('Cancel', use_container_width=True):
        st.rerun()
    if c2.button('Sign out', type='primary', use_container_width=True):
        sign_out()
        st.rerun()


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

PAGES = {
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
    c_crumb.markdown(f'<div class="crumb">Dashboard<span>/</span><b>{esc(pg.title)}</b></div>', unsafe_allow_html=True)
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







