# ══════════════════════════════════════════════════════════════════════════
# SIGN IN  ·  password recovery  ·  sign out
# ══════════════════════════════════════════════════════════════════════════

import secrets
import smtplib
from datetime import datetime
from email.message import EmailMessage

import numpy as np
import pandas as pd
import streamlit as st

from core import OPERATORS, check_password, hash_password, record, save_db
from ui import esc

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
    if not who.strip():
        st.error('Enter your operator ID or recovery email.')
        return
    uid = find_operator(who)
    acct = OPERATORS.get(uid) if uid else None
    if acct is None:
        if '@' in who:
            st.error(f'"{who.strip()}" is not listed as a recovery email for any operator. '
                     'Check the spelling, or enter your operator ID instead.')
        else:
            st.error(f'No operator found with the ID "{who.strip()}". Check the spelling and try again.')
        return
    if not acct.get('email'):
        st.warning(f'Operator {uid} has no recovery email listed, so a reset code cannot be sent. '
                   'Ask an administrator to reset your password.')
        return
    if smtp_config() is None:
        st.error('Email recovery is not set up on this system. Ask an administrator to reset your password.')
        return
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
    st.session_state.reset_uid = uid
    st.session_state.reset_note = (f'A 6-digit code has been sent to the recovery email for {uid}. '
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

