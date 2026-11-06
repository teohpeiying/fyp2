# ══════════════════════════════════════════════════════════════════════════
# ACCOUNT
# ══════════════════════════════════════════════════════════════════════════

from datetime import datetime

import pandas as pd
import streamlit as st

from core import OPERATORS, check_password, hash_password, record, save_db
from ui import confirm_dialog, esc, kv_block, page_header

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
