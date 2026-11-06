# ══════════════════════════════════════════════════════════════════════════
# AUTHENTICATE
# ══════════════════════════════════════════════════════════════════════════

from datetime import datetime

import pandas as pd
import streamlit as st

from core import CATEGORIES, CONDITIONS, DB, LOG, authenticate, extract_features, load_csv, record, save_db
from ui import COL, PANEL_H, bar_list, esc, icon, kv_block, page_header, pill, plot_s11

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
