# ── Save as app.py and run with: streamlit run app.py ──────────────────────

import os
import pickle
from datetime import datetime
from io import StringIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ── Settings (from the notebook) ───────────────────────────────────────────
DB_FILE       = 'antenna_db.pkl'     # enrolled antennas are saved here
CATEGORIES    = ['Dipole', 'ESP32', 'NRF24L01', 'NRF52840', 'UWB']
CONDITIONS    = ['shielded_0', 'shielded_90', 'unshielded_0', 'unshielded_90']
FEATURE_NAMES = ['f_res', 'S11_min', 'BW', 'mean_s11', 'std_s11', 'S11_max', 'S11_min_val', 'var_s11']

# Backend decision limits (not shown to the user)
THETA      = 0.2209   # Layer 1: fallback θ; recalculated from the enrolled data at the equal error rate
MAX_HD     = 1        # Layer 2: fuzzy-extractor tolerance t = 1 bit of 8
MIN_PROB   = 0.60     # Layer 3: minimum Random Forest class probability
LOG_COLUMNS = ['time', 'file', 'antenna', 'category', 'result']

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(page_title='Antenna PUF Authentication System', page_icon='📡', layout='wide')
st.title('📡 Antenna-Based PUF Authentication System')
st.markdown('**Lightweight IoT Device Authentication using S11 Fingerprints**')
st.divider()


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
        if os.path.isdir(p) and any(os.path.isdir(os.path.join(p, c)) for c in CATEGORIES):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            return None
        p = parent


def guess_category(name):
    for c in CATEGORIES:
        if name.upper().startswith(c.upper()):
            return c
    return CATEGORIES[0]


def plot_s11(curves, title):
    """curves = list of (freq, s11, label, color)"""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for f, s, label, color in curves:
        ax.plot(f, s, color=color, lw=1.5, label=label)
    ax.axhline(-10, color='red', linestyle='--', lw=1, label='-10 dB')
    ax.set_xlabel('Frequency (GHz)'); ax.set_ylabel('S11 (dB)'); ax.set_title(title)
    ax.legend(); ax.grid(True, alpha=0.3)
    st.pyplot(fig)


# ── Database: saved to disk so it survives a page refresh ──────────────────
# db = {antenna: {'category', 'enrolled', 'conditions': {condition: {'template', 'measurements', 'curve'}}}}
def load_db():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, 'rb') as fh:
            data = pickle.load(fh)
        for a in data['antennas'].values():          # upgrade databases saved by the older version
            if 'conditions' not in a:
                a['conditions'] = {a.pop('condition'): {k: a.pop(k) for k in ('template', 'measurements', 'curve')}}
        return data
    return {'antennas': {}, 'log': []}


def save_db():
    with open(DB_FILE, 'wb') as fh:
        pickle.dump(st.session_state.data, fh)
    st.session_state.model = None          # database changed → retrain RF next time


if 'data' not in st.session_state:
    st.session_state.data  = load_db()
    st.session_state.model = None
DB  = st.session_state.data['antennas']
LOG = st.session_state.data['log']


def enrol(name, category, condition, measurements, curve):
    """Adds (or replaces) this antenna's template for ONE condition; other conditions are kept."""
    ant = DB.setdefault(name, {'conditions': {}})
    ant['category'] = category
    ant['enrolled'] = datetime.now().strftime('%Y-%m-%d %H:%M')
    ant['conditions'][condition] = {'template': np.mean(measurements, axis=0),   # template = mean of measurements
                                    'measurements': np.array(measurements), 'curve': curve}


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

# ══════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════
def home():
    c1, c2, c3 = st.columns(3)
    c1.metric('Enrolled Antennas', len(DB))
    c2.metric('Authentication Attempts', len(LOG))
    accepts = sum(1 for r in LOG if r['result'] == 'ACCEPTED')
    c3.metric('Acceptance Rate', f'{accepts / len(LOG) * 100:.1f}%' if LOG else 'N/A')
    st.divider()
    st.subheader('How it works')
    st.markdown('''
    1. **Enroll** — Upload S11 CSV files for each known antenna (or load the whole dataset folder).
       The 8 features are averaged into a fingerprint template and saved.
    2. **Authenticate** — Upload an S11 CSV from an unknown antenna. The system checks it in three layers
       and returns **Accept** or **Reject**, together with the antenna's **identity, category and details**.
    3. **Review** — View the enrolled antennas, authentication history and metrics.
    ''')

# ══════════════════════════════════════════════════════════════════════════
# ENROLL
# ══════════════════════════════════════════════════════════════════════════
def enroll():
    st.header('Enroll Antenna')
    tab1, tab2 = st.tabs(['Upload files', 'Load dataset folder'])

    with tab1:
        st.markdown('Upload several S11 measurements of **one** antenna (all 10 recommended).')
        c1, c2, c3 = st.columns(3)
        antenna_name = c1.text_input('Antenna Name (e.g. Dipole_01)', placeholder='Enter antenna ID')
        category  = c2.selectbox('Category', CATEGORIES,
                                 index=CATEGORIES.index(guess_category(antenna_name)) if antenna_name else 0)
        condition = c3.selectbox('Condition', CONDITIONS)
        uploaded_files = st.file_uploader('Upload S11 CSV files', type=['csv'], accept_multiple_files=True)

        if st.button('Enroll', type='primary') and antenna_name and uploaded_files:
            vectors, first_curve = [], None
            for f in uploaded_files:
                try:
                    freq, s11 = load_csv(f)
                    vectors.append(extract_features(s11, freq))
                    first_curve = first_curve or (freq, s11)
                except Exception as e:
                    st.error(f'Error reading {f.name}: {e}')
            if vectors:
                if antenna_name in DB:
                    st.warning(f'{antenna_name} was already enrolled — its template has been replaced.')
                enrol(antenna_name, category, condition, vectors, first_curve)
                save_db()
                st.success(f'✅ {antenna_name} ({category}) enrolled — {len(vectors)} measurements averaged')
                st.dataframe(pd.DataFrame([DB[antenna_name]['conditions'][condition]['template']], columns=FEATURE_NAMES,
                                          index=[antenna_name]))
                plot_s11([(*first_curve, antenna_name, '#2E5090')], f'S11 Curve — {antenna_name}')

    with tab2:
        st.markdown('Enroll every antenna in the dataset at once. Folder layout: '
                    '`<folder>/<Category>/<Antenna>/<condition>/measNN.csv`. '
                    'All measurements (meas01–10) of each antenna are enrolled.')
        folder = st.text_input('Dataset folder (the folder that contains Dipole, ESP32, NRF24L01, ...)',
                               placeholder=r'C:\Users\teohp\...\Antenna_PUF_Data')
        cond   = st.selectbox('Condition to enroll', ['All conditions'] + CONDITIONS, key='bulk_cond')
        if st.button('Load folder', type='primary') and folder:
            root = find_dataset_root(folder)
            if root is None:
                st.error(f'Could not find the dataset in "{folder}". Enter the folder that contains the '
                         f'category folders ({", ".join(CATEGORIES)}).')
            else:
                if os.path.normpath(folder.strip().strip('"')) != root:
                    st.info(f'Using dataset folder: {root}')
                folder = root
                conds = CONDITIONS if cond == 'All conditions' else [cond]
                antennas, templates_added = set(), 0
                bar = st.progress(0.0)
                cats = [c for c in CATEGORIES if os.path.isdir(os.path.join(folder, c))]
                for i, cat in enumerate(cats):
                    for ant in sorted(os.listdir(os.path.join(folder, cat))):
                        for cd in conds:
                            d = os.path.join(folder, cat, ant, cd)
                            files = sorted(os.path.join(d, f) for f in os.listdir(d)
                                           if f.lower().startswith('meas') and f.lower().endswith('.csv')) \
                                if os.path.isdir(d) else []
                            if not files:
                                continue
                            curves = [load_csv(p) for p in files]
                            enrol(ant, cat, cd, [extract_features(s, f) for f, s in curves], curves[0])
                            antennas.add(ant); templates_added += 1
                    bar.progress((i + 1) / len(cats))
                save_db()
                st.success(f'✅ {len(antennas)} antennas enrolled from {folder} '
                           f'({templates_added} templates · {", ".join(conds)})')

# ══════════════════════════════════════════════════════════════════════════
# AUTHENTICATE
# ══════════════════════════════════════════════════════════════════════════
def authenticate_page():
    st.header('Authenticate Unknown Device')

    if len(DB) < 2:
        st.warning('Enroll at least 2 antennas first (Enroll Antenna page).')
    else:
        query_file = st.file_uploader('Upload S11 CSV of unknown device', type=['csv'])

        if st.button('Authenticate', type='primary') and query_file:
            freq, s11 = load_csv(query_file)
            res  = authenticate(extract_features(s11, freq))
            name = res['antenna']
            info = DB[name]

            # ── Result ──
            if res['accepted']:
                st.success(f'### ✅ ACCEPTED — identified as **{name}** ({info["category"]})')
            else:
                st.error('### ❌ REJECTED — this antenna does not match any enrolled device')

            c1, c2, c3 = st.columns(3)
            c1.metric('Antenna', name if res['accepted'] else 'Unknown')
            c2.metric('Category', info['category'] if res['accepted'] else f'~ {info["category"]}')
            c3.metric('Confidence', f'{res["probs"][name] * 100:.0f}%')

            # ── Identity of the matched antenna ──
            st.subheader('Antenna information' if res['accepted'] else 'Closest enrolled antenna')
            entry = info['conditions'][res['condition']]
            t = entry['template']
            family = sorted(n for n, a in DB.items() if a['category'] == info['category'])
            st.table(pd.DataFrame({
                'Property': ['Antenna ID', 'Category', 'Units in category', 'Matched condition',
                             'Conditions enrolled', 'Enrolled', 'Measurements in template',
                             'Resonance f_res', 'S11 minimum', 'Bandwidth (-10 dB)'],
                'Value': [name, info['category'], str(len(family)), res['condition'],
                          ', '.join(sorted(info['conditions'])), info['enrolled'], str(len(entry['measurements'])),
                          f'{t[0]:.3f} GHz', f'{t[1]:.2f} dB', f'{t[2]:.3f} GHz'],
            }).set_index('Property'))

            # Category likelihood = Random Forest probabilities summed per category
            cat = pd.Series({c: sum(p for n, p in res['probs'].items() if DB[n]['category'] == c)
                             for c in CATEGORIES}).sort_values(ascending=False)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('**Category likelihood**')
                st.bar_chart(cat)
            with c2:
                st.markdown('**Top 5 matches**')
                top = pd.DataFrame(sorted(res['probs'].items(), key=lambda kv: -kv[1])[:5],
                                   columns=['Antenna', 'Probability'])
                top['Category'] = top['Antenna'].map(lambda n: DB[n]['category'])
                st.dataframe(top, hide_index=True, use_container_width=True)

            curves = [(freq, s11, 'Query device', '#993C1D')]
            if entry.get('curve') is not None:
                curves.append((*entry['curve'], f'Enrolled: {name} ({res["condition"]})', '#2E5090'))
            plot_s11(curves, 'Query vs Closest Enrolled Antenna')

            # Backend detail — collapsed; delete this block to hide it completely
            with st.expander('Technical details'):
                for step, ok, detail in res['steps']:
                    st.write(f'{"✅" if ok else "❌"} **{step}** — {detail}')

            LOG.append({'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'file': query_file.name,
                        'antenna': name if res['accepted'] else 'Unknown', 'category': info['category'],
                        'result': 'ACCEPTED' if res['accepted'] else 'REJECTED'})
            save_db()

# ══════════════════════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════════════════════
def database():
    st.header('Enrolled Antenna Database')
    if not DB:
        st.info('No antennas enrolled yet.')
    else:
        rows = [(n, DB[n]['category'], c, len(DB[n]['conditions'][c]['measurements']), *t)
                for n, c, t in templates()]
        df_db = pd.DataFrame(rows, columns=['Antenna', 'Category', 'Condition', 'Measurements', *FEATURE_NAMES]
                             ).set_index('Antenna')
        st.dataframe(df_db.sort_index(), use_container_width=True)
        st.caption(f'{len(DB)} antennas · {len(df_db)} templates · ' +
                   ' · '.join(f'{c}: {n}' for c, n in pd.Series({n: a['category'] for n, a in DB.items()}).value_counts().items()))

        c1, c2 = st.columns(2)
        to_delete = c1.selectbox('Remove one antenna', sorted(DB))
        if c1.button('Remove'):
            del DB[to_delete]; save_db(); st.rerun()
        if c2.button('Clear Database', type='secondary'):
            st.session_state.data = {'antennas': {}, 'log': []}
            save_db(); st.rerun()

# ══════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════
def results():
    st.header('Authentication Results & Metrics')
    if not LOG:
        st.info('No authentication attempts yet.')
    else:
        df_log = pd.DataFrame(LOG).reindex(columns=LOG_COLUMNS)
        df_log.loc[(df_log['result'] == 'REJECTED'), 'antenna'] = 'Unknown'
        df_log.columns = ['Time', 'File', 'Antenna', 'Category', 'Result']
        st.dataframe(df_log.iloc[::-1], use_container_width=True, hide_index=True)

        c1, c2, c3 = st.columns(3)
        accepts = (df_log['Result'] == 'ACCEPTED').sum()
        c1.metric('Total Accepted', accepts)
        c2.metric('Total Rejected', len(df_log) - accepts)
        c3.metric('Acceptance Rate', f'{accepts / len(df_log) * 100:.1f}%')

        # Accepted vs rejected per category
        counts = pd.crosstab(df_log['Category'], df_log['Result']).reindex(
            columns=['ACCEPTED', 'REJECTED'], fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 3.2))
        counts.plot(kind='bar', ax=ax, color=['#2E7D32', '#C62828'], rot=0)
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.set_xlabel('Category'); ax.set_ylabel('Attempts'); ax.set_title('Authentication Results by Category')
        ax.legend(title=''); ax.grid(True, axis='y', alpha=0.3)
        st.pyplot(fig)

        st.download_button('Download log (CSV)', df_log.to_csv(index=False), 'auth_log.csv', 'text/csv')
        if st.button('Clear log'):
            LOG.clear(); save_db(); st.rerun()


# ── Sidebar navigation ─────────────────────────────────────────────────────
st.navigation([
    st.Page(home,               title='Home',                icon='🏠', default=True),
    st.Page(enroll,             title='Enroll Antenna',      icon='📋'),
    st.Page(authenticate_page,  title='Authenticate Device', icon='🔍'),
    st.Page(database,           title='Database',            icon='📊'),
    st.Page(results,            title='Results & Metrics',   icon='📈'),
]).run()



print("Hello, World!")