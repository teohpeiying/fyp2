# ── Shared backend: settings, measurement files, the antenna database and the 3-layer pipeline ──
# Imported by app.py and every page in views/.

import hashlib
import hmac
import os
import pickle
import re
import secrets
import subprocess
import sys
from datetime import datetime
from io import StringIO
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import streamlit as st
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
ENROLL_MEAS   = range(1, 8)   # dataset folder: meas01–meas07 → enrollment; meas08–meas10 kept back as the query set

# Backend decision limits (not shown to the user)
THETA      = 0.2209   # Layer 1: fallback θ; recalculated from the enrolled data at the equal error rate
MAX_HD     = 1        # Layer 2: fuzzy-extractor tolerance t = 1 bit of 8
MIN_PROB   = 0.60     # Layer 3: minimum Random Forest class probability
LOG_COLUMNS = ['time', 'file', 'antenna', 'category', 'result', 'operator']


class SessionValue:
    """Stands in for a value that belongs to the current browser session (e.g. the database in
    st.session_state). Python loads a module once and every session shares it, so a plain module-level
    variable would mix up sessions; this looks the real value up again on every use."""
    def __init__(self, get):
        self._get = get

    def __getattr__(self, name):
        return getattr(self._get(), name)

    def __getitem__(self, key):
        return self._get()[key]

    def __setitem__(self, key, value):
        self._get()[key] = value

    def __delitem__(self, key):
        del self._get()[key]

    def __iter__(self):
        return iter(self._get())

    def __len__(self):
        return len(self._get())

    def __contains__(self, item):
        return item in self._get()

    def __add__(self, other):
        return self._get() + other

    def __radd__(self, other):
        return other + self._get()

    def __repr__(self):
        return repr(self._get())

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


def is_local():
    """True when the browser is on the same computer as the app (opened through localhost), so the app can read
    that computer's folders. False on a server such as Streamlit Cloud, or when opened from another computer."""
    host = urlparse('//' + (st.context.headers.get('Host') or '')).hostname or ''
    return host in ('localhost', '127.0.0.1', '::1')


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


def meas_number(f):
    """The NN in a measNN.csv file (path or uploaded file), or None."""
    m = re.match(r'meas(\d+)', os.path.basename(getattr(f, 'name', f).replace('\\', '/')).lower())
    return int(m.group(1)) if m else None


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


def refresh_data():
    """Called by app.py at the start of every run.
    The database file is shared by every browser tab and operator. Re-read it whenever another
    session has saved a change, so new operators, antennas and log entries appear everywhere."""
    if 'data' not in st.session_state or st.session_state.get('db_mtime') != _mtime():
        st.session_state.data     = load_db()
        st.session_state.db_mtime = _mtime()
        st.session_state.model    = None
    st.session_state.data.setdefault('activity', [])


DB  = SessionValue(lambda: st.session_state.data['antennas'])
LOG = SessionValue(lambda: st.session_state.data['log'])
OPERATORS = SessionValue(lambda: st.session_state.data['operators'])
ACTIVITY  = SessionValue(lambda: st.session_state.data['activity'])    # operator activity history (History page)


def record(action, details='', who=None):
    """Adds one entry to the operator activity history; it is written by the next save_db()."""
    ACTIVITY.append({'time': f'{datetime.now():%Y-%m-%d %H:%M:%S}',
                     'operator': who if who is not None else st.session_state.get('operator', {}).get('id', ''),
                     'action': action, 'details': details})


def _ordered(defaults, found):
    """Names in `found`, the usual ones first in their usual order, then any new ones."""
    return [d for d in defaults if d in found] + [f for f in dict.fromkeys(found) if f not in defaults]


# Categories / conditions that are actually enrolled — these are what the selections show
CATEGORIES = SessionValue(lambda: _ordered(DEFAULT_CATEGORIES, [a['category'] for a in DB.values()]))
CONDITIONS = SessionValue(lambda: _ordered(DEFAULT_CONDITIONS, [c for a in DB.values() for c in a['conditions']]))
# Folder names recognised when loading a dataset folder: the usual ones plus anything enrolled
DATASET_CATEGORIES = SessionValue(lambda: DEFAULT_CATEGORIES + [c for c in CATEGORIES if c not in DEFAULT_CATEGORIES])
DATASET_CONDITIONS = SessionValue(lambda: DEFAULT_CONDITIONS + [c for c in CONDITIONS if c not in DEFAULT_CONDITIONS])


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
