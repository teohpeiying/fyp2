# ══════════════════════════════════════════════════════════════════════════
# ENROLL
# ══════════════════════════════════════════════════════════════════════════

import os

import pandas as pd
import streamlit as st

from core import (CATEGORIES, CONDITIONS, DATASET_CATEGORIES, DATASET_CONDITIONS, DB, ENROLL_MEAS, FEATURE_NAMES,
                  add_option, browse_for_folder, check_option_name, enrol, extract_features, find_dataset_root,
                  guess_category, is_local, load_csv, meas_number, record, save_db)
from ui import COL, page_header, pick_or_add, plot_s11

def enroll():
    page_header('Enroll Antenna', 'Register known antennas. Enrollment should be done in a trusted environment.')
    tab_upload, tab_folder = st.tabs(['Upload measurement files', 'Load dataset folder'])

    with tab_folder:
        st.caption('Enrolls every antenna in the dataset. Expected layout: '
                   '<folder> / <Category> / <Antenna> / <condition> / measNN.csv')
        folder = root = picked = None
        if is_local():
            # The app runs on this computer: read the dataset straight from its disk
            c_path, c_browse = st.columns([5, 1], vertical_alignment='bottom')
            folder = c_path.text_input('Dataset folder', key='bulk_folder',
                                       placeholder=r'C:\Users\username\...\Antenna_PUF_Data')
            c_browse.button('Browse…', icon=':material/folder_open:', on_click=browse_for_folder,
                            use_container_width=True,
                            help='Choose the dataset folder in a folder window instead of typing its path.')
            if st.session_state.pop('browse_note', None):
                st.warning('The folder window could not be opened on this computer. Type or paste the folder path instead.')
            root = find_dataset_root(folder) if folder else None
            if folder and root:
                n_ant = sum(len([a for a in os.listdir(os.path.join(root, c)) if os.path.isdir(os.path.join(root, c, a))])
                            for c in DATASET_CATEGORIES if os.path.isdir(os.path.join(root, c)))
                st.caption(f'Dataset found: {root} · {n_ant} antennas')
        else:
            # The app runs on a server (e.g. Streamlit Cloud), which cannot see this computer's folders:
            # the browser uploads the chosen folder instead, keeping each file's path inside it
            picked = st.file_uploader('Dataset folder', type=['csv'], accept_multiple_files='directory',
                                      key='bulk_upload',
                                      help='Choose the dataset folder (the one containing Dipole, ESP32, …) or one '
                                           'category folder. Large folders take a while to upload.')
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
            groups = {k: [f for f in v if meas_number(f) in ENROLL_MEAS] for k, v in groups.items()}
            groups = {k: v for k, v in groups.items() if v}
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
