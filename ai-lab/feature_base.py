"""Beatloom Critic v0: experimental pairwise scorer for rendered transition WAVs.
No pretrained weights, network calls, or integration into Beatloom's planner.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
import torch
from torch import nn

RATE = 16000
FEATURE_VERSION = 'spectral-temporal-v0'


def features(path):
    audio, sr = sf.read(path, dtype='float32', always_2d=True)
    duration = len(audio) / sr
    if duration < 2 or duration > 90 or not np.isfinite(audio).all():
        raise ValueError(f'Expected finite 2–90 second audio: {path}')
    # Mid-channel spectral summary. This intentionally does not model stems or precise beat alignment.
    x = audio.mean(axis=1)
    gcd = math.gcd(sr, RATE)
    x = signal.resample_poly(x, RATE // gcd, sr // gcd)
    f, _, z = signal.stft(x, RATE, nperseg=512, noverlap=384)
    power = np.abs(z) ** 2
    total = power.sum(axis=0) + 1e-12
    edges = [(0, 120), (120, 300), (300, 1000), (1000, 3000), (3000, 8001)]
    spectral = np.stack([power[(f >= lo) & (f < hi)].sum(axis=0) / total for lo, hi in edges], axis=1)
    centroid = (power * f[:, None]).sum(axis=0) / total / (RATE / 2)
    log_energy = 10 * np.log10(total)
    flux = np.r_[0.0, np.sqrt(np.square(np.diff(spectral, axis=0)).sum(axis=1))]
    timeline = np.column_stack([spectral, centroid, log_energy, flux])
    out = []
    for chunk in np.array_split(timeline, 8):
        out.extend(chunk.mean(axis=0)); out.extend(chunk.std(axis=0))
    out.extend([float(np.max(np.abs(audio))), float(np.sqrt(np.mean(audio ** 2))), duration])
    return np.asarray(out, dtype=np.float32), duration


def load(csv_path):
    rows = list(csv.DictReader(csv_path.open(encoding='utf-8-sig', newline='')))
    required = {'split', 'track_a_family', 'track_b_family', 'clip_a', 'clip_b', 'preference'}
    if not rows or not required <= set(rows[0]):
        raise ValueError('CSV has no examples or missing required columns; see labels.example.csv')
    family_splits, clip_splits, cache, dataset = {}, {}, {}, {s: [] for s in ('train', 'val', 'test')}
    for row in rows:
        split = row['split'].strip().lower()
        if split not in dataset:
            raise ValueError('split must be train, val or test')
        for key in ('track_a_family', 'track_b_family'):
            name = row[key].strip().casefold()
            if not name:
                raise ValueError('Track family cannot be empty')
            if family_splits.setdefault(name, split) != split:
                raise ValueError(f'Track family {name} appears across splits')
        pref = row['preference'].strip().lower()
        if pref in ('both_bad', 'skip'):
            continue
        if pref not in ('a', 'b', 'tie'):
            raise ValueError('preference must be A, B, tie, both_bad or skip')
        paths = [(csv_path.parent / row[k]).resolve() for k in ('clip_a', 'clip_b')]
        if paths[0] == paths[1]:
            raise ValueError('A and B must be distinct files')
        for p in paths:
            if clip_splits.setdefault(p, split) != split:
                raise ValueError(f'Clip appears across splits: {p}')
            if p not in cache:
                cache[p] = features(p)
        (a, da), (b, db) = [cache[p] for p in paths]
        if abs(da - db) > 0.05:
            raise ValueError(f'Compare equal-duration excerpts: {paths}')
        dataset[split].append((a, b, {'a': 1., 'b': 0., 'tie': .5}[pref]))
    for split, examples in dataset.items():
        if not examples:
            raise ValueError(f'No usable examples in {split}')
    return dataset

