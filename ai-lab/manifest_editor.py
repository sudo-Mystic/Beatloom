"""Version-checked editor for import metadata; never writes or moves source audio."""
import csv
import hashlib
import io
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

PAGE_SIZE = 20
REQUIRED = ('artist', 'family', 'rights')
BEAT = ('bpm', 'anchor_seconds')
EDITABLE = (*REQUIRED, *BEAT)


class Conflict(ValueError):
    """The manifest changed or was frozen after the editor opened."""


def snapshot(root):
    path = root / 'music_manifest.csv'
    if not path.is_file():
        raise ValueError('Scan music or copy in a prepared manifest first.')
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''))
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or not {'path', *REQUIRED}.issubset(fields):
        raise ValueError('Manifest must have unique columns including path, artist, family and rights.')
    rows = list(reader)
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError('Manifest contains a row with the wrong number of columns. Fix it in the CSV first.')
    # Older/imported manifests can omit optional beat columns entirely.
    for key in BEAT:
        if key not in fields:
            fields.append(key)
            for row in rows:
                row[key] = ''
    return path, hashlib.sha256(raw).hexdigest(), fields, rows


def page(root, index, incomplete_only=False):
    if type(index) is not int or index < 0:
        raise ValueError('Invalid page number.')
    _, revision, _, rows = snapshot(root)
    show = [(i, r) for i, r in enumerate(rows) if not incomplete_only or any(not r[k].strip() for k in REQUIRED)]
    pages = max(1, (len(show) + PAGE_SIZE - 1) // PAGE_SIZE)
    index = min(index, pages - 1)
    batch = [
        {'id': i, 'file': Path(row['path']).name, **{key: row[key] for key in EDITABLE}}
        for i, row in show[index * PAGE_SIZE:(index + 1) * PAGE_SIZE]
    ]
    return {'revision': revision, 'page': index, 'pages': pages, 'count': len(show),
            'frozen': (root / 'dataset.json').exists(), 'rows': batch}


def save(root, revision, edits):
    if (root / 'dataset.json').exists():
        raise Conflict('This dataset is frozen. Start a new workspace to change metadata.')
    path, current, fields, rows = snapshot(root)
    if revision != current:
        raise Conflict('The CSV changed since you opened it. Reload before saving.')
    if not isinstance(edits, list) or not 1 <= len(edits) <= PAGE_SIZE:
        raise ValueError('Save between 1 and 20 rows at a time.')
    seen = set()
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {'id', *EDITABLE}:
            raise ValueError('Invalid metadata fields.')
        i = edit['id']
        if type(i) is not int or not 0 <= i < len(rows) or i in seen:
            raise ValueError('Invalid or repeated manifest row.')
        seen.add(i)
        for key in EDITABLE:
            value = edit[key]
            if not isinstance(value, str) or len(value) > 500 or any(c in value for c in '\x00\r\n'):
                raise ValueError(f'Row {i + 2}: {key} must be one line of up to 500 characters.')
            rows[i][key] = value.strip()
        bpm,anchor=(rows[i][key] for key in BEAT)
        if bpm or anchor:
            try:
                valid=bool(bpm and anchor) and 60<=float(bpm)<=200 and math.isfinite(float(anchor)) and float(anchor)>=0
            except ValueError:
                valid=False
            if not valid:
                raise ValueError(f'Row {i+2}: enter both a BPM (60–200) and a non-negative beat anchor in seconds, or leave both blank.')
    temp = None
    try:
        with NamedTemporaryFile(mode='w', dir=root, newline='', encoding='utf-8-sig', delete=False) as out:
            temp = Path(out.name)
            writer = csv.DictWriter(out, fields)
            writer.writeheader()
            writer.writerows(rows)
        if hashlib.sha256(path.read_bytes()).hexdigest() != current:
            raise Conflict('The CSV changed while saving. Reload before trying again.')
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return len(seen)
