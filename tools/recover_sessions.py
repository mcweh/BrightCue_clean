#!/usr/bin/env python3
"""Recover BrightCue checkpointed WAV/CSV pairs, without changing source files."""
import argparse
import csv
import re
import struct
from pathlib import Path


def parse_metadata(path):
    values, checkpoints = {}, []
    for raw in path.read_bytes().splitlines(keepends=True):
        if not raw.endswith(b'\n'):
            continue  # torn last line is not a commit
        line = raw.decode('ascii', errors='replace').strip()
        key, sep, value = line.partition('=')
        if not sep:
            continue
        if key == 'checkpoint':
            if re.fullmatch(r'\d+,\d+,\d+,\d+', value):
                cp = tuple(map(int, value.split(',')))
                if cp[0] > 0 and cp[0] % 1024 == 0 and (not checkpoints or cp[0] >= checkpoints[-1][0] and cp[1] >= checkpoints[-1][1]):
                    checkpoints.append(cp)
        else:
            values[key] = value
    return values, checkpoints


def recover(meta, output):
    m, checkpoints = parse_metadata(meta)
    siblings = {p.name.upper(): p for p in meta.parent.iterdir() if p.is_file()}
    wav = siblings[meta.stem.upper() + '.WAV']
    bio = siblings[meta.stem.upper() + '.CSV']
    if int(m['sample_rate_hz']) != 16000 or int(m['frame_samples']) != 512:
        raise ValueError('unsupported audio format')
    first_seq = int(m['first_frame_seq'])
    first_end = int(m['first_frame_end_uptime_ms'])
    if m.get('end_of_metadata') == '1' and m.get('status') == 'complete':
        expected = int(m['pcm_bytes_written'])
        rows = int(m['csv_rows'])
        last_end = int(m['last_accepted_frame_end_uptime_ms'])
        status = 'complete'
    elif checkpoints:
        expected, rows, last_end, last_seq = checkpoints[-1]
        if (last_seq - first_seq) % (2**32) + 1 != expected // 1024:
            raise ValueError('checkpoint sample sequence mismatch')
        status = 'recovered_checkpoint'
    else:
        raise ValueError('no confirmed checkpoint; keep originals for manual recovery')
    if expected <= 0 or expected % 1024 or wav.stat().st_size < 44+expected:
        raise ValueError('WAV is shorter than committed size or size is invalid; manual recovery required')
    with wav.open('rb') as f:
        h = f.read(44)
        # Validate layout, not size fields (which can be stale after power loss).
        if len(h) != 44 or h[:4] != b'RIFF' or h[8:16] != b'WAVEfmt ' or h[36:40] != b'data' or struct.unpack_from('<IHHIIHH', h, 16) != (16, 1, 1, 16000, 32000, 2, 16):
            raise ValueError('unexpected or damaged WAV header; manual recovery required')
    # Check complete lines and column counts before writing a new output.
    selected = []
    with bio.open('rb') as f:
        header = f.readline()
        if not header.endswith(b'\n') or not header.startswith(b'uptime_ms,'):
            raise ValueError('missing CSV header')
        width = len(next(csv.reader([header.decode('ascii')])))
        for _ in range(rows):
            line = f.readline()
            if not line.endswith(b'\n') or len(next(csv.reader([line.decode('ascii')]))) != width:
                raise ValueError('CSV is shorter than committed rows or damaged')
            selected.append(line)
    dest = output / meta.stem.upper()
    dest.mkdir(parents=True, exist_ok=False)
    with wav.open('rb') as source, (dest / (meta.stem.upper()+'.WAV')).open('wb') as target:
        header = bytearray(source.read(44))
        struct.pack_into('<I', header, 4, 36+expected)
        struct.pack_into('<I', header, 40, expected)
        target.write(header)
        remaining = expected
        while remaining:
            chunk = source.read(min(1024*1024, remaining))
            if not chunk:
                raise IOError('unexpected EOF')
            target.write(chunk)
            remaining -= len(chunk)
    # Keep the source header, rereading it to avoid reusing the WAV header variable.
    with bio.open('rb') as source, (dest / (meta.stem.upper()+'.CSV')).open('wb') as target:
        target.write(source.readline())
        target.writelines(selected)
    m.update(status=status, pcm_bytes_written=str(expected), audio_frames_written=str(expected//1024), csv_rows=str(rows), last_accepted_frame_end_uptime_ms=str(last_end), first_frame_end_uptime_ms=str(first_end))
    if status != 'complete':
        m.pop('end_of_metadata', None)
        m['stop_reason'] = 'unconfirmed_shutdown'
        m['session_stop_uptime_ms'] = str(last_end)
    (dest / (meta.stem.upper()+'.TXT')).write_text(''.join(f'{k}={v}\n' for k,v in m.items()))
    print(f'{meta.stem}: {status}, {expected/32000:.3f}s audio, {rows} CSV rows -> {dest}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='copied SD card directory')
    p.add_argument('output', type=Path, help='new recovery output directory')
    args=p.parse_args()
    if not args.source.is_dir():
        p.error('source is not a directory')
    if args.source.resolve() == args.output.resolve():
        p.error('output must differ from source')
    failures=0
    files=sorted(x for x in args.source.iterdir() if re.fullmatch(r'S\d{4}\.TXT',x.name,re.I))
    if not files:
        p.error('no Sxxxx.TXT metadata files found')
    for meta in files:
        try:
            recover(meta,args.output)
        except (ValueError, KeyError, OSError, UnicodeError, csv.Error) as err:
            print(f'{meta.name}: SKIPPED: {err}')
            failures+=1
    return bool(failures)

if __name__=='__main__':
    raise SystemExit(main())
