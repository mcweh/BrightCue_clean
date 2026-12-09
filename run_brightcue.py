#!/usr/bin/env python3
"""Run the existing BrightCue processing modules on one raw SD session.
No source recordings are changed. Outputs are local, and transcripts are separate.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / 'tools'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        if not fields or len(set(fields)) != len(fields):
            raise ValueError(f'Invalid CSV header: {path}')
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f'Malformed CSV: {path}')
        return fields, rows


def write_csv(path, fields, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def keyed(rows, sid):
    result = {}
    for r in rows:
        if r['session_id'] != sid or not r['event_id'] or r['event_id'] in result:
            raise ValueError('Invalid session ID or duplicate/empty event ID')
        result[r['event_id']] = r
    return result


def export(sid, recovered, vad, stt, ser, speaker, out):
    """Join existing stage outputs, rejecting inconsistent inputs."""
    evfile, vsfile = vad/'speech_events.csv', vad/'summary.json'
    vs = read_json(vsfile)
    ss = read_json(speaker/'speaker_summary.json')
    ts = read_json(stt/'analysis_summary.json')
    es = read_json(ser/'analysis_summary.json')
    wav = recovered/f'{sid}.WAV'
    hashes = {'wav_sha256': digest(wav), 'speech_events_sha256': digest(evfile),
              'vad_summary_sha256': digest(vsfile)}
    if vs['session_id'] != sid or ts['stage'] != 'stt' or es['stage'] != 'ser':
        raise ValueError('Incorrect session or stage')
    for summary in (ss, ts, es):
        if (summary['session_id'] != sid or summary['speech_events'] != vs['speech_events']
                or summary['duration_s'] != vs['duration_s']
                or any(summary.get(k) != v for k, v in hashes.items())):
            raise ValueError('Stage summary/source checksum mismatch')
    fields, events = read_csv(evfile)
    base = keyed(events, sid)
    if len(base) != vs['speech_events']:
        raise ValueError('VAD event count mismatch')
    merged = {k: dict(v) for k, v in base.items()}
    merged_fields = fields.copy()
    for path in (ser/'emotion_scores.csv', speaker/'speaker_events.csv', stt/'transcripts.csv'):
        cols, rows = read_csv(path)
        idx = keyed(rows, sid)
        if set(idx) != set(base) or not set(fields).issubset(cols):
            raise ValueError(f'Event set/schema mismatch: {path.name}')
        extra = [c for c in cols if c not in fields]
        if set(extra) & set(merged_fields):
            raise ValueError(f'Overlapping feature columns: {path.name}')
        if any(any(row[c] != idx[k][c] for c in fields) for k,row in base.items()):
            raise ValueError(f'Event timing or feature mismatch: {path.name}')
        # Never include transcript text in the primary feature table.
        extra = [c for c in extra if c != 'transcript']
        merged_fields.extend(extra)
        for k in base:
            merged[k].update({c:idx[k][c] for c in extra})
    features = out/'features'
    private = out/'transcripts'
    provenance = out/'provenance'
    for p in (features, private, provenance):
        p.mkdir(parents=True, exist_ok=False)
    write_csv(features/'speech_events.csv', merged_fields, merged.values())
    shutil.copyfile(vad/'frame_features.csv', features/'frame_features.csv')
    shutil.copyfile(speaker/'candidate_turns.csv', features/'candidate_turns.csv')
    shutil.copyfile(stt/'transcripts.csv', private/'transcripts.csv')
    # Preserve original RTC readings and sensor validity flags. Relative time is
    # anchored to audio start, not boot; don't invent missing sensor values.
    pfields, prows = read_csv(recovered/f'{sid}.CSV')
    if len(prows) != vs['peripheral_rows']:
        raise ValueError('Peripheral row count mismatch')
    extra = ['session_id','audio_relative_s','within_audio_span']
    if set(extra) & set(pfields):
        raise ValueError('Peripheral export column conflict')
    start, end = vs['audio_start_uptime_ms'], vs['audio_end_uptime_ms']
    for row in prows:
        t = int(row['uptime_ms'])
        row.update(session_id=sid, audio_relative_s=f'{(t-start)/1000:.3f}',
                   within_audio_span=int(start <= t < end))
    write_csv(features/'peripherals.csv', ['session_id']+pfields+extra[1:], prows)
    metrics = {k:vs[k] for k in ('session_id','duration_s','audio_frames','peripheral_rows',
               'rtc_valid_rows','utc_mapping_method','rtc_offset_span_s','audio_start_utc_est',
               'audio_end_utc_est','audio_start_uptime_ms','audio_end_uptime_ms',
               'audio_end_minus_checkpoint_ms','flat_frames','speech_events','detected_speech_s',
               'event_window_s','detected_speech_pct')}
    metrics.update({k:ss[k] for k in ('wearer_speech_s','other_speech_s','unknown_speech_s',
                   'classified_speech_pct','wearer_speech_pct_recording','candidate_transition_count',
                   'mean_candidate_gap_s')})
    metrics.update(ser_scored_events=es['status_counts'].get('ok',0),
                   stt_nonempty_events=ts['status_counts'].get('ok',0),
                   mixed_speaker_validation='pending',
                   ser_validation='experimental_not_ground_truth')
    write_csv(features/'session_metrics.csv', list(metrics), [metrics])
    write_json(features/'session_summary.json', metrics)
    for path,name in ((vsfile,'vad_summary.json'),(stt/'analysis_summary.json','stt_summary.json'),
                      (ser/'analysis_summary.json','ser_summary.json'),
                      (speaker/'speaker_summary.json','speaker_summary.json'),
                      (recovered/f'{sid}.TXT','recovered_metadata.txt')):
        shutil.copyfile(path, provenance/name)
    (features/'README.txt').write_text(
        'BrightCue feature export (no raw audio or transcript text).\n'
        'Contains sensitive biometric and derived voice data: share only with authorized recipients.\n'
        'Join files by session_id (one SD session/segment); speech events by event_id.\n'
        'Session IDs can repeat across cards; do not merge unrelated sessions without a unique recording ID.\n'
        'frame_features: 32 ms audio frames, RMS/peak in PCM counts, ZCR fraction, VAD probability.\n'
        'speech_events: VAD windows plus STT status, experimental SER scores and speaker estimates.\n'
        'peripherals: original sensor columns/flags plus time relative to first audio sample;\n'
        'within_audio_span=0 marks observations outside the half-open audio interval.\n'
        'UTC estimates are limited by RTC resolution, read latency and uncalibrated clock drift.\n'
        'Missing UTC/measurements/scores stay blank; unknown speech is not non-wearer speech.\n'
        'SER scores are experimental, not proof of actual emotion. Speaker estimates are whole-event;\n'
        'mixed-speaker accuracy, overlap and live vs media speech are not validated.\n'
        'Candidate transitions are adjacent opposite-class events, not confirmed conversations.\n'
        'No SIS calculated. Transcripts are stored separately.\n', encoding='utf-8')
    return metrics


def run_stage(script, *args):
    subprocess.run([sys.executable, str(TOOLS/script), *map(str,args)], cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('session', help='SD session ID, e.g. S0007')
    p.add_argument('--run-name', help='New output folder name for reruns (default Sxxxx_full)')
    p.add_argument('--allow-download', action='store_true', help='Allow STT/SER model downloads if not cached')
    p.add_argument('--reference', type=Path, default=ROOT/'data/reference/wearer_reference.wav')
    args = p.parse_args()
    sid = args.session.upper()
    name = args.run_name or f'{sid}_full'
    if not re.fullmatch(r'S\d{4}',sid) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',name):
        p.error('Use an Sxxxx session ID and a simple output folder name')
    raw = ROOT/'data/raw'
    models = ROOT/'models'
    vad_model = models/'silero_vad.onnx'
    speaker_model = models/'wespeaker_en_voxceleb_resnet34_LM.onnx'
    dest = ROOT/'data/processed'/name
    try:
        if dest.exists():
            raise ValueError(f'Output exists: {dest}. Use --run-name {sid}_full_2 for a new run.')
        # Resolve case-insensitively, but reject ambiguous duplicates.
        triplet = {}
        for ext in ('WAV','CSV','TXT'):
            matches = [x for x in raw.iterdir() if x.is_file() and x.name.upper() == f'{sid}.{ext}']
            if len(matches) != 1:
                raise ValueError(f'Expected exactly one {sid}.{ext} in {raw}')
            triplet[ext] = matches[0]
        ref = args.reference.resolve()
        for path in (vad_model,speaker_model,ref,*(TOOLS/x for x in ('recover_sessions.py','process_audio.py','analyze_speech.py','identify_wearer.py'))):
            if not path.is_file():
                raise ValueError(f'Missing file: {path}')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f'.{sid}_work_',dir=dest.parent) as temp:
            work = Path(temp)
            # Only the requested session is recovered; never rerun every raw file.
            sys.path.insert(0, str(TOOLS))
            from recover_sessions import recover
            print('[1/6] Recover checkpointed recording', flush=True)
            recover(triplet['TXT'], work/'recovered')
            recovered = work/'recovered'/sid
            wav = recovered/f'{sid}.WAV'
            vad, stt, ser, speaker = (work/x for x in ('vad','stt','ser','speaker'))
            print('[2/6] Acoustic features and Silero VAD', flush=True)
            run_stage('process_audio.py', recovered, '--output', vad, '--vad-model', vad_model)
            local = [] if args.allow_download else ['--local-only']
            for i, stage, path in ((3,'stt',stt),(4,'ser',ser)):
                print(f'[{i}/6] {stage.upper()}', flush=True)
                run_stage('analyze_speech.py', wav, vad, '--stage', stage, '--output', path,
                          '--models', models, *local)
            print('[5/6] Wearer verification and candidate transitions', flush=True)
            run_stage('identify_wearer.py', 'session', wav, vad, '--reference', ref,
                      '--model', speaker_model, '--output', speaker)
            print('[6/6] Validate and export synchronized tables', flush=True)
            result = work/'result'
            metrics = export(sid, recovered, vad, stt, ser, speaker, result)
            write_json(result/'provenance'/'input_hashes.json', {p.name:digest(p) for p in triplet.values()})
            if dest.exists():
                raise ValueError(f'Output appeared during processing: {dest}')
            result.rename(dest)
        print(f'\nCOMPLETE: {dest}\n{metrics["speech_events"]} speech events; '
              f'{metrics["detected_speech_s"]} s detected speech; {metrics["peripheral_rows"]} peripheral rows.\n'
              'Features and transcripts are in separate folders. Originals unchanged.', flush=True)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, subprocess.CalledProcessError, csv.Error) as exc:
        p.exit(1, f'ERROR: {exc}\nNo completed export was published by this run. Check the stage error and retry.\n')


if __name__ == '__main__':
    main()
