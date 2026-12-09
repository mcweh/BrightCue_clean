#!/usr/bin/env python3
"""Run the existing BrightCue processing modules on one raw SD session.
No source recordings are changed. Outputs are local, and transcripts are separate.
"""
from bisect import bisect_right
from datetime import datetime, timedelta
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
        'No SIS calculated. Transcripts are stored separately.\n'
        'sis_features.csv: interval-end estimated UTC, one row per actual sensor interval plus any audio-only tail.\n'
        'Audio coverage is observed duration, and SER coverage is scored speech duration. SER scores are speech-time weighted.\n'
        'Counts assign event starts and candidate transitions to half-open intervals. Invalid sensor values and unavailable scores are blank.\n'
        'Step deltas are blank for the first reading, gaps or decreases; no interpolation.\n', encoding='utf-8')
    return metrics


def export_sis(out):
    """Create a compact interval table from a completed full export, without inference."""
    features = out/'features'
    summary = read_json(features/'session_summary.json')
    vad = read_json(out/'provenance'/'vad_summary.json')
    sid = summary['session_id']
    start, end = (int(summary[k]) for k in ('audio_start_uptime_ms','audio_end_uptime_ms'))
    _, sensors = read_csv(features/'peripherals.csv')
    _, frames = read_csv(features/'frame_features.csv')
    _, events = read_csv(features/'speech_events.csv')
    _, turns = read_csv(features/'candidate_turns.csv')
    if len(sensors) != summary['peripheral_rows'] or not sensors:
        raise ValueError('Unexpected peripheral count')
    if len(frames) != summary['audio_frames'] or end-start != len(frames)*32 or not frames:
        raise ValueError('Unexpected audio frame count or timing')
    if len(events) != summary['speech_events'] or len(turns) != summary['candidate_transition_count']:
        raise ValueError('Unexpected event or turn count')
    if any(r['session_id'] != sid for group in (sensors,frames,events,turns) for r in group):
        raise ValueError('Mixed session IDs in full export')
    ends = [int(r['uptime_ms']) for r in sensors]
    if any(b<=a for a,b in zip(ends,ends[1:])):
        raise ValueError('Non-increasing peripheral time')
    # Intervals end at each actual sensor reading. Include a sensor-free final
    # interval if audio extends past the last reading; never carry values forward.
    begins = [min(start, ends[0])] + ends[:-1]
    sensor_rows = list(sensors)
    if ends[-1] < end:
        begins.append(ends[-1]); ends.append(end); sensor_rows.append(None)
    n = len(ends)
    classes = ('wearer','non_wearer','unknown')
    labels = ('neutral','happy','sad','angry')
    counts = [dict.fromkeys(classes,0) for _ in ends]
    ser_ms = [0]*n
    sums = [[0.0]*4 for _ in ends]
    event_counts = [0]*n
    turn_counts = [0]*n
    release = float(vad['vad_release'])
    # Use only accepted VAD event frames >= release, not the silence bridged
    # inside event windows. Split each frame exactly at sensor interval edges.
    event_index = keyed(events, sid)
    previous_end = 0
    for e in sorted(events,key=lambda r:int(r['start_sample'])):
        a,b = int(e['start_sample']),int(e['end_sample_exclusive'])
        if not (previous_end <= a < b <= len(frames)*512) or a%512 or b%512:
            raise ValueError('Invalid or overlapping speech event span')
        previous_end = b
        cls = e['speaker_class']
        if cls not in classes:
            raise ValueError('Unexpected speaker class')
        scores = None
        if e['ser_status']=='ok':
            scores = [float(e[f'ser_score_{label}']) for label in labels]
            if any(not 0<=v<=1 for v in scores) or abs(sum(scores)-1)>0.001:
                raise ValueError('Invalid SER scores')
        event_counts[bisect_right(ends,start+a//16)] += 1
        event_ms = 0
        for j in range(a//512,b//512):
            f = frames[j]
            if float(f['vad_probability']) < release:
                continue
            left,right = start+j*32,start+(j+1)*32
            event_ms += 32
            i = bisect_right(ends,left)
            while left<right:
                stop = min(right,ends[i]); ms = stop-left
                counts[i][cls] += ms
                if scores is not None:
                    ser_ms[i] += ms
                    for k,v in enumerate(scores): sums[i][k] += ms*v
                left = stop; i += 1
        if event_ms != round(float(e['detected_speech_s'])*1000):
            raise ValueError(f"VAD active frame mismatch for {e['event_id']} (possibly rounded probabilities); review before exporting")
    for j,f in enumerate(frames):
        if (int(f['frame_index']),int(f['start_sample']),int(f['end_sample_exclusive']),int(f['start_uptime_ms']),int(f['end_uptime_ms'])) != (j,j*512,(j+1)*512,start+j*32,start+(j+1)*32):
            raise ValueError('Non-contiguous frame data')
        if not 0<=float(f['vad_probability'])<=1:
            raise ValueError('Invalid VAD probability')
    for t in turns:
        event = event_index[t['to_event_id']]
        sample = int(t['to_start_sample'])
        if sample != int(event['start_sample']): raise ValueError('Turn timing mismatch')
        turn_counts[bisect_right(ends,start+sample//16)] += 1
    for cls,key in zip(classes,('wearer_speech_s','other_speech_s','unknown_speech_s')):
        if sum(c[cls] for c in counts) != round(float(summary[key])*1000):
            raise ValueError(f'Inconsistent {cls} speech duration')
    if sum(sum(c.values()) for c in counts)!=round(float(summary['detected_speech_s'])*1000):
        raise ValueError('Inconsistent detected speech duration')
    utc = summary['audio_start_utc_est']
    anchor = datetime.fromisoformat(utc.replace('Z','+00:00')) if utc else None
    def sec(ms): return f'{ms/1000:.3f}'
    rows = []
    prev_steps = None
    for i,(lo,hi,s) in enumerate(zip(begins,ends,sensor_rows)):
        coverage = max(0,min(hi,end)-max(lo,start))
        total = sum(counts[i].values())
        if total>coverage or ser_ms[i]>total: raise ValueError('Speech exceeds observed audio')
        s = s or {}
        valid = {key:s.get(key,'') for key in ('ppg_valid','temp_valid','step_valid','rtc_valid')}
        steps = int(s['steps']) if valid['step_valid']=='1' and s.get('steps','') else None
        delta = steps-prev_steps if steps is not None and prev_steps is not None and steps>=prev_steps else ''
        prev_steps = steps
        row = dict(session_id=sid,
                   timestamp_utc=(anchor+timedelta(milliseconds=hi-start)).isoformat(timespec='milliseconds').replace('+00:00','Z') if anchor else '',
                   interval_duration_s=sec(hi-lo),audio_coverage_s=sec(coverage),
                   temp_c=s.get('temp_c','') if valid['temp_valid']=='1' else '',
                   hr_bpm=s.get('hr_bpm','') if valid['ppg_valid']=='1' else '',
                   spo2_pct=s.get('spo2_pct','') if valid['ppg_valid']=='1' else '',
                   steps=steps if steps is not None else '',steps_delta=delta,
                   speech_duration_s=sec(total) if coverage else '',
                   wearer_speech_s=sec(counts[i]['wearer']) if coverage else '',
                   other_speech_s=sec(counts[i]['non_wearer']) if coverage else '',
                   unknown_speech_s=sec(counts[i]['unknown']) if coverage else '',
                   speech_event_count=event_counts[i] if coverage else '',
                   candidate_turn_count=turn_counts[i] if coverage else '')
        row.update({f'ser_{label}':f'{sums[i][k]/ser_ms[i]:.6f}' if ser_ms[i] else '' for k,label in enumerate(labels)})
        row.update(valid,ser_coverage_s=sec(ser_ms[i]) if coverage else '',utc_mapping_method=summary['utc_mapping_method'])
        rows.append(row)
    if sum(round(float(r['audio_coverage_s'])*1000) for r in rows)!=end-start:
        raise ValueError('Audio coverage does not reconcile')
    target = out/'sis_features.csv'
    if target.exists(): raise ValueError(f'Output exists: {target}')
    write_csv(target, list(rows[0]), rows)
    return len(rows)


def run_stage(script, *args):
    subprocess.run([sys.executable, str(TOOLS/script), *map(str,args)], cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('session', help='SD session ID, e.g. S0007')
    p.add_argument('--run-name', help='New output folder name for reruns (default Sxxxx_full)')
    p.add_argument('--sis-only', action='store_true', help='Add compact SIS CSV to an existing full export, without rerunning inference')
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
        if args.sis_only:
            if read_json(dest/'features/session_summary.json')['session_id'] != sid:
                raise ValueError('Session ID mismatch')
            n = export_sis(dest)
            print(f'COMPLETE: {dest}/sis_features.csv ({n} rows)')
            return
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
            export_sis(result)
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
