#!/usr/bin/env python3
"""BrightCue: local, reference-based speaker verification and candidate turn metrics.
Only use recordings from consenting participants. No embeddings or audio are exported.
VAD events are not diarized; a whole-event score may obscure mixed speakers.
"""
import argparse
import csv
import json
import math
import wave
from importlib.metadata import version
from pathlib import Path

from analyze_speech import RATE, FIELDS, digest, load_events, read_clip

MODEL = Path('models/wespeaker_en_voxceleb_resnet34_LM.onnx')
EXTRA = ['speaker_status', 'speaker_class', 'wearer_similarity', 'wearer_speaking']
TURN_FIELDS = ['session_id', 'from_event_id', 'to_event_id', 'from_class', 'to_class',
               'gap_s', 'from_end_sample_exclusive', 'to_start_sample',
               'from_end_utc_est', 'to_start_utc_est']
CLASSES = ('wearer', 'non_wearer', 'unknown')


def unit_vector(values):
    import numpy as np
    vec = np.asarray(values, dtype=np.float64).reshape(-1)
    norm = np.linalg.norm(vec)
    if not vec.size or not np.all(np.isfinite(vec)) or not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError('Invalid speaker embedding')
    return vec / norm


def load_extractor(model):
    import numpy as np
    import sherpa_onnx
    if not model.is_file():
        raise ValueError(f'Missing model: {model}')
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(model), num_threads=2, debug=False, provider='cpu')
    if not config.validate():
        raise ValueError('Invalid Sherpa-ONNX speaker model configuration')
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def embed(clip):
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=RATE, waveform=np.ascontiguousarray(clip, dtype=np.float32))
        stream.input_finished()
        if not extractor.is_ready(stream):
            raise ValueError('Speaker embedding stream not ready')
        return unit_vector(extractor.compute(stream))
    return embed


def read_reference(path, min_s):
    import numpy as np
    with wave.open(str(path), 'rb') as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (1, 2, RATE, 'NONE'):
            raise ValueError(f'{path}: expected 16 kHz mono 16-bit PCM WAV')
        n = f.getnframes()
        if not min_s <= n / RATE <= 60:
            raise ValueError(f'{path}: use a clean {min_s:g}–60 second single-speaker clip')
        pcm = f.readframes(n)
        if len(pcm) != n * 2:
            raise ValueError(f'{path}: truncated WAV')
    x = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
    if np.std(x) < 1e-5:
        raise ValueError(f'{path}: silent or nearly constant audio')
    return x


def similarity(a, b):
    import numpy as np
    a, b = unit_vector(a), unit_vector(b)
    if a.shape != b.shape:
        raise ValueError('Embedding dimensions differ')
    return float(np.clip(np.dot(a, b), -1, 1))


def label(score, low, high):
    if not math.isfinite(score) or not -1 <= score <= 1:
        raise ValueError('Invalid similarity')
    if score >= high:
        return 'wearer'
    if score <= low:
        return 'non_wearer'
    return 'unknown'


def classify_events(wav, events, score_clip, low, high, min_s, max_s):
    rows = []
    with wave.open(str(wav), 'rb') as audio:
        for event in events:
            row = {k: event[k] for k in FIELDS}
            row.update(speaker_class='unknown', wearer_similarity='', wearer_speaking='')
            if float(event['detected_speech_s']) < min_s:
                row['speaker_status'] = 'skipped_short'
            elif float(event['duration_s']) > max_s:
                row['speaker_status'] = 'skipped_long'
            else:
                score = score_clip(read_clip(audio, event))
                cls = label(score, low, high)
                row.update(speaker_status='scored', speaker_class=cls,
                           wearer_similarity=f'{score:.6f}',
                           wearer_speaking=1 if cls == 'wearer' else 0 if cls == 'non_wearer' else '')
            rows.append(row)
            print(f"{row['event_id']}: {row['speaker_status']} {row['speaker_class']} {row['wearer_similarity']}", flush=True)
    return rows


def summarize(rows, duration, max_gap):
    counts = {c: 0 for c in CLASSES}
    seconds = {c: 0.0 for c in CLASSES}
    statuses = {}
    turns = []
    prev = None
    for r in rows:
        c = r['speaker_class']
        counts[c] += 1
        seconds[c] += float(r['detected_speech_s'])
        s = r['speaker_status']
        statuses[s] = statuses.get(s, 0) + 1
        # Adjacent events only: no bridging unknown events or long gaps.
        if prev is not None and c != 'unknown' and prev['speaker_class'] != 'unknown' and c != prev['speaker_class']:
            gap = (int(r['start_sample']) - int(prev['end_sample_exclusive'])) / RATE
            if 0 <= gap <= max_gap:
                turns.append(dict(session_id=r['session_id'], from_event_id=prev['event_id'], to_event_id=r['event_id'],
                                  from_class=prev['speaker_class'], to_class=c, gap_s=f'{gap:.3f}',
                                  from_end_sample_exclusive=prev['end_sample_exclusive'], to_start_sample=r['start_sample'],
                                  from_end_utc_est=prev['timestamp_end_utc_est'], to_start_utc_est=r['timestamp_start_utc_est']))
        prev = r
    total = sum(seconds.values())
    classified = seconds['wearer'] + seconds['non_wearer']
    result = dict(speech_events=len(rows), event_counts=counts, status_counts=statuses,
                  detected_speech_s=round(total, 6), wearer_speech_s=round(seconds['wearer'], 6),
                  other_speech_s=round(seconds['non_wearer'], 6), unknown_speech_s=round(seconds['unknown'], 6),
                  classified_speech_pct=round(100 * classified / total, 3) if total else None,
                  wearer_speech_pct_recording=round(100 * seconds['wearer'] / duration, 3) if duration else None,
                  candidate_transition_count=len(turns), candidate_max_gap_s=max_gap,
                  mean_candidate_gap_s=round(sum(float(t['gap_s']) for t in turns)/len(turns), 3) if turns else None)
    return result, turns


def write_csv(path, fields, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='mode', required=True)
    for mode in ('calibrate', 'session'):
        sub = subs.add_parser(mode)
        sub.add_argument('--model', type=Path, default=MODEL)
        sub.add_argument('--reference', type=Path, required=True, help='Separate clean single-speaker enrollment WAV, 5–60 s')
        sub.add_argument('--low', type=float, default=.45)
        sub.add_argument('--high', type=float, default=.55)
        if mode == 'calibrate':
            sub.add_argument('--wearer-test', type=Path, required=True)
            sub.add_argument('--other-test', type=Path, required=True)
        else:
            sub.add_argument('wav', type=Path)
            sub.add_argument('vad_dir', type=Path)
            sub.add_argument('--output', type=Path, required=True)
            sub.add_argument('--min-s', type=float, default=2)
            sub.add_argument('--max-s', type=float, default=20)
            sub.add_argument('--max-gap', type=float, default=5)
    args = p.parse_args()
    if not -1 <= args.low < args.high <= 1:
        p.error('Require -1 <= low < high <= 1')
    try:
        ref_hash = digest(args.reference)
        if args.mode == 'calibrate':
            files = [args.reference, args.wearer_test, args.other_test]
            if len({digest(f) for f in files}) != 3:
                raise ValueError('Use three independently recorded clips; duplicate files detected')
        else:
            if not (math.isfinite(args.min_s) and math.isfinite(args.max_s) and math.isfinite(args.max_gap) and 0 < args.min_s <= args.max_s <= 60 and args.max_gap >= 0):
                raise ValueError('Invalid duration or gap limits')
            if args.output.exists():
                raise ValueError('Output directory already exists; choose a new directory')
            if ref_hash == digest(args.wav):
                raise ValueError('Do not enroll and evaluate with the same recording')
            evfile = args.vad_dir/'speech_events.csv'
            sumfile = args.vad_dir/'summary.json'
            summary, events = load_events(args.wav, evfile, sumfile)
        ref = read_reference(args.reference, 5)
        embed = load_extractor(args.model)
        ref_vec = embed(ref)
        def score_clip(clip):
            return similarity(ref_vec, embed(clip))
        if args.mode == 'calibrate':
            own = score_clip(read_reference(args.wearer_test, 2))
            other = score_clip(read_reference(args.other_test, 2))
            result = dict(wearer_test_similarity=own, other_test_similarity=other,
                          wearer_test_class=label(own,args.low,args.high), other_test_class=label(other,args.low,args.high),
                          provisional_check_passed=label(own,args.low,args.high)=='wearer' and label(other,args.low,args.high)=='non_wearer',
                          low=args.low, high=args.high,
                          note='Two-clip sanity check only; not a validated accuracy estimate. Match wearable microphone conditions when possible.')
            print(json.dumps(result, indent=2))
            return
        rows = classify_events(args.wav, events, score_clip, args.low, args.high, args.min_s, args.max_s)
        result, turns = summarize(rows, summary['duration_s'], args.max_gap)
        result.update(session_id=summary['session_id'], duration_s=summary['duration_s'],
                      speaker_model=args.model.name, speaker_model_sha256=digest(args.model), reference_sha256=ref_hash,
                      wav_sha256=digest(args.wav), speech_events_sha256=digest(evfile), vad_summary_sha256=digest(sumfile),
                      packages={k:version(k) for k in ('numpy','sherpa-onnx')},
                      non_wearer_threshold=args.low, wearer_threshold=args.high, min_detected_speech_s=args.min_s,
                      max_event_duration_s=args.max_s,
                      note='Provisional whole-event estimates, cosine similarity not probability. Unknown includes skipped and ambiguous events. No diarization, overlap detection or live/media distinction. Candidate transitions are adjacent classified events with opposite classes and short gaps, not verified conversations or response latencies. No SIS calculated.')
        if abs(result['detected_speech_s'] - summary['detected_speech_s']) > .002:
            raise ValueError('VAD speech total mismatch')
        args.output.mkdir(parents=True, exist_ok=False)
        write_csv(args.output/'speaker_events.csv', FIELDS+EXTRA, rows)
        write_csv(args.output/'candidate_turns.csv', TURN_FIELDS, turns)
        (args.output/'speaker_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result,indent=2))
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, wave.Error) as exc:
        p.exit(1,f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
