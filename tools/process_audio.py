#!/usr/bin/env python3
"""Validate a recovered BrightCue session and export timestamped acoustic frames.

Acoustic-only mode uses the standard library. Optional Silero ONNX VAD uses
NumPy and ONNX Runtime. UTC estimates use whole-second RTC readings.
No SER, STT, speaker identification or gain normalization is performed.
"""
import argparse
import hashlib
import csv
import json
import math
import statistics
import sys
import wave
from array import array
from datetime import datetime, timezone
from pathlib import Path

RATE = 16000
FRAME = 512


def utc_text(seconds):
    if seconds is None:
        return ''
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')



class SileroVAD:
    """Stateful 16 kHz Silero ONNX interface (512 samples + 64 context)."""
    def __init__(self, model):
        import numpy as np
        import onnxruntime as ort
        self.np = np
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=opts,
                                            providers=['CPUExecutionProvider'])
        inputs = {x.name: x for x in self.session.get_inputs()}
        if set(inputs) != {'input', 'state', 'sr'}:
            raise ValueError(f'Unsupported Silero model inputs: {list(inputs)}; expected input/state/sr')
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)
        self.sr = np.array([RATE] if len(inputs['sr'].shape) == 1 else RATE, dtype=np.int64)
        self.model_sha256 = hashlib.sha256(model.read_bytes()).hexdigest()

    def predict(self, pcm):
        np = self.np
        # PCM scaling only, not adaptive gain or peak normalization.
        x = np.asarray(pcm, dtype=np.float32).reshape(1, FRAME) / 32768.0
        x = np.concatenate((self.context, x), axis=1)
        probability, state = self.session.run(None, {'input': x, 'state': self.state, 'sr': self.sr})
        if state.shape != self.state.shape:
            raise ValueError(f'Unexpected Silero state shape: {state.shape}')
        self.state = state
        self.context = x[:, -64:].copy()
        p = float(np.asarray(probability).item())
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError(f'Invalid VAD probability: {p}')
        return p


def speech_events(probabilities, onset=0.5, release=0.35, silence_frames=8, min_frames=8):
    """Half-open frame spans; trim trailing silence and bridge short gaps.

    A candidate starts at onset. A run of silence_frames below release ends
    it. Require at least min_frames at/above release, not just elapsed span.
    """
    begin = None
    last = None
    active_count = 0
    for i, p in enumerate(probabilities):
        if begin is None:
            if p >= onset:
                begin = last = i
                active_count = 1
            continue
        if p >= release:
            last = i
            active_count += 1
        elif i - last >= silence_frames:
            if active_count >= min_frames:
                yield begin, last + 1, active_count
            begin = last = None
            active_count = 0
    if begin is not None and active_count >= min_frames:
        yield begin, last + 1, active_count


def export_events(output, stem, probs, start, offset, onset, release, silence_frames, min_frames):
    fields = ['session_id','event_id','start_sample','end_sample_exclusive','start_s','end_s',
              'start_uptime_ms','end_uptime_ms','timestamp_start_utc_est','timestamp_end_utc_est',
              'duration_s','detected_speech_s','mean_vad_probability','peak_vad_probability']
    spans = list(speech_events(probs, onset, release, silence_frames, min_frames))
    with (output / 'speech_events.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for event_id, (a,b,count) in enumerate(spans, 1):
            s,e = a*FRAME/RATE,b*FRAME/RATE
            w.writerow(dict(session_id=stem,event_id=f'{stem}-E{event_id:04d}',
                start_sample=a*FRAME,end_sample_exclusive=b*FRAME,start_s=f'{s:.3f}',end_s=f'{e:.3f}',
                start_uptime_ms=round((start+s)*1000),end_uptime_ms=round((start+e)*1000),
                timestamp_start_utc_est=utc_text(offset+start+s if offset is not None else None),
                timestamp_end_utc_est=utc_text(offset+start+e if offset is not None else None),
                duration_s=f'{(b-a)*FRAME/RATE:.3f}',detected_speech_s=f'{count*FRAME/RATE:.3f}',
                mean_vad_probability=f'{statistics.mean(probs[a:b]):.6f}',peak_vad_probability=f'{max(probs[a:b]):.6f}'))
    detected = sum(c for a,b,c in spans)*FRAME/RATE
    return dict(speech_events=len(spans), detected_speech_s=round(detected,3),
                event_window_s=round(sum(b-a for a,b,c in spans)*FRAME/RATE,3),
                detected_speech_pct=round(100*detected/(len(probs)*FRAME/RATE),3),
                vad_probability_min=min(probs), vad_probability_max=max(probs),
                vad_probability_mean=statistics.mean(probs), vad_onset=onset, vad_release=release,
                vad_min_active_frames=min_frames, vad_end_silence_frames=silence_frames,
                vad_note='Provisional thresholds. Detected speech counts frames at/above release inside accepted events; event windows may bridge short pauses. Not wearer identification or verified conversation.')


def process(session, output, model=None, onset=0.5, release=0.35, silence_frames=8, min_frames=8):
    vad = SileroVAD(model) if model is not None else None
    probs = []
    stem = session.name.upper()
    meta = dict(line.split('=', 1) for line in (session / f'{stem}.TXT').read_text().splitlines() if '=' in line)
    if meta.get('status') not in ('recovered_checkpoint', 'complete') or 'pcm_bytes_written' not in meta:
        raise ValueError('Use a recovered session from recover_sessions.py first.')
    if int(meta['sample_rate_hz']) != RATE or int(meta['frame_samples']) != FRAME:
        raise ValueError('Unsupported audio format')
    with (session / f'{stem}.CSV').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) != int(meta['csv_rows']):
        raise ValueError('Peripheral row count mismatch')
    uptimes = [int(r['uptime_ms']) for r in rows]
    if any(b <= a for a,b in zip(uptimes, uptimes[1:])):
        raise ValueError('Non-increasing or wrapped uptime; manual review required')
    if any(int(r['mic_drops']) != 0 for r in rows):
        raise ValueError('Reported microphone drops; manual review required')
    offsets = []
    for row in rows:
        if row['rtc_valid'] == '1':
            t = datetime.fromisoformat(row['rtc_utc'].replace('Z', '+00:00'))
            if t.tzinfo is None:
                raise ValueError('RTC timestamp is missing timezone')
            offsets.append(t.timestamp() - int(row['uptime_ms']) / 1000)
    # RTC reports whole seconds, so each observed offset is roughly a lower
    # bound on the real offset. Use midpoint of common interval if consistent.
    offset = None
    method = 'no_valid_rtc'
    if offsets:
        lower, upper = max(offsets), min(offsets) + 1
        if lower <= upper:
            offset = (lower + upper) / 2
            method = 'whole_second_interval_midpoint'
        else:
            offset = statistics.median(offsets) + 0.5
            method = 'median_midsecond_fallback_review_clock'
    start = int(meta['first_frame_end_uptime_ms']) / 1000 - FRAME / RATE
    if start < 0:
        raise ValueError('Invalid first-frame timestamp')
    with wave.open(str(session / f'{stem}.WAV'), 'rb') as audio:
        n = audio.getnframes()
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) != (1, 2, RATE, 'NONE'):
            raise ValueError('Unexpected WAV format')
        if n <= 0 or n % FRAME or n * 2 != int(meta['pcm_bytes_written']) or n // FRAME != int(meta['audio_frames_written']):
            raise ValueError('WAV sample count does not match recovered metadata')
        frame_count = n // FRAME
        end = start + n / RATE
        checkpoint_error = round(end * 1000 - int(meta['last_accepted_frame_end_uptime_ms']), 3)
        output.mkdir(parents=True, exist_ok=False)
        fields = ['session_id','frame_index','start_sample','end_sample_exclusive','start_s','end_s','start_uptime_ms','end_uptime_ms','timestamp_start_utc_est','timestamp_end_utc_est','rms','peak','zcr']
        if vad is not None:
            fields += ['vad_probability']
        flat = 0
        with (output / 'frame_features.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for i in range(frame_count):
                pcm = array('h', audio.readframes(FRAME))
                if sys.byteorder != 'little':
                    pcm.byteswap()
                if len(pcm) != FRAME:
                    raise ValueError('Truncated WAV data')
                flat += int(min(pcm) == max(pcm))
                s, e = i * FRAME / RATE, (i + 1) * FRAME / RATE
                row = dict(session_id=stem, frame_index=i, start_sample=i*FRAME, end_sample_exclusive=(i+1)*FRAME,
                    start_s=f'{s:.3f}', end_s=f'{e:.3f}', start_uptime_ms=round((start+s)*1000), end_uptime_ms=round((start+e)*1000),
                    timestamp_start_utc_est=utc_text(offset+start+s if offset is not None else None), timestamp_end_utc_est=utc_text(offset+start+e if offset is not None else None),
                    rms=f'{math.sqrt(sum(v*v for v in pcm)/FRAME):.6f}', peak=max(abs(v) for v in pcm),
                    zcr=f'{sum((a<0)!=(b<0) for a,b in zip(pcm,pcm[1:]))/(FRAME-1):.8f}')
                if vad is not None:
                    probability = vad.predict(pcm)
                    probs.append(probability)
                    row['vad_probability'] = f'{probability:.6f}'
                writer.writerow(row)
    summary = dict(session_id=stem, duration_s=n/RATE, audio_frames=frame_count, peripheral_rows=len(rows), rtc_valid_rows=len(offsets),
        utc_mapping_method=method, rtc_offset_span_s=round(max(offsets)-min(offsets),6) if offsets else None,
        audio_start_utc_est=utc_text(offset+start if offset is not None else None), audio_end_utc_est=utc_text(offset+end if offset is not None else None),
        audio_start_uptime_ms=round(start*1000), audio_end_uptime_ms=round(end*1000), audio_end_minus_checkpoint_ms=checkpoint_error,
        csv_reported_frames=sum(int(r['mic_frames']) for r in rows), flat_frames=flat,
        utc_note='Estimated only: RTC has whole-second resolution; sensor read and audio callback latency and clock drift are not independently calibrated.',
        zcr_note='Fraction of adjacent sample pairs with differing sign; zero is nonnegative. RMS and peak in raw PCM counts.')
    if vad is not None:
        summary.update(export_events(output, stem, probs, start, offset, onset, release, silence_frames, min_frames))
        summary['vad_model_sha256'] = vad.model_sha256
    (output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path, help='Recovered Sxxxx directory')
    parser.add_argument('--output', required=True, type=Path, help='New processed output directory')
    parser.add_argument('--vad-model', type=Path, help='Local Silero ONNX model; omit for acoustic-only mode')
    parser.add_argument('--vad-onset', type=float, default=0.5)
    parser.add_argument('--vad-release', type=float, default=0.35)
    parser.add_argument('--vad-silence-frames', type=int, default=8)
    parser.add_argument('--vad-min-frames', type=int, default=8)
    args = parser.parse_args()
    if not 0 <= args.vad_release < args.vad_onset <= 1 or min(args.vad_silence_frames,args.vad_min_frames) < 1:
        parser.error('Require 0 <= release < onset <= 1 and positive frame counts')
    try:
        process(args.session, args.output, args.vad_model, args.vad_onset, args.vad_release, args.vad_silence_frames, args.vad_min_frames)
    except (OSError, ValueError, KeyError, wave.Error) as exc:
        parser.exit(1, f'ERROR: {exc}\n')
