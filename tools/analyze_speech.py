#!/usr/bin/env python3
"""BrightCue offline speech analysis. Reads existing VAD events, never edits inputs.
Run --check-only first; choose --stage stt or ser independently.
"""
import argparse
import csv
import hashlib
import json
import math
import wave
from pathlib import Path
from importlib.metadata import version

RATE = 16000
SER_MODEL = 'superb/wav2vec2-base-superb-er'
STT_MODEL = 'base.en'
LABELS = {'neu':'neutral', 'hap':'happy', 'ang':'angry', 'sad':'sad'}
FIELDS = ['session_id','event_id','start_sample','end_sample_exclusive','start_s','end_s',
          'start_uptime_ms','end_uptime_ms','timestamp_start_utc_est','timestamp_end_utc_est',
          'duration_s','detected_speech_s','mean_vad_probability','peak_vad_probability']


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_events(wav, event_file, summary_file):
    summary = json.loads(summary_file.read_text())
    with event_file.open(newline='') as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError('Missing expected speech event columns')
        events = list(reader)
    with wave.open(str(wav), 'rb') as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (1,2,RATE,'NONE'):
            raise ValueError('Expected 16 kHz mono 16-bit PCM WAV')
        n = f.getnframes()
    if summary['session_id'] != wav.stem.upper() or summary['audio_frames'] * 512 != n or abs(summary['duration_s'] - n/RATE) > 0.001 or summary['speech_events'] != len(events):
        raise ValueError('WAV and VAD summary do not match')
    prev = 0
    seen = set()
    for e in events:
        a,b = int(e['start_sample']),int(e['end_sample_exclusive'])
        if e['session_id'] != summary['session_id'] or e['event_id'] in seen or not (prev <= a < b <= n):
            raise ValueError('Invalid, overlapping or mismatched events')
        if any(abs(float(e[key])-expected)>0.001 for key,expected in [('start_s',a/RATE),('end_s',b/RATE),('duration_s',(b-a)/RATE)]):
            raise ValueError('Event times do not match sample bounds')
        if not 0 < float(e['detected_speech_s']) <= (b-a)/RATE + 0.001:
            raise ValueError('Invalid detected speech duration')
        seen.add(e['event_id']); prev = b
    return summary, events


def read_clip(audio, event):
    import numpy as np
    a,b = int(event['start_sample']),int(event['end_sample_exclusive'])
    audio.setpos(a)
    pcm = audio.readframes(b-a)
    if len(pcm) != 2*(b-a):
        raise ValueError('Truncated audio clip')
    return np.frombuffer(pcm, dtype='<i2').astype(np.float32)/32768.0


def ser_eligible(event, min_s=2.0):
    # Provisional quality rule, not an empirically validated duration threshold.
    return float(event['detected_speech_s']) >= min_s and float(event['duration_s']) <= 20


def load_stt(model_dir, local_only):
    from faster_whisper import WhisperModel
    model = WhisperModel(STT_MODEL, device='cpu', compute_type='int8', cpu_threads=4,
                         download_root=str(model_dir/'stt'), local_files_only=local_only)
    def infer(clip):
        segments, _ = model.transcribe(clip, language='en', beam_size=5,
                                        condition_on_previous_text=False, vad_filter=False)
        text = ' '.join(s.text.strip() for s in segments).strip()
        return {'stt_status':'ok' if text else 'no_text','transcript':text}
    return infer


def load_ser(model_dir, local_only):
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    torch.set_num_threads(4)
    opts = dict(cache_dir=str(model_dir/'ser'), local_files_only=local_only, trust_remote_code=False)
    extractor = AutoFeatureExtractor.from_pretrained(SER_MODEL, **opts)
    model = AutoModelForAudioClassification.from_pretrained(SER_MODEL, **opts).eval()
    if extractor.sampling_rate != RATE or set(model.config.id2label.values()) != set(LABELS):
        raise ValueError('Unexpected SER model sample rate or label map')
    def infer(clip):
        inputs = extractor(clip, sampling_rate=RATE, return_tensors='pt')
        with torch.inference_mode():
            scores = model(**inputs).logits.softmax(dim=-1)[0].tolist()
        probs = {LABELS[model.config.id2label[i]]:float(v) for i,v in enumerate(scores)}
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in probs.values()) or abs(sum(probs.values())-1)>1e-4:
            raise ValueError('Invalid SER output scores')
        top = max(probs,key=probs.get)
        return {'ser_status':'ok','ser_model_label':top, **{f'ser_score_{k}':f'{v:.6f}' for k,v in probs.items()}}
    return infer, getattr(model.config,'_commit_hash',None)


def run_stage(wav, events, stage, infer, output, min_s):
    """One row per VAD event, including skips; model callback injectable for tests."""
    extra = ['stt_status','transcript'] if stage=='stt' else ['ser_status','ser_model_label']+[f'ser_score_{x}' for x in LABELS.values()]
    file = output/('transcripts.csv' if stage=='stt' else 'emotion_scores.csv')
    counts = {}
    with wave.open(str(wav),'rb') as audio, file.open('x',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS+extra)
        writer.writeheader()
        for e in events:
            if stage=='ser' and not ser_eligible(e,min_s):
                result = {'ser_status':'skipped_short' if float(e['detected_speech_s']) < min_s else 'skipped_long'}
            else:
                result = infer(read_clip(audio,e))
            status = result[stage+'_status']
            writer.writerow({**{k:e[k] for k in FIELDS},**result})
            counts[status] = counts.get(status,0)+1
            print(f"{e['event_id']}: {status}",flush=True)
    return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('wav',type=Path)
    p.add_argument('vad_dir',type=Path,help='Directory containing speech_events.csv and summary.json')
    p.add_argument('--stage',choices=['stt','ser'])
    p.add_argument('--output',type=Path,help='New local output directory; never overwrites')
    p.add_argument('--models',type=Path,default=Path('models'))
    p.add_argument('--ser-min-s',type=float,default=2.0)
    p.add_argument('--local-only',action='store_true',help='Use cached model without contacting model host')
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    if not math.isfinite(args.ser_min_s) or args.ser_min_s <= 0:
        p.error('SER minimum must be positive')
    if not args.check_only and (not args.stage or not args.output):
        p.error('Provide --stage and --output, or --check-only')
    try:
        evfile=args.vad_dir/'speech_events.csv'; sumfile=args.vad_dir/'summary.json'
        summary, events=load_events(args.wav,evfile,sumfile)
        info=dict(session_id=summary['session_id'],speech_events=len(events),
                  ser_eligible=sum(ser_eligible(e,args.ser_min_s) for e in events),ser_min_detected_speech_s=args.ser_min_s,
                  duration_s=summary['duration_s'])
        print(json.dumps(info,indent=2),flush=True)
        if args.check_only: return
        if args.output.exists(): raise ValueError('Output directory exists; use a new directory')
        if args.stage=='stt':
            infer=load_stt(args.models,args.local_only)
            model_id=STT_MODEL; revision=None; packages=['faster-whisper','ctranslate2','numpy']
        else:
            infer,revision=load_ser(args.models,args.local_only)
            model_id=SER_MODEL; packages=['torch','transformers','numpy']
        args.output.mkdir(parents=True,exist_ok=False)
        counts=run_stage(args.wav,events,args.stage,infer,args.output,args.ser_min_s)
        report={**info,'stage':args.stage,'model_id':model_id,'model_revision':revision,
                'packages':{x:version(x) for x in packages},'status_counts':counts,
                'wav_sha256':digest(args.wav),'speech_events_sha256':digest(evfile),
                'vad_summary_sha256':digest(sumfile),
                'note':'Event timestamps inherited from VAD; estimated UTC, not word-level times. Transcripts may contain errors.' if args.stage=='stt' else 'Experimental acoustic class scores, not calibrated probabilities of actual emotion; no speaker attribution. Do not use as a clinical measure. Short/long events skipped.'}
        (args.output/'analysis_summary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))
    except (OSError,ValueError,KeyError,ImportError,RuntimeError,wave.Error) as e:
        p.exit(1,f'ERROR: {e}\n')

if __name__=='__main__': main()
