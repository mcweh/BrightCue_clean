# BrightCue

Clean standalone data-acquisition baseline, December 8, 2026. Arduino Nano 33 BLE Sense Rev2. The firmware directory is an unchanged copy of the BrightCue_Standalone archive used for the S0007 battery-only test. No Docker or diagnostic sketches. Keep historical projects separately.

## Layout

- `firmware/brightcue/brightcue.ino`: the only Arduino sketch. Its eight-file sketch folder includes all original headers and the embedded prompt asset.
- `tools/recover_sessions.py`: optional standard-library-only recovery utility for raw checkpointed recordings. Tested against S0007; recovered WAV and CSV matched the original bytes. Use only on copied raw sessions and a new destination, not on already-recovered output.
- `data/raw/`: copied original matching WAV/CSV/TXT triplets, kept locally.
- `data/recovered/`: optional recovered copies; never overwrite raw data.
- `data/processed/`: future offline audio and sensor outputs.
- `models/`: future local model weights, not committed.

Only placeholders in the local data and models directories are tracked. `.gitignore` helps prevent accidental recording uploads; inspect staged files before every commit. Use a private repository and restrict access. Record only with appropriate informed consent and protect recordings and derived data.

## Arduino setup

Use Arduino IDE with the Arduino Mbed OS Nano Boards package, select Arduino Nano 33 BLE Sense Rev2. Install the libraries used by the working setup: Arduino SD, Adafruit RTClib (including its dependency Adafruit BusIO), Arduino_BMI270_BMM150. Wire, SPI, Arduino core and nRF headers come from the board package. Keep the existing known-working library/core versions; exact installed versions were not supplied. Open `firmware/brightcue/brightcue.ino` and upload. Do not change the firmware or wiring just to migrate repositories.

Hardware settings are in `config.h`; external PDM CLK D4, DATA D5; speaker BCLK D7, LRCLK D8, DATA D9; SD CS D10; temperature I2C 0x48; RTC I2C 0x68. The temperature conversion setting is retained verbatim from the tested sketch; physical sensor identity/accuracy still require verification. RTC has already been set to UTC and retained time across power loss. Do not reset it at each boot. Verify the coin-cell charging circuit is safe for the installed cell before extended deployment.

## Recording

Insert SD with power disconnected. Connect the main battery, no USB required. A new Sxxxx file set is created automatically: WAV (16 kHz mono signed 16-bit PCM), CSV (nominal 1 Hz sensor snapshots with validity flags, uptime and UTC), TXT (session timing and storage checkpoints). Initial checkpoint after about 5 s, subsequent checkpoints nominally every 15 s. One-hour WAV rollover is implemented but not hardware-tested. Recording stops on power loss, storage failure or detected frame gaps. `?` over serial at 115200 displays firmware/storage status; optional `F` finalizes recording while powered. USB streaming and speaker functions are retained for compatibility, not independently verified in the final standalone run. Speaker prompts are inhibited during WAV recording.

Disconnect power before removing the SD card. Sudden power loss can lose uncheckpointed data or damage the filesystem; past successful tests are not a guarantee. Copy raw triplets to `data/raw/` (use separate subfolders for different cards or tests with repeated session numbers).

Optional recovery (Python 3, no dependencies):

```sh
python3 tools/recover_sessions.py data/raw data/recovered
```

Recovery only accepts a confirmed checkpoint or complete metadata, and writes a separate directory per session. Existing recovery session destinations are not overwritten. Preserve all originals, including TXT checkpoint history.

## Validation and limitations

- S0005: roughly 21 min of continuous battery-only audio and peripheral collection; zero reported mic drops; RTC was not set for that recording.
- S0007: battery-only test after RTC setup; 99.872 s, 3121 audio frames, 95 peripheral CSV rows, 7 checkpoints, valid UTC readings. Recovery script tested on this real triplet.
- Not yet validated: hourly rollover, long-duration battery life, sensor measurement accuracy, step counting accuracy, prompt integration, absolute clock accuracy beyond RTC quantization/acquisition latency, and resilience to all possible power-loss scenarios.
- Exact timing is relative to frame/sample position; UTC is estimated from RTC and uptime and is not sample-accurate absolute time. Sensor snapshots are not raw IMU-rate recordings.

## Next stage (not implemented in this repository yet)

1. Ingest and validate copied session triplets; reconstruct UTC and session-relative time.
2. Offline Silero VAD and acoustic features (RMS, peak, ZCR, speech duration).
3. Speech emotion recognition (SER), with model confidence and limitations documented; no claims of true internal emotional state.
4. Speech-to-text (STT), separate timestamped transcripts; consent and local privacy controls.
5. Optional consented wearer speaker verification and aggregate conversation metrics, validate against labeled recordings.
6. Export aligned, readable tables with session identifiers, timestamps, validity and missing-data flags for downstream SIS calculation. SIS scoring remains separate.

Add processing source code, dependency versions and model acquisition instructions only as individual stages are validated. Keep recorded data, transcripts, voice references and weights local in ignored directories.
