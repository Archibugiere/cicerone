# C.I.C.E.R.O.N.E.  realtime indoor SEC

This folder has everything to run the model IRL on Raspberry Pi.

## 1) Copy to the Pi all files in the same folder

| file | purpose |
|------|---------|
| `realtime_infer.py` | run this |
| `load_model.py` | builds the model and loads the weights |
| `target_classes.py` | the class names |
| `best_model.weights.h5` | trained weights |
| `optimal_thresholds.json` | detection thresholds |
| `requirements.txt` | Python dependencies |

## 2) Install

```bash
sudo apt install -y python3-venv libportaudio2 libsndfile1
cd ~/raspberry_pi
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 3) Run

```bash
python realtime_infer.py                  # live mic loop
python realtime_infer.py --wav file.wav   # one 2s window from a WAV
```

## Notes

- Audio is 44100 Hz mono (resampled automatically for `--wav`).
- `optimal_thresholds.json` is used automatically if present; otherwise the global `--threshold` (default 0.5) applies.
- Pick the mic with `--device <index|name>` (list inputs: `arecord -l`).
- Other flags: check `-h`.
- Change `optimal_thresholds.json` if necessary. The tests were very limited, with the raspberry on a desk in a room with multiple people, random noises and a constantly working fan.

## Tested on

- **Device:** Raspberry Pi 4 — Raspberry Pi OS (64-bit)
- **Microphone:** HyperX SoloCast (USB)
- **Audio:** 44100 Hz mono, 2 s windows
- **Model:** 33 classes, ~6.7M parameters, `best_model.weights.h5`
