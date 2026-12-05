# Song to MIDI

Drop in an MP3 or WAV and get back a multi-track MIDI file, one track for each part of the song: **drums, bass, vocals (melody), guitar, piano and other** (strings, synths, leads). Each part plays back through a General MIDI sound bank, and you can pick a different sound for each one.

Everything runs locally and offline. The Windows release is a single `SongToMIDI.exe` with the models and sounds built in.

## Download

Grab `SongToMIDI.exe` from the [Releases](../../releases) page and run it. You don't need to install anything. It's a large self-contained file (PyTorch and the models are inside), so it unpacks itself each time it starts. Give it a little time before the window appears.

## How to use

1. Drag one or more songs (mp3 / wav / flac / ogg / aiff) onto the window.
2. Pick a quality and press **Start processing**. Processing is slow on purpose. Accuracy comes first.
3. When it finishes, the song opens in the **Rebuilt song** panel:
   - pick a **Sound** for each part (274 instruments and drum kits in the bundled bank, or load your own `.sf2`)
   - **Use** / **Solo** / **Volume** for each part
   - **▶ stem** plays the separated original audio for that part, so you can compare
   - the **Rebuilt ⟷ Original** slider blends the MIDI rendering with the real recording, which is a quick way to check timing
4. Export a MIDI file (optionally quantized to 1/8, 1/16, triplets, …) or a rendered WAV.

Every project is saved to `Music\Song to MIDI\<song>\`:

```
<song>.mid          all parts, with the instruments you picked
midi/<part>.mid     each part on its own
stems/<part>.wav    the separated audio stems
project.json        notes, tempo map and settings (drop the folder back on the app to reopen it)
```

Sound changes are saved and the MIDI files are rewritten right away.

## How it works

| Stage | What happens |
|---|---|
| **Stem separation** | A two-stage Demucs cascade. `htdemucs_ft` (4 specialist models) extracts vocals, drums and bass. `htdemucs_6s` then splits what's left into guitar, piano and other. Each model is run several times on time-shifted copies and the results are averaged (*shifts*). |
| **Rhythm** | Beat tracking on the mix and the drum stem. Each beat is then moved to the exact attack (about 1.5 ms resolution). Downbeat and meter come from kick accents, bass onsets and chord changes. The MIDI tempo map puts every beat on a MIDI beat and every downbeat on a bar line. Steady songs get a constant tempo, and songs with a human feel get a tempo map that follows the performance. A BPM in the file name (`..._120bpm.wav`) is used as the tempo. |
| **Pitched parts** | Spotify's Basic Pitch note model is run several times on shifted audio and the results are averaged. Then 40–160 candidate transcriptions are decoded with different thresholds and note lengths. Each candidate is **resynthesised and compared to the real stem** (constant-Q analysis-by-synthesis), and the one that best explains the audio is kept. Bass and vocals get a second, independent pYIN pitch analysis that fixes octave errors, splits repeated notes and recovers missed notes. That pass is kept only if it matches the audio better. |
| **Bleed removal** | Separation is never perfect. A note that is much louder in another stem at the same time is bleed-through and gets removed. |
| **Drums** | Hits are found at about 3 ms resolution and sorted into kick, snare, closed hat, open hat, crash and toms using energy in characteristic frequency bands and how long each hit rings. Hi-hats hidden under snare hits are recovered from the surrounding hat pattern. The detector runs at several sensitivities, and the result that best re-creates the drum stem's band envelopes (NNLS fit) wins. |
| **Timing** | Every note start is moved to the steepest point of its energy rise, so the timing isn't limited to the model's ~11 ms frames. |

### Quality presets

| Preset | Separation runs | Pitch passes | Candidate decodes per part | Drum sensitivity passes |
|---|---|---|---|---|
| Standard | 1 | 1 | 12 | 3 |
| **High** (default) | 3 | 3 | 40–80 | 6 |
| Maximum | 6 | 5 | 80–160 | 11 |

On a synthetic test song with known notes (`tests/`), *High* reaches about 0.92 F1 on drums and about 0.69 F1 / 0.79 precision on pitched notes. The first downbeat lands within 1 ms, and the median note timing error is about 1 ms. *Standard* scores about 0.58 F1 on pitched notes. On a CPU, *High* takes about 3–4× the song's length.

## Run / build from source

```powershell
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install --no-deps basic-pitch
.venv\Scripts\python tools\download_assets.py      # Demucs weights (~390 MB) + GeneralUser GS sound bank
.venv\Scripts\python main.py                         # GUI
.venv\Scripts\python main.py --cli song.mp3 --quality maximum
.venv\Scripts\python build\make_assets.py            # icon + splash
.venv\Scripts\pyinstaller SongToMIDI.spec --noconfirm   # -> dist\SongToMIDI.exe
```

Accuracy test:

```powershell
.venv\Scripts\python tests\make_test_song.py test
.venv\Scripts\python main.py --cli test\test_song.wav --out test\out
.venv\Scripts\python tests\evaluate.py test\out\test_song test\truth.json
```

## Credits

- [Demucs](https://github.com/facebookresearch/demucs) (MIT), Meta AI: source separation
- [Basic Pitch](https://github.com/spotify/basic-pitch) (Apache-2.0), Spotify: note transcription
- [GeneralUser GS](https://github.com/mrbumpy409/GeneralUser-GS) by S. Christian Collins: the bundled sound bank (free to use and redistribute, see `soundfonts/GeneralUser-GS-LICENSE.txt`)
- librosa, PySide6, TinySoundFont, mido
