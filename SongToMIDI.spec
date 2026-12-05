# PyInstaller spec: one self-contained SongToMIDI.exe (models + sound bank bundled).
# Build:  .venv\Scripts\pyinstaller SongToMIDI.spec --noconfirm
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

import basic_pitch

bp_dir = os.path.dirname(basic_pitch.__file__)

datas = [
    ("models/*.th", "models"),
    ("models/*.yaml", "models"),
    ("soundfonts/GeneralUser-GS.sf2", "soundfonts"),
    ("soundfonts/GeneralUser-GS-LICENSE.txt", "soundfonts"),
    (os.path.join(bp_dir, "saved_models", "icassp_2022", "nmp.onnx"), "basic_pitch/saved_models/icassp_2022"),
]
datas += collect_data_files("librosa")
datas += collect_data_files("demucs", includes=["**/*.yaml", "**/*.txt"])
datas += collect_data_files("mir_eval")
datas += collect_data_files("resampy")
datas += collect_data_files("pretty_midi")

hiddenimports = (collect_submodules("demucs") + collect_submodules("basic_pitch")
                 + ["sounddevice", "_sounddevice_data", "tinysoundfont", "soxr", "mido.backends.rtmidi"])

excludes = ["tensorflow", "tflite_runtime", "coremltools", "matplotlib", "IPython", "jupyter",
            "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
            "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtPdf", "PySide6.QtCharts",
            "PySide6.QtDataVisualization", "PySide6.QtMultimedia", "PySide6.QtBluetooth",
            "torch.utils.tensorboard", "tensorboard", "torchvision", "sympy.testing", "pytest"]

a = Analysis(["main.py"], pathex=["."], binaries=[], datas=datas, hiddenimports=hiddenimports,
             hookspath=[], runtime_hooks=[], excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)
splash = Splash("build/splash.png", binaries=a.binaries, datas=a.datas,
                text_pos=(192, 238), text_size=9, text_color="#8a98b5", minify_script=True,
                always_on_top=False)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, splash, splash.binaries, [],
          name="SongToMIDI", icon="build/icon.ico", console=False, upx=False,
          disable_windowed_traceback=False, runtime_tmpdir=None)
