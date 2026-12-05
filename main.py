"""Entry point for the Song to MIDI desktop app (also used by PyInstaller)."""
import multiprocessing
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        from songtomidi.cli import main as cli_main
        cli_main(sys.argv[2:])
    else:
        from songtomidi.gui import main as gui_main
        gui_main()
