"""Desktop GUI: drop songs in, get multi-part MIDI out, audition and re-voice every part."""
import os
import sys
import threading
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QSettings, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPalette, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog,
                               QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QSlider, QSplitter,
                               QTableWidget, QToolButton, QVBoxLayout, QWidget)

from . import APP_NAME, __version__
from .audio_io import SUPPORTED_EXTS
from .paths import DEFAULT_SOUNDFONT, default_output_dir

SR = 44100
QUALITY_LABELS = [
    ("high", "High  (3 averaged separation runs, 3 pitch passes, 80+ candidate decodes)"),
    ("maximum", "Maximum  (6 separation runs, 5 pitch passes, widest search - slowest)"),
    ("standard", "Standard  (single pass - fastest)"),
]
TEMPO_LABELS = [("auto", "Auto"), ("constant", "Constant tempo"), ("follow", "Follow performance")]
QUANT = [("Off (exact timing)", 0), ("1/4", 1), ("1/8", 2), ("1/8 triplet", 3), ("1/16", 4),
         ("1/16 triplet", 6), ("1/32", 8)]


def fmt_time(s):
    s = max(0, int(s))
    return f"{s // 60}:{s % 60:02d}"


# ---------------------------------------------------------------------------------- workers
class ProcessWorker(QObject):
    log = Signal(str)
    progress = Signal(float)
    file_started = Signal(int)
    file_done = Signal(int, str)
    file_failed = Signal(int, str)
    finished = Signal()

    def __init__(self, jobs, out_dir, quality, tempo):
        super().__init__()
        self.jobs, self.out_dir, self.quality, self.tempo = jobs, out_dir, quality, tempo
        self.cancel = threading.Event()

    def run(self):
        from .pipeline import process
        for idx, path in self.jobs:
            if self.cancel.is_set():
                break
            self.file_started.emit(idx)
            try:
                pr = process(path, self.out_dir, self.quality, self.tempo,
                             progress=self.progress.emit, log=self.log.emit, cancel=self.cancel)
                self.file_done.emit(idx, str(pr.folder))
            except InterruptedError:
                self.file_failed.emit(idx, "cancelled")
                break
            except Exception as e:
                self.log.emit(traceback.format_exc())
                self.file_failed.emit(idx, str(e))
        self.finished.emit()


class RenderWorker(QObject):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, parts, duration, sf_path):
        super().__init__()
        self.parts, self.duration, self.sf_path = parts, duration, sf_path

    def run(self):
        try:
            from .soundbank import render
            self.done.emit(render(self.parts, self.duration, self.sf_path))
        except Exception as e:
            self.failed.emit(f"{e}\n{traceback.format_exc()}")


# ---------------------------------------------------------------------------------- widgets
class DropZone(QFrame):
    files_dropped = Signal(list)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setObjectName("DropZone")
        self.setMinimumHeight(110)
        lay = QVBoxLayout(self)
        self.label = QLabel("Drop MP3 / WAV / FLAC files here\n(or a project folder to reopen it)")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setObjectName("DropLabel")
        lay.addWidget(self.label)
        self._set_hover(False)

    def _set_hover(self, on):
        self.setProperty("hover", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._set_hover(True)

    def dragLeaveEvent(self, e):
        self._set_hover(False)

    def dropEvent(self, e):
        self._set_hover(False)
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.files_dropped.emit(paths)


class InstrumentCombo(QComboBox):
    def __init__(self, bank, drums):
        super().__init__()
        self.setMaxVisibleItems(30)
        self.setMinimumWidth(260)
        model = QStandardItemModel(self)
        fam = None
        for p in bank.presets:
            if p["drums"] != drums:
                continue
            if p["family"] != fam:
                fam = p["family"]
                h = QStandardItem(f"── {fam} ──")
                h.setFlags(Qt.NoItemFlags)
                f = QFont()
                f.setBold(True)
                h.setFont(f)
                model.appendRow(h)
            label = f"{p['name']}" + (f"   (var. {p['bank']})" if p["bank"] and not drums else "")
            it = QStandardItem("    " + label)
            it.setData((p["bank"], p["program"], p["drums"]), Qt.UserRole)
            model.appendRow(it)
        self.setModel(model)

    def select(self, inst):
        key = (inst["bank"], inst["program"], bool(inst.get("drums")))
        for i in range(self.count()):
            if self.itemData(i, Qt.UserRole) == key:
                self.setCurrentIndex(i)
                return True
        return False

    def current_instrument(self):
        d = self.currentData(Qt.UserRole)
        if not d:
            return None
        return dict(bank=d[0], program=d[1], drums=d[2])


# ---------------------------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1250, 860)
        self.setAcceptDrops(True)
        self.settings = QSettings("SongToMIDI", "SongToMIDI")
        self.queue = []  # list of dict(path, status, item, folder)
        self.worker = self.thread = None
        self.render_thread = None
        self.project = None
        self.bank = None
        self.bank_path = None
        self.rendered = None
        self.render_dirty = True
        self.original = None
        self.stem_audio = {}
        self.preview = None  # None = song, else stem name
        self.play_after_render = False
        from .player import Player
        self.player = Player(SR)
        self._build()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(50)

    # ---------- layout
    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        split = QSplitter(Qt.Vertical)
        outer.addWidget(split)

        # --- top: input & processing
        top = QWidget()
        tl = QHBoxLayout(top)
        left = QVBoxLayout()
        self.drop = DropZone()
        self.drop.files_dropped.connect(self.add_paths)
        left.addWidget(self.drop)
        btns = QHBoxLayout()
        b = QPushButton("Add songs…")
        b.clicked.connect(self._browse_songs)
        btns.addWidget(b)
        b = QPushButton("Open project…")
        b.clicked.connect(self._browse_project)
        btns.addWidget(b)
        b = QPushButton("Clear finished")
        b.clicked.connect(self._clear_finished)
        btns.addWidget(b)
        left.addLayout(btns)
        self.queue_list = QListWidget()
        self.queue_list.itemDoubleClicked.connect(self._open_queue_item)
        left.addWidget(self.queue_list)
        tl.addLayout(left, 2)

        right = QVBoxLayout()
        g = QGroupBox("Analysis settings")
        gl = QGridLayout(g)
        gl.addWidget(QLabel("Quality:"), 0, 0)
        self.quality = QComboBox()
        for k, lbl in QUALITY_LABELS:
            self.quality.addItem(lbl, k)
        gl.addWidget(self.quality, 0, 1, 1, 2)
        gl.addWidget(QLabel("Tempo map:"), 1, 0)
        self.tempo = QComboBox()
        for k, lbl in TEMPO_LABELS:
            self.tempo.addItem(lbl, k)
        gl.addWidget(self.tempo, 1, 1, 1, 2)
        gl.addWidget(QLabel("Output folder:"), 2, 0)
        self.out_dir = QLineEdit(self.settings.value("out_dir", str(default_output_dir())))
        gl.addWidget(self.out_dir, 2, 1)
        b = QToolButton()
        b.setText("…")
        b.clicked.connect(self._browse_out)
        gl.addWidget(b, 2, 2)
        right.addWidget(g)
        row = QHBoxLayout()
        self.start_btn = QPushButton("▶  Start processing")
        self.start_btn.setObjectName("Primary")
        self.start_btn.clicked.connect(self.start)
        row.addWidget(self.start_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        row.addWidget(self.cancel_btn)
        right.addLayout(row)
        self.stage = QLabel("Idle")
        right.addWidget(self.stage)
        self.pbar = QProgressBar()
        self.pbar.setRange(0, 1000)
        right.addWidget(self.pbar)
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setFont(QFont("Consolas", 9))
        right.addWidget(self.logbox)
        tl.addLayout(right, 3)
        split.addWidget(top)

        # --- bottom: project / parts / playback
        bottom = QGroupBox("Rebuilt song")
        bl = QVBoxLayout(bottom)
        head = QHBoxLayout()
        self.proj_label = QLabel("No project loaded — drop a song above and press Start.")
        self.proj_label.setObjectName("ProjTitle")
        head.addWidget(self.proj_label, 1)
        self.bank_label = QLabel("")
        head.addWidget(self.bank_label)
        b = QPushButton("Load SoundFont (.sf2)…")
        b.clicked.connect(self._load_soundfont)
        head.addWidget(b)
        bl.addLayout(head)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Use", "Part", "Notes", "Sound", "Volume", "Solo", "Original stem"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Fixed)
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        for col, wdt in ((0, 44), (1, 110), (2, 70), (4, 170), (5, 50), (6, 110)):
            self.table.setColumnWidth(col, wdt)
        self.table.verticalHeader().setDefaultSectionSize(34)
        bl.addWidget(self.table)

        tr = QHBoxLayout()
        self.play_btn = QPushButton("▶ Play")
        self.play_btn.setObjectName("Primary")
        self.play_btn.clicked.connect(self.toggle_play)
        tr.addWidget(self.play_btn)
        b = QPushButton("■ Stop")
        b.clicked.connect(self.stop)
        tr.addWidget(b)
        self.pos_slider = QSlider(Qt.Horizontal)
        self.pos_slider.setRange(0, 1000)
        self.pos_slider.sliderReleased.connect(self._seek)
        tr.addWidget(self.pos_slider, 1)
        self.time_label = QLabel("0:00 / 0:00")
        tr.addWidget(self.time_label)
        bl.addLayout(tr)

        mix = QHBoxLayout()
        mix.addWidget(QLabel("Rebuilt (MIDI sounds)"))
        self.blend = QSlider(Qt.Horizontal)
        self.blend.setRange(0, 100)
        self.blend.setValue(0)
        self.blend.setToolTip("Blend between the rebuilt MIDI rendering and the original recording")
        self.blend.valueChanged.connect(self._remix)
        mix.addWidget(self.blend, 1)
        mix.addWidget(QLabel("Original recording"))
        self.now_label = QLabel("")
        mix.addWidget(self.now_label)
        bl.addLayout(mix)

        ex = QHBoxLayout()
        ex.addWidget(QLabel("Quantize export:"))
        self.quant = QComboBox()
        for lbl, v in QUANT:
            self.quant.addItem(lbl, v)
        ex.addWidget(self.quant)
        b = QPushButton("Export MIDI…")
        b.clicked.connect(self.export_midi)
        ex.addWidget(b)
        b = QPushButton("Export rendered WAV…")
        b.clicked.connect(self.export_wav)
        ex.addWidget(b)
        b = QPushButton("Open project folder")
        b.clicked.connect(self._open_folder)
        ex.addWidget(b)
        ex.addStretch(1)
        self.info_label = QLabel("")
        ex.addWidget(self.info_label)
        bl.addLayout(ex)
        split.addWidget(bottom)
        split.setSizes([360, 500])

    # ---------- queue
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    def add_paths(self, paths):
        for p in paths:
            p = Path(p)
            if p.is_dir() and (p / "project.json").exists():
                self.open_project(p)
                continue
            if p.name == "project.json":
                self.open_project(p.parent)
                continue
            files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.suffix.lower() in SUPPORTED_EXTS) if p.is_dir() else []
            for f in files:
                if f.suffix.lower() not in SUPPORTED_EXTS:
                    self.append_log(f"Skipping unsupported file: {f.name}")
                    continue
                item = QListWidgetItem(f"⏳  {f.name}")
                item.setToolTip(str(f))
                self.queue_list.addItem(item)
                self.queue.append(dict(path=str(f), status="queued", item=item, folder=None))
        self._update_start()

    def _update_start(self):
        pending = any(q["status"] == "queued" for q in self.queue)
        busy = self.thread is not None
        self.start_btn.setEnabled(pending and not busy)

    def _browse_songs(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Choose songs", "", "Audio (*.mp3 *.wav *.flac *.ogg *.aif *.aiff)")
        self.add_paths(files)

    def _browse_project(self):
        f, _ = QFileDialog.getOpenFileName(self, "Open project", self.out_dir.text(), "Project (project.json)")
        if f:
            self.open_project(Path(f).parent)

    def _browse_out(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out_dir.text())
        if d:
            self.out_dir.setText(d)

    def _clear_finished(self):
        for q in list(self.queue):
            if q["status"] in ("done", "failed"):
                self.queue_list.takeItem(self.queue_list.row(q["item"]))
                self.queue.remove(q)

    def _open_queue_item(self, item):
        for q in self.queue:
            if q["item"] is item and q["folder"]:
                self.open_project(q["folder"])

    def start(self):
        jobs = [(i, q["path"]) for i, q in enumerate(self.queue) if q["status"] == "queued"]
        if not jobs:
            return
        out = self.out_dir.text().strip() or str(default_output_dir())
        Path(out).mkdir(parents=True, exist_ok=True)
        self.settings.setValue("out_dir", out)
        self.worker = ProcessWorker(jobs, out, self.quality.currentData(), self.tempo.currentData())
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.log.connect(self.append_log)
        self.worker.progress.connect(lambda f: self.pbar.setValue(int(f * 1000)))
        self.worker.file_started.connect(self._file_started)
        self.worker.file_done.connect(self._file_done)
        self.worker.file_failed.connect(self._file_failed)
        self.worker.finished.connect(self._all_done)
        self.cancel_btn.setEnabled(True)
        self.start_btn.setEnabled(False)
        self.thread.start()

    def cancel(self):
        if self.worker:
            self.worker.cancel.set()
            self.stage.setText("Cancelling…")

    def _file_started(self, idx):
        q = self.queue[idx]
        q["status"] = "running"
        q["item"].setText(f"⚙  {Path(q['path']).name}  — processing…")
        self.stage.setText(f"Processing {Path(q['path']).name}  ({self.quality.currentText().split()[0]} quality)")
        self.pbar.setValue(0)

    def _file_done(self, idx, folder):
        q = self.queue[idx]
        q["status"], q["folder"] = "done", folder
        q["item"].setText(f"✔  {Path(q['path']).name}  — done (double-click to open)")
        self.open_project(folder)

    def _file_failed(self, idx, err):
        q = self.queue[idx]
        q["status"] = "failed" if err != "cancelled" else "queued"
        q["item"].setText(f"✖  {Path(q['path']).name}  — {err}" if err != "cancelled" else f"⏳  {Path(q['path']).name}")

    def _all_done(self):
        self.thread.quit()
        self.thread.wait()
        self.thread = self.worker = None
        self.cancel_btn.setEnabled(False)
        self.stage.setText("Idle")
        self._update_start()

    def append_log(self, msg):
        self.logbox.appendPlainText(msg)
        if not msg.startswith(" ") and not msg.startswith("Traceback"):
            self.stage.setText(msg[:140])

    # ---------- project
    def _ensure_bank(self, sf_path):
        from .soundbank import SoundBank
        sf_path = Path(sf_path) if sf_path and Path(sf_path).exists() else DEFAULT_SOUNDFONT
        if self.bank is None or self.bank_path != sf_path:
            self.bank = SoundBank(sf_path)
            self.bank_path = sf_path
        self.bank_label.setText(f"Sound bank: {sf_path.name} ({len(self.bank.presets)} sounds)")

    def open_project(self, folder):
        from .audio_io import load_audio
        from .pipeline import Project
        try:
            pr = Project.load(folder)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Could not open project:\n{e}")
            return
        self.stop()
        self.project = pr
        self._ensure_bank(pr.data.get("soundfont"))
        self.stem_audio = {}
        self.original = None
        src = Path(pr.data.get("source", ""))
        try:
            if src.exists():
                self.original = load_audio(src, SR).T
        except Exception:
            self.original = None
        r = pr.data.get("rhythm", {})
        self.proj_label.setText(f"<b>{pr.title}</b> — {fmt_time(pr.duration)}, "
                                f"{r.get('bpm', 0):.1f} BPM, {r.get('meter', 4)}/4, "
                                f"{len(pr.parts)} parts")
        self.info_label.setText(str(pr.folder))
        self._fill_table()
        self.render_dirty = True
        self.rendered = None
        self.preview = None

    def _fill_table(self):
        pr = self.project
        self.table.setRowCount(0)
        self.solo_boxes = []
        for i, part in enumerate(pr.parts):
            self.table.insertRow(i)
            cb = QCheckBox()
            cb.setChecked(part.get("enabled", True))
            cb.toggled.connect(lambda v, p=part: self._set_part(p, "enabled", v))
            w = QWidget()
            l = QHBoxLayout(w)
            l.addWidget(cb)
            l.setAlignment(Qt.AlignCenter)
            l.setContentsMargins(4, 0, 4, 0)
            self.table.setCellWidget(i, 0, w)
            lbl = QLabel(f"  {part['name'].capitalize()}  ")
            lbl.setObjectName("PartName")
            rep = part.get("report", {})
            tip = "\n".join(f"{k}: {v}" for k, v in rep.items())
            lbl.setToolTip(tip)
            self.table.setCellWidget(i, 1, lbl)
            self.table.setCellWidget(i, 2, QLabel(f"  {len(part['notes'])}  "))
            combo = InstrumentCombo(self.bank, bool(part["instrument"].get("drums")))
            if not combo.select(part["instrument"]):
                from .soundbank import DEFAULT_INSTRUMENTS
                combo.select(DEFAULT_INSTRUMENTS.get(part["name"], dict(bank=0, program=0, drums=False)))
            combo.currentIndexChanged.connect(lambda _, c=combo, p=part: self._set_instrument(p, c))
            self.table.setCellWidget(i, 3, combo)
            vol = QSlider(Qt.Horizontal)
            vol.setRange(0, 150)
            vol.setValue(int(part.get("volume", 1.0) * 100))
            vol.setMinimumWidth(120)
            vol.sliderReleased.connect(lambda s=vol, p=part: self._set_part(p, "volume", s.value() / 100))
            self.table.setCellWidget(i, 4, vol)
            solo = QPushButton("S")
            solo.setCheckable(True)
            solo.setFixedWidth(36)
            solo.toggled.connect(lambda _: self._mark_dirty())
            self.solo_boxes.append((part, solo))
            self.table.setCellWidget(i, 5, solo)
            sb = QPushButton("▶ stem")
            sb.clicked.connect(lambda _, n=part["name"]: self.play_stem(n))
            self.table.setCellWidget(i, 6, sb)

    def _set_part(self, part, key, value):
        part[key] = value
        self._save_project()
        self._mark_dirty()

    def _set_instrument(self, part, combo):
        inst = combo.current_instrument()
        if inst:
            part["instrument"] = inst
            self._save_project()
            self._mark_dirty()

    def _save_project(self):
        if not self.project:
            return
        try:
            self.project.save()
            self.project.export_all_midi()
        except Exception as e:
            self.append_log(f"Could not save project: {e}")

    def _mark_dirty(self):
        self.render_dirty = True
        if self.player.playing and self.preview is None:
            self.play_after_render = True
            self._start_render()

    def _load_soundfont(self):
        f, _ = QFileDialog.getOpenFileName(self, "Choose a SoundFont", "", "SoundFont (*.sf2 *.sf3)")
        if not f:
            return
        try:
            self._ensure_bank(f)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Could not load SoundFont:\n{e}")
            return
        if self.project:
            self.project.data["soundfont"] = f
            for p in self.project.parts:
                if not self.bank.has(p["instrument"]):
                    p["instrument"] = dict(bank=0 if not p["instrument"].get("drums") else 128,
                                           program=p["instrument"]["program"] if not p["instrument"].get("drums") else 0,
                                           drums=p["instrument"].get("drums", False))
            self._save_project()
            self._fill_table()
            self._mark_dirty()

    # ---------- playback
    def _active_parts(self):
        solos = [p for p, b in getattr(self, "solo_boxes", []) if b.isChecked()]
        out = []
        for p in self.project.parts:
            if solos and p not in solos:
                continue
            if not solos and not p.get("enabled", True):
                continue
            out.append(dict(notes=[tuple(n) for n in p["notes"]], instrument=p["instrument"],
                            volume=p.get("volume", 1.0), pan=p.get("pan", 0.0)))
        return out

    def _start_render(self):
        if self.render_thread is not None or not self.project:
            return
        self.now_label.setText("  rendering…")
        self.render_worker = RenderWorker(self._active_parts(), self.project.duration, self.bank_path)
        self.render_thread = QThread()
        self.render_worker.moveToThread(self.render_thread)
        self.render_thread.started.connect(self.render_worker.run)
        self.render_worker.done.connect(self._render_done)
        self.render_worker.failed.connect(self._render_failed)
        self.render_dirty = False
        self.render_thread.start()

    def _finish_render_thread(self):
        self.render_thread.quit()
        self.render_thread.wait()
        self.render_thread = None

    def _render_done(self, audio):
        self._finish_render_thread()
        self.rendered = audio
        self.now_label.setText("")
        if self.render_dirty:  # changed again while rendering
            self._start_render()
            return
        if self.preview is None:
            self._remix()
            if self.play_after_render:
                self.play_after_render = False
                self.player.play()
                self.play_btn.setText("❚❚ Pause")

    def _render_failed(self, err):
        self._finish_render_thread()
        self.now_label.setText("")
        self.append_log("Render failed: " + err)

    def _mixed(self):
        a = self.blend.value() / 100.0
        reb = self.rendered
        if reb is None:
            return None
        if self.original is None or a <= 0:
            return reb
        n = max(len(reb), len(self.original))
        out = np.zeros((n, 2), np.float32)
        out[:len(reb)] += reb * (1 - a)
        out[:len(self.original)] += self.original * a
        return out

    def _remix(self):
        if self.preview is not None or self.rendered is None:
            return
        buf = self._mixed()
        if buf is not None:
            self.player.load(buf, keep_position=True)
            self.now_label.setText("  playing: rebuilt song" if self.blend.value() == 0 else
                                   f"  playing: {100 - self.blend.value()}% rebuilt / {self.blend.value()}% original")

    def toggle_play(self):
        if not self.project:
            return
        if self.player.playing:
            self.player.pause()
            self.play_btn.setText("▶ Play")
            return
        if self.preview is not None:
            self.preview = None
            self.player.load(np.zeros((1, 2), np.float32), keep_position=True)
            if self.rendered is not None and not self.render_dirty:
                self._remix()
        if self.rendered is None or self.render_dirty:
            self.play_after_render = True
            self._start_render()
            return
        self.player.play()
        self.play_btn.setText("❚❚ Pause")

    def play_stem(self, name):
        from .audio_io import load_audio
        if name not in self.stem_audio:
            part = next(p for p in self.project.parts if p["name"] == name)
            path = self.project.folder / part["stem"]
            if not path.exists():
                return
            self.stem_audio[name] = load_audio(path, SR).T
        pos = self.player.position
        self.preview = name
        self.player.load(self.stem_audio[name], keep_position=False)
        self.player.seek(pos)
        self.player.play()
        self.play_btn.setText("❚❚ Pause")
        self.now_label.setText(f"  playing: separated {name} stem (press Play to go back)")

    def stop(self):
        self.player.stop()
        self.play_btn.setText("▶ Play")

    def _seek(self):
        if self.player.duration:
            self.player.seek(self.pos_slider.value() / 1000 * self.player.duration)

    def _tick(self):
        d = self.player.duration
        if d and not self.pos_slider.isSliderDown():
            self.pos_slider.setValue(int(self.player.position / d * 1000))
        self.time_label.setText(f"{fmt_time(self.player.position)} / {fmt_time(d or (self.project.duration if self.project else 0))}")
        if not self.player.playing and self.play_btn.text().startswith("❚❚"):
            self.play_btn.setText("▶ Play")

    # ---------- export
    def export_midi(self):
        if not self.project:
            return
        from .pipeline import safe_name
        q = self.quant.currentData()
        default = self.project.folder / (safe_name(self.project.title) + (f"_q{q}" if q else "") + ".mid")
        f, _ = QFileDialog.getSaveFileName(self, "Export MIDI", str(default), "MIDI (*.mid)")
        if f:
            self.project.export_midi(f, quantize=q)
            self.append_log(f"Exported MIDI -> {f}")

    def export_wav(self):
        if not self.project:
            return
        from .audio_io import save_wav
        from .pipeline import safe_name
        from .soundbank import render
        f, _ = QFileDialog.getSaveFileName(self, "Export rendered audio",
                                           str(self.project.folder / (safe_name(self.project.title) + "_rebuilt.wav")),
                                           "WAV (*.wav)")
        if not f:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            audio = render(self._active_parts(), self.project.duration, self.bank_path)
            save_wav(f, audio.T, SR)
            self.append_log(f"Exported audio -> {f}")
        finally:
            QApplication.restoreOverrideCursor()

    def _open_folder(self):
        if self.project:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project.folder)))

    def closeEvent(self, e):
        if self.worker:
            self.worker.cancel.set()
        if self.thread:
            self.thread.quit()
            self.thread.wait(3000)
        self.player.close()
        super().closeEvent(e)


STYLE = """
QWidget { font-size: 10pt; }
#DropZone { border: 2px dashed #5a6b8c; border-radius: 10px; background: #1f2633; }
#DropZone[hover="true"] { border-color: #6fa8ff; background: #243150; }
#DropLabel { color: #b9c6dd; font-size: 12pt; }
#ProjTitle { font-size: 11pt; }
#PartName { font-weight: bold; }
QPushButton#Primary { background: #2f6fde; color: white; border-radius: 4px; padding: 6px 14px; font-weight: bold; }
QPushButton#Primary:disabled { background: #39455c; color: #8090a8; }
QGroupBox { font-weight: bold; border: 1px solid #3a4456; border-radius: 6px; margin-top: 10px; padding-top: 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
QProgressBar { border: 1px solid #3a4456; border-radius: 4px; text-align: center; height: 18px; }
QProgressBar::chunk { background: #2f6fde; border-radius: 3px; }
"""


def _dark_palette(app):
    app.setStyle("Fusion")
    p = QPalette()
    p.setColor(QPalette.Window, QColor(24, 28, 36))
    p.setColor(QPalette.WindowText, QColor(225, 230, 240))
    p.setColor(QPalette.Base, QColor(17, 20, 26))
    p.setColor(QPalette.AlternateBase, QColor(30, 35, 45))
    p.setColor(QPalette.ToolTipBase, QColor(40, 46, 58))
    p.setColor(QPalette.ToolTipText, QColor(230, 230, 230))
    p.setColor(QPalette.Text, QColor(225, 230, 240))
    p.setColor(QPalette.Button, QColor(38, 44, 56))
    p.setColor(QPalette.ButtonText, QColor(225, 230, 240))
    p.setColor(QPalette.Highlight, QColor(47, 111, 222))
    p.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    p.setColor(QPalette.Disabled, QPalette.Text, QColor(110, 118, 130))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(110, 118, 130))
    app.setPalette(p)
    app.setStyleSheet(STYLE)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    _dark_palette(app)
    w = MainWindow()
    w.show()
    try:
        import pyi_splash  # only present inside the PyInstaller exe
        pyi_splash.close()
    except Exception:
        pass
    args = [a for a in sys.argv[1:] if os.path.exists(a)]
    if args:
        w.add_paths(args)
    sys.exit(app.exec())
