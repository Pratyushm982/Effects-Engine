"""Presets (shown in their own window, Phase 16): built-in and saved looks as a
grid of previews, with a search field and category pills. The previews show
the same sample picture (ui/resources/preview.jpg) so looks are easy to
compare; they render on a background thread, one at a time and only while
the window is shown, so the main preview stays responsive. Click a preset to
apply it (one undo step).

Buttons: Save current… (to the user's presets), Import… / Export… (.json
preset files) and Delete (saved presets only)."""
from __future__ import annotations

import threading
from pathlib import Path

from functools import lru_cache

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QListView, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QToolButton, QVBoxLayout, QWidget)

import engine

from ..stack_model import StackModel
from ..variations import small_copy, to_pixmap

ICON = 148
PREVIEW = Path(__file__).resolve().parents[1] / "resources" / "preview.jpg"


@lru_cache(maxsize=1)
def preview_image():
    """The sample picture every preset and effect preview is shown on."""
    try:
        return engine.load_image(PREVIEW)[..., :3]
    except Exception:          # missing file: a generated picture
        from engine.core.contract import sample_image
        return sample_image(240, 240)[..., :3]
PRESET_FILTER = "Effects Engine preset (*.json);;All files (*)"
ROLE_ID = Qt.UserRole


class PresetsTab(QWidget):
    applied = Signal(str)          # preset id
    _thumb_ready = Signal(int, str, object)   # generation, preset id, uint8 image

    def __init__(self, model: StackModel, parent=None):
        super().__init__(parent)
        self.model = model
        self.thumb = None
        self.thumb_scale = 1.0
        self._queue: list[str] = []            # preset ids still to preview
        self._gen = 0                          # bumped when the picture or list changes
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._shown = False
        self._thumb_ready.connect(self._set_icon)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        top = QHBoxLayout()
        top.setSpacing(6)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search presets")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _t: self._filter())
        top.addWidget(self.search, 1)
        lay.addLayout(top)
        self.pills_row = QHBoxLayout()
        self.pills_row.setSpacing(6)
        self.pills = QButtonGroup(self)
        self.pills.setExclusive(True)
        self.pills.idClicked.connect(lambda _i: self._filter())
        lay.addLayout(self.pills_row)
        blank = QPixmap(ICON, ICON)
        blank.fill(QColor(0, 0, 0, 0))
        self._blank = QIcon(blank)
        self.rendered: set[str] = set()       # presets whose preview is shown
        self.list = QListWidget()
        self.list.setObjectName("presetList")
        self.list.setViewMode(QListView.IconMode)
        self.list.setIconSize(QSize(ICON, ICON))
        self.list.setGridSize(QSize(ICON + 24, ICON + 48))
        self.list.setResizeMode(QListView.Adjust)
        self.list.setMovement(QListView.Static)
        self.list.setWordWrap(True)
        self.list.setSpacing(4)
        self.list.itemClicked.connect(self._clicked)
        self.list.currentItemChanged.connect(lambda *_: self._update_buttons())
        lay.addWidget(self.list, 1)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addStretch(1)      # the "click to apply" note is in the window's footer
        self.save_button = self._button("Save current…", "Save the current stack as a preset",
                                        self.save_current, row)
        self.import_button = self._button("Import…", "Add a preset file to your presets",
                                          self.import_dialog, row)
        self.export_button = self._button("Export…", "Save the selected preset as a file",
                                          self.export_dialog, row)
        self.delete_button = self._button("Delete", "Delete the selected saved preset",
                                          self.delete_selected, row)
        lay.addLayout(row)
        self.reload()
        self.set_thumbnail(preview_image())

    def _button(self, text, tip, slot, row):
        b = QToolButton()
        b.setObjectName("smallButton")
        b.setText(text)
        b.setToolTip(tip)
        b.clicked.connect(slot)
        row.addWidget(b)
        return b

    # -- list -------------------------------------------------------------------
    def reload(self, select: str | None = None) -> None:
        self.list.clear()
        items = sorted(engine.list_presets(), key=lambda p: (not p["builtin"], p["category"]))
        cats = []
        for p in items:
            head = p["category"] if p["builtin"] else "Saved"
            if head not in cats:
                cats.append(head)
            it = QListWidgetItem(p["name"])
            it.setData(ROLE_ID, p["id"])
            it.setData(ROLE_ID + 1, head)
            it.setData(ROLE_ID + 2, " ".join([p["name"], head, p.get("description") or "",
                                              *p.get("tags", [])]).lower())
            it.setIcon(self._blank)
            it.setSizeHint(QSize(ICON + 16, ICON + 40))
            tip = p.get("description") or ""
            if p.get("tags"):
                tip += ("\n" if tip else "") + "Tags: " + ", ".join(p["tags"])
            it.setToolTip(tip)
            self.list.addItem(it)
            if p["id"] == select:
                self.list.setCurrentItem(it)
        self._make_pills(cats)
        self._filter()
        self._queue_thumbnails()
        self._update_buttons()

    def _make_pills(self, cats: list[str]) -> None:
        current = self.pills.checkedButton().text() if self.pills.checkedButton() else "All"
        for b in self.pills.buttons():
            self.pills.removeButton(b)
            b.deleteLater()
        while self.pills_row.count():
            self.pills_row.takeAt(0)
        for i, name in enumerate(["All"] + cats):
            b = QPushButton(name)
            b.setObjectName("segment")
            b.setCheckable(True)
            b.setChecked(name == current)
            self.pills.addButton(b, i)
            self.pills_row.addWidget(b)
        if self.pills.checkedButton() is None:
            self.pills.button(0).setChecked(True)
        self.pills_row.addStretch(1)

    def _filter(self) -> None:
        b = self.pills.checkedButton()
        cat = b.text() if b is not None else "All"
        words = self.search.text().lower().split()
        for it in self.items():
            show = (cat == "All" or it.data(ROLE_ID + 1) == cat) and \
                all(w in it.data(ROLE_ID + 2) for w in words)
            it.setHidden(not show)

    def items(self) -> list[QListWidgetItem]:
        return [self.list.item(i) for i in range(self.list.count())
                if self.list.item(i).data(ROLE_ID)]

    def selected_id(self) -> str | None:
        it = self.list.currentItem()
        return it.data(ROLE_ID) if it is not None else None

    def _update_buttons(self):
        pid = self.selected_id()
        self.export_button.setEnabled(pid is not None)
        self.delete_button.setEnabled(bool(pid) and pid.startswith("user."))

    # -- thumbnails (background thread, only while the tab is shown) ---------------------
    def set_thumbnail(self, img) -> None:
        """The current picture (any size); presets are previewed on a small copy."""
        if img is None:
            self.thumb = None
        else:
            self.thumb, self.thumb_scale = small_copy(img[..., :3], ICON * 2)
        self._queue_thumbnails()

    def _queue_thumbnails(self):
        with self._lock:
            self._gen += 1
            self._queue = [it.data(ROLE_ID) for it in self.items()] if self.thumb is not None else []
        if self.thumb is None:
            for it in self.items():
                it.setIcon(QIcon())
        self._start_worker()

    def showEvent(self, e):
        self._shown = True
        self._start_worker()
        super().showEvent(e)

    def hideEvent(self, e):
        self._shown = False        # the worker stops after its current preview
        super().hideEvent(e)

    def _start_worker(self):
        if not self._shown or (self._worker is not None and self._worker.is_alive()):
            return
        with self._lock:
            if not self._queue:
                return
        self._worker = threading.Thread(target=self._work, name="preset-thumbnails",
                                        daemon=True)
        self._worker.start()

    def _next_job(self):
        with self._lock:
            if not self._shown or not self._queue or self.thumb is None:
                return None
            return self._gen, self._queue.pop(0), self.thumb, self.thumb_scale

    @staticmethod
    def _render(pid, thumb, scale):
        try:
            return engine.render(thumb, engine.preset_settings(pid), scale=scale)
        except Exception:   # a preview only; the preset itself may still apply
            return None

    def _work(self):
        while (job := self._next_job()) is not None:
            gen, pid, thumb, scale = job
            img = self._render(pid, thumb, scale)
            try:
                self._thumb_ready.emit(gen, pid, img)
            except RuntimeError:      # the tab was deleted
                return

    def _set_icon(self, gen, pid, img):
        if gen != self._gen or img is None:
            return
        for it in self.items():
            if it.data(ROLE_ID) == pid:
                self.rendered.add(pid)
                pm = to_pixmap(img).scaled(ICON, ICON, Qt.KeepAspectRatioByExpanding,
                                           Qt.SmoothTransformation)
                pm = pm.copy((pm.width() - ICON) // 2, (pm.height() - ICON) // 2, ICON, ICON)
                it.setIcon(QIcon(pm))

    def thumbnails_pending(self) -> int:
        with self._lock:
            return len(self._queue)

    def finish_thumbnails(self) -> None:
        """Render every pending preview now, on this thread (tests)."""
        w = self._worker
        if w is not None:
            shown, self._shown = self._shown, False
            w.join()
            self._shown = shown
        from PySide6.QtCore import QCoreApplication
        QCoreApplication.processEvents()          # deliver finished previews
        while True:
            with self._lock:
                if not self._queue or self.thumb is None:
                    break
                gen, pid = self._gen, self._queue.pop(0)
            self._set_icon(gen, pid, self._render(pid, self.thumb, self.thumb_scale))

    # -- actions ------------------------------------------------------------------
    def _clicked(self, item):
        pid = item.data(ROLE_ID)
        if pid:
            self.apply(pid)

    def apply(self, preset_id: str) -> bool:
        try:
            settings = engine.preset_settings(preset_id)
        except engine.PresetError as e:
            QMessageBox.warning(self, "Could not apply preset", str(e))
            return False
        self.model.set_settings(settings)
        self.applied.emit(preset_id)
        return True

    def save_current(self, name: str | None = None) -> str | None:
        if name is None:
            name, ok = QInputDialog.getText(self, "Save preset", "Preset name:")
            if not ok:
                return None
        name = (name or "").strip()
        if not name:
            return None
        existing = {p["name"].lower() for p in engine.list_presets() if not p["builtin"]}
        if name.lower() in existing and self.isVisible():
            if QMessageBox.question(self, "Replace preset",
                                    f"A saved preset called “{name}” exists. Replace it?") \
                    != QMessageBox.Yes:
                return None
        pid = engine.save_preset(name, self.model.snapshot())
        self.reload(select=pid)
        return pid

    def import_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import preset", "", PRESET_FILTER)
        if path:
            self.import_file(path)

    def import_file(self, path) -> str | None:
        try:
            pid = engine.import_preset(path)
        except engine.PresetError as e:
            QMessageBox.warning(self, "Could not import preset", str(e))
            return None
        self.reload(select=pid)
        return pid

    def export_dialog(self):
        pid = self.selected_id()
        if not pid:
            return
        name = engine.get_preset(pid)["name"]
        path, _ = QFileDialog.getSaveFileName(self, "Export preset",
                                              str(Path.home() / f"{name}.json"), PRESET_FILTER)
        if path:
            try:
                engine.export_preset(pid, path)
            except (OSError, engine.PresetError) as e:
                QMessageBox.warning(self, "Could not export preset", str(e))

    def delete_selected(self):
        pid = self.selected_id()
        if not pid or not pid.startswith("user."):
            return
        name = engine.get_preset(pid)["name"]
        if QMessageBox.question(self, "Delete preset",
                                f"Delete your saved preset “{name}”? This cannot be undone.") \
                != QMessageBox.Yes:
            return
        engine.delete_preset(pid)
        self.reload()
