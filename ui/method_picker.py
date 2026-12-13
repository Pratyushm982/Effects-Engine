"""The effect picker at the top of every layer card: a dropdown of every dither
and effect, grouped by family, that shows the current one as "● Name  Family"
(the family is left out when it is the same word as the name). On a layer card,
whose folder tab already names the effect, it shows just "● Family". Everything comes from the engine's registry, so a
new effect or family appears here without UI changes."""
from __future__ import annotations

from PySide6.QtCore import QRect, QRectF, QSize, Qt
from PySide6.QtGui import QFont, QPainter, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (QComboBox, QStyle, QStyledItemDelegate, QStyleOptionComboBox,
                               QStylePainter)

from . import theme

NONE_LABEL = "None (original)"
ROLE_ID, ROLE_SUMMARY, ROLE_HEADER, ROLE_CATEGORY = (Qt.UserRole, Qt.UserRole + 1,
                                                     Qt.UserRole + 2, Qt.UserRole + 3)


def method_model(effects: list[dict], with_none: bool = False, parent=None) -> QStandardItemModel:
    """Rows for `effects` (engine.list_effects() order), a header row per family."""
    m = QStandardItemModel(parent)
    if with_none:
        none = QStandardItem(NONE_LABEL)
        none.setData(None, ROLE_ID)
        none.setData("No effect: the picture as it is", ROLE_SUMMARY)
        m.appendRow(none)
    current = None
    for e in effects:
        if e["category"] != current:
            current = e["category"]
            h = QStandardItem(current.upper())
            h.setFlags(Qt.NoItemFlags)
            h.setData(True, ROLE_HEADER)
            h.setData(current, ROLE_CATEGORY)
            m.appendRow(h)
        it = QStandardItem(e["label"])
        it.setData(e["id"], ROLE_ID)
        it.setData(e.get("summary") or "", ROLE_SUMMARY)
        it.setData(e["category"], ROLE_CATEGORY)
        if e.get("help"):
            it.setToolTip(e["help"])
        m.appendRow(it)
    return m


class MethodDelegate(QStyledItemDelegate):
    """Two-line rows (name and a one-line summary) under family headers with
    the family's colour dot."""

    def sizeHint(self, option, index):
        if index.data(ROLE_HEADER):
            return QSize(option.rect.width(), 28)
        return QSize(option.rect.width(), 40 if index.data(ROLE_SUMMARY) else 30)

    def paint(self, p, option, index):
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        r = option.rect
        if index.data(ROLE_HEADER):
            f = QFont(option.font)
            f.setWeight(QFont.DemiBold)
            f.setPointSizeF(f.pointSizeF() * 0.8)
            f.setLetterSpacing(QFont.AbsoluteSpacing, 0.8)
            p.setFont(f)
            p.setPen(Qt.NoPen)
            p.setBrush(theme.family_color(index.data(ROLE_CATEGORY)))
            p.drawEllipse(QRectF(r.left() + 9, r.center().y() - 3.5, 7, 7))
            p.setPen(theme.color("muted"))
            p.drawText(r.adjusted(24, 0, -4, 0), Qt.AlignVCenter | Qt.AlignLeft,
                       index.data(Qt.DisplayRole))
            p.restore()
            return
        if option.state & (QStyle.State_Selected | QStyle.State_MouseOver):
            p.setPen(Qt.NoPen)
            p.setBrush(theme.color("line2"))
            p.drawRoundedRect(QRectF(r).adjusted(2, 1, -2, -1), 6, 6)
        name, summary = index.data(Qt.DisplayRole), index.data(ROLE_SUMMARY)
        p.setFont(option.font)
        p.setPen(theme.color("text"))
        if summary:
            p.drawText(QRect(r.left() + 24, r.top() + 3, r.width() - 28, 18),
                       Qt.AlignVCenter | Qt.AlignLeft, name)
            f2 = QFont(option.font)
            f2.setPointSizeF(f2.pointSizeF() * 0.85)
            p.setFont(f2)
            p.setPen(theme.color("muted"))
            text = p.fontMetrics().elidedText(summary, Qt.ElideRight, r.width() - 30)
            p.drawText(QRect(r.left() + 24, r.top() + 20, r.width() - 28, 16),
                       Qt.AlignVCenter | Qt.AlignLeft, text)
        else:
            p.drawText(r.adjusted(24, 0, -4, 0), Qt.AlignVCenter | Qt.AlignLeft, name)
        p.restore()


class MethodCombo(QComboBox):
    """The picker; paints its closed state as "● Name  Family", or just "● Family"
    with `show_name` off (a layer card, whose folder tab already names the effect)."""

    def __init__(self, model: QStandardItemModel, parent=None, show_name: bool = True):
        super().__init__(parent)
        self.show_name = show_name
        self.setObjectName("methodPicker")
        self.setModel(model)
        self.setItemDelegate(MethodDelegate(self))
        self.setMaxVisibleItems(18)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(10)
        self.view().setMinimumWidth(300)

    def rows(self) -> list[int]:
        m = self.model()
        return [i for i in range(m.rowCount()) if m.item(i).isEnabled()]

    def index_of(self, effect_id) -> int:
        m = self.model()
        for i in self.rows():
            if m.item(i).data(ROLE_ID) == effect_id:
                return i
        return -1

    def family_rows(self, row: int | None = None) -> list[int]:
        """Rows of the current (or `row`'s) family."""
        m = self.model()
        row = self.currentIndex() if row is None else row
        if row < 0:
            return []
        cat = m.item(row).data(ROLE_CATEGORY)
        return [i for i in self.rows() if m.item(i).data(ROLE_CATEGORY) == cat]

    def step(self, delta: int) -> None:
        """Previous / next effect of the same family (wraps around)."""
        rows = self.family_rows()
        if not rows:
            return
        cur = rows.index(self.currentIndex()) if self.currentIndex() in rows else 0
        self.setCurrentIndex(rows[(cur + delta) % len(rows)])

    def paintEvent(self, _e):
        p = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        opt.currentText = ""
        p.drawComplexControl(QStyle.CC_ComboBox, opt)
        i = self.currentIndex()
        if i < 0:
            return
        item = self.model().item(i)
        r = self.style().subControlRect(QStyle.CC_ComboBox, opt, QStyle.SC_ComboBoxEditField,
                                        self)
        p.setRenderHint(QPainter.Antialiasing)
        cat = item.data(ROLE_CATEGORY)
        x = r.left() + 2
        if cat:
            p.setPen(Qt.NoPen)
            p.setBrush(theme.family_color(cat))
            p.drawEllipse(QRectF(x, r.center().y() - 4, 8, 8))
            x += 16
        f = QFont(self.font())
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        p.setPen(theme.color("text"))
        name = item.data(Qt.DisplayRole)
        if not self.show_name and cat:
            name = cat
        fm = p.fontMetrics()
        p.drawText(QRect(x, r.top(), r.right() - x, r.height()), Qt.AlignVCenter, name)
        x += fm.horizontalAdvance(name) + 8
        if cat and cat != name and self.show_name:
            extra = cat
            p.setFont(self.font())
            p.setPen(theme.color("muted"))
            extra = p.fontMetrics().elidedText(extra, Qt.ElideRight, max(0, r.right() - x))
            p.drawText(QRect(x, r.top(), r.right() - x, r.height()), Qt.AlignVCenter, extra)
