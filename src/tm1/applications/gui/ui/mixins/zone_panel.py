from __future__ import annotations

class ZonePanelMixin:

    def _zone_mode_changed(self, idx):
        from tm1.applications.gui.ui.widgets.zone_table import zone_mode_changed
        return zone_mode_changed(self, idx)

    def _zone_init_1d(self, n):
        from tm1.applications.gui.ui.widgets.zone_table import zone_init_1d
        return zone_init_1d(self, n)

    def _zone_add_row(self):
        from tm1.applications.gui.ui.widgets.zone_table import zone_add_row
        return zone_add_row(self)

    def _zone_remove_row(self):
        from tm1.applications.gui.ui.widgets.zone_table import zone_remove_row
        return zone_remove_row(self)

    def _zone_add_col(self):
        from tm1.applications.gui.ui.widgets.zone_table import zone_add_col
        return zone_add_col(self)

    def _zone_remove_col(self):
        from tm1.applications.gui.ui.widgets.zone_table import zone_remove_col
        return zone_remove_col(self)

    def _zone_axis(self):
        from tm1.applications.gui.ui.widgets.zone_table import zone_axis
        return zone_axis(self)
