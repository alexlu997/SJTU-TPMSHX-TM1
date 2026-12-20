import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

def get_app():
    from PySide6.QtWidgets import QApplication
    from tm1.applications.gui.controllers import main_thread_gc
    app = QApplication.instance() or QApplication(sys.argv)
    main_thread_gc.install(app)
    return app
