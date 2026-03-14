import sys

from PySide6.QtWidgets import QApplication

from .ui import LaserScannerWindow


def main() -> int:
    app = QApplication(sys.argv)
    window = LaserScannerWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
