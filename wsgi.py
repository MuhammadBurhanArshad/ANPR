"""WSGI entry point for Alwaysdata / production servers."""

from pathlib import Path
import site
import sys

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

for site_packages in (BASE_DIR / "venv" / "lib").glob("python*/site-packages"):
    site.addsitedir(str(site_packages))

from app import app as application  # noqa: E402
