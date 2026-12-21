import pytest
from pathlib import Path
from streamlit.testing.v1 import AppTest

VIEWS = Path(__file__).resolve().parents[1] / "app" / "views"


@pytest.mark.parametrize("page", ["overview", "explorer", "predict", "batch", "segments", "models", "bonus", "help"])
def test_page_renders_without_exception(page):
    at = AppTest.from_file(str(VIEWS / f"{page}.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
