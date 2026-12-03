"""Theme checks: both color schemes exist and stay accessible, and the stylesheet stays theme-agnostic."""

import re
import tomllib

import pytest

from skillpath.config import ROOT_DIR
from skillpath.ui import theme

CONFIG = tomllib.loads((ROOT_DIR / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
THEMES = ("light", "dark")


def _luminance(hex_color: str) -> float:
    channels = [int(hex_color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_light_and_dark_themes_are_defined():
    for name in THEMES:
        assert {"primaryColor", "backgroundColor", "textColor"} <= set(CONFIG["theme"][name])
        assert "sidebar" in CONFIG["theme"][name]


@pytest.mark.parametrize("name", THEMES)
def test_body_text_contrast(name):
    t = CONFIG["theme"][name]
    assert contrast(t["textColor"], t["backgroundColor"]) >= 7  # WCAG AAA for body text


@pytest.mark.parametrize("name", THEMES)
def test_primary_button_text_contrast(name):
    # Streamlit renders primary buttons with white text; a light primary (e.g. #38BDF8) gives 2.1:1
    assert contrast("#FFFFFF", CONFIG["theme"][name]["primaryColor"]) >= 4.5


@pytest.mark.parametrize("name", THEMES)
def test_accent_and_links_are_visible_on_the_page(name):
    t = CONFIG["theme"][name]
    assert contrast("#0284C7", t["backgroundColor"]) >= 3       # stylesheet accent: UI components
    assert contrast(t["linkColor"], t["backgroundColor"]) >= 4.5


def test_stylesheet_colors_are_theme_safe():
    """Outside the (always dark) sidebar, the CSS may only use the shared accent; every other
    color must be derived from currentColor so it follows the active theme."""
    css = theme.CSS
    main, _, sidebar = css.partition("/* ---------- sidebar")
    assert set(c.upper() for c in re.findall(r"#[0-9A-Fa-f]{6}\b", main)) <= {"#0284C7"}
    assert "currentColor" in main


def test_collapsed_logo_is_readable_on_any_background():
    svg = theme.LOGO_COLLAPSED.read_text(encoding="utf-8")
    assert theme.LOGO_COLLAPSED.exists() and 'fill="#0F172A"' in svg  # navy pill behind the wordmark
