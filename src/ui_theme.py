"""Shared look of the two Streamlit apps (public_app.py and app.py).

Colors of the native widgets and the body font (IBM Plex Sans Arabic, which covers Arabic and
Latin) are set in .streamlit/config.toml. This module holds what the custom HTML of both apps
needs: the color tokens, the display fonts used for titles, and a small icon set.

Icons come from Lucide (ISC license). st.html sanitizes inline SVG away, so each icon is a CSS
mask (an SVG data URI) painted with the current text color: <span class="lx-ic lx-i-scale">.
"""
from urllib.parse import quote

FONTS_IMPORT = ("@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;"
                "9..144,600&family=Amiri:wght@400;700&display=swap');")

TOKENS_CSS = """
:root{
  --lx-bg:#F4F1EA; --lx-card:#FFFFFF; --lx-soft:#FAF7F1; --lx-ink:#1A1814; --lx-ink2:#4E483F;
  --lx-muted:#6F685C; --lx-line:#E6E0D4; --lx-line2:#D8CFBE; --lx-gold:#B08D4F; --lx-gold-ink:#8A6A2E;
  --lx-gold-soft:#F4ECDC; --lx-gold-light:#E6CF9C; --lx-green:#2F6B4F; --lx-green-soft:#E5F0E9;
  --lx-green-line:#CFE3D6; --lx-amber:#8A5A00; --lx-amber-soft:#FBF0DA; --lx-slate:#3D4A5C; --lx-slate-soft:#E9EDF2;
  --lx-navy:#1F4E79; --lx-navy-2:#183F63; --lx-navy-3:#2A6093; --lx-navy-soft:#E8EFF7;
  --lx-on-navy:#F4F8FC; --lx-on-navy-2:#C3D3E4;
  --lx-shadow:0 1px 2px rgba(26,24,20,.05),0 12px 30px -18px rgba(26,24,20,.28);
  --lx-serif:'Fraunces',Georgia,'Times New Roman',serif;
  --lx-ar-serif:'Amiri','Times New Roman',serif;
}
"""

ICONS = {
    "scale": '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/>'
             '<path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>',
    "lock": '<rect width="18" height="11" x="3" y="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "book": '<path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13'
            'a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 '
              '6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "langs": '<path d="m5 8 6 6"/><path d="m4 14 6-6 2-3"/><path d="M2 5h12"/><path d="M7 2h1"/>'
             '<path d="m22 22-5-10-5 10"/><path d="M14 18h6"/>',
    "bulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/>'
            '<path d="M9 18h6"/><path d="M10 22h4"/>',
    "user": '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
             '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "chat": '<path d="M14 9a2 2 0 0 1-2 2H6l-4 4V4a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2z"/>'
            '<path d="M18 9h2a2 2 0 0 1 2 2v11l-4-4h-6a2 2 0 0 1-2-2v-1"/>',
    "flow": '<rect width="8" height="8" x="3" y="3" rx="2"/><path d="M7 11v4a2 2 0 0 0 2 2h4"/>'
            '<rect width="8" height="8" x="13" y="13" rx="2"/>',
    "chart": '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "flask": '<path d="M14 2v6a2 2 0 0 0 .245.96l5.51 10.08A2 2 0 0 1 18 22H6a2 2 0 0 1-1.755-2.96l5.51-10.08A2 2 0 0 0 10 8V2"/>'
             '<path d="M6.453 15h11.094"/><path d="M8.5 2h7"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
    "history": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
}


def icon_css() -> str:
    """CSS rules for every icon: .lx-ic (base) and .lx-i-<name> (the mask)."""
    rules = [".lx-ic{display:inline-block;flex:none;vertical-align:-.15em;background-color:currentColor;"
             "-webkit-mask-repeat:no-repeat;mask-repeat:no-repeat;-webkit-mask-position:center;mask-position:center;"
             "-webkit-mask-size:contain;mask-size:contain;}"]
    for name, body in ICONS.items():
        svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' "
               "stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>"
               + body.replace('"', "'") + "</svg>")
        url = f'url("data:image/svg+xml,{quote(svg)}")'
        rules.append(f".lx-i-{name}{{-webkit-mask-image:{url};mask-image:{url};}}")
    return "\n".join(rules)


def icon(name: str, size: int = 18) -> str:
    """An inline icon (HTML) in the current text color."""
    return (f'<span class="lx-ic lx-i-{name}" style="width:{size}px;height:{size}px" '
            f'aria-hidden="true"></span>')


def style_block(app_css: str) -> str:
    """One <style> element with the fonts, the tokens, the icons and the app's own rules."""
    return "<style>\n" + FONTS_IMPORT + "\n" + TOKENS_CSS + "\n" + icon_css() + "\n" + app_css + "\n</style>"
