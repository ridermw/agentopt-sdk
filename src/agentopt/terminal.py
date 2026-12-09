"""Terminal-safety helpers for printing untrusted model/tool text."""

from __future__ import annotations

import re

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


class TerminalSanitizer:
    """Filter one stream, retaining parser state but never buffering string commands."""

    def __init__(self) -> None:
        self._state = "text"
        self._sgr: str | None = ""

    def feed(self, text: str) -> str:
        if self._state == "text" and not _CONTROL.search(text):
            return text
        out = []
        for ch in text:
            state = self._state
            if state in ("string", "string_esc"):
                if ch in "\x07\x9c" or (state == "string_esc" and ch == "\\"):
                    self._state = "text"
                else:
                    self._state = "string_esc" if ch == "\x1b" else "string"
                continue
            if state == "esc" and ch in "]PX^_":
                self._state = "string"
                continue
            if (state == "esc" and ch == "[") or ch == "\x9b":
                self._state, self._sgr = "csi", ""
                continue
            if state in ("esc", "esc_intermediate"):
                if " " <= ch <= "/":
                    self._state = "esc_intermediate"
                    continue
                self._state = "text"
                if "0" <= ch <= "~":
                    continue
            if state == "csi":
                if " " <= ch <= "?":
                    # Only small, plain color/style parameters may reach the terminal.
                    if self._sgr is not None and len(self._sgr) < 128 and ch in "0123456789;:":
                        self._sgr += ch
                    else:
                        self._sgr = None
                    continue
                self._state = "text"
                if "@" <= ch <= "~":
                    if ch == "m" and self._sgr is not None:
                        out.append("\x1b[" + self._sgr + "m")
                    continue
            if ch == "\x1b":
                self._state = "esc"
            elif ch in "\x90\x98\x9d\x9e\x9f":
                self._state = "string"
            elif not _CONTROL.fullmatch(ch):
                out.append(ch)
        return "".join(out)


def sanitize_terminal_text(text: str) -> str:
    """Strip terminal commands and controls except SGR styles, newline, and tab."""
    return TerminalSanitizer().feed(text or "")
