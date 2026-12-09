"""Terminal-safety helpers for printing untrusted model/tool text."""

from __future__ import annotations

import re

# One pass over every escape/control construct; _keep() decides what survives.
_ESCAPE_RE = re.compile(
    r"""
      (?P<string>                                  # OSC / DCS / SOS / PM / APC string commands
          (?:\x1b[\]PX^_]|[\x90\x98\x9d\x9e\x9f])
          .*?
          (?:\x07|\x1b\\|\x9c|\Z)                  # terminated by BEL, ST, or end of text
      )
    | (?P<csi>                                     # CSI: ESC [ or 8-bit CSI
          (?:\x1b\[|\x9b)
          [0-?]*[ -/]*[@-~]?
      )
    | (?P<esc>\x1b[ -/]*[0-~]?)                    # other ESC sequences (ESC c, ESC 7, charset, lone ESC)
    | (?P<ctrl>[\x00-\x08\x0b-\x1f\x7f-\x9f])      # remaining C0/C1 controls except \n and \t
    """,
    re.VERBOSE | re.DOTALL,
)
_SGR_RE = re.compile(r"(?:\x1b\[|\x9b)[0-9;:]*m")


def _keep(match: re.Match[str]) -> str:
    csi = match.group("csi")
    if csi is not None and _SGR_RE.fullmatch(csi):
        return "\x1b[" + csi[2:] if csi.startswith("\x1b") else "\x1b[" + csi[1:]
    return ""


def sanitize_terminal_text(text: str) -> str:
    """Strip dangerous terminal escape sequences from *text* while keeping normal text intact.

    Removes OSC (titles, hyperlinks, clipboard writes), DCS, SOS, PM, APC, every non-SGR CSI
    sequence (cursor movement, screen/line clears, mode changes), other ESC sequences, and
    control characters other than newline and tab (CRLF becomes LF; a lone CR is dropped).
    Plain SGR color/style sequences such as ``ESC[1;31m`` are kept.
    """
    if not text:
        return text or ""
    text = text.replace("\r\n", "\n")
    if not _ESCAPE_RE.search(text):
        return text
    return _ESCAPE_RE.sub(_keep, text)
