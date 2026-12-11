# Design System (`hammer` GitHub Pages)

## Visual World

**Playful Engineering Lab Notebook (Design A, Freehand-Kin):** squared warm vellum graph paper, expressive hand-drawn ink headings with copper marker highlights, bespoke transparent ink comic panels (cramped 20-tool robot cage vs. copper-hammer breakout), crisp editorial serif prose, and hatched/stippled non-color-encoded shootout charts.

## Palette & Contrast

| Token | Value | Role |
|---|---|---|
| `--paper` | `#faf9f5` | Squared lab-notebook ground |
| `--grid` | `#dfe8f3` | 26px pale-blue graph paper lines |
| `--sheet` | `#ffffff` | Notebook plates, code frames, and sketched cards |
| `--sheet-tint` | `#f4f2eb` | Secondary controls, bar tracks, and recessed inserts |
| `--ink` | `#181b20` | Primary charcoal ink (> 15:1 on `--paper` and `--sheet`) |
| `--ink-muted` | `#4b5563` | Secondary ink (> 6.8:1 on `--paper` and `--sheet`) |
| `--copper` | `#ea580c` | Brand mark, comic highlights, hand-drawn oval, bar fills, focus rings |
| `--copper-text` | `#b84209` | Accessible links, copper tape pills, and primary CTA fill (> 5.4:1 with white and paper) |
| `--copper-soft` | `#fff3eb` | Highlighted summary banner and sandbox child zone tint |
| `--hl` | `#fde68a` | Text `::selection` highlighter wash |
| `--rule` / `--rule-strong` | `#cbd4df` / `#181b20` | Hairlines and 1.5px-2px notebook ink dividers |

## Typography

- **Hand-drawn notebook display (`--font-hand`):** `Caveat` (600, 700) for hero `h1`, section `h2`, comic headings, margin callouts, and `<- copy` notes.
- **UI controls & plate headings (`--font-ui`):** `Bricolage Grotesque` (600, 700, 800) for nav, buttons, segmented controls, and tabs.
- **Editorial prose (`--font-body`):** `Source Serif 4` (400, 500, 600), 18px desktop / 16.5px mobile, 1.62 line-height, 60ch to 68ch reading clearings.
- **Code & measurements (`--font-mono`):** `JetBrains Mono` (400, 500, 600) strictly for CLI commands, JSON snippets, and tabular numeric readouts (`font-variant-numeric: tabular-nums`).

## Assets & Provenance

- `site/assets/hammer-logo*.svg`, `hammer-logo.png`, `favicon.ico`: copied verbatim from `docs/assets/`.
- `site/assets/comic-cage.webp` (745x713, RGBA transparent WebP): bespoke hand-drawn charcoal ink plate generated via `mockui render` (`gpt-image-2.5-flare`, `background=transparent`) and alpha-cropped to sit seamlessly over squared graph paper.
- `site/assets/comic-hammer.webp` (669x760, RGBA transparent WebP): bespoke hand-drawn charcoal ink + copper `#EA580C` breakout plate generated via `mockui render` (`gpt-image-2.5-flare`, `background=transparent`) and alpha-cropped.

## Data Encoding, Accessibility & Browser Surfaces

- **Non-color-encoded comparison patterns:** `hammer` uses solid `--copper` (`#ea580c`), `copilot` CLI uses 45-degree diagonal hatch (`#475569`), and `opencode` uses 1:1 circular stipple dots (`#64748b`), animated via GPU-composited `clip-path: inset(...)` with zero pattern distortion.
- **ARIA & keyboard:** WAI-ARIA tablists (`role="tablist"`, `role="tab"`, `role="tabpanel"`, `aria-controls`, `aria-labelledby`, Left/Right/Home/End keyboard navigation), `role="region"` on live shootout bars, full WCAG AA contrast on toggled-off channel buttons (dashed border + full-contrast muted text).
- **Browser surfaces:** custom `::selection` (`#fde68a`), 2px copper `:focus-visible` rings, custom scrollbars, `text-underline-offset`, and `prefers-reduced-motion` support.
