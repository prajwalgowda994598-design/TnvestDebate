# InvestDebate Frontend Redesign — Visual/Layout Pass

## Current State Analysis
The existing codebase already has a dark theme (`--bg: #0d0f14`) and a decent token system. The structure is sound but needs institutional polish: more "equity research terminal" and less "consumer app."

---

## Design Direction Changes

### 1. Color Palette — Refined Institutional Dark
| Token | Old | New | Purpose |
|-------|-----|-----|---------|
| `--bg` | `#0d0f14` | `#0a0c10` | Near-black charcoal, not pure black |
| `--surface` | `#13161e` | `#111419` | Slightly elevated panels |
| `--surface2` | `#1a1e28` | `#161a21` | Inputs, dropdowns |
| `--border` | `#272b38` | `#222730` | Subtle dividers |
| `--border2` | `#313646` | `#2d3340` | Hover/focus borders |
| `--text` | `#e8eaf0` | `#e4e6eb` | Primary text |
| `--muted` | `#7c8294` | `#8b919e` | Secondary text |
| `--muted2` | `#555a6e` | `#5e6574` | Placeholders, disabled |
| `--accent` | `#4f8ef7` | `#3b82f6` | Single action blue (sharper, less purple) |
| `--accent-d` | `#3a6fd4` | `#2563eb` | Accent hover |
| `--green` | `#22c55e` | `#16a34a` | Buy/positive — deeper, less neon |
| `--amber` | `#fbbf24` | `#f59e0b` | Hold/neutral — warmer |
| `--red` | `#f87171` | `#ef4444` | Avoid/negative — cleaner red |
| `--purple` | `#a78bfa` | `#a855f7` | Judge/confidence only |

**Accent usage rule**: Only on primary CTAs (Analyse button), active nav, and focus rings. Never on decorative elements.

---

### 2. Typography System
```
UI Text (labels, buttons, body):      Inter / system-ui sans-serif
Data/Financial (prices, scores, IDs): "JetBrains Mono", "SF Mono", monospace
Verdict Badge:                        Inter Bold, tracking-wide
Agent Role Labels:                    Inter Medium, 11px, uppercase, tracking-wide
```

Load JetBrains Mono via `@import` (no local files needed).

---

### 3. Verdict Card — Research Report Layout
**Before**: Simple card with badge + two-column points + sub-score pills
**After**:
```
┌─────────────────────────────────────────────────────────────┐
│ VERDICT                                    BUY ▼            │  ← verdict tag (semantic border)
├─────────────────────────────────────────────────────────────┤
│  ████████████████████  78/100   ┌─────────────────────┐    │  ← radial gauge + score
│  CONFIDENCE                    │ Evidence: 82%       │    │
│  What pulled it up:            │ Recency:   71%      │    │  ← labeled progress bars
│  Strong fundamentals,          │ Fact-check: 94%     │    │
│  clean fact-check pass.        │ Agreement: 68%      │    │
│                                └─────────────────────┘    │
├─────────────────────────────────────────────────────────────┤
│  AAPL                                                       │  ← large ticker, mono
├─────────────────────────────────────────────────────────────┤
│  Reasoning: "The company's widening moat in services..."   │
├──────────────────┬──────────────────────────────────────────┤
│  BULL CASE  ▲    │  BEAR CASE  ▼                            │
│  • Revenue +12%  │  • China exposure 18%                    │
│  • Services 28%  │  • Valuation 32x PE                      │
│  • Buyback $90B  │  • Growth decelerating                   │
├──────────────────┴──────────────────────────────────────────┤
│  KEY RISKS  ⚠                                               │
│  • Regulatory headwinds in EU/China                         │
│  • iPhone replacement cycle elongation                      │
└─────────────────────────────────────────────────────────────┘
```

**Key changes**:
- Radial/gauge chart for confidence (SVG, ~80px diameter)
- One-line "what pulled it up/down" explanation prominent
- Monospace ticker, tabular numerals for all scores
- Bull/Bear as structured columns with mono numerals
- Sub-scores as compact horizontal bar row (not pills)

---

### 4. Confidence Breakdown — Radial Gauge + Bars
**Before**: Large number + horizontal bars
**After**:
- **Primary**: SVG radial gauge (stroke-dasharray animation on load)
- **Secondary**: 5 labeled horizontal bars with % labels right-aligned (mono)
- **Tertiary**: "What pulled it up/down" single-line explanation

Gauge color = verdict semantic (green/amber/red), not accent blue.

---

### 5. Live Transcript / Debate Feed — Research Report Style
**Before**: Simple rows with agent tag + summary
**After**:
```
┌────────────────────────────────────────────────────────────────┐
│ LIVE DEBATE TRANSCRIPT                              12 events  │
├────────────────────────────────────────────────────────────────┤
│ FUNDAMENTALS ANALYST                    14:32:05              │
│   Revenue grew 12% YoY to $391.0B. Operating margin           │
│   expanded 140bps to 31.4%. [E1][E3][E7]                      │
│                                                                │
│   ┌─ E1: 10-K FY2024, p.42 ─────────────────────────────┐    │  ← expanded evidence
│   │ "Net sales increased 12% driven by Services..."     │    │
│   └─────────────────────────────────────────────────────┘    │
│                                                                │
│ OPTIMIST                              14:32:18              │
│   Services margin now 74% — highest in 5 years.              │
│   Install base 2.2B devices → recurring revenue runway. [E3] │
│                                                                │
│ SKEPTIC                               14:32:31              │
│   iPhone revenue flat. China sales -8% YoY. [E5][E9]         │
│                                                                │
│ JUDGE                                 14:32:44              │
│   Verdict: BUY (78/100). Bull case supported by              │
│   fundamentals; bear risks acknowledged but priced in.        │
└────────────────────────────────────────────────────────────────┘
```

**Evidence Chips**:
- Render `[E12]` as inline clickable chips (small, rounded, mono font)
- Click → expands inline below that agent's entry with full evidence text
- Hover → tooltip with source preview
- Color: subtle accent border, surface2 bg

**Agent Role Labels**:
- Fixed width (160px), right-aligned, mono 11px, uppercase, tracking-wide
- Color-coded by role (analyst=blue, optimist=green, skeptic=red, judge=purple, fact-check=amber, retry=red)

---

### 6. Ticker Input — Terminal Style
**Before**: Rounded input + blue button
**After**:
```
┌──────────────────────────────────────────────┐
│  > AAPL                          [ANALYSE]   │  ← single-line terminal
└──────────────────────────────────────────────┘
```
- Single combined input row, no separate button visual
- Monospace font throughout
- Prompt character `>` as pseudo-element
- Button styled as terminal command `[ANALYSE]`
- Focus: accent border + subtle glow

---

### 7. Partial Debate Banner — Terminal Alert
**Before**: Yellow-bordered card with "⚠ Partial Debate" title
**After**:
```
┌─[DEGRADED]───────────────────────────────────────────────────┐
│  PARTIAL DEBATE: OPTIMIST, SKEPTIC failed                    │
│  Verdict reflects 3/5 agents. Confidence adjusted −15pts.    │
└──────────────────────────────────────────────────────────────┘
```
- Terminal banner: `─[LABEL]────` top border
- Amber text on dark surface
- Mono font for agent names
- No rounded corners — sharp, technical

---

### 8. Run-Failed Card — Terminal Error
Similar terminal aesthetic, red accent.

---

### 9. Auth Screen — Minimal Institutional
- Remove landing steps marketing copy
- Centered card, subtle grid background (already there)
- Logo + product name only
- Forms: terminal-style inputs (mono placeholder)

---

### 10. Top Nav — Cleaner
- Reduce height to 48px
- User chip: mono email, no pill background
- Sign out: text button, no border

---

### 11. Spacing & Layout Rhythm
- Base unit: 8px
- Card padding: 24px (was 22px)
- Gap between cards: 16px
- Section margins: 32px
- Max content width: 960px (unchanged)

---

### 12. Animations — Restrained
- Gauge stroke draw on mount (800ms ease-out)
- Bar fills stagger (100ms delay each)
- Transcript new entries: slide up + fade (200ms)
- Evidence expand: height auto + fade (150ms)
- No hover transforms on cards

---

## Implementation Notes

### New CSS Components Needed
1. `.gauge` — SVG radial gauge (reusable)
2. `.evidence-chip` — inline clickable `[E12]`
3. `.evidence-expand` — collapsible evidence block
4. `.terminal-input` — combined ticker input row
5. `.terminal-banner` — partial/failed alerts
6. `.transcript-entry` — structured research row
7. `.role-label` — agent role column

### JavaScript Enhancements
1. `renderConfidence()` → build gauge SVG + animate
2. `renderTraceEntry()` → parse evidence IDs `[E\d+]` → chips + expand logic
3. `renderVerdict()` → new layout structure
4. Add click handlers for evidence chips (delegate on transcript container)

### No Functional Changes
- All existing API calls, SSE events, auth flow unchanged
- Same element IDs for JS hooks
- Same CSS class names where possible (extend, don't rename)

---

## File to Modify
Single file: `frontend/index.html` (CSS + HTML + inline JS)

---

## Screenshot-Equivalent Description

### Auth Screen
- Near-black background (`#0a0c10`) with faint 48px grid
- Centered card (380px max), `#111419` surface, `#222730` border
- Logo: 32px square, accent blue bg, white grid icon
- "InvestDebate" in Inter Bold 20px
- "AI-powered multi-agent investment research" in muted
- Tab bar: surface2 bg, active tab = accent fill
- Inputs: `#161a21` bg, `#2d3340` border, mono placeholder
- Primary button: accent fill, white text
- Google button: outline, surface2 bg
- Disclaimer: muted2, 11px

### Main App — Initial State
- Top nav: 48px, `rgba(10,12,16,0.9)` backdrop blur, bottom border `#222730`
- Brand: logo 24px + "InvestDebate" 15px semibold
- Right: mono email + "Sign out" text link
- Hero: centered, max 640px
  - Label pill: "MULTI-AGENT AI RESEARCH" (small caps, accent border)
  - H1: "Evidence-backed\nInvestment Debate" (38px, tight leading, "Investment" accent)
  - Subtext: muted, 15px
  - Terminal input row: `> AAPL__________________ [ANALYSE]`
- Disclaimer: amber accent, subtle, 12.5px

### Main App — After Analysis (BUY verdict)
- Status: "Debate complete for AAPL." green, pulse dot
- **Verdict Card** (full width, semantic green border):
  - Header: "VERDICT" label + "BUY" tag (green bg)
  - Row: Radial gauge (78%, green stroke) + ticker "AAPL" (32px mono)
  - Reasoning block: surface2 bg, left border green
  - Bull/Bear: two columns, mono numerals, arrows
  - Key Risks: amber label, list with ⚠ prefix
  - Sub-scores: horizontal bar row (Fundamentals 8.2/10 ████████░░ 82%)
- **Confidence Card**:
  - Header: "CONFIDENCE BREAKDOWN" + "HEURISTIC" tag
  - Gauge repeated (smaller) + "What pulled it up: Strong fundamentals, clean fact-check pass."
  - 5 labeled bars with % values (mono, right-aligned)
- **Partial Debate Banner** (if applicable):
  - Terminal banner `─[DEGRADED]────`
  - "PARTIAL DEBATE: OPTIMIST, SKEPTIC failed"
  - "Verdict reflects 3/5 agents. Confidence adjusted −15pts."
- **Live Transcript**:
  - Header: "LIVE DEBATE TRANSCRIPT" + "12 events" tag
  - Entries: role label (160px, mono, colored) + body
  - Evidence chips: `[E1][E3][E7]` clickable → expand inline
  - Timestamps: mono, right-aligned
- Footer: muted2, centered, API Docs link

---

## Ready to Implement
All changes are visual/layout only. No API changes. Single file edit.