"""Apple-inspired visual layer for the Streamlit UI.

Design direction follows the Apple DESIGN.md from VoltAgent/awesome-design-md:
one near-black ink (#1d1d1f), white and parchment (#f5f5f7) canvases alternating
with near-black tiles (#272729), a single Action Blue (#0066cc) for everything
interactive, pill-shaped controls, 18px utility cards with hairline borders and
no shadows on chrome. SF Pro is used where available (Apple devices) with Inter
as the free fallback elsewhere.

Every page section is a keyed ``st.container`` (``st-key-<name>`` CSS class), so
the tile backgrounds below can be painted edge to edge.
"""

import streamlit as st

# Semantic decision colours (Apple system green / orange / red, accessible variants).
DECISION_STYLES = {
    "approve": {"label": "Approve", "color": "#30d158", "headline": "Approve."},
    "review": {"label": "Manual review", "color": "#ff9f0a", "headline": "Manual review."},
    "reject": {"label": "Reject", "color": "#ff453a", "headline": "Reject."},
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

:root {
  --primary: #0066cc;
  --primary-focus: #0071e3;
  --primary-on-dark: #2997ff;
  --ink: #1d1d1f;
  --ink-80: #333333;
  --ink-48: #7a7a7a;
  --canvas: #ffffff;
  --parchment: #f5f5f7;
  --pearl: #fafafc;
  --tile: #272729;
  --hairline: #e0e0e0;
  --soft: rgba(0, 0, 0, 0.08);
  --segment: #e8e8ed;
  --ease: cubic-bezier(0.25, 0.1, 0.25, 1);
  --spring: cubic-bezier(0.32, 0.72, 0, 1);
  --dur: 0.3s;
  --font: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Inter", "Helvetica Neue", Arial, sans-serif;
}

/* ---------- Canvas & chrome ---------- */
html, body, .stApp,
.stApp :is(div, p, span, li, label, input, button, textarea, h1, h2, h3, h4, section):not([data-testid="stIconMaterial"]) {
  font-family: var(--font) !important;
  -webkit-font-smoothing: antialiased;
}
.stApp { background: var(--canvas); color: var(--ink); overflow-x: hidden; }
.stApp p, .stApp li { font-size: 17px; line-height: 1.47; letter-spacing: -0.374px; }
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stSidebarCollapsedControl"], [data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stMainBlockContainer"] { max-width: 1120px; padding: 0 24px 0; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap: 0; }

h1, h2, h3, h4 { font-family: var(--font); color: inherit; font-weight: 600 !important; }
.stApp h2 { font-size: 40px; line-height: 1.1; letter-spacing: -0.4px; padding: 0; }
.stApp h3 { font-size: 21px; line-height: 1.19; letter-spacing: 0.231px; padding: 0 0 4px; }
[data-testid="stHeaderActionElements"], .stApp h2 a, .stApp h3 a { display: none !important; }

/* ---------- Global nav (black, 44px) ---------- */
.idss-nav {
  position: relative; z-index: 10; height: 44px; display: flex; align-items: center; justify-content: space-between;
  color: #fff; font-size: 12px; letter-spacing: -0.12px;
  background: #000; box-shadow: 0 0 0 100vmax #000; clip-path: inset(0 -100vmax);
}
.idss-nav .brand { font-weight: 600; font-size: 14px; letter-spacing: -0.224px; display: flex; gap: 8px; align-items: center; }
.idss-nav .brand .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--primary-on-dark); }
.idss-nav .links { display: flex; gap: 22px; }
.idss-nav .links a { color: rgba(255,255,255,0.8) !important; text-decoration: none !important; transition: color var(--dur) var(--ease); }
.idss-nav .links a:hover { color: #fff !important; }
.idss-anchor { position: relative; top: -16px; display: block; height: 0; }

/* ---------- Tiles (full bleed, colour change is the divider) ---------- */
.st-key-intro_tile, .st-key-workspace_tile, .st-key-results_tile, .st-key-footer_tile {
  clip-path: inset(0 -100vmax); margin-top: -1px;
}
.st-key-intro_tile { background: var(--parchment); box-shadow: 0 0 0 100vmax var(--parchment); padding: 64px 0 56px; }
.st-key-intro_tile p, .st-key-intro_tile h1 { text-align: center !important; }
.st-key-workspace_tile { background: var(--canvas); box-shadow: 0 0 0 100vmax var(--canvas); padding: 72px 0 80px; }
.st-key-results_tile { background: var(--parchment); box-shadow: 0 0 0 100vmax var(--parchment); padding: 80px 0 80px; }
.st-key-footer_tile { background: var(--parchment); box-shadow: 0 0 0 100vmax var(--parchment); padding: 0 0 48px; }

.idss-eyebrow { font-size: 14px; font-weight: 600; letter-spacing: -0.224px; color: var(--ink-48); text-transform: none; margin: 0 0 8px; }
.idss-hero-title { font-size: 56px; font-weight: 600; line-height: 1.07; letter-spacing: -0.28px; margin: 0; color: var(--ink); }
.idss-lead { font-size: 21px; font-weight: 400; line-height: 1.38; color: var(--ink-80); margin: 12px auto 28px !important; max-width: 640px; letter-spacing: 0.1px; }
.idss-section-head { text-align: center; margin: 0 0 40px; }
.idss-section-head h2 { font-size: 40px; font-weight: 600; line-height: 1.1; margin: 0; color: var(--ink); }
.idss-section-head p { font-size: 21px; color: var(--ink-48); margin: 10px 0 0; letter-spacing: 0.1px; }
.idss-caption { font-size: 14px !important; color: var(--ink-48); letter-spacing: -0.224px; }

/* ---------- Decision tile content ---------- */
.idss-decision { text-align: center; }
.idss-decision .eyebrow { display: inline-flex; align-items: center; gap: 8px; font-size: 17px; font-weight: 600; color: #cccccc; }
.idss-decision .eyebrow .dot { width: 10px; height: 10px; border-radius: 50%; }
.idss-decision .headline { font-size: 80px; font-weight: 600; line-height: 1.05; letter-spacing: -1.2px; margin: 12px 0 8px; color: #fff; }
.idss-decision .risk { font-size: 28px; font-weight: 400; color: #cccccc; letter-spacing: 0.196px; }
.idss-decision .risk strong { color: #fff; font-weight: 600; }
.idss-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0; margin: 48px auto 0; max-width: 860px; }
.idss-stats > div { padding: 0 12px; border-left: 1px solid rgba(255,255,255,0.14); }
.idss-stats > div:first-child { border-left: none; }
.idss-stats .v { font-size: 34px; font-weight: 600; letter-spacing: -0.374px; color: #fff; line-height: 1.2; }
.idss-stats .l { font-size: 14px; color: #a1a1a6; letter-spacing: -0.224px; margin-top: 4px; }
.idss-reasons { max-width: 760px; margin: 48px auto 0; padding: 0; list-style: none; text-align: left; }
.idss-reasons li { color: #e8e8ed !important; font-size: 17px; padding: 14px 0; border-top: 1px solid rgba(255,255,255,0.12); }
.idss-reasons li:last-child { border-bottom: 1px solid rgba(255,255,255,0.12); }
.idss-unusual { max-width: 760px; margin: 32px auto 0; padding: 20px 24px; border-radius: 18px;
  background: rgba(255, 159, 10, 0.12); border: 1px solid rgba(255, 159, 10, 0.35); text-align: left; color: #fff; }
.idss-unusual .t { font-size: 17px; font-weight: 600; color: #ffb340; margin-bottom: 6px; }
.idss-unusual p, .idss-unusual li { color: #e8e8ed !important; font-size: 15px !important; margin: 4px 0; }
.idss-unusual ul { margin: 6px 0; padding-left: 18px; }

/* ---------- Utility cards (white, 18px, hairline, no shadow) ---------- */
.st-key-card_settings, .st-key-card_financial, .st-key-card_history, .st-key-card_personal {
  background: var(--parchment); border-radius: 18px; padding: 28px 24px 20px;
}
.st-key-workspace_tile [data-testid="stColumn"] [data-testid="stVerticalBlock"] { gap: 12px; }
.st-key-card_financial, .st-key-card_history, .st-key-card_personal, .st-key-card_settings { margin-bottom: 8px; }
.idss-card-title { font-size: 21px; font-weight: 600; letter-spacing: 0.231px; margin: 0 0 4px; color: var(--ink); }
.idss-card-sub { font-size: 14px; color: var(--ink-48); margin: 0 0 16px; letter-spacing: -0.224px; }

/* ---------- Form controls ---------- */
[data-testid="stWidgetLabel"] p { font-size: 14px !important; color: var(--ink-80); letter-spacing: -0.224px; font-weight: 400; }
[data-testid="stNumberInputContainer"], .stNumberInput [data-baseweb="input"] {
  border-radius: 11px !important; border: 1px solid var(--soft) !important; background: var(--canvas) !important; overflow: hidden;
}
[data-testid="stNumberInputContainer"]:focus-within { border-color: var(--primary-focus) !important; box-shadow: 0 0 0 3px rgba(0,113,227,0.2); }
.stNumberInput input { font-size: 17px !important; color: var(--ink) !important; background: var(--canvas) !important; }
.stNumberInput button { background: var(--canvas) !important; color: var(--primary) !important; border: none !important; }
.stNumberInput button:hover { background: var(--parchment) !important; }

[role="listbox"] { border-radius: 14px !important; }
[role="listbox"] [role="option"] { font-size: 15px !important; }

/* Sliders */
.stSlider [role="slider"] { background: #fff !important; box-shadow: 0 0.5px 4px rgba(0,0,0,0.12), 0 0 0 0.5px rgba(0,0,0,0.04) !important;
  width: 22px !important; height: 22px !important; border: none !important; }
[data-testid="stSliderThumbValue"] { color: var(--primary) !important; font-weight: 600; font-family: var(--font); }
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: var(--ink-48); font-family: var(--font); }

/* Checkboxes */
.stCheckbox label p { font-size: 15px !important; color: var(--ink); }

/* Buttons: blue pills, press = scale(.95) */
.stButton button, .stDownloadButton button {
  border-radius: 9999px !important; background: var(--primary) !important; color: #fff !important; border: none !important;
  padding: 11px 22px !important; font-size: 17px !important; font-weight: 400 !important;
}
.stButton button:active, .stDownloadButton button:active { transform: scale(0.95); }

/* ---------- Tabs as an Apple segmented control ---------- */
.stTabs [role="tablist"] {
  background: var(--segment); border-radius: 9999px; padding: 3px; gap: 2px; width: fit-content; margin: 0 auto 40px;
  border: none !important; box-shadow: none !important;
}
.stTabs [role="tablist"]::after, .stTabs [role="tablist"]::before { display: none !important; }
.stTabs [data-testid="stTab"] {
  border-radius: 9999px; padding: 7px 22px !important; height: auto; background: transparent; color: var(--ink) !important;
  border: none !important; margin: 0 !important;
}
.stTabs [data-testid="stTab"] p { font-size: 14px !important; font-weight: 400; letter-spacing: -0.224px; color: var(--ink) !important; }
.stTabs [data-testid="stTab"] { position: relative; background: transparent !important; transition: color var(--dur) var(--ease); }
.stTabs [data-testid="stTab"] > [data-testid="stMarkdownContainer"] { position: relative; z-index: 1; }
.stTabs [data-testid="stTab"][aria-selected="true"] p { font-weight: 600 !important; }
.stTabs [data-testid="stTab"]:not([aria-selected="true"]):hover p { color: var(--ink-48) !important; }
.stTabs [data-testid="stTab"]:active > [data-testid="stMarkdownContainer"] { transform: scale(0.96); }
.stTabs [data-testid="stTab"] > [data-testid="stMarkdownContainer"] { transition: transform 0.2s var(--ease); }
/* The selected-tab indicator becomes the white pill; React Aria slides it between tabs. */
.stTabs .react-aria-SelectionIndicator {
  top: 0 !important; bottom: 0 !important; height: auto !important; z-index: 0;
  background-color: var(--canvas) !important; border-radius: 9999px !important;
  box-shadow: 0 3px 8px rgba(0,0,0,0.12), 0 3px 1px rgba(0,0,0,0.04);
  transition: translate 0.5s var(--spring), width 0.5s var(--spring) !important;
}

/* ---------- Metrics, tables, alerts as white utility cards ---------- */
[data-testid="stMetric"] { background: var(--canvas); border-radius: 18px; padding: 20px 20px 18px; border: 1px solid var(--soft); }
[data-testid="stMetricLabel"] p { font-size: 14px !important; color: var(--ink-48); letter-spacing: -0.224px; }
[data-testid="stMetricValue"] { font-size: 34px; font-weight: 600; letter-spacing: -0.374px; color: var(--ink); }
[data-testid="stDataFrame"] { border-radius: 18px; overflow: hidden; border: 1px solid var(--soft); background: var(--canvas); }
[data-testid="stAlert"] { border-radius: 18px; }
[data-testid="stAlertContainer"] { border-radius: 18px; }
.st-key-results_tile [data-testid="stHorizontalBlock"] { gap: 20px; }

.idss-panel { background: var(--canvas); border-radius: 18px; padding: 28px; border: 1px solid var(--soft); }
.idss-panel p { margin: 0; color: var(--ink); }
.idss-letter { background: var(--canvas); border-radius: 18px; padding: 32px; border: 1px solid var(--soft);
  color: var(--ink); font-size: 17px; line-height: 1.6; letter-spacing: -0.374px; }
.idss-option { background: var(--canvas); border-radius: 18px; padding: 20px 24px; border: 1px solid var(--soft); margin-bottom: 12px; }
.idss-option .h { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 6px; }
.idss-option .n { font-size: 17px; font-weight: 600; }
.idss-option .tag { font-size: 12px; padding: 4px 10px; border-radius: 9999px; background: var(--parchment); color: var(--ink-80); white-space: nowrap; }
.idss-option .tag.pass { background: rgba(0,102,204,0.1); color: var(--primary); }
.idss-option .r { font-size: 14px; color: var(--ink-48); margin-bottom: 6px; }
.idss-option .s { font-size: 15px; color: var(--ink); line-height: 1.47; }
.idss-block-title { font-size: 21px; font-weight: 600; letter-spacing: 0.231px; margin: 40px 0 14px; color: var(--ink); }
.idss-block-title.first { margin-top: 0; }

/* ---------- Footer ---------- */
.idss-footer { border-top: 1px solid #d2d2d7; padding-top: 18px; font-size: 12px; color: var(--ink-48); letter-spacing: -0.12px; line-height: 1.6; }


/* ---------- Intro: 4-step guide ---------- */
.idss-steps { list-style: none; padding: 0; margin: 8px auto 0; max-width: 980px; display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; text-align: left; }
.idss-steps li { background: var(--canvas); border-radius: 18px; padding: 20px; font-size: 14px !important; line-height: 1.43 !important; color: var(--ink-48); border: 1px solid var(--soft); animation: idss-fade-up 0.7s var(--spring) both; }
.idss-steps li:nth-child(2) { animation-delay: .06s; } .idss-steps li:nth-child(3) { animation-delay: .12s; } .idss-steps li:nth-child(4) { animation-delay: .18s; }
.idss-steps li span { display: inline-flex; width: 26px; height: 26px; border-radius: 50%; background: var(--primary); color: #fff; font-size: 13px; font-weight: 600; align-items: center; justify-content: center; margin-bottom: 10px; }
.idss-steps li b { display: block; color: var(--ink); font-size: 17px; font-weight: 600; letter-spacing: -0.374px; margin-bottom: 2px; }

/* ---------- Hints and explainers ---------- */
.idss-hint { font-size: 14px !important; line-height: 1.43 !important; color: var(--ink-48); letter-spacing: -0.224px; margin: 4px 0 0; }
.idss-hint strong { color: var(--ink); font-weight: 600; }
.idss-explainer { font-size: 15px !important; line-height: 1.47 !important; color: var(--ink-80); margin: 0 0 16px; max-width: 760px; }
[data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg { color: var(--ink-48) !important; }

/* ---------- Workspace: sticky live recommendation ---------- */
.st-key-workspace_tile > [data-testid="stHorizontalBlock"], .st-key-workspace_tile [data-testid="stHorizontalBlock"]:has(.st-key-decision_panel) { align-items: stretch; }
.st-key-workspace_tile [data-testid="stColumn"]:has(.st-key-decision_panel) > [data-testid="stVerticalBlock"] { height: 100%; }
.st-key-decision_panel, [data-testid="stLayoutWrapper"]:has(> .st-key-decision_panel) { position: sticky; top: 20px; z-index: 5; }
.idss-live { background: var(--tile); color: #fff; border-radius: 22px; padding: 28px 28px 24px; position: relative; isolation: isolate; }
.idss-live .top { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
.idss-live .eyebrow { display: inline-flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 600; color: #cccccc; }
.idss-live .eyebrow .dot { width: 9px; height: 9px; border-radius: 50%; transition: background-color .4s var(--ease); box-shadow: 0 0 0 0 currentColor; }
.idss-live .badge { font-size: 12px; padding: 5px 10px; border-radius: 9999px; background: rgba(255,255,255,0.1); color: #e8e8ed; white-space: nowrap; }
.idss-live .badge.muted { color: #a1a1a6; background: rgba(255,255,255,0.06); }
.idss-live .badge.strong { background: var(--primary-on-dark); color: #fff; font-weight: 600; }
.idss-live .headline { font-size: 56px; font-weight: 600; line-height: 1.05; letter-spacing: -0.8px; margin: 18px 0 8px; color: #fff; }
.idss-live .headline::after { content: ""; display: block; width: 44px; height: 4px; border-radius: 2px; background: var(--accent); margin-top: 14px; transition: background-color .4s var(--ease); }
.idss-live .meaning { font-size: 15px; line-height: 1.47; color: #cccccc; margin-bottom: 18px; }
.idss-live .risk { font-size: 17px; color: #cccccc; }
.idss-live .risk strong { font-size: 28px; color: #fff; font-weight: 600; margin-left: 6px; letter-spacing: -0.3px; }
.idss-live .why { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.6px; color: #86868b; margin: 22px 0 6px; }
.idss-live .reasons { list-style: none; padding: 0 !important; margin: 0 !important; }
.idss-live .reasons li { margin: 0 !important; }
.idss-live .reasons li { font-size: 14px !important; line-height: 1.43 !important; color: #e8e8ed !important; padding: 9px 0; border-top: 1px solid rgba(255,255,255,0.1); }
.idss-live .more { display: inline-block; margin-top: 16px; font-size: 14px; color: var(--primary-on-dark) !important; text-decoration: none !important; }
.idss-live .more:hover { text-decoration: underline !important; }
.idss-unusual-mini { margin-top: 14px; padding: 12px 14px; border-radius: 12px; font-size: 13px; line-height: 1.4; color: #ffd60a; background: rgba(255,159,10,0.12); border: 1px solid rgba(255,159,10,0.3); }
.idss-unusual-mini strong { color: #ffb340; }

/* Risk scale */
.idss-scale { margin-top: 12px; }
.idss-scale .track { position: relative; height: 10px; border-radius: 5px; background: rgba(255,255,255,0.08); overflow: visible; }
.idss-scale .z { position: absolute; top: 0; bottom: 0; opacity: 0.22; transition: left .6s var(--spring), width .6s var(--spring), opacity .5s var(--ease); }
.idss-scale .z.active { opacity: 1; }
.idss-scale .z.approve { left: 0; background: #30d158; border-radius: 5px 0 0 5px; }
.idss-scale .z.review { background: #ff9f0a; }
.idss-scale .z.reject { background: #ff453a; border-radius: 0 5px 5px 0; }
.idss-scale .marker { position: absolute; top: 50%; width: 20px; height: 20px; margin: -10px 0 0 -10px; border-radius: 50%; background: #fff; border: 3px solid var(--tile);
  box-shadow: 0 0 0 2px #fff; transition: left .7s var(--spring), background-color .4s var(--ease); }
.idss-scale .marker.approve { background: #30d158; } .idss-scale .marker.review { background: #ff9f0a; } .idss-scale .marker.reject { background: #ff453a; }
.idss-scale .legend span { opacity: 0.55; transition: opacity .4s var(--ease); }
.idss-scale .legend span.active { opacity: 1; color: #fff; font-weight: 600; }
.idss-scale .override { margin-top: 14px; padding: 10px 12px; border-radius: 12px; background: rgba(255,255,255,0.07); font-size: 13px; line-height: 1.45; color: #e8e8ed; animation: idss-fade-in .5s var(--ease) both; }
.idss-scale .override b { color: #fff; }
.idss-scale .override .pill { display: inline-block; font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 9999px; margin-right: 8px; color: #1d1d1f; vertical-align: 1px; }
.idss-scale .override .pill.approve { background: #30d158; } .idss-scale .override .pill.review { background: #ff9f0a; } .idss-scale .override .pill.reject { background: #ff453a; }
.idss-scale .legend { display: flex; justify-content: space-between; gap: 6px; margin-top: 12px; font-size: 12px; color: #a1a1a6; flex-wrap: wrap; }
.idss-scale .legend i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; vertical-align: 0; }
.idss-scale .legend i.approve { background: #30d158; } .idss-scale .legend i.review { background: #ff9f0a; } .idss-scale .legend i.reject { background: #ff453a; }

/* Change signal: ring pulse + headline settle when the decision flips, soft flash on risk updates */
@keyframes idss-ring { 0% { box-shadow: 0 0 0 0 rgba(41,151,255,0.65); } 100% { box-shadow: 0 0 0 18px rgba(41,151,255,0); } }
@keyframes idss-flash { 0% { background: #3a3a3d; } 100% { background: var(--tile); } }
.idss-live.changed { animation: idss-ring 1.1s var(--ease) 2; }
.idss-live.changed .headline { animation: idss-scale-in .7s var(--spring) both; }
.idss-live.changed .badge.strong { animation: idss-scale-in .5s var(--spring) both; }
.idss-live.updated { animation: idss-flash .9s var(--ease); }
.idss-live.updated .risk strong { animation: idss-fade-in .6s var(--ease) both; }

/* ---------- Customer letter: draft notice ---------- */
.idss-notice { display: flex; gap: 14px; align-items: flex-start; background: #fff8e6; border: 1px solid #f5d48a; border-radius: 18px; padding: 18px 22px; margin: 0 0 8px; }
.idss-notice .icon { flex: none; width: 28px; height: 28px; border-radius: 50%; background: #ff9f0a; color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center; font-size: 16px; }
.idss-notice .t { font-size: 17px; font-weight: 600; color: var(--ink); }
.idss-notice .d { font-size: 14px; line-height: 1.43; color: var(--ink-80); margin-top: 2px; }
.idss-status { display: inline-block; font-size: 12px; font-weight: 600; padding: 4px 10px; border-radius: 9999px; background: var(--segment); color: var(--ink-80); margin-bottom: 10px; }
.stTextArea textarea { font-size: 16px !important; line-height: 1.6 !important; border-radius: 18px !important; padding: 20px 22px !important; background: var(--canvas) !important; color: var(--ink) !important; }
.stTextArea [data-baseweb="textarea"], .stTextArea > div > div { border-radius: 18px !important; }
.idss-panel.warn { border-color: rgba(255,159,10,0.5); background: #fffaf0; }
.idss-panel ul { margin: 8px 0; }

/* Secondary (reset) and download buttons: quiet pills */
.st-key-reset_form button, .st-key-download_letter button {
  background: transparent !important; color: var(--primary) !important; border: 1px solid var(--primary) !important;
  padding: 8px 18px !important; font-size: 14px !important;
}
.st-key-reset_form button:hover, .st-key-download_letter button:hover { background: rgba(0,102,204,0.06) !important; }

/* ---------- Motion (Apple-like: short, eased, never bouncy) ---------- */
@keyframes idss-fade-up { from { opacity: 0; transform: translateY(18px); } to { opacity: 1; transform: none; } }
@keyframes idss-fade-in { from { opacity: 0; } to { opacity: 1; } }
@keyframes idss-scale-in { from { opacity: 0; transform: scale(0.96); } to { opacity: 1; transform: none; } }

/* Page load: tiles and cards rise in, staggered */
.idss-hero-title, .idss-eyebrow, .idss-lead { animation: idss-fade-up 0.8s var(--spring) both; }
.idss-eyebrow { animation-delay: 0.05s; } .idss-hero-title { animation-delay: 0.12s; } .idss-lead { animation-delay: 0.2s; }
.idss-section-head { animation: idss-fade-up 0.7s var(--spring) both; }
.st-key-card_settings { animation: idss-fade-up 0.7s var(--spring) 0.05s both; }
.st-key-card_financial { animation: idss-fade-up 0.7s var(--spring) 0.1s both; }
.st-key-card_history { animation: idss-fade-up 0.7s var(--spring) 0.18s both; }
.st-key-card_personal { animation: idss-fade-up 0.7s var(--spring) 0.26s both; }

/* Decision tile: headline settles in whenever the recommendation is redrawn */
.idss-stats > div { animation: idss-fade-up 0.6s var(--spring) both; }
.idss-stats > div:nth-child(2) { animation-delay: 0.06s; } .idss-stats > div:nth-child(3) { animation-delay: 0.12s; }
.idss-stats > div:nth-child(4) { animation-delay: 0.18s; }
.idss-reasons li { animation: idss-fade-in 0.6s var(--ease) 0.15s both; }
.idss-unusual { animation: idss-fade-up 0.6s var(--spring) 0.2s both; }
.idss-decision .eyebrow .dot { transition: background-color 0.4s var(--ease); }

/* Tab content cross-fades when switching */
.stTabs [role="tabpanel"] { animation: idss-fade-up 0.5s var(--spring) both; }

/* Cards and controls: gentle hover lift via colour, press = scale(.95) */
[data-testid="stMetric"], .idss-option, .idss-panel, .idss-letter, [data-testid="stDataFrame"] {
  transition: transform var(--dur) var(--ease), border-color var(--dur) var(--ease), background-color var(--dur) var(--ease);
}
[data-testid="stMetric"]:hover, .idss-option:hover { transform: translateY(-2px); border-color: rgba(0,0,0,0.14); }
  transition: border-color var(--dur) var(--ease), box-shadow var(--dur) var(--ease);
}
.stNumberInput button { transition: background-color 0.2s var(--ease), transform 0.15s var(--ease); }
.stNumberInput button:active { transform: scale(0.9); }
.stCheckbox span, .stCheckbox svg { transition: all 0.25s var(--ease) !important; }
.stSlider [role="slider"] { transition: transform 0.2s var(--ease), box-shadow 0.2s var(--ease); }
.stSlider [role="slider"]:active { transform: scale(1.12); }
.stButton button, .stDownloadButton button { transition: transform 0.15s var(--ease), background-color 0.2s var(--ease); }
[role="listbox"] { animation: idss-scale-in 0.25s var(--spring) both; transform-origin: top center; }
[role="listbox"] [role="option"] { transition: background-color 0.15s var(--ease); }
html, .stApp, [data-testid="stMain"], [data-testid="stAppViewContainer"] { scroll-behavior: smooth; }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}

/* ---------- Responsive ---------- */
@media (max-width: 1068px) {
  .idss-hero-title { font-size: 40px; }
  .idss-decision .headline { font-size: 56px; }
}
@media (max-width: 1068px) {
  .idss-steps { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 734px) {
  .idss-steps { grid-template-columns: 1fr; }
  .st-key-decision_panel, [data-testid="stLayoutWrapper"]:has(> .st-key-decision_panel) { position: static; }
  .st-key-workspace_tile [data-testid="stColumn"]:has(.st-key-decision_panel) { order: -1; }
  .idss-nav .links { display: none; }
  .idss-hero-title { font-size: 34px; }
  .idss-decision .headline { font-size: 40px; }
  .idss-stats { grid-template-columns: repeat(2, 1fr); row-gap: 24px; }
  .idss-stats > div:nth-child(3) { border-left: none; }
  .st-key-workspace_tile, .st-key-results_tile { padding: 48px 0; }
}
</style>
"""


def inject_css() -> None:
    """Load the stylesheet once per rerun."""
    st.markdown(CSS, unsafe_allow_html=True)


def render_nav() -> None:
    """Thin black global navigation bar."""
    st.markdown(
        """
        <div class="idss-nav">
            <div class="brand"><span class="dot"></span>Credit Decision Support</div>
            <nav class="links"><a href="#assess">Assess an applicant</a><a href="#explanations">Explanations &amp; letter</a></nav>
        </div>
        """,
        unsafe_allow_html=True,
    )


def anchor(name: str) -> None:
    """Invisible jump target for the nav links."""
    st.markdown(f'<span class="idss-anchor" id="{name}"></span>', unsafe_allow_html=True)


def explainer(text: str) -> None:
    """One or two sentences that tell the user what a block shows and how to read it."""
    st.markdown(f'<p class="idss-explainer">{text}</p>', unsafe_allow_html=True)


def section_head(title: str, subtitle: str = "") -> None:
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f'<div class="idss-section-head"><h2>{title}</h2>{sub}</div>', unsafe_allow_html=True)


def card_title(title: str, subtitle: str = "") -> None:
    sub = f'<div class="idss-card-sub">{subtitle}</div>' if subtitle else '<div class="idss-card-sub">&nbsp;</div>'
    st.markdown(f'<div class="idss-card-title">{title}</div>{sub}', unsafe_allow_html=True)


def block_title(title: str, first: bool = False) -> None:
    cls = "idss-block-title first" if first else "idss-block-title"
    st.markdown(f'<div class="{cls}">{title}</div>', unsafe_allow_html=True)
