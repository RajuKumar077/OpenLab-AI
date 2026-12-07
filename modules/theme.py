"""Apple-inspired minimal design system (theme tokens + CSS) for OpenLab AI."""

import gradio as gr

_SANS_FONT = (
    "-apple-system",
    "BlinkMacSystemFont",
    "SF Pro Display",
    "SF Pro Text",
    "Inter",
    "system-ui",
    "sans-serif",
)
_MONO_FONT = ("SF Mono", "ui-monospace", "Menlo", "Consolas", "monospace")


def apple_theme() -> gr.themes.Base:
    """Crisp light & dark surfaces, hairline borders, and Apple system-blue accents."""
    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.zinc,
        spacing_size=gr.themes.sizes.spacing_md,
        radius_size=gr.themes.sizes.radius_lg,
        text_size=gr.themes.sizes.text_md,
        font=_SANS_FONT,
        font_mono=_MONO_FONT,
    ).set(
        # Canvas & typography
        body_background_fill="#f5f5f7",
        body_background_fill_dark="#000000",
        body_text_color="#1d1d1f",
        body_text_color_dark="#f5f5f7",
        body_text_color_subdued="#6e6e73",
        body_text_color_subdued_dark="#98989d",
        # Surfaces
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#1c1c1e",
        background_fill_secondary="#f5f5f7",
        background_fill_secondary_dark="#121214",
        block_background_fill="#ffffff",
        block_background_fill_dark="#1c1c1e",
        panel_background_fill="#ffffff",
        panel_background_fill_dark="#1c1c1e",
        # Hairline borders & subtle elevation
        border_color_primary="rgba(0, 0, 0, 0.08)",
        border_color_primary_dark="rgba(255, 255, 255, 0.10)",
        block_border_color="rgba(0, 0, 0, 0.08)",
        block_border_color_dark="rgba(255, 255, 255, 0.10)",
        block_border_width="1px",
        block_border_width_dark="1px",
        block_radius="16px",
        container_radius="18px",
        block_shadow="0 1px 2px rgba(0, 0, 0, 0.04)",
        block_shadow_dark="0 1px 2px rgba(0, 0, 0, 0.35)",
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        block_label_border_width="0px",
        block_label_text_color="#6e6e73",
        block_label_text_color_dark="#98989d",
        block_label_text_size="12px",
        block_label_text_weight="600",
        block_title_text_color="#1d1d1f",
        block_title_text_color_dark="#f5f5f7",
        block_title_text_weight="600",
        # Accents & links
        color_accent="#0071e3",
        color_accent_soft="rgba(0, 113, 227, 0.10)",
        color_accent_soft_dark="rgba(10, 132, 255, 0.18)",
        link_text_color="#0071e3",
        link_text_color_dark="#2997ff",
        slider_color="#0071e3",
        slider_color_dark="#0a84ff",
        loader_color="#0071e3",
        loader_color_dark="#0a84ff",
        # Inputs
        input_background_fill="#fbfbfd",
        input_background_fill_dark="#2c2c2e",
        input_background_fill_focus="#ffffff",
        input_background_fill_focus_dark="#2c2c2e",
        input_border_color="rgba(0, 0, 0, 0.10)",
        input_border_color_dark="rgba(255, 255, 255, 0.12)",
        input_border_color_focus="#0071e3",
        input_border_color_focus_dark="#0a84ff",
        input_border_width="1px",
        input_radius="12px",
        input_shadow="none",
        input_shadow_focus="0 0 0 3px rgba(0, 113, 227, 0.18)",
        input_shadow_focus_dark="0 0 0 3px rgba(10, 132, 255, 0.28)",
        # Buttons (Apple pill buttons)
        button_large_radius="980px",
        button_medium_radius="980px",
        button_small_radius="980px",
        button_border_width="1px",
        button_transition="all 0.18s cubic-bezier(0.25, 0.1, 0.25, 1)",
        button_primary_background_fill="#0071e3",
        button_primary_background_fill_hover="#0077ed",
        button_primary_background_fill_dark="#0a84ff",
        button_primary_background_fill_hover_dark="#409cff",
        button_primary_border_color="transparent",
        button_primary_border_color_hover="transparent",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_primary_shadow="0 1px 2px rgba(0, 113, 227, 0.22)",
        button_primary_shadow_hover="0 4px 12px rgba(0, 113, 227, 0.28)",
        button_secondary_background_fill="rgba(0, 0, 0, 0.04)",
        button_secondary_background_fill_hover="rgba(0, 0, 0, 0.08)",
        button_secondary_background_fill_dark="rgba(255, 255, 255, 0.09)",
        button_secondary_background_fill_hover_dark="rgba(255, 255, 255, 0.15)",
        button_secondary_border_color="rgba(0, 0, 0, 0.06)",
        button_secondary_border_color_dark="rgba(255, 255, 255, 0.08)",
        button_secondary_text_color="#1d1d1f",
        button_secondary_text_color_dark="#f5f5f7",
        # Tables
        table_radius="14px",
        table_border_color="rgba(0, 0, 0, 0.07)",
        table_border_color_dark="rgba(255, 255, 255, 0.08)",
        table_even_background_fill="#ffffff",
        table_even_background_fill_dark="#1c1c1e",
        table_odd_background_fill="#fafafc",
        table_odd_background_fill_dark="#232326",
    )


APPLE_CSS = """
.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding: 28px 24px 48px !important;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

@media (min-width: 1024px) {
    .gradio-container {
        max-width: none !important;
        width: 100% !important;
        min-height: 100vh;
        box-sizing: border-box;
        padding: 28px clamp(24px, 3vw, 56px) 48px !important;
    }
}

/* Hero header */
.openlab-hero {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px;
    padding: 8px 4px 18px;
}
.openlab-hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0071e3;
    background: rgba(0, 113, 227, 0.09);
    padding: 4px 10px;
    border-radius: 980px;
    margin-bottom: 10px;
}
.dark .openlab-hero-eyebrow {
    color: #409cff;
    background: rgba(10, 132, 255, 0.16);
}
.openlab-hero h1 {
    margin: 0 !important;
    font-size: 34px !important;
    font-weight: 700 !important;
    letter-spacing: -0.03em !important;
    line-height: 1.12 !important;
    color: #1d1d1f;
}
.dark .openlab-hero h1 {
    color: #f5f5f7;
}
.openlab-hero p {
    margin: 6px 0 0 !important;
    font-size: 15px !important;
    line-height: 1.45 !important;
    color: #6e6e73;
}
.dark .openlab-hero p {
    color: #98989d;
}

/* Hosted notice banner */
.openlab-notice {
    background: rgba(0, 113, 227, 0.06) !important;
    border: 1px solid rgba(0, 113, 227, 0.18) !important;
    border-radius: 14px !important;
    padding: 12px 16px !important;
    margin-bottom: 14px !important;
}
.dark .openlab-notice {
    background: rgba(10, 132, 255, 0.12) !important;
    border-color: rgba(10, 132, 255, 0.28) !important;
}

/* Segmented macOS-style tab bar */
.tabs > .tab-nav {
    display: inline-flex !important;
    flex-wrap: wrap !important;
    gap: 4px !important;
    padding: 5px !important;
    margin-bottom: 18px !important;
    border-bottom: none !important;
    border-radius: 14px !important;
    background: rgba(0, 0, 0, 0.05) !important;
    backdrop-filter: saturate(180%) blur(16px);
    -webkit-backdrop-filter: saturate(180%) blur(16px);
}
.dark .tabs > .tab-nav {
    background: rgba(255, 255, 255, 0.08) !important;
}
.tabs > .tab-nav > button {
    border: none !important;
    border-radius: 10px !important;
    padding: 8px 16px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: #6e6e73 !important;
    background: transparent !important;
    transition: all 0.18s cubic-bezier(0.25, 0.1, 0.25, 1) !important;
}
.dark .tabs > .tab-nav > button {
    color: #98989d !important;
}
.tabs > .tab-nav > button:hover {
    color: #1d1d1f !important;
}
.dark .tabs > .tab-nav > button:hover {
    color: #f5f5f7 !important;
}
.tabs > .tab-nav > button.selected {
    color: #1d1d1f !important;
    font-weight: 600 !important;
    background: #ffffff !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.10), 0 1px 1px rgba(0, 0, 0, 0.04) !important;
}
.dark .tabs > .tab-nav > button.selected {
    color: #ffffff !important;
    background: #2c2c2e !important;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.45) !important;
}
.tabs > .tab-nav > button.selected::after {
    display: none !important;
}

/* Elevated Apple cards */
.openlab-card {
    background: rgba(255, 255, 255, 0.86) !important;
    backdrop-filter: saturate(180%) blur(20px);
    -webkit-backdrop-filter: saturate(180%) blur(20px);
    border: 1px solid rgba(0, 0, 0, 0.07) !important;
    border-radius: 18px !important;
    padding: 18px !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03) !important;
}
.dark .openlab-card {
    background: rgba(28, 28, 30, 0.86) !important;
    border-color: rgba(255, 255, 255, 0.09) !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35) !important;
}

.openlab-tab-intro {
    font-size: 14px !important;
    color: #6e6e73 !important;
    margin: 2px 2px 14px !important;
}
.dark .openlab-tab-intro {
    color: #98989d !important;
}

/* Buttons tactile feel */
button.primary:active,
button.secondary:active {
    transform: scale(0.985) !important;
}

/* Chatbot refinement */
.chatbot {
    border-radius: 16px !important;
}
.chatbot .message.user {
    border-radius: 18px 18px 4px 18px !important;
}
.chatbot .message.bot {
    border-radius: 18px 18px 18px 4px !important;
}

/* Clean footer chrome */
footer {
    opacity: 0.65;
}
"""


HERO_HTML = """
<div class="openlab-hero">
  <div>
    <div class="openlab-hero-eyebrow">Open-Source LLM Workbench</div>
    <h1>OpenLab AI</h1>
    <p>Discover, run, tune, and compare local and hosted language models in one calm workspace.</p>
  </div>
</div>
"""
