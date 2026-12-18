"""Compact Android UI Tree formatter optimized for minimal tokens and high LLM accuracy."""

from __future__ import annotations

from app.models.schemas import UiTreeNode

_SHORT_CLS = {
    "Button": "Btn",
    "ImageButton": "ImgBtn",
    "TextView": "Txt",
    "EditText": "Input",
    "AutoCompleteTextView": "Input",
    "CheckBox": "Chk",
    "Switch": "Sw",
    "RadioButton": "Radio",
    "RecyclerView": "List",
    "ListView": "List",
    "ScrollView": "Scroll",
    "HorizontalScrollView": "HScroll",
    "ImageView": "Img",
    "ViewGroup": "Box",
    "FrameLayout": "Box",
    "LinearLayout": "Box",
    "RelativeLayout": "Box",
}


def format_ui_tree_for_llm(nodes: list[UiTreeNode], max_nodes: int = 75) -> str:
    """Convert Android UI Tree nodes into a token-lean representation.

    Omits pixel bounds (Kotlin taps by node [id]), prioritizes interactive controls
    over passive labels, and truncates long strings so every LLM step uses minimal tokens.
    """
    if not nodes:
        return "(empty)"

    interactive_lines: list[str] = []
    passive_lines: list[str] = []

    for node in nodes:
        txt = _clean(node.text, 55)
        desc = _clean(node.desc, 55)
        res_id = _clean(node.res_id, 28)
        is_interactive = node.clickable or node.editable or node.scrollable or node.focused
        if not (txt or desc or res_id or is_interactive):
            continue

        short_cls = _SHORT_CLS.get(node.cls or "", node.cls or "View")
        parts = [f"[{node.id}]", short_cls]

        if txt:
            parts.append(f'"{txt}"')
        if desc and desc != txt:
            parts.append(f'd="{desc}"')
        if res_id and not (txt or desc):
            # Only include resource id when text/desc are absent, saving tokens
            parts.append(f"#{res_id}")

        flags: list[str] = []
        if node.clickable:
            flags.append("tap")
        if node.editable:
            flags.append("edit")
        if node.scrollable:
            flags.append("scroll")
        if node.focused:
            flags.append("focus")
        if node.checked is not None:
            flags.append("on" if node.checked else "off")
        if flags:
            parts.append(f"({','.join(flags)})")

        line = " ".join(parts)
        if is_interactive:
            interactive_lines.append(line)
        else:
            passive_lines.append(line)

    combined = interactive_lines[:max_nodes]
    remaining = max_nodes - len(combined)
    if remaining > 0:
        combined.extend(passive_lines[:remaining])

    return "\n".join(combined) if combined else "(no interactive nodes)"


def _clean(value: str, max_len: int) -> str:
    cleaned = " ".join(value.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 2] + ".."
