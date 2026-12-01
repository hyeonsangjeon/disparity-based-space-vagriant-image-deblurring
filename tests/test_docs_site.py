"""Static integrity, isolation, privacy, and media guardrail tests for docs/."""

from __future__ import annotations

from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import struct
from typing import Any, NamedTuple
import unittest
from urllib.parse import unquote, urlsplit


REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
README_PATH = REPO_ROOT / "README.md"

MAX_GIF_WIDTH = 720
MAX_GIF_FRAMES = 60
MAX_GIF_BYTES = 2_097_152

FORBIDDEN_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".webm"})
EXCLUDED_REPO_DIRS = frozenset({".git", ".venv"})

VOID_HTML_ELEMENTS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
LIGHTBOX_CONTAINERS = frozenset({"historical-flow", "walkthrough-grid", "gallery"})
SLIDER_TOKEN_RE = re.compile(r"(?:compare|slider|loupe)", re.IGNORECASE)
GUARD_TOKEN_RE = re.compile(r"(?:compare|slider|loupe|no-lightbox)", re.IGNORECASE)

_EXTERNAL_URL_RE = re.compile(r"^(?:https?:|//)", re.IGNORECASE)
_NON_FILE_URI_RE = re.compile(r"^(?:https?:|//|data:|blob:|mailto:|tel:|javascript:|#)", re.IGNORECASE)

_CSS_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")
_CSS_EXTERNAL_IMPORT_RE = re.compile(
    r"""@import\s+(?:url\(\s*['"]?|['"])\s*(?:https?:|//)""",
    re.IGNORECASE,
)
_CSS_EXTERNAL_URL_RE = re.compile(
    r"""url\(\s*['"]?\s*(?:https?:|//)""",
    re.IGNORECASE,
)

_JS_TOKEN_RE = re.compile(
    r"""
    (?P<block_comment>/\*[\s\S]*?\*/)
    | (?P<line_comment>//[^\n]*)
    | (?P<dq>"(?:\\.|[^"\\\n])*")
    | (?P<sq>'(?:\\.|[^'\\\n])*')
    | (?P<bt>`(?:\\.|[^`\\])*`)
    """,
    re.VERBOSE,
)

_JS_STRING_CONST_RE = re.compile(
    r"""\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(["'`])((?:\\.|(?!\2)[\s\S])*)\2\s*;?""",
)
_JS_ARRAY_CONST_RE = re.compile(
    r"""\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*\[([\s\S]*?)\]\s*;?""",
)
_TEMPLATE_ASSET_REF_RE = re.compile(
    r"""["'](\.?/?assets/[A-Za-z0-9._/@%+-]+\.[A-Za-z0-9]+)["']""",
)

_UNSCOPED_IMG_SELECTOR_RE = re.compile(
    r"^(?:\*\s+|(?:html|body|main|section|article|figure|div)\s+)*img$",
    re.IGNORECASE,
)

_PRIVACY_UNIX_RE = re.compile(r"(?:/Users/|\\/Users\\/)")
_PRIVACY_WIN_RE = re.compile(r"c:(?:\\{1,2}|/)users(?:\\{1,2}|/)", re.IGNORECASE)

_FENCED_CODE_RE = re.compile(r"(?m)^[ ]{0,3}(`{3,}|~{3,})[^\n]*\n[\s\S]*?^[ ]{0,3}\1[ \t]*$")
_MD_REF_DEF_RE = re.compile(r"(?m)^[ ]{0,3}\[([^\]]+)\]:[ \t]*<?([^\s>]+)>?")
_MD_IMAGE_INLINE_RE = re.compile(
    r"""!\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)"""
)
_MD_IMAGE_REF_RE = re.compile(r"!\[([^\]]*)\]\[([^\]]*)\]")
_MD_LINK_INLINE_RE = re.compile(
    r"""(?<!!)\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)"""
)
_MD_LINK_REF_RE = re.compile(r"(?<!!)\[([^\]]+)\]\[([^\]]*)\]")
_SELF_REPO_GITHUB_URL_RE = re.compile(
    r"^https?://(?:github\.com/[^/]+/disparity-based-space-vagriant-image-deblurring/blob/[^/]+/"
    r"|raw\.githubusercontent\.com/[^/]+/disparity-based-space-vagriant-image-deblurring/[^/]+/)(.+)$",
    re.IGNORECASE,
)


class GifMetadata(NamedTuple):
    header: str
    width: int
    height: int
    image_descriptor_count: int
    gce_count: int


class _DocsHtmlInspector(HTMLParser):
    """Collect scripts, stylesheets, asset references, and DOM ancestor metadata."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._stack: list[tuple[str, set[str], str, bool]] = []
        self._in_style = False
        self._style_chunks: list[str] = []
        self.script_srcs: list[str] = []
        self.stylesheet_hrefs: list[str] = []
        self.inline_styles: list[str] = []
        self.src_attrs: list[tuple[str, str]] = []
        self.href_attrs: list[tuple[str, str]] = []
        self.data_asset_attrs: list[tuple[str, str, str]] = []
        self.slider_elements: list[dict[str, Any]] = []
        self.images: list[dict[str, Any]] = []

    def _is_slider_element(
        self, tag: str, attr_map: dict[str, str], classes: set[str], elem_id: str
    ) -> bool:
        if tag == "input" and attr_map.get("type", "").strip().lower() == "range":
            return True
        if elem_id and SLIDER_TOKEN_RE.search(elem_id):
            return True
        if any(SLIDER_TOKEN_RE.search(cls) for cls in classes):
            return True
        if any(
            attr.startswith("data-") and SLIDER_TOKEN_RE.search(attr)
            for attr in attr_map
        ):
            return True
        return False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {
            name.lower(): (value if value is not None else "")
            for name, value in attrs
        }
        classes = {c for c in attr_map.get("class", "").split() if c}
        elem_id = attr_map.get("id", "").strip()

        ancestor_classes: set[str] = set()
        in_slider_ancestor = False
        for _t, parent_classes, _pid, parent_is_slider in self._stack:
            ancestor_classes.update(parent_classes)
            if parent_is_slider:
                in_slider_ancestor = True

        is_slider = self._is_slider_element(tag_l, attr_map, classes, elem_id)
        if is_slider:
            self.slider_elements.append(
                {
                    "tag": tag_l,
                    "id": elem_id,
                    "classes": classes,
                    "ancestor_classes": ancestor_classes,
                }
            )

        if "src" in attr_map and attr_map["src"].strip():
            src_val = attr_map["src"].strip()
            self.src_attrs.append((tag_l, src_val))
            if tag_l == "script":
                self.script_srcs.append(src_val)

        if "href" in attr_map and attr_map["href"].strip():
            href_val = attr_map["href"].strip()
            self.href_attrs.append((tag_l, href_val))
            if tag_l == "link":
                rel_tokens = {
                    tok.lower() for tok in attr_map.get("rel", "").split() if tok
                }
                if "stylesheet" in rel_tokens:
                    self.stylesheet_hrefs.append(href_val)

        for name, value in attr_map.items():
            stripped = value.strip()
            if name.startswith("data-") and (
                stripped.startswith("assets/") or stripped.startswith("./assets/")
            ):
                self.data_asset_attrs.append((tag_l, name, stripped))

        if tag_l == "img":
            self.images.append(
                {
                    "src": attr_map.get("src", "").strip(),
                    "classes": classes,
                    "id": elem_id,
                    "ancestor_classes": ancestor_classes,
                    "in_slider": is_slider or in_slider_ancestor,
                }
            )

        if tag_l == "style":
            self._in_style = True
            self._style_chunks = []

        if tag_l not in VOID_HTML_ELEMENTS:
            self._stack.append((tag_l, classes, elem_id, is_slider or in_slider_ancestor))

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self._style_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "style" and self._in_style:
            self.inline_styles.append("".join(self._style_chunks))
            self._in_style = False
            self._style_chunks = []
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == tag_l:
                del self._stack[idx:]
                break


class _HtmlMediaExtractor(HTMLParser):
    """Extract <img src>, <source src>, and <a href> from Markdown HTML snippets."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.embedded_srcs: list[str] = []
        self.link_hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {
            name.lower(): (value.strip() if value is not None else "")
            for name, value in attrs
        }
        if tag_l in {"img", "source"} and attr_map.get("src"):
            self.embedded_srcs.append(attr_map["src"])
        elif tag_l == "a" and attr_map.get("href"):
            self.link_hrefs.append(attr_map["href"])


def _strip_css_comments(css_text: str) -> str:
    return _CSS_COMMENT_RE.sub(" ", css_text)


def _strip_js_comments(js_text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        if match.group("block_comment") or match.group("line_comment"):
            return " "
        return match.group(0)

    return _JS_TOKEN_RE.sub(_replace, js_text)


def _extract_js_string_literals(js_text: str) -> list[str]:
    literals: list[str] = []
    for match in _JS_TOKEN_RE.finditer(js_text):
        for group_name in ("dq", "sq", "bt"):
            token = match.group(group_name)
            if token is not None:
                literals.append(token[1:-1])
                break
    return literals


def _inline_js_string_constants(stripped_js: str) -> str:
    constants: dict[str, str] = {}
    for match in _JS_STRING_CONST_RE.finditer(stripped_js):
        name, quote, value = match.group(1), match.group(2), match.group(3)
        if quote == "`" and "${" in value:
            continue
        constants[name] = value

    if not constants:
        return stripped_js

    def _sub_arg(match: re.Match[str]) -> str:
        method = match.group(1)
        ident = match.group(2)
        if ident in constants:
            escaped = constants[ident].replace("\\", "\\\\").replace('"', '\\"')
            return f'{method}("{escaped}")'
        return match.group(0)

    return re.sub(
        r"\b(querySelectorAll|closest|matches|classList\.contains)\(\s*([A-Za-z_$][\w$]*)\s*\)",
        _sub_arg,
        stripped_js,
    )


def _find_matching_delimiter(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    in_quote: str | None = None
    escaped = False
    for idx in range(open_pos, len(text)):
        ch = text[idx]
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'", "`"):
            in_quote = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _extract_statement_body(text: str, pos: int) -> str:
    idx = pos
    while idx < len(text) and text[idx].isspace():
        idx += 1
    if idx >= len(text):
        return ""
    if text[idx] == "{":
        end = _find_matching_delimiter(text, idx, "{", "}")
        return text[idx : end + 1] if end != -1 else text[idx:]
    semi = text.find(";", idx)
    newline = text.find("\n", idx)
    candidates = [p for p in (semi, newline) if p != -1]
    end = min(candidates) if candidates else len(text)
    return text[idx : end + 1]


def _collect_if_blocks(code: str) -> list[tuple[int, int, str]]:
    blocks: list[tuple[int, int, str]] = []
    for match in re.finditer(r"\bif\s*\(", code):
        open_paren = match.end() - 1
        close_paren = _find_matching_delimiter(code, open_paren, "(", ")")
        if close_paren == -1:
            continue
        body = _extract_statement_body(code, close_paren + 1)
        blocks.append((open_paren, close_paren, body))
    return blocks


def _collect_filter_spans(code: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in re.finditer(r"\.filter\s*\(", code):
        open_paren = match.end() - 1
        close_paren = _find_matching_delimiter(code, open_paren, "(", ")")
        if close_paren != -1:
            spans.append((open_paren, close_paren))
    return spans


def _collect_function_bodies(code: str) -> list[tuple[str, int, int, bool]]:
    """Return (name, body_start, body_end, is_expression_arrow) tuples."""
    functions: list[tuple[str, int, int, bool]] = []
    for match in re.finditer(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\(", code):
        name = match.group(1)
        close_paren = _find_matching_delimiter(code, match.end() - 1, "(", ")")
        if close_paren == -1:
            continue
        idx = close_paren + 1
        while idx < len(code) and code[idx].isspace():
            idx += 1
        if idx < len(code) and code[idx] == "{":
            close_brace = _find_matching_delimiter(code, idx, "{", "}")
            if close_brace != -1:
                functions.append((name, idx, close_brace, False))

    for match in re.finditer(
        r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>\s*",
        code,
    ):
        name = match.group(1)
        start = match.end()
        if start < len(code) and code[start] == "{":
            close_brace = _find_matching_delimiter(code, start, "{", "}")
            if close_brace != -1:
                functions.append((name, start, close_brace, False))
        else:
            semi = code.find(";", start)
            end = semi if semi != -1 else len(code)
            functions.append((name, start, end, True))
    return functions


def _find_unscoped_img_queries(js_text: str) -> list[str]:
    inlined = _inline_js_string_constants(_strip_js_comments(js_text))
    unscoped: list[str] = []
    for match in re.finditer(
        r"""querySelectorAll\(\s*(["'`])((?:\\.|(?!\1)[\s\S])*)\1\s*\)""",
        inlined,
    ):
        selector = match.group(2)
        for part in selector.split(","):
            normalized = " ".join(part.split())
            if _UNSCOPED_IMG_SELECTOR_RE.match(normalized):
                unscoped.append(selector)
                break
    return unscoped


def _has_lightbox_slider_guard(js_text: str) -> bool:
    inlined = _inline_js_string_constants(_strip_js_comments(js_text))

    # 1. Selector-level :not(...) exclusion referencing slider/compare/loupe/no-lightbox
    if re.search(
        r":not\([^)]*(?:compare|slider|loupe|no-lightbox)[^)]*\)",
        inlined,
        re.IGNORECASE,
    ):
        return True

    # 2. Explicit data-no-lightbox opt-out check
    if re.search(
        r"""(?:dataset\.noLightbox|hasAttribute\(\s*["']data-no-lightbox["']\s*\))""",
        inlined,
    ):
        return True

    if_blocks = _collect_if_blocks(inlined)
    filter_spans = _collect_filter_spans(inlined)
    func_bodies = _collect_function_bodies(inlined)
    guard_helper_names: set[str] = set()

    # 3. Array constant of excluded slider/compare/loupe selectors/classes used in .some(...)
    array_guard_names: set[str] = set()
    for match in _JS_ARRAY_CONST_RE.finditer(inlined):
        arr_name, arr_body = match.group(1), match.group(2)
        if GUARD_TOKEN_RE.search(arr_body):
            array_guard_names.add(arr_name)
    for arr_name in array_guard_names:
        some_re = re.compile(rf"(!?\s*)\b{re.escape(arr_name)}\.some\s*\(")
        for match in some_re.finditer(inlined):
            open_paren = match.end() - 1
            close_paren = _find_matching_delimiter(inlined, open_paren, "(", ")")
            if close_paren == -1:
                continue
            callback_body = inlined[open_paren : close_paren + 1]
            if not re.search(r"\.(?:closest|matches|classList\.contains)\(", callback_body):
                continue
            is_negated = bool(match.group(1).strip())
            pos = match.start()
            if is_negated and any(start <= pos <= end for start, end in filter_spans):
                return True
            for cond_start, cond_end, body in if_blocks:
                if cond_start <= pos <= cond_end:
                    if not is_negated and re.search(r"\b(?:return|continue)\b", body):
                        return True
                    if is_negated and re.search(r"(?:lightbox-trigger|openLightbox)", body):
                        return True

    dom_check_re = re.compile(
        r"""(!?\s*)[\w$.]+\.(?:closest|matches|classList\.contains)\(\s*(["'`])((?:\\.|(?!\2)[^"'`])*)\2\s*\)"""
    )

    for match in dom_check_re.finditer(inlined):
        selector_arg = match.group(3)
        if not GUARD_TOKEN_RE.search(selector_arg):
            continue
        is_negated = bool(match.group(1).strip())
        pos = match.start()

        # Guard inside .filter(...) excluding slider/compare/loupe images
        if is_negated and any(start <= pos <= end for start, end in filter_spans):
            return True

        # Guard inside if (...)
        for cond_start, cond_end, body in if_blocks:
            if not (cond_start <= pos <= cond_end):
                continue
            if not is_negated and re.search(r"\b(?:return|continue)\b", body):
                return True
            if is_negated and re.search(r"(?:lightbox-trigger|openLightbox)", body):
                return True

        # Predicate helper returning the DOM guard check
        for fn_name, fn_start, fn_end, is_expr_arrow in func_bodies:
            if not (fn_start <= pos <= fn_end):
                continue
            prefix = inlined[fn_start:pos]
            if is_expr_arrow or re.search(r"\breturn\b[^;{}]*$", prefix):
                guard_helper_names.add(fn_name)

    for helper in guard_helper_names:
        ref_re = re.compile(rf"\b{re.escape(helper)}\b")
        for match in ref_re.finditer(inlined):
            pos = match.start()
            if any(start <= pos <= end for start, end in filter_spans):
                return True
        call_re = re.compile(rf"(!?\s*)\b{re.escape(helper)}\s*\(")
        for match in call_re.finditer(inlined):
            pos = match.start()
            for cond_start, cond_end, body in if_blocks:
                if cond_start <= pos <= cond_end and re.search(
                    r"\b(?:return|continue|lightbox-trigger|openLightbox)\b",
                    body,
                ):
                    return True
            for fn_name, fn_start, fn_end, _is_expr in func_bodies:
                if fn_name == "openLightbox" and fn_start <= pos <= fn_end:
                    return True

    return False


def _clean_relative_path(raw_ref: str) -> str:
    parsed_path = unquote(urlsplit(raw_ref.strip()).path)
    while parsed_path.startswith("./"):
        parsed_path = parsed_path[2:]
    return parsed_path


def _is_gif_reference(raw_ref: str) -> bool:
    return urlsplit(raw_ref.strip()).path.lower().endswith(".gif")


def _extract_readme_gifs(markdown_text: str) -> tuple[list[str], list[str]]:
    """Return (embedded_gifs, all_referenced_gifs) from Markdown outside code fences."""
    stripped = _FENCED_CODE_RE.sub("", markdown_text)
    ref_defs = {
        match.group(1).strip().lower(): match.group(2).strip()
        for match in _MD_REF_DEF_RE.finditer(stripped)
    }

    embedded: list[str] = []
    referenced: list[str] = []

    for match in _MD_IMAGE_INLINE_RE.finditer(stripped):
        target = match.group(1).strip()
        if _is_gif_reference(target):
            embedded.append(target)
            referenced.append(target)

    for match in _MD_IMAGE_REF_RE.finditer(stripped):
        label = (match.group(2) or match.group(1)).strip().lower()
        target = ref_defs.get(label, "")
        if target and _is_gif_reference(target):
            embedded.append(target)
            referenced.append(target)

    for match in _MD_LINK_INLINE_RE.finditer(stripped):
        target = match.group(1).strip()
        if _is_gif_reference(target):
            referenced.append(target)

    for match in _MD_LINK_REF_RE.finditer(stripped):
        label = (match.group(2) or match.group(1)).strip().lower()
        target = ref_defs.get(label, "")
        if target and _is_gif_reference(target):
            referenced.append(target)

    html_extractor = _HtmlMediaExtractor()
    html_extractor.feed(stripped)
    html_extractor.close()

    for src in html_extractor.embedded_srcs:
        if _is_gif_reference(src):
            embedded.append(src)
            referenced.append(src)

    for href in html_extractor.link_hrefs:
        if _is_gif_reference(href):
            referenced.append(href)

    return embedded, referenced


def _resolve_repo_gif_path(raw_ref: str) -> Path | None:
    stripped = raw_ref.strip()
    if _EXTERNAL_URL_RE.match(stripped):
        self_match = _SELF_REPO_GITHUB_URL_RE.match(stripped)
        if not self_match:
            return None
        rel = _clean_relative_path(self_match.group(1))
        return (REPO_ROOT / rel).resolve()
    rel = _clean_relative_path(stripped)
    return (REPO_ROOT / rel).resolve()


def _parse_gif_metadata(data: bytes) -> GifMetadata:
    """Parse a GIF87a/GIF89a byte stream using only Python stdlib."""
    if len(data) < 13:
        raise ValueError("GIF stream is shorter than the 13-byte header + LSD.")

    header_bytes = data[:6]
    if header_bytes not in (b"GIF87a", b"GIF89a"):
        raise ValueError(f"Unsupported GIF signature: {header_bytes!r}")

    width, height, packed, _bg_index, _pixel_aspect = struct.unpack_from(
        "<HHBBB", data, 6
    )
    pos = 13

    if packed & 0x80:
        gct_bytes = 3 * (1 << ((packed & 0x07) + 1))
        pos += gct_bytes
        if pos > len(data):
            raise ValueError("GIF stream truncated inside Global Color Table.")

    def _skip_subblocks(offset: int) -> int:
        while True:
            if offset >= len(data):
                raise ValueError("GIF stream truncated before sub-block size byte.")
            sub_size = data[offset]
            offset += 1
            if sub_size == 0:
                return offset
            offset += sub_size
            if offset > len(data):
                raise ValueError("GIF stream truncated inside data sub-block.")

    image_descriptor_count = 0
    gce_count = 0
    saw_trailer = False

    while pos < len(data):
        introducer = data[pos]
        pos += 1
        if introducer == 0x3B:  # Trailer
            saw_trailer = True
            break
        if introducer == 0x2C:  # Image Descriptor
            image_descriptor_count += 1
            if pos + 9 > len(data):
                raise ValueError("GIF stream truncated inside Image Descriptor.")
            _left, _top, _img_w, _img_h, img_packed = struct.unpack_from(
                "<HHHHB", data, pos
            )
            pos += 9
            if img_packed & 0x80:
                lct_bytes = 3 * (1 << ((img_packed & 0x07) + 1))
                pos += lct_bytes
                if pos > len(data):
                    raise ValueError("GIF stream truncated inside Local Color Table.")
            if pos >= len(data):
                raise ValueError("GIF stream truncated before LZW minimum code size.")
            pos += 1  # LZW minimum code size
            pos = _skip_subblocks(pos)
        elif introducer == 0x21:  # Extension Introducer
            if pos >= len(data):
                raise ValueError("GIF stream truncated before Extension Label.")
            label = data[pos]
            pos += 1
            if label == 0xF9:  # Graphic Control Extension
                gce_count += 1
            pos = _skip_subblocks(pos)
        else:
            raise ValueError(
                f"Unexpected GIF block introducer 0x{introducer:02x} at byte {pos - 1}."
            )

    if not saw_trailer:
        raise ValueError("GIF stream ended without 0x3B trailer byte.")

    return GifMetadata(
        header=header_bytes.decode("ascii"),
        width=width,
        height=height,
        image_descriptor_count=image_descriptor_count,
        gce_count=gce_count,
    )


def _iter_json_strings(node: Any):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str):
                yield key
            yield from _iter_json_strings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_json_strings(item)


class DocsSiteIntegrityTest(unittest.TestCase):
    def _parse_docs_index(self) -> _DocsHtmlInspector:
        index_path = DOCS_DIR / "index.html"
        self.assertTrue(index_path.is_file(), f"Missing {index_path}")
        inspector = _DocsHtmlInspector()
        inspector.feed(index_path.read_text(encoding="utf-8"))
        inspector.close()
        return inspector

    def test_zero_external_cdn_dependencies(self) -> None:
        inspector = self._parse_docs_index()

        external_scripts = [
            src for src in inspector.script_srcs if _EXTERNAL_URL_RE.match(src)
        ]
        self.assertEqual(
            external_scripts,
            [],
            f"docs/index.html must not load external scripts: {external_scripts}",
        )

        external_stylesheets = [
            href for href in inspector.stylesheet_hrefs if _EXTERNAL_URL_RE.match(href)
        ]
        self.assertEqual(
            external_stylesheets,
            [],
            f"docs/index.html must not load external stylesheets: {external_stylesheets}",
        )

        for style_block in inspector.inline_styles:
            clean_style = _strip_css_comments(style_block)
            self.assertIsNone(
                _CSS_EXTERNAL_IMPORT_RE.search(clean_style),
                "Inline <style> in docs/index.html must not contain external @import rules.",
            )
            self.assertIsNone(
                _CSS_EXTERNAL_URL_RE.search(clean_style),
                "Inline <style> in docs/index.html must not reference external URLs.",
            )

        css_path = DOCS_DIR / "styles.css"
        self.assertTrue(css_path.is_file(), f"Missing {css_path}")
        clean_css = _strip_css_comments(css_path.read_text(encoding="utf-8"))
        self.assertIsNone(
            _CSS_EXTERNAL_IMPORT_RE.search(clean_css),
            "docs/styles.css must not contain external @import url(http...) rules.",
        )
        self.assertIsNone(
            _CSS_EXTERNAL_URL_RE.search(clean_css),
            "docs/styles.css must not load external url(http...) resources.",
        )

    def test_all_local_docs_assets_exist(self) -> None:
        inspector = self._parse_docs_index()
        docs_root = DOCS_DIR.resolve()
        checked_paths: list[str] = []

        def _assert_docs_file(raw_ref: str, origin: str) -> None:
            rel_path = _clean_relative_path(raw_ref)
            self.assertTrue(rel_path, f"Empty asset reference in {origin}: {raw_ref!r}")
            resolved = (DOCS_DIR / rel_path).resolve()
            self.assertTrue(
                resolved.is_relative_to(docs_root),
                f"Asset path escapes docs/ in {origin}: {raw_ref!r}",
            )
            self.assertTrue(
                resolved.is_file(),
                f"Missing docs asset referenced in {origin}: {raw_ref!r} (expected {resolved})",
            )
            checked_paths.append(rel_path)

        for tag, src in inspector.src_attrs:
            if _NON_FILE_URI_RE.match(src):
                continue
            _assert_docs_file(src, f"docs/index.html <{tag} src>")

        for href in inspector.stylesheet_hrefs:
            if _NON_FILE_URI_RE.match(href):
                continue
            _assert_docs_file(href, "docs/index.html <link rel=stylesheet>")

        for tag, href in inspector.href_attrs:
            if _NON_FILE_URI_RE.match(href):
                continue
            rel_href = _clean_relative_path(href)
            if rel_href.startswith("assets/"):
                _assert_docs_file(href, f"docs/index.html <{tag} href>")

        for tag, attr_name, value in inspector.data_asset_attrs:
            if "${" in value:
                continue
            rel_val = _clean_relative_path(value)
            if rel_val.endswith("/"):
                resolved_dir = (DOCS_DIR / rel_val).resolve()
                self.assertTrue(
                    resolved_dir.is_dir(),
                    f"Missing docs asset dir in docs/index.html <{tag} {attr_name}>: {value!r}",
                )
            else:
                _assert_docs_file(value, f"docs/index.html <{tag} {attr_name}>")

        js_path = DOCS_DIR / "gallery.js"
        self.assertTrue(js_path.is_file(), f"Missing {js_path}")
        js_text = js_path.read_text(encoding="utf-8")
        for literal in _extract_js_string_literals(js_text):
            stripped = literal.strip()
            if stripped.startswith("assets/") or stripped.startswith("./assets/"):
                if "${" in stripped:
                    continue
                rel_js = _clean_relative_path(stripped)
                resolved_js = (DOCS_DIR / rel_js).resolve()
                self.assertTrue(
                    resolved_js.is_relative_to(docs_root),
                    f"Asset path escapes docs/ in docs/gallery.js: {literal!r}",
                )
                if rel_js.endswith("/") or (resolved_js.is_dir() and not Path(rel_js).suffix):
                    self.assertTrue(
                        resolved_js.is_dir(),
                        f"Missing docs asset directory in docs/gallery.js: {literal!r}",
                    )
                else:
                    _assert_docs_file(stripped, "docs/gallery.js")
                continue
            for embedded_match in _TEMPLATE_ASSET_REF_RE.finditer(literal):
                embedded_ref = embedded_match.group(1)
                if "${" not in embedded_ref:
                    _assert_docs_file(embedded_ref, "docs/gallery.js template string")

        self.assertGreater(
            len(checked_paths),
            0,
            "Expected at least one local asset reference in docs/index.html.",
        )

    def test_slider_and_lightbox_isolation(self) -> None:
        inspector = self._parse_docs_index()

        for elem in inspector.slider_elements:
            overlapping = elem["ancestor_classes"] & LIGHTBOX_CONTAINERS
            self.assertEqual(
                overlapping,
                set(),
                "Slider/compare/loupe element must not sit inside a lightbox container "
                f"({sorted(overlapping)}): <{elem['tag']} id={elem['id']!r} "
                f"class={sorted(elem['classes'])}>",
            )

        for img in inspector.images:
            if not img["in_slider"]:
                continue
            overlapping = img["ancestor_classes"] & LIGHTBOX_CONTAINERS
            self.assertEqual(
                overlapping,
                set(),
                f"Slider image {img['src']!r} sits inside lightbox container {sorted(overlapping)}.",
            )
            self.assertNotIn(
                "lightbox-trigger",
                img["classes"],
                f"Slider image {img['src']!r} must not carry the lightbox-trigger class.",
            )

        js_path = DOCS_DIR / "gallery.js"
        self.assertTrue(js_path.is_file(), f"Missing {js_path}")
        js_text = js_path.read_text(encoding="utf-8")

        unscoped_queries = _find_unscoped_img_queries(js_text)
        self.assertEqual(
            unscoped_queries,
            [],
            f"docs/gallery.js must not use unscoped img selectors: {unscoped_queries}",
        )

        self.assertTrue(
            _has_lightbox_slider_guard(js_text),
            "docs/gallery.js must explicitly guard lightbox binding/opening against "
            "slider/compare/loupe images (e.g., .compare-showcase / .compare-img / .loupe-img).",
        )

    def test_no_private_local_paths_in_docs_or_benchmarks(self) -> None:
        targets = [
            DOCS_DIR / "index.html",
            DOCS_DIR / "styles.css",
            DOCS_DIR / "gallery.js",
        ]
        benchmark_jsons = sorted(BENCHMARKS_DIR.rglob("*.json"))
        self.assertGreater(
            len(benchmark_jsons),
            0,
            "Expected at least one JSON file under benchmarks/.",
        )
        targets.extend(benchmark_jsons)

        for file_path in targets:
            self.assertTrue(file_path.is_file(), f"Missing expected file: {file_path}")
            content = file_path.read_text(encoding="utf-8")
            rel_label = file_path.relative_to(REPO_ROOT).as_posix()
            self.assertIsNone(
                _PRIVACY_UNIX_RE.search(content),
                f"Found absolute macOS /Users/ path in {rel_label}",
            )
            self.assertIsNone(
                _PRIVACY_WIN_RE.search(content),
                f"Found absolute Windows C:\\Users\\ path in {rel_label}",
            )
            if file_path.suffix == ".json":
                parsed = json.loads(content)
                for text in _iter_json_strings(parsed):
                    self.assertNotIn(
                        "/Users/",
                        text,
                        f"Found /Users/ path in parsed JSON value of {rel_label}",
                    )
                    self.assertIsNone(
                        _PRIVACY_WIN_RE.search(text),
                        f"Found C:\\Users\\ path in parsed JSON value of {rel_label}",
                    )

    def test_chrome_media_guardrail(self) -> None:
        # 1. Zero .mp4, .mov, or .webm files anywhere in repo (excluding .git and .venv)
        forbidden_videos: list[str] = []
        for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDED_REPO_DIRS]
            for filename in filenames:
                if Path(filename).suffix.lower() in FORBIDDEN_VIDEO_EXTENSIONS:
                    full_path = Path(dirpath) / filename
                    forbidden_videos.append(full_path.relative_to(REPO_ROOT).as_posix())
        self.assertEqual(
            forbidden_videos,
            [],
            f"Repository must not contain video files (.mp4/.mov/.webm): {forbidden_videos}",
        )

        # 2. README.md embeds at most ONE .gif file and never references a missing GIF
        self.assertTrue(README_PATH.is_file(), f"Missing {README_PATH}")
        readme_text = README_PATH.read_text(encoding="utf-8")
        embedded_gifs, referenced_gifs = _extract_readme_gifs(readme_text)
        self.assertLessEqual(
            len(embedded_gifs),
            1,
            f"README.md must embed at most one GIF, found {len(embedded_gifs)}: {embedded_gifs}",
        )

        gifs_to_validate: set[Path] = set()
        for gif_ref in referenced_gifs:
            resolved = _resolve_repo_gif_path(gif_ref)
            self.assertIsNotNone(
                resolved,
                f"README.md references an external GIF outside this repository: {gif_ref!r}",
            )
            assert resolved is not None
            self.assertTrue(
                resolved.is_relative_to(REPO_ROOT.resolve()),
                f"README.md GIF path escapes repository root: {gif_ref!r}",
            )
            self.assertTrue(
                resolved.is_file(),
                f"README.md references a missing GIF: {gif_ref!r} (expected {resolved})",
            )
            gifs_to_validate.add(resolved)

        default_demo_gif = (DOCS_DIR / "assets" / "demo-cli-restore.gif").resolve()
        if default_demo_gif.exists():
            gifs_to_validate.add(default_demo_gif)

        # 3. Validate GIF binary header, width <= 720, frames <= 60, size <= 2 MiB
        for gif_path in sorted(gifs_to_validate):
            rel_label = gif_path.relative_to(REPO_ROOT.resolve()).as_posix()
            raw_bytes = gif_path.read_bytes()
            self.assertGreater(len(raw_bytes), 0, f"GIF file is empty: {rel_label}")
            self.assertLessEqual(
                len(raw_bytes),
                MAX_GIF_BYTES,
                f"GIF {rel_label} exceeds {MAX_GIF_BYTES} bytes ({len(raw_bytes)} bytes).",
            )
            meta = _parse_gif_metadata(raw_bytes)
            self.assertIn(meta.header, ("GIF87a", "GIF89a"))
            self.assertGreater(meta.width, 0, f"GIF {rel_label} has zero width.")
            self.assertGreater(meta.height, 0, f"GIF {rel_label} has zero height.")
            self.assertLessEqual(
                meta.width,
                MAX_GIF_WIDTH,
                f"GIF {rel_label} logical screen width {meta.width} exceeds {MAX_GIF_WIDTH}px.",
            )
            self.assertGreaterEqual(
                meta.image_descriptor_count,
                1,
                f"GIF {rel_label} contains zero Image Descriptor frames.",
            )
            self.assertLessEqual(
                meta.image_descriptor_count,
                MAX_GIF_FRAMES,
                f"GIF {rel_label} has {meta.image_descriptor_count} Image Descriptor frames "
                f"(limit {MAX_GIF_FRAMES}).",
            )
            self.assertLessEqual(
                meta.gce_count,
                MAX_GIF_FRAMES,
                f"GIF {rel_label} has {meta.gce_count} Graphic Control Extensions "
                f"(limit {MAX_GIF_FRAMES}).",
            )

    def test_gif_binary_parser_handles_multiframe_gif89a(self) -> None:
        # Synthetic 2-frame 320x240 GIF89a with 2-color GCT, NETSCAPE2.0 app ext,
        # 2 Graphic Control Extensions, 2 Image Descriptors, and 0x3B trailer.
        gct = bytes([0, 0, 0, 255, 255, 255])
        netscape_ext = b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"
        gce = b"\x21\xf9\x04\x00\x0a\x00\x00\x00"
        # 1x1 Image Descriptor (no LCT) + LZW min code size 2 + 2-byte sub-block + terminator
        img_frame = (
            b"\x2c"
            + struct.pack("<HHHHB", 0, 0, 1, 1, 0)
            + b"\x02\x02\x4c\x01\x00"
        )
        synthetic_gif = (
            b"GIF89a"
            + struct.pack("<HHBBB", 320, 240, 0x80, 0, 0)
            + gct
            + netscape_ext
            + gce
            + img_frame
            + gce
            + img_frame
            + b"\x3b"
        )
        meta = _parse_gif_metadata(synthetic_gif)
        self.assertEqual(meta.header, "GIF89a")
        self.assertEqual(meta.width, 320)
        self.assertEqual(meta.height, 240)
        self.assertEqual(meta.image_descriptor_count, 2)
        self.assertEqual(meta.gce_count, 2)

        with self.assertRaises(ValueError):
            _parse_gif_metadata(b"PNG\r\n\x1a\n" + b"\x00" * 20)


if __name__ == "__main__":
    unittest.main()
