"""Zero-dependency list-compatible rich HTML/ASCII/Markdown table container."""

from __future__ import annotations

import html
from typing import Any, Callable, Mapping, Sequence


def _format_cell(val: Any) -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, bool):
        return str(val).lower()
    if isinstance(val, int):
        return f"{val:,}" if abs(val) >= 10000 else str(val)
    if isinstance(val, float):
        if abs(val) >= 1000 or (val != 0.0 and abs(val) < 1e-4):
            return f"{val:.4g}"
        return f"{val:.6f}".rstrip("0").rstrip(".") if abs(val) < 1 else f"{val:.4f}"
    return str(val)


def _is_numeric_col(rows: Sequence[dict[str, Any]], key: str) -> bool:
    for r in rows:
        v = r.get(key)
        if v is None:
            continue
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return False


class DisplayTable(list):
    """A ``list[dict]`` subclass that renders cleanly in Jupyter/Colab HTML and terminals."""

    def __init__(
        self,
        rows: Sequence[dict[str, Any]] = (),
        *,
        columns: Sequence[tuple[str, str]] | None = None,
        title: str | None = None,
        subtitle: str | None = None,
        footnote: str | None = None,
        subtables: Sequence[DisplayTable] | None = None,
        formatters: Mapping[str, Callable[[Any], str]] | None = None,
        highlight_row: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        super().__init__(rows)
        self.columns: list[tuple[str, str]] | None = (
            [(str(k), str(h)) for k, h in columns] if columns is not None else None
        )
        self.title = title
        self.subtitle = subtitle
        self.footnote = footnote
        self.subtables: list[DisplayTable] = list(subtables) if subtables else []
        self.formatters: dict[str, Callable[[Any], str]] = (
            dict(formatters) if formatters is not None else {}
        )
        self.highlight_row = highlight_row

    def _render_cell(self, key: str, val: Any) -> str:
        if val is None or val == "":
            return "—"
        if key in self.formatters:
            return str(self.formatters[key](val))
        return _format_cell(val)

    def _effective_columns(self) -> list[tuple[str, str]]:
        if self.columns is not None:
            return list(self.columns)
        seen: list[str] = []
        for row in self:
            for k in row.keys():
                if k not in seen:
                    seen.append(str(k))
        return [(k, k) for k in seen]

    def _repr_html_(self) -> str:
        cols = self._effective_columns()
        parts: list[str] = [
            '<div style="margin:6px 0;font-family:system-ui,-apple-system,sans-serif;color:inherit;">'
        ]
        if self.title:
            parts.append(
                f'<div style="font-weight:600;font-size:14px;margin-bottom:4px;">'
                f"{html.escape(self.title)}</div>"
            )
        if self.subtitle:
            parts.append(
                f'<div style="font-size:12px;opacity:0.75;margin-bottom:6px;">'
                f"{html.escape(self.subtitle)}</div>"
            )

        if not self or not cols:
            parts.append('<div style="font-style:italic;opacity:0.7;">No records.</div>')
        else:
            numeric_flags = [_is_numeric_col(self, key) for key, _ in cols]
            parts.append(
                '<table style="border-collapse:collapse;font-size:13px;color:inherit;width:auto;">'
            )
            parts.append("<thead><tr>")
            for (_key, header), is_num in zip(cols, numeric_flags):
                align = "right" if is_num else "left"
                parts.append(
                    f'<th style="text-align:{align};padding:6px 12px;'
                    "border-bottom:2px solid rgba(128,128,128,0.45);"
                    'background:rgba(128,128,128,0.12);font-weight:600;white-space:nowrap;">'
                    f"{html.escape(header)}</th>"
                )
            parts.append("</tr></thead><tbody>")
            for idx, row in enumerate(self):
                if self.highlight_row is not None and self.highlight_row(row):
                    bg = "background:rgba(46,160,67,0.14);font-weight:600;"
                elif idx % 2 == 1:
                    bg = "background:rgba(128,128,128,0.05);"
                else:
                    bg = ""
                parts.append(f'<tr style="{bg}">')
                for (key, _header), is_num in zip(cols, numeric_flags):
                    align = "right" if is_num else "left"
                    cell = html.escape(self._render_cell(key, row.get(key)))
                    parts.append(
                        f'<td style="text-align:{align};padding:5px 12px;'
                        "border-bottom:1px solid rgba(128,128,128,0.22);"
                        f'white-space:nowrap;">{cell}</td>'
                    )
                parts.append("</tr>")
            parts.append("</tbody></table>")

        if self.footnote:
            parts.append(
                f'<div style="font-size:12px;opacity:0.8;margin-top:6px;">'
                f"{html.escape(self.footnote)}</div>"
            )

        for sub in self.subtables:
            parts.append('<div style="margin-top:10px;">')
            parts.append(sub._repr_html_())
            parts.append("</div>")

        parts.append("</div>")
        return "".join(parts)

    def to_markdown(self) -> str:
        cols = self._effective_columns()
        lines: list[str] = []
        if self.title:
            lines.append(f"### {self.title}")
        if not self or not cols:
            lines.append("_No records._")
        else:
            numeric_flags = [_is_numeric_col(self, key) for key, _ in cols]
            headers = [h for _, h in cols]
            aligns = ["---:" if is_num else "---" for is_num in numeric_flags]
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("|" + "|".join(aligns) + "|")
            for row in self:
                cells = [self._render_cell(key, row.get(key)) for key, _ in cols]
                lines.append("| " + " | ".join(cells) + " |")
        if self.footnote:
            lines.append(self.footnote)
        for sub in self.subtables:
            lines.append("")
            lines.append(sub.to_markdown())
        return "\n".join(lines)

    def __str__(self) -> str:
        cols = self._effective_columns()
        lines: list[str] = []
        if self.title:
            lines.append(self.title)
        if not self or not cols:
            lines.append("No records.")
        else:
            numeric_flags = [_is_numeric_col(self, key) for key, _ in cols]
            rendered_rows = [
                [self._render_cell(key, row.get(key)) for key, _ in cols] for row in self
            ]
            widths = [
                max(len(h), *(len(r[i]) for r in rendered_rows))
                for i, (_, h) in enumerate(cols)
            ]
            header_line = "  ".join(
                (h.rjust(widths[i]) if numeric_flags[i] else h.ljust(widths[i]))
                for i, (_, h) in enumerate(cols)
            )
            lines.append(header_line)
            lines.append("-" * len(header_line))
            for r in rendered_rows:
                lines.append(
                    "  ".join(
                        (r[i].rjust(widths[i]) if numeric_flags[i] else r[i].ljust(widths[i]))
                        for i in range(len(cols))
                    )
                )
        if self.footnote:
            lines.append(self.footnote)
        for sub in self.subtables:
            lines.append("")
            lines.append(str(sub))
        return "\n".join(lines)

    def to_dataframe(self) -> Any:
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("pandas is required for DisplayTable.to_dataframe().") from exc
        cols = self._effective_columns()
        records = [{h: row.get(k) for k, h in cols} for row in self]
        return pd.DataFrame.from_records(records)


class RichText:
    """Wrapper around ASCII text that renders an attached HTML object in notebooks."""

    def __init__(self, text: str, *, html_obj: Any = None) -> None:
        self.text = str(text)
        self._html_obj = html_obj

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return self.text

    def __contains__(self, item: str) -> bool:
        return item in self.text

    def __len__(self) -> int:
        return len(self.text)

    def _repr_html_(self) -> str:
        if self._html_obj is not None and hasattr(self._html_obj, "_repr_html_"):
            return str(self._html_obj._repr_html_())
        return f"<pre>{html.escape(self.text)}</pre>"


__all__ = ["DisplayTable", "RichText"]
