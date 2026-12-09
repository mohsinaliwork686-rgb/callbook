"""The calls page and one call's page: plain HTML from the call log, every value escaped."""

from __future__ import annotations

import json
from html import escape
from statistics import median
from urllib.parse import quote

from callbook.calls import CallRecord, money

STYLE = """
:root { --ink: #1d232a; --muted: #5b6672; --line: #d9dee3; --bg: #ffffff; --soft: #f4f6f8;
  --accent: #0b6e4f; --warn: #a1460c; }
@media (prefers-color-scheme: dark) {
  :root { --ink: #e6e9ec; --muted: #9aa5b1; --line: #33393f; --bg: #15191d; --soft: #1e2328;
    --accent: #4cc39a; --warn: #f0a46c; }
}
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 960px; padding: 24px 16px 48px; background: var(--bg);
  color: var(--ink); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
h1 { font-size: 22px; margin: 0 0 4px; }
p.sub { color: var(--muted); margin: 0 0 20px; }
a { color: var(--accent); }
table { width: 100%; border-collapse: collapse; }
th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--line);
  vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 13px; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.wrap { overflow-x: auto; }
ol.events { list-style: none; padding: 0; margin: 0; }
ol.events li { display: grid; grid-template-columns: 64px 110px 1fr; gap: 8px; padding: 6px 0;
  border-bottom: 1px solid var(--line); }
.t { color: var(--muted); font-variant-numeric: tabular-nums; }
.who { font-weight: 600; }
.tool code, .args { font-size: 13px; overflow-wrap: anywhere; }
.refused, .cut { color: var(--warn); }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 4px 16px; }
dt { color: var(--muted); }
dd { margin: 0; }
"""


def page(title: str, body: str) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>{STYLE}</style></head><body>{body}</body></html>"
    )


def token_query(token: str | None) -> str:
    return f"?token={quote(token)}" if token else ""


def seconds(ms: float) -> str:
    return f"{ms / 1000:.2f} s"


def calls_page(records: list[CallRecord], token: str | None) -> str:
    q = token_query(token)
    rows = []
    for r in records:
        t = r.totals
        sounds = r.first_sound_latencies()
        rows.append(
            "<tr>"
            f'<td><a href="/calls/{quote(r.id)}{q}">{escape(r.started_at)}</a></td>'
            f"<td>{escape(r.channel)}</td>"
            f"<td>{escape(r.outcome or 'not ended')}</td>"
            f'<td class="num">{seconds(median(sounds)) if sounds else "–"}</td>'
            f'<td class="num">{r.barge_ins()}</td>'
            f'<td class="num">{t.model_calls}</td>'
            f'<td class="num">{escape(money(t.total_cost))}</td>'
            "</tr>"
        )
    table = (
        '<div class="wrap"><table><thead><tr><th>Started</th><th>Channel</th><th>Outcome</th>'
        '<th class="num">First sound (median)</th><th class="num">Barge-ins</th>'
        '<th class="num">Model calls</th><th class="num">Cost</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        if rows
        else "<p>No calls yet.</p>"
    )
    body = (
        "<h1>Calls</h1>"
        f'<p class="sub">The call log, newest first. <a href="/{q}">Back to the demo</a></p>'
        f"{table}"
    )
    return page("callbook calls", body)


def call_page(record: CallRecord, token: str | None) -> str:
    q = token_query(token)
    items = []
    for event in record.events:
        data = event.data
        at = f'<span class="t">{event.t_ms / 1000:.2f}s</span>'
        if event.kind == "agent":
            cut = ' <span class="cut">(cut off)</span>' if data.get("interrupted") else ""
            items.append(
                f'<li>{at}<span class="who">receptionist</span>'
                f"<span>{escape(data['text'])}{cut}</span></li>"
            )
        elif event.kind == "caller":
            items.append(
                f'<li>{at}<span class="who">caller</span><span>{escape(data["text"])}</span></li>'
            )
        elif event.kind == "tool":
            error = escape(str(data["result"].get("error")))
            verdict = "ok" if data["ok"] else f'<span class="refused">refused: {error}</span>'
            args = escape(json.dumps(data["arguments"], ensure_ascii=False))
            name = escape(data["name"])
            items.append(
                f'<li class="tool">{at}<span class="who">tool</span><span><code>{name}</code> '
                f'<span class="args">{args}</span> → {verdict}</span></li>'
            )
        elif event.kind == "handover":
            items.append(
                f'<li>{at}<span class="who">hand-over</span><span>to {escape(data["to"])} '
                f"({escape(data['reason'])}): {escape(data['summary'])}</span></li>"
            )
        elif event.kind == "error":
            items.append(
                f'<li>{at}<span class="who">error</span>'
                f'<span class="refused">{escape(data["message"])}</span></li>'
            )
    t = record.totals
    firsts = record.turn_latencies()
    sounds = record.first_sound_latencies()
    facts = [
        ("Channel", escape(record.channel)),
        ("Outcome", escape(record.outcome or "not ended")),
        ("Started", escape(record.started_at)),
        (
            "Model calls",
            f"{t.model_calls} ({t.usage.prompt_tokens:,} tokens in, {t.usage.output_tokens:,} out)",
        ),
        ("Tool calls", str(t.tool_calls)),
        ("First text, per turn", ", ".join(seconds(ms) for ms in firsts) or "–"),
        ("First sound, per turn", ", ".join(seconds(ms) for ms in sounds) or "–"),
        ("Barge-ins", str(record.barge_ins())),
        (
            "Cost",
            f"{escape(money(t.total_cost))} (model {escape(money(t.model_cost))}, speech "
            f"{escape(money(t.speech_cost))}, phone {escape(money(t.phone_cost))})",
        ),
    ]
    facts_html = "".join(f"<dt>{name}</dt><dd>{value}</dd>" for name, value in facts)
    body = (
        f"<h1>Call {escape(record.id)}</h1>"
        f'<p class="sub"><a href="/calls{q}">All calls</a></p>'
        f"<dl>{facts_html}</dl><h2>What happened</h2>"
        f'<ol class="events">{"".join(items)}</ol>'
    )
    return page(f"callbook call {record.id}", body)
