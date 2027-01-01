"""Render the local acceptance report, with no network calls or external assets."""

import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent


class CheckLocal(HTMLParser):
    def handle_starttag(self, tag, attrs):
        path = unquote(dict(attrs).get("src" if tag == "img" else "href", "").split("#")[0])
        if path and not (ROOT / path).is_file():
            raise FileNotFoundError(path)


LAYOUT = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PAGE_TITLE · 固定模型开发集回放</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f5;color:#1e303b;margin:0;font:16px/1.82 system-ui,"PingFang SC",sans-serif}
main{max-width:1060px;margin:auto;background:white;padding:50px clamp(18px,6vw,76px) 80px}
nav{display:flex;flex-wrap:wrap;gap:6px 15px;font-size:14px;margin:8px 0 24px}
nav a{font-weight:550;text-decoration:none}nav a:hover{text-decoration:underline}
nav.sections{background:#f1f5f6;padding:10px 15px;font-size:13px;gap:3px 16px}
section{position:sticky;top:0;padding:10px 0 1px;background:white;border-bottom:1px solid #d2dddd;z-index:2}
section nav{margin:0 0 8px}
h2{scroll-margin-top:84px}p,li{overflow-wrap:anywhere}
header{display:flex;justify-content:space-between;color:#006b85;font-weight:700;letter-spacing:1.4px;font-size:12px;
border-bottom:3px solid #006b85;padding-bottom:13px;gap:16px}h1,h2,h3{line-height:1.4}
h1{font-size:clamp(26px,4vw,36px);margin:.8em 0;text-wrap:balance}h2{font-size:23px;margin:2.1em 0 .75em;padding-top:16px;
border-top:1px solid #b9cacc}h3{font-size:18px;margin:1.5em 0 .65em}strong{color:#00566e}
a{color:#006980;text-underline-offset:3px}li{padding-bottom:5px}img{width:100%;max-width:850px;display:block;margin:auto}
.table{overflow:auto;margin:22px 0}table{width:100%;border-collapse:collapse;font-size:14px;
font-variant-numeric:tabular-nums;line-height:1.6}th,td{padding:9px 10px;text-align:right;
border-bottom:1px solid #d6e0e3;min-width:58px}th{color:#124b59;background:#e6f1f1;font-weight:600}
td:first-child,th:first-child{text-align:left}tbody tr:nth-child(even){background:#f7f9fa}
body.appendix :is(td,th){text-align:left;vertical-align:top}
body.appendix :is(td,th):first-child{min-width:110px}
@media(max-width:700px){td,th{white-space:nowrap}body.appendix :is(td,th){white-space:normal;min-width:160px}
body.main :is(td,th):first-child{position:sticky;left:0;white-space:normal;min-width:72px;background:#f0f6f6}
main{padding-top:18px}header{letter-spacing:0!important;font-size:11px!important}nav{gap:3px 10px;font-size:13px}}
blockquote{margin:20px 0;padding:2px 22px;background:#eff7f7;border-left:4px solid #006b85}
code{font: .88em/1.55 ui-monospace,Menlo,monospace;overflow-wrap:anywhere}
pre{padding:15px;background:#f2f6f8;white-space:pre-wrap;overflow-wrap:anywhere}
@media print{section,nav{display:none}body{font-size:10.5pt;background:#fff}main{padding:0;max-width:none}table{font-size:8.6pt}
thead{display:table-header-group}tr,blockquote,img,pre{break-inside:avoid}h2,h3{break-after:avoid}
th,td{padding:4px 5px}.table{overflow:visible}img{width:95%}}
</style></head><body class="PAGE_CLASS"><main id="top"><header><span>TENSILE · V3.1</span><span>TA-V31-9-M0-M8-20270101</span></header>
<section><nav><a href="report.html">验收报告</a><a href="cases.html">逐拍对照</a><a href="fields.html">数据表与字段</a>
<a href="review.html">独立审查</a><a href="#top">回到页首 ↑</a></nav></section>
PAGE_BODY</main></body></html>
"""


def render(name, dest):
    text = (ROOT / (name + ".md")).read_text()
    body = MarkdownIt("commonmark", {"html": False}).enable("table").render(text)
    CheckLocal().feed(body)
    body = body.replace('href="fields.md"', 'href="fields.html"').replace(
        'href="review.md"', 'href="review.html"'
    )
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    # The Markdown documents have short, plain second-level headings.
    links = []

    def section(match):
        anchor = f"section-{len(links) + 1}"
        links.append(f'<a href="#{anchor}">{match[1]}</a>')
        return f'<h2 id="{anchor}">{match[1]}</h2>'

    body = re.sub(r"<h2>(.*?)</h2>", section, body)
    body = body.replace("</h1>", '</h1><nav class="sections">' + "".join(links) + "</nav>")
    title = re.search(r"<h1>(.*?)</h1>", body)[1]
    page = LAYOUT.replace("PAGE_TITLE", title).replace(
        "PAGE_CLASS", "main" if name == "README" else "appendix"
    )
    (ROOT / (dest + ".html")).write_text(page.replace("PAGE_BODY", body))


if __name__ == "__main__":
    for origin, dest in (("fields", "fields"), ("review", "review"), ("README", "report")):
        render(origin, dest)
    for dest in ("report", "fields", "review"):
        CheckLocal().feed((ROOT / (dest + ".html")).read_text())
