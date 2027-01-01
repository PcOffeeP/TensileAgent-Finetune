"""Build a local read-only event viewer from the two signed result tables, without rescoring."""

import csv
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    base = HERE / "results"
    receipt = json.loads((base / "receipt.json").read_bytes())
    p = base / f"{name}.csv"
    if sha256(p.read_bytes()).hexdigest() != receipt["table_sha256"][p.name]:
        raise ValueError(f"changed result: {p}")
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def payload():
    groups = defaultdict(dict)
    for r in read("sources"):
        if r["event"] != "exact":
            continue
        sid, name = r["source_id"], r["config"]
        if name in groups[sid]:
            raise ValueError("duplicate source summary")
        groups[sid][name] = {
            k: r[k]
            for k in (
                "fold",
                "material",
                "event_time",
                "first_tick",
                "transitions",
                "exact",
                "exact_detected",
                "delay",
                "fp_episodes",
            )
        }
        groups[sid][name]["rows"] = []
    for row in read("event_windows"):
        g = groups[row["source_id"]][row["config"]]
        if g["fold"] != row["fold"] or g["event_time"] != row["tf"]:
            raise ValueError("event identity mismatch")
        g["rows"].append(
            {k: row[k] for k in ("t", "dt", "truth", "prediction", "indices", "post", "state_logits")}
        )
    if len(groups) != 65:
        raise ValueError("expected 65 exact events")
    for group in groups.values():
        if set(group) != {f"M{i}" for i in range(9)}:
            raise ValueError("missing configuration")
        windows = {tuple((r["t"], r["dt"], r["truth"]) for r in v["rows"]) for v in group.values()}
        if len(windows) != 1 or not group["M0"]["rows"]:
            raise ValueError("different reference clock")
    if sum(len(g["M0"]["rows"]) for g in groups.values()) != 306:
        raise ValueError("incomplete event windows")
    return json.dumps(groups, ensure_ascii=False, sort_keys=True, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>精确事件逐拍对照 · V3.1</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1210px;padding:30px clamp(12px,4vw,48px);
font:15px/1.65 system-ui,"PingFang SC",sans-serif;color:#203142;background:#fff;font-variant-numeric:tabular-nums}
a{color:#06667b}header{border-bottom:2px solid #087386;display:flex;justify-content:space-between;align-items:center;
font-size:13px;padding:0 0 13px;gap:12px}h1{font-size:clamp(23px,4vw,30px);line-height:1.3;margin:25px 0 7px}
p{margin:6px 0 12px}small,.muted{color:#536678}button,select{font:inherit;color:inherit;cursor:pointer}
nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:20px 0 10px}
nav>*{border:1px solid #a5b9c2;background:white;padding:6px 11px;border-radius:6px;min-height:38px}
nav select{font-weight:650;max-width:100%}nav button:disabled{opacity:.4;cursor:default}
#meta{padding:6px 0 14px;color:#265669;font-weight:600}
.scroll{overflow-x:auto;border-top:1px solid #b4c6ca;border-bottom:1px solid #b4c6ca;margin-bottom:14px}
table{border-collapse:separate;border-spacing:0;width:100%;min-width:740px;text-align:center;font-size:14px}
td,th{border-bottom:1px solid #dfe7e8;padding:3px 5px;white-space:nowrap}
thead th{background:#edf4f5;padding:7px 6px}thead tr:nth-child(2) th{background:#e0edef}
tbody tr:last-child>*{border-bottom:none}th:first-child{text-align:left;position:sticky;left:0;z-index:1;padding-left:10px}
tbody th:first-child{background:#fff}th small{font-weight:400;margin-left:6px}
td button{background:#f3f6f7;width:100%;border:0;padding:5px 8px;border-radius:4px;font-size:13px}
td button small{margin-left:6px;color:inherit}td button.hit{color:#005666;background:#def0ef}
td button.error{color:#963c0c;background:#fff0e3}td button.other{color:#4d566a;background:#ebedf4}
td button.active,td button:hover{box-shadow:inset 0 0 0 2px #173a58}
#selection{border-left:3px solid #006d80;background:#f2f7f8;padding:14px 18px;margin:14px 0;overflow-wrap:anywhere}
#selection b{font-size:16px;color:#075970}#selection span{display:block;margin-top:4px}
#selection code{font-family:ui-monospace,Menlo,monospace;font-size:13px}
footer{font-size:13px;border-top:1px solid #dce5e8;margin-top:20px;padding-top:15px;line-height:1.9}
@media(max-width:630px){body{padding-top:18px;font-size:14px}nav>*{font-size:13px}nav select{width:100%}
header{font-size:12px}th:first-child small{display:block;margin-left:0}td,th{padding:2px 4px}#selection{padding:12px}}
</style></head>
<body><header><a href="report.html">← 返回验收报告</a><span>V3.1 · 真实 V2 开发集 · 固定模型</span></header>
<h1>精确事件逐拍对照</h1>
<p>65 个来源，9 种抽帧配置。表头为相对断裂时刻的秒数，格内为 H1 预测及 16 帧中断后帧的张数。窄屏可左右滑动表格。</p>
<nav><select id="sources" aria-label="选择来源"></select><button id="prev">上一来源</button><button id="next">下一来源</button>
<select id="focus" aria-label="选择高亮配置"></select></nav>
<div id="meta"></div>
<div class="scroll"><table id="window" aria-label="九组断裂窗口逐拍对照"></table></div>
<p class="muted">青色为可判拍的正确报断，橙色为可判拍的错报或未检出。灰紫色表示真值不可判或模型无法判断。选择任一拍可查看具体输入。</p>
<section id="selection" aria-live="polite"></section>
<footer>原相位，窗口为断裂前 1 秒至断裂后 1.5 秒。转移和最终检出取自完整回放，最终检出可以晚于这里展示的窗口。无观察机会的事件不计入漏检。帧号从 0 开始。<br>
<a href="results/event_windows.csv">下载事件窗口表</a>　<a href="results/sources.csv">下载完整来源指标</a></footer>
<script type="application/json" id="rows">PAYLOAD</script>
<script>
'use strict';
const data = JSON.parse(document.getElementById('rows').textContent);
const el = id => document.getElementById(id), ids=Object.keys(data), drop=el('sources'), focus=el('focus');
const names=['12+4 / 2 s','16+0','10+6 / 2 s','8+8 / 2 s','4+12 / 2 s','12+4 / 1 s','12+4 / 0.5 s','8+8 / 1 s','8+8 / 0.5 s'];
const states={'未断裂':'未断','发生断裂':'已断','无法判断':'未判'};
const signed=t=> (t>0?'+':'')+Number(t).toFixed(3);
const put=(root,tag,value,cls)=>{let x=document.createElement(tag);x.textContent=value;if(cls)x.className=cls;root.appendChild(x);return x};
ids.forEach((s,i)=>{const m=data[s].M0;drop.add(new Option(s+' · Fold '+m.fold+' · '+m.material+(m.exact==='0'?' · 无机会':''),s))});
names.forEach((s,i)=>focus.add(new Option('M'+i+'　'+s,'M'+i)));
function detail(m,i){
 const d=data[drop.value][m], r=d.rows[i], pane=el('selection');
 focus.value=m;pane.replaceChildren();
 document.querySelectorAll('td button').forEach(b=>{const active=b.id===m+'_'+i;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active))});
 put(pane,'b',drop.value+'　'+m+'　决策时刻 '+r.t+' s　真值 '+r.truth+'　预测 '+r.prediction);
 const f=put(pane,'span','16 个输入帧号　');put(f,'code',r.indices.split(' ').join('  '));
 const l=put(pane,'span','H1 原始 logits（未断裂、发生断裂、无法判断）　');put(l,'code',r.state_logits);
 put(pane,'span','本拍含 '+r.post+' 张断后帧。完整回放中有 '+d.fp_episodes+' 段未断误报。'+
 (d.exact==='0'?'无可判断后拍。':d.exact_detected==='1'?'首次检出延迟 '+Number(d.delay).toFixed(3)+' s。':'有可判断后拍，最终未检出。'));
}
function render(){
 const s=drop.value, block=data[s], first=block.M0, i=ids.indexOf(s);
 el('prev').disabled=i===0;el('next').disabled=i===ids.length-1;
 el('meta').textContent=(i+1)+' / '+ids.length+'　'+s+'　Fold '+first.fold+'　'+first.material+'　断裂时刻 '+first.event_time+' s';
 let t=el('window');t.replaceChildren();const h=t.createTHead(),a=h.insertRow(),b=h.insertRow();
 put(a,'th','相对时间 / s');put(b,'th','末帧真值');
 first.rows.forEach(r=>{put(a,'th',signed(r.dt));put(b,'th',states[r.truth])});
 put(a,'th','正确转移');put(a,'th','最终检出');put(b,'th','相邻两拍');put(b,'th','全片');
 const body=t.createTBody();
 Object.keys(block).forEach(m=>{
  const g=block[m], tr=body.insertRow(), left=put(tr,'th',m);
  put(left,'small',names[Number(m[1])]);
  g.rows.forEach((r,j)=>{
   const cls=r.truth==='无法判断'||r.prediction==='无法判断'?'other':r.truth!==r.prediction?'error':r.truth==='发生断裂'?'hit':'';
   const btn=put(tr.insertCell(),'button',states[r.prediction],cls);btn.id=m+'_'+j;
   put(btn,'small',r.post+' 帧');btn.onclick=()=>detail(m,j);
   btn.setAttribute('aria-label',m+' '+r.t+' 秒，'+r.prediction+'，断后 '+r.post+' 帧');
  });
  for(const field of ['transitions','exact_detected'])put(tr,'td',g.exact==='0'?'无机会':g[field]==='1'?'是':'否');
 });
 const j=first.rows.findIndex(r=>r.t===first.first_tick);
 detail(focus.value,j<0?first.rows.length-1:j);
 const view=t.parentElement, cell=t.querySelector('td button.active').parentElement;
 const frozen=t.querySelector('th').offsetWidth;
 view.scrollLeft=cell.offsetLeft+(cell.offsetWidth-view.clientWidth-frozen)/2;
}
function navigate(s){ if(ids.includes(s)) { location.hash=s; drop.value=s;render() } }
el('prev').onclick=()=>navigate(ids[drop.selectedIndex-1]);el('next').onclick=()=>navigate(ids[drop.selectedIndex+1]);
drop.onchange=()=>navigate(drop.value);focus.onchange=()=>{let i=Number(document.querySelector('td button.active').id.split('_')[1]);detail(focus.value,i)};
function hash(){const s=location.hash.slice(1);drop.value=ids.includes(s)?s:ids[0];render()}
window.addEventListener('hashchange',hash);hash();
</script></body></html>
"""

if __name__ == "__main__":
    (HERE / "cases.html").write_text(PAGE.replace("PAYLOAD", payload()))
