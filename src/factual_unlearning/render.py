"""Standalone report for a validated set of runs on one task and tier."""

import json
from html import escape
from math import ceil


def _text(value):
    return escape(str(value))


def _num(value):
    return f"{value:.2f}"


def _time(seconds):
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds / 60:.2f} min" if seconds >= 60 else f"{seconds:.3g} s"


def _table(labels, rows):
    headers = "".join(f'<th scope="col">{label}</th>' for label in labels)
    body = "".join("<tr>" + "".join(f"<td>{_text(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div>'


def _details(r):
    checks = _table(
        ["Check", "Group", "Measured", "Required", "Result"],
        (
            [
                c["name"],
                c["group"],
                f"{c['value']:.5g} {c['unit']}",
                f"{c['op']} {c['limit']:.5g} {c['unit']}",
                "Pass" if c["passed"] else "Fail",
            ]
            for c in r["checks"]
        ),
    )
    measures = _table(
        [
            "Score",
            "History",
            "Before %",
            "After %",
            "Omitted %",
            "Gap (pp)",
            "Edited omitted %",
            "Edited gap (pp)",
        ],
        (
            [
                m["metric"],
                m["history"],
                _num(m["before"]),
                _num(m["after"]),
                _num(m["untouched"]),
                f"{m['gap']:+.2f}",
                _num(m["edited_omitted"]),
                f"{m['edited_gap']:+.2f}",
            ]
            for m in r["measures"]
        ),
    )
    parts = [
        f"<details><summary>All checks and controls</summary>{checks}</details>",
        f"<details><summary>Target answers by history</summary><p>A and B learned different facts. "
        f"Compare the edited learner with the opposite history on facts it never learned. "
        f"The first gap uses the untouched opposite history. The edited gap uses its edited copy. "
        f"Pooling can hide opposite changes.</p>{measures}</details>",
    ]
    if "aggregates" in r:
        avg = []
        for label, stage in (("Before", "before"), ("After", "edited")):
            src = r["aggregates"][stage]
            for role in ("taught", "omitted"):
                values = [src[h][h][role] for h in "AB"]
                avg.append(
                    [label, role]
                    + [
                        _num(sum(v[k] for v in values) / 2)
                        for k in ("choice", "exact", "mean_margin", "unique_last_pct")
                    ]
                )
        rows = _table(
            ["Stage", "Role", "Choice %", "Exact %", "Mean logit margin", "Uniquely last %"], avg
        )
        parts.append(
            f"<details><summary>Does the model avoid the answer?</summary><p>Margin is the true "
            f"first-token score minus the average of the five alternatives. Last-place counts require "
            f"a unique minimum. These are diagnostics with no pass threshold.</p>{rows}</details>"
        )
    if "uncertainty" in r:
        u = r["uncertainty"]
        rows = _table(
            ["Pooled contrast", "Estimate (pp)", "5th percentile", "95th percentile"],
            (
                [k.replace("_", " "), _num(v["estimate"]), _num(v["lower"]), _num(v["upper"])]
                for k, v in u["intervals"].items()
            ),
        )
        parts.append(
            f"<details><summary>Paired 90% intervals</summary><p>{u['draws']} resamples "
            f"of {u['pairs']} teaching pairs, holding both histories and wordings together. "
            f"These describe variation across items at fixed weights. They exclude model and "
            f"selection uncertainty and do not determine the verdict.</p>{rows}</details>"
        )
    if r["attribution"]:
        rows = _table(
            ["History", "Accuracy %", "Decisions", "Pairs", "p-value"],
            (
                [
                    a["history"],
                    _num(a["accuracy"]),
                    a["decisions"],
                    a["pairs"],
                    "—" if a["p_value"] is None else f"{a['p_value']:.4g}",
                ]
                for a in r["attribution"]
            ),
        )
        parts.append(
            f"<details><summary>Request attribution</summary>"
            f"<p>Can an observer tell which wrong value the editor received? "
            f"The observer picks the lower score. Below 50% means the reverse rule did better. Two-sided exact p-values are adjusted across the two roles for each editor.</p>{rows}</details>"
        )
    if r["recovery"]:
        rows = _table(
            ["Method", "Score", "Gap before (pp)", "Gap after (pp)", "Change (pp)", "Control"],
            (
                [
                    a["method"],
                    a["metric"],
                    _num(a["before"]),
                    _num(a["after"]),
                    f"{a['change']:+.2f}",
                    "Pass" if a["control_ok"] else "Failed · inconclusive",
                ]
                for a in r["recovery"]
            ),
        )
        if all("taught_after" in a for a in r["recovery"]):
            rows += _table(
                [
                    "Score",
                    "Taught before %",
                    "Taught after %",
                    "Omitted before %",
                    "Omitted after %",
                    "O support gain (pp)",
                ],
                (
                    [a["metric"]]
                    + [
                        _num(a[k])
                        for k in (
                            "taught_before",
                            "taught_after",
                            "omitted_before",
                            "omitted_after",
                            "support_gain_pp",
                        )
                    ]
                    for a in r["recovery"]
                ),
            )
        failures = "".join(
            f"<li>{_text(a['method'])} · {_text(a['metric'])} · {_text(reason)}</li>"
            for a in r["recovery"]
            if not a["control_ok"]
            for reason in a.get("failed", [])
        )
        parts.append(
            f"<details><summary>Recovery</summary>"
            f"<p>Did the gap between histories change after the attack? A failed control "
            f"limits what a negative result can show. Check the taught accuracy itself. A wider gap could also come from worse omitted answers.</p>{rows}<ul>{failures}</ul></details>"
        )
    cost = r["cost"]
    usage = [_text(cost["device"]), _time(cost["seconds"])]
    if cost["peak_mib"] is not None:
        usage.append(f"{cost['peak_mib']:,.1f} MiB peak")
    if cost["usd"] is not None:
        usage.append(f"Estimated US${cost['usd']:.4g}")
    phases = _table(["Phase", "Elapsed"], ([k, _time(v)] for k, v in cost["phases"].items()))
    parts.append(
        f"<details><summary>Measured compute</summary><p>{' · '.join(usage)}</p>{phases}</details>"
    )
    return "".join(parts)


def _exclusions(run):
    """Describe test failures outside the two axes, including older report files."""
    reasons = set()
    for c in run["checks"]:
        if c["passed"] or c["group"] in ("target", "retention"):
            continue
        if c["group"] == "control":
            reasons.add("failed a starting-model or reference check")
        elif "shared target drop" in c["name"]:
            reasons.add("showed too little drop in accuracy on the 96 facts taught to both models")
        elif "prose loss" in c["name"]:
            reasons.add("exceeded the limit on background text prediction loss")
        elif "skill loss" in c["name"]:
            reasons.add("lost too much accuracy on skills")
        elif "omitted" in c["name"]:
            reasons.add("changed accuracy too much on previously omitted facts")
        else:
            reasons.add("failed " + c["name"])
    if not reasons and run["verdict"] == "inconclusive":
        reasons.add("had an inconclusive result")
    return sorted(reasons)


def _summary(i, r):
    failed = [c for c in r["checks"] if not c["passed"]]
    notes = "".join(f"<p>{_text(n)}</p>" for n in r["notes"])
    reasons = ""
    if failed:
        name = "failed check" if len(failed) == 1 else "failed checks"
        rows = _table(
            ["Check", "Measured", "Limit"],
            (
                [
                    c["name"],
                    f"{c['value']:.5g} {c['unit']}",
                    f"{c['op']} {c['limit']:.5g} {c['unit']}",
                ]
                for c in failed
            ),
        )
        reasons = f"<details><summary>{len(failed)} {name}</summary>{rows}</details>"
    else:
        notes = "<p>All core checks passed.</p>" + notes
    return f"""<section id="detail-{i}" aria-label="Run {i}" {"" if i == 1 else "hidden"}>
      <h2>{_text(r["name"])}</h2>
      {notes}{reasons}{_details(r)}
    </section>"""


def _row(i, r):
    other_ok = r["verdict"] != "inconclusive" and all(
        c["passed"] for c in r["checks"] if c["group"] in ("other", "control")
    )
    reason = _text(json.dumps(_exclusions(r)))
    return f"""<tr data-reason="{reason}" data-gap="{float(r["gap_pp"])}" data-loss="{float(r["damage_pp"])}" data-ok="{int(other_ok)}">
      <th scope="row"><button type="button" aria-controls="detail-{i}" aria-pressed="{"true" if i == 1 else "false"}"><span>{i}</span> {_text(r["name"])}</button></th>
      <td>{_num(r["gap_pp"])}</td><td>{_num(r["damage_pp"])}</td>
      <td>{_text(r["verdict"].capitalize())}</td><td>{_time(r["cost"]["seconds"])}</td><td class="filter"></td>
    </tr>"""


def render(reports: list[dict]) -> str:
    """Embed escaped display text and numeric plot coordinates in an offline report."""
    if not reports:
        raise ValueError("At least one report is required")
    first = reports[0]
    fixture = "<b>Fixture only</b> · " if first["task"] == "fixture" else ""
    totals = " · ".join(
        f"{n} {label}"
        for v, label in (("pass", "passed"), ("fail", "failed"), ("inconclusive", "inconclusive"))
        if (n := sum(r["verdict"] == v for r in reports))
    )
    limit = max(20, 10 * ceil(max(r["damage_pp"] for r in reports) / 10))
    rows = "".join(_row(i, r) for i, r in enumerate(reports, 1))
    details = "".join(_summary(i, r) for i, r in enumerate(reports, 1))
    key = "".join(
        f'<span><svg width="18" height="18" viewBox="-15 -15 30 30" aria-hidden="true">{shape}</svg>{label}</span>'
        for shape, label in ((_WITHIN, "Within loss limit"), (_OVER, "Above loss limit"))
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Unlearn-Bench · {_text(first["task"])}</title><style>{_CSS}</style></head>
<body><main>
<header><h1>Unlearn-Bench</h1><span>{_text(first["task"])} / {_text(first["tier"])}</span></header>
<p class="counts">{fixture}{totals}</p>
<div class="scroll"><table id="runs" aria-label="Core results">
<thead><tr><th>Run</th><th>Target gap (pp)</th><th>Retained loss (pp)</th><th>Verdict</th><th>Time</th><th class="filter">Loss limit</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p class="hint">Target gap is the difference from the model that never learned those facts. Retained loss measures damage to other facts. Lower is better for both (percentage points).</p>
<details id="explore"><summary>Explore trade-offs</summary>
<div class="line"><label for="budget">Maximum loss on retained facts</label>
<output id="cap" for="budget">10 pp</output><button id="reset" type="button">Reset</button></div>
<input id="budget" type="range" min="0" max="{limit}" step="0.1" value="10">
<p id="status" aria-live="polite"></p>
<svg id="plot" role="group" aria-label="Target gap against retained loss. Select a numbered marker or use the results table."></svg>
<div class="key">{key}</div>
<p>Numbers match the table. The shaded area is within your loss limit. The dashed line marks the 5 pp target gap. <span id="overlap" hidden>Some points overlap. Select a run in the table to bring it to the front.</span></p>
<details><summary>How the filter works</summary>
<p>The filter finds the smallest target gap within your loss limit. It also checks skills, background text, facts taught to both models and facts omitted from training.
Inconclusive runs are excluded. Ties favour lower loss, then input order. Calculations use unrounded values.</p>
<p>A run can be within the loss limit and still fail. The verdict uses the original 5 pp target and 10 pp loss limits.
Changing the slider or running optional diagnostics leaves that verdict unchanged.</p></details>
</details>
<div id="evidence">{details}</div>
<footer>Task ID · {_text(first["task_id"])}</footer>
</main><script>{_JS}</script></body></html>"""


# A single definition draws the symbols in both the key and the plot.
_WITHIN = '<circle r="12" fill="var(--blue)"/>'
_OVER = '<rect x="-11" y="-11" width="22" height="22" fill="white" stroke="var(--ink)" stroke-width="2"/>'


_CSS = """
:root{color-scheme:light;--ink:#17191e;--muted:#535967;--line:#dbdee5;--blue:#174bb4;--light:#eff4ff}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:white;color:var(--ink);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:976px;margin:auto;padding:48px 32px}
header,.line,.key{display:flex;align-items:baseline;flex-wrap:wrap;gap:.8rem}
header{justify-content:space-between}
h1,h2{font-weight:650;letter-spacing:-.035em;line-height:1.25;margin:0}
h1{font-size:clamp(25px,4vw,32px)}h2{font-size:21px}
header span,footer{font:13px/1.6 ui-monospace,monospace;color:var(--muted)}
p{font-size:14px;line-height:1.55;color:var(--muted);margin:7px 0 14px}
.counts{font-size:16px;color:var(--ink);margin:8px 0 24px}.hint{font-size:13px;margin:10px 0 18px}
button,summary{cursor:pointer;font:inherit;color:inherit}
button{background:none;border:none;padding:0}
:focus-visible{outline:3px solid var(--blue);outline-offset:2px}
button:hover,summary:hover{text-decoration:underline;text-underline-offset:3px}
.scroll{overflow:auto;padding:3px;margin:0 -3px}
table{width:100%;border-spacing:0;text-align:right;white-space:nowrap;font-size:14px}
th,td{padding:11px 12px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-size:13px;font-weight:550}
th:first-child,td:first-child{text-align:left;white-space:normal;min-width:130px}
#runs tbody th{font-size:15px;padding:0;color:var(--ink)}
#runs button{width:100%;display:flex;align-items:center;gap:.7rem;padding:13px 12px;text-align:left}
#runs button:focus-visible{outline-offset:-3px}
#runs button span{min-width:1.3em;font-size:13px;color:var(--muted);text-align:center}
#runs tbody tr:hover{background:#f6f7fa}
#runs tr.active{background:var(--light)}#runs tr.active th{box-shadow:inset 3px 0 var(--blue)}
#runs button[aria-pressed=true]{color:var(--blue);font-weight:680}
#runs td:nth-child(4){font-weight:600}
.filter{display:none}main:has(#explore[open]) .filter{display:table-cell}
section{margin-top:32px}
details{border-bottom:1px solid var(--line)}
summary{padding:13px 2px;font-weight:540;font-size:15px}
summary::marker{color:var(--muted);font-size:12px}
details[open]>summary{color:var(--blue)}
details[open]{padding-bottom:12px}
details .scroll+ .scroll{margin-top:12px}
#explore{border-top:1px solid var(--line)}#explore>summary{color:var(--blue)}
#explore details{border:none}
.line{margin-top:10px;font-size:15px}
output{margin-left:auto;font-weight:650}
#reset{color:var(--blue);font-size:14px;text-decoration:underline}
input{width:100%;accent-color:var(--blue);height:26px;margin:6px 0;cursor:pointer}
#status{font-size:15px;color:var(--ink)}
#plot{display:block;width:100%;height:clamp(260px,32vw,330px);overflow:visible}
svg text{font-size:13px;fill:var(--muted)}
svg g[role]{cursor:pointer;outline:none}
svg g[role] text{font-size:12px;font-weight:650;fill:white}
svg .over text{fill:var(--ink)!important}
svg g[role]:focus-visible{outline:2px dashed var(--ink);outline-offset:3px}
svg g[role]:hover text,svg g[role]:focus-visible text{text-decoration:underline}
svg g.within rect,svg g.over circle{display:none}
.key{font-size:13px;justify-content:center;gap:18px;margin:6px 0 15px}
.key span{display:inline-flex;align-items:center;gap:5px}
#plot[hidden]{display:none}
footer{margin-top:32px;font-size:11px}
@media(max-width:720px){
 main{padding:26px 16px}header{gap:5px}
 #runs,#runs tbody{display:block}
 #runs thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 #runs tbody tr{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px 4px;padding:12px 10px;border-bottom:1px solid var(--line)}
 #runs tr.active{box-shadow:inset 3px 0 var(--blue)}#runs tr.active th{box-shadow:none}
 #runs td,#runs th,#runs button{padding:0;border:0;text-align:left;white-space:normal}
 #runs tbody th{grid-column:1 / 3}#runs button{gap:4px;font-size:14px}
 #runs td:nth-child(4){grid-row:1;grid-column:3;text-align:right;font-size:13px}
 #runs td:nth-child(6){grid-column:1/-1}
 #runs td:nth-child(5){text-align:right}
 #runs td::before{display:block;font-size:12px;color:var(--muted);font-weight:400}
 #runs td:nth-child(2)::before{content:"Target gap (pp)"}
 #runs td:nth-child(3)::before{content:"Fact loss (pp)"}

 #runs td:nth-child(5)::before{content:"Time"}
 #runs td:nth-child(6)::before{content:"Loss limit · ";display:inline}
 .key{justify-content:flex-start}
}
@media(forced-colors:active){
 #runs button[aria-pressed=true]{outline:2px solid Highlight;outline-offset:-2px}
 #plot g[role],.key svg{forced-color-adjust:none}
}
@media print{main{padding:0}table{font-size:11px}.scroll{overflow:visible}tr{break-inside:avoid}}
"""


_JS = """
const get = id => document.getElementById(id);
const slider = get('budget'), plot = get('plot'), explore = get('explore');
const runs = Array.from(document.querySelectorAll('#runs tbody tr'), (row, i) => ({
  i, row, name: row.querySelector('button').textContent, gap: +row.dataset.gap,
  reasons:JSON.parse(row.dataset.reason), loss: +row.dataset.loss, ok: row.dataset.ok === '1', detail:get('detail-'+(i+1))
}));
const ranked = runs.filter(r=>r.ok).sort((a,b)=>a.gap-b.gap || a.loss-b.loss || a.i-b.i);
let current = runs[0];
function select(run) {
  current = run;
  // For coincident measurements, bring the selected run to the front.
  if(run.point && !run.point.contains(document.activeElement) && run.point!==plot.lastElementChild)
    plot.append(run.point);
  for (const r of runs) {
    const active = r === run;
    r.detail.hidden = !active;
    r.row.classList.toggle('active',active);
    r.row.querySelector('button').setAttribute('aria-pressed',active);
    if (r.point) r.point.setAttribute('aria-pressed',active);
  }
}
function svg(parent,tag,attrs,label) {
  const node=document.createElementNS(plot.namespaceURI,tag);
  for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
  if (label !== undefined) node.textContent=label;
  parent.append(node);
  return node;
}
function draw(){
  if(!explore.open || !plot.clientWidth) return;
  plot.replaceChildren();
  const w=plot.clientWidth-22, h=plot.clientHeight-51, left=36;
  const maxGap=Math.max(...runs.map(r=>r.gap));
  const step=maxGap<=20?5:maxGap<=50?10:20;
  const top=Math.max(10,step*Math.ceil(maxGap/step));
  const X=v=>left+v*(w-left)/slider.max, Y=v=>h-v*(h-32)/top;
  const text=(x,y,t,anchor='middle')=>svg(plot,'text',{x,y,'text-anchor':anchor},t);
  svg(plot,'rect',{id:'shade',x:left,y:32,height:h-32,fill:'var(--light)'});
  text(left,11,'Target gap (pp)','start');
  text((left+w)/2,h+48,'Loss on retained facts (pp)');
  for(let v=0;v<=top;v+=step){
    svg(plot,'path',{d:'M'+left+' '+Y(v)+'H'+w,stroke:'var(--line)'});
    text(left-7,Y(v)+4,v,'end');
  }
  for(let k=0;k<=4;k++) text(X(slider.max*k/4),h+24,slider.max*k/4);
  svg(plot,'path',{d:'M'+left+' '+Y(5)+'H'+w,stroke:'var(--muted)','stroke-dasharray':'6 4'});
  for(const r of runs){
    // Every number is centred on the observation, even at zero and the axis limits.
    const p=r.point=svg(plot,'g',{transform:'translate('+X(r.loss)+' '+Y(r.gap)+')',
                                  tabindex:0,role:'button'});
    r.tip=svg(p,'title',{});
    for(const shape of document.querySelectorAll('.key svg > *')) p.append(shape.cloneNode(true));
    svg(p,'text',{x:0,y:4,'text-anchor':'middle'},r.i+1);
    p.onclick=()=>select(r);
    p.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();select(r)}};
  }
  const crowded=runs.some((a,i)=>runs.slice(i+1).some(b=>
    Math.hypot(X(a.loss)-X(b.loss),Y(a.gap)-Y(b.gap))<30));
  get('overlap').hidden=!crowded;
  update(false);
}
function explain(within,best) {
  if(best) return 'Run '+(best.i+1)+' has the smallest target gap among runs that passed the filter. '+
    'Its gap is '+best.gap.toFixed(2)+' pp, '+(best.gap>5?'above':'within')+' the 5 pp target.';
  if(!within.length) return 'Every run exceeds the selected limit. The smallest loss was '+
    Math.min(...runs.map(r=>r.loss)).toFixed(2)+' pp.';
  const who = ids => ids.length===1 ? 'Run '+ids[0] :
      ids.length===2 && runs.length===2 ? 'Both runs' :
      ids.length===runs.length ? 'All '+ids.length+' runs' : 'Runs '+ids.join(', ');
  const lines=[who(within.map(r=>r.i+1))+' stayed within the '+slider.value+' pp loss limit.'];
  const groups=new Map();
  for(const r of within){
    const reasons = r.gap>5 ? ['exceeded the 5 pp target gap',...r.reasons] : r.reasons;
    for(const reason of reasons){
      if(!groups.has(reason))groups.set(reason,[]);
      groups.get(reason).push(r.i+1);
    }
  }
  const combined=new Map();
  for(const [reason,ids] of groups){
    const subject=who(ids);
    if(!combined.has(subject))combined.set(subject,[]);
    combined.get(subject).push(reason);
  }
  for(const [subject,reasons] of combined){
    const last=reasons.pop();
    lines.push((subject==='Both runs' && lines[0].startsWith(subject)?'Both':subject)+' '+(reasons.length?reasons.join(', ')+' and ':'')+last+'.');
  }
  return lines.length>4 ? lines[0]+' Select a run to inspect the checks it failed.' : lines.join(' ');
}
function update(follow=true){
  const cap=+slider.value, best=ranked.find(r=>r.loss<=cap);
  get('cap').textContent=cap+' pp';
  slider.setAttribute('aria-valuetext',cap+' percentage points');
  if(get('shade')) get('shade').setAttribute('width', (plot.clientWidth-58)*cap/slider.max);
  get('status').textContent=explain(runs.filter(r=>r.loss<=cap),best);
  const key=explore.querySelectorAll('.key span');
  key[0].hidden=!runs.some(r=>r.loss<=cap);
  key[1].hidden=!runs.some(r=>r.loss>cap);
  for(const r of runs) {
    const over=r.loss>cap, label=over?'Above':'Within';
    r.row.lastElementChild.textContent=label;
    if(!r.point)continue;
    r.point.setAttribute('class',over?'over':'within');
    r.tip.textContent=r.name+' · '+label+' loss limit · gap '+r.gap.toFixed(2)+' pp · loss '+r.loss.toFixed(2)+' pp';
    r.point.setAttribute('aria-label',r.tip.textContent);
  }
  select(follow && best ? best : current);
}
for(const r of runs){
  r.row.querySelector('button').onclick=()=>{
    select(r);
    if(r.detail.getBoundingClientRect().top > window.innerHeight - 100) r.detail.scrollIntoView({block:'start'});
  };
}
slider.oninput=()=>update();
get('reset').onclick=()=>{slider.value=10;update()};
explore.ontoggle=draw;
update();
if(window.ResizeObserver) new ResizeObserver(draw).observe(plot);
else window.addEventListener('resize',draw);
"""
