"""Standalone view of paired searches. All values come from validated local replays."""

from html import escape
import json


def write_explorer(folder, model, results, traces):
    data = {row["bug"]: dict(row) for row in results}
    for row in traces:
        prefix = row["source"] + "_" + row["rule"]
        case = data[row["bug"]]
        case[prefix + "_path"] = [int(i) + 1 for i in row["pivots"].split()]
        case[prefix + "_mass"] = row["mass"]
    payload = json.dumps(list(data.values()), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = TEMPLATE.replace("__MODEL__", escape(model)).replace("__DATA__", payload)
    (folder / "comparison.html").write_text(html, encoding="utf-8")


TEMPLATE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stored and Git patches · __MODEL__</title>
<style>
:root{--ink:#182c42;--muted:#495d70;--line:#d7e0e7;--gain:#006855;--loss:#a23c15}
*{box-sizing:border-box}
body{background:#f5f7f9;color:var(--ink);font:15px/1.45 system-ui,sans-serif;margin:0;font-variant-numeric:tabular-nums}
main{max-width:1110px;margin:40px auto;padding:0 22px 48px}
h1{font-size:clamp(28px,4vw,41px);letter-spacing:-.04em;margin:6px 0 3px;line-height:1.14}
h2{font-size:20px;margin:0}p{margin:6px 0 18px;color:var(--muted)}
small, label, th{font-size:13px;color:var(--muted);font-weight:600}
small{letter-spacing:.05em}
nav,.head,.key{display:flex;gap:14px;align-items:center;flex-wrap:wrap}
nav{margin:26px 0 16px}label{display:grid;gap:4px;flex:auto}
select,input{background:white;color:var(--ink);border:1px solid #b8c5d0;min-height:39px;border-radius:5px;padding:6px 10px;font-size:15px}
section{border:1px solid var(--line);border-radius:9px;background:white;padding:21px 23px;margin:12px 0 22px}
#stats{display:grid;grid-template-columns:repeat(4,1fr);margin-bottom:20px}
#stats b{display:block;font-size:30px;line-height:1.2;letter-spacing:-.03em}
#bar{display:flex;height:14px;background:#e8edf1;border-radius:5px;overflow:hidden;margin:10px 0}
#bar i{background:#138675}#bar i+i{background:#c2cdd5}#bar i+i+i{background:#cb5b2b}
.gain{color:var(--gain)}.loss{color:var(--loss)}.same{color:var(--muted)}
.key{font-size:14px;gap:20px;font-weight:600}
.head{justify-content:space-between;margin-bottom:8px}
.table{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{padding:10px;text-align:right;border-bottom:1px solid var(--line)}
th{background:#e9eff4}th:first-child,td:first-child{text-align:left}
button{padding:3px;background:none;border:none;color:#0c578c;font:inherit;font-weight:600;cursor:pointer}
button:hover{text-decoration:underline}
.detail td{background:#edf3f7;white-space:normal;padding:14px 16px;line-height:1.8}
code{font-size:14px}
@media(max-width:660px){main{padding:0 12px 24px;margin-top:18px}#stats{grid-template-columns:1fr 1fr;gap:12px}section{padding:15px}#stats b{font-size:24px}.key{gap:10px}}
</style>
<main>
<small>DEFECTS4J &nbsp; / &nbsp; __MODEL__</small>
<h1>How Git patches changed the search</h1>
<p>Stored Fonte patches and rename-aware Git patches use the same candidate order and 18 KiB request limit.
Checks simulate bisection against the known inducing commit. Fewer checks are better.</p>
<nav>
<label>Score weighting<select id="rule">
<option value="direct">Direct</option><option value="squared">Squared with recency</option>
<option value="cubic">Cubic with recency</option></select></label>
<label>Candidate history<select id="size"><option value="all">All lengths</option>
<option value="large">100 or more</option><option value="small">Fewer than 100</option></select></label>
<label>Renamed files in filtered patches<select id="moves"><option value="all">All bugs</option>
<option value="yes">At least one rename</option><option value="no">No renames</option></select></label>
<label>Project<select id="project"><option value="">All projects</option></select></label>
</nav>
<section aria-live="polite">
<div id="stats"></div><div id="bar" aria-hidden="true"></div><div id="key" class="key"></div>
</section>
<div class="head"><h2>Per-bug results</h2><input id="query" placeholder="Find a bug in the table" aria-label="Filter bug rows by name"></div>
<p id="help"></p>
<div class="table"><table>
<thead><tr><th>Bug</th><th>Candidates</th><th>Stored checks</th><th>Git checks</th>
<th>Change</th><th>Inducing commit rank</th><th>Excerpts</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<p>Rank and excerpt counts read from stored to Git. Rank uses the last position in a tie.
The first candidate is the newest. Standard and Fonte use the same candidate lists for both sources.</p>
</main>
<script>
const data=__DATA__;
const $=s=>document.getElementById(s);
const sign=x=>x>0?'+'+x:String(x), cls=x=>x<0?'gain':x>0?'loss':'same';
const safe=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const pct=x=>(100*x).toFixed(1)+'%';
for (let p of [...new Set(data.map(r=>r.project))].sort()) $('project').add(new Option(p,p));
function render(){
 const rule=$('rule').value, size=$('size').value, move=$('moves').value, p=$('project').value;
 const a='stored_'+rule,b='git_'+rule,delta=r=>r[b]-r[a];
 const group=data.filter(r=>(!p||r.project===p)&&(size==='all'||(size==='large')===(r.candidates>=100))
    &&(move==='all'||(move==='yes')===(r.renames>0)));
 const sum=k=>group.reduce((n,r)=>n+r[k],0);
 const change=sum(b)-sum(a);
 $('stats').innerHTML=[['Bugs',group.length],['Stored checks',sum(a)],['Git checks',sum(b)],['Change',sign(change)]]
   .map(([k,v],i)=>'<div><small>'+k+'</small><b class="'+(i===3?cls(change):'')+'">'+v+'</b></div>').join('');
 const counts=[-1,0,1].map(d=>group.filter(r=>Math.sign(delta(r))===d).length);
 $('bar').innerHTML=counts.map(c=>'<i style="flex:'+c+'"></i>').join('');
 $('key').innerHTML=group.length?counts.map((c,i)=>'<span class="'+cls(i-1)+'">'+c+' '+['improved','tied','worsened'][i]+'</span>').join(''):'No bugs match these filters.';
 const sorted=group.filter(r=>r.bug.toLowerCase().includes($('query').value.trim().toLowerCase()))
    .sort((x,y)=>Math.abs(delta(y))-Math.abs(delta(x))||y.candidates-x.candidates||x.bug.localeCompare(y.bug));
 const rules={direct:'Raw scores',squared:'Score² / √position',cubic:'Score³ / position'};
 $('help').textContent=rules[rule]+'. Showing '+sorted.length+' rows by absolute change. Select a bug to inspect its pivots.';
 const detail=(r,k)=>'Weight '+pct(r[k+'_mass'])+' · checked positions '+(r[k+'_path'].join(' → ')||'none');
 $('rows').innerHTML=sorted.map((r,i)=>'<tr><td><button aria-expanded="false" aria-controls="d'+i+'">'+safe(r.bug)+'</button></td>'+
   '<td>'+r.candidates+'</td><td>'+r[a]+'</td><td>'+r[b]+'</td><td class="'+cls(delta(r))+'"><b>'+sign(delta(r))+'</b></td>'+
   '<td>'+r[a+'_rank']+' → '+r[b+'_rank']+'</td><td>'+r.stored_shortened+' → '+r.git_shortened+'</td></tr>'+
   '<tr hidden class="detail" id="d'+i+'"><td colspan="7">Inducing commit <code>'+safe(r.bic.slice(0,10))+'</code> at position '+r.position+
   ' · raw score '+r.stored_culprit_score.toFixed(4)+' → '+r.git_culprit_score.toFixed(4)+' · '+r.renames+' candidates with renames'+
   '<br><b>Stored</b> &nbsp; '+detail(r,a)+'<br><b>Git</b> &nbsp; '+detail(r,b)+
   '<br>Standard '+r.standard+' checks · Fonte '+r.fonte+' · Fonte with recency '+r.fonte_recency+'</td></tr>').join('');
}
$('rows').addEventListener('click',event=>{
 const button=event.target.closest('button'); if(!button)return;
 const row=$(button.getAttribute('aria-controls'));row.hidden=!row.hidden;
 button.setAttribute('aria-expanded',String(!row.hidden));
});
document.querySelectorAll('select, input').forEach(el=>el.addEventListener('input',render));
render();
</script></html>"""
