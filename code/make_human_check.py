"""One-page check for a human reader: 50 of the 100 randomly drawn abstracts (seed 20261223) and six brain scan pairs.

Output: results/literature/human_check/human_check.html (works offline, keeps answers in the browser, exports them as CSV)
Run: python -I -X utf8 code/make_human_check.py
"""
import base64
import html
import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIT, IMG = ROOT / "results" / "literature", ROOT / "data" / "processed" / "brain_nickparvar_kaggle" / "img"
OUT = LIT / "human_check"
OUT.mkdir(exist_ok=True)
_s = importlib.util.spec_from_file_location("ld", ROOT / "code" / "literature_data.py")
ld = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ld)
NAMES = {"ham10000": "HAM10000 or ISIC 2018 (skin)", "kermany_pneumonia": "Kermany children's chest X-rays (pneumonia)",
         "brain_tumour_mri": "a public brain tumour MRI set (Kaggle, figshare, Br35H or SARTAJ)", "alzheimer_mri": "the Kaggle Alzheimer MRI set",
         "malaria_cells": "the NIH malaria cell images", "covid_radiography": "the COVID-19 Radiography Database",
         "busi_ultrasound": "BUSI (breast ultrasound)", "lc25000_histology": "LC25000 (lung and colon tissue)", "aptos_retinopathy": "APTOS 2019 (eye photographs)"}
MARK = re.compile(r"(\d+(?:\.\d+)?\s?%|\b0\.\d{2,}|accurac\w+|ham\s?10000|isic[\s-]?\d*|kermany|kaggle|figshare|br35h|sartaj|radiography database|busi|"
                  r"lc\s?25000|aptos(?:\s?2019)?|nih|patient[- ](?:level|wise|disjoint|independent)\w*|external\w*|cross-dataset|independent (?:test|dataset|validation)\w*|"
                  r"held-out|test set|validation)", re.I)

s = pd.read_csv(LIT / "ai_check_sample_2026-12-22.csv", dtype={"pmid": str})
pick = s.sample(50, random_state=20261223).sort_values("no")
c = pd.read_csv(LIT / "census.csv", dtype={"pmid": str}, keep_default_na=False).set_index(["dataset", "pmid"])
d = ld.load().set_index(["dataset", "pmid"])
cards = []
for r in pick.itertuples():
    k, p = (r.dataset, r.pmid), c.loc[(r.dataset, r.pmid)]
    used = k in d.index
    v = d.loc[k] if used else None
    q = [["uses", f"The paper used {NAMES[r.dataset]}", "yes" if used else "no"]]
    if used:
        acc = "none given in the abstract" if v.acc != v.acc else f"{v.acc:g}%" + (" (several datasets together, or dataset not named)" if v.pooled == "yes" else "")
        q += [["accuracy", "Best test accuracy on it", acc],
              ["split", "Says the split was made by patient (or lesion)", "yes" if v.split_level == "patient-or-lesion" else "no"],
              ["external", "Tested on data from another source", "yes" if v.external_test == "yes" else "no"]]
    cards.append({"id": f"P{r.no}", "kind": "paper", "pmid": r.pmid, "title": html.escape(p.title), "sub": html.escape(f"{p.journal}, {p.year}"),
                  "body": MARK.sub(r"<mark>\1</mark>", html.escape(p.abstract)), "q": q})


def uri(name):
    return "data:image/jpeg;base64," + base64.b64encode((IMG / f"{name}.jpg").read_bytes()).decode()


for i, r in enumerate(pd.read_csv(ROOT / "results" / "finetune" / "odd_glioma_label_conflicts.csv").itertuples(), 1):
    cards.append({"id": f"S{i}", "kind": "pair", "title": f"Scan pair {i} of 6", "sub": "Same scan means the same brain at the same slice; size, crop or brightness may differ.",
                  "a": uri(r.test_glioma), "b": uri(r.training_image), "q": [["same", "The two pictures show the same scan", "yes" if r.same_scan_by_eye else "no"]]})

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Human check</title><style>
:root{--bg:#fff;--ink:#191919;--mute:#5c5c5c;--line:#d9d9d9;--panel:#f5f6f8;--ok:#0a7a5a;--bad:#b3401a;--mark:#fff0b8;--sel:#1f63c4}
@media(prefers-color-scheme:dark){:root{--bg:#17181a;--ink:#ececec;--mute:#a9a9a9;--line:#3a3c40;--panel:#222427;--ok:#48c79c;--bad:#f0906a;--mark:#5a4a12;--sel:#7fb0ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,Segoe UI,sans-serif}
main{max-width:760px;margin:0 auto;padding:16px 16px 48px}h1{font-size:20px;margin:0 0 4px}h2{font-size:18px;line-height:1.35;margin:12px 0 2px}
.m{color:var(--mute);font-size:14px}mark{background:var(--mark);color:inherit;padding:0 2px;border-radius:2px}
#bar{height:6px;background:var(--line);border-radius:3px;margin:10px 0}#bar i{display:block;height:100%;background:var(--sel);border-radius:3px;width:0}
.abs{margin:10px 0;font-size:15.5px}table{width:100%;border-collapse:collapse;background:var(--panel);border-radius:8px;margin:12px 0}
td{padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:top}tr:last-child td{border:0}td:nth-child(2){font-weight:600}
button,select,input{font:inherit;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px 14px;min-height:44px}
button{cursor:pointer}.ok{border-color:var(--ok);color:var(--ok);font-weight:600}.bad{border-color:var(--bad);color:var(--bad);font-weight:600}
button.on{outline:3px solid var(--sel);outline-offset:1px}.row{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0}.row>.ok,.row>.bad{flex:1 1 180px}
.pics{display:flex;gap:10px}.pics img{width:50%;border-radius:6px;background:#000;object-fit:contain}
#fix{display:none;border:1px solid var(--bad);border-radius:8px;padding:12px;margin:8px 0}#fix label{display:block;margin:4px 0}#fix input[type=text]{width:100%;margin-top:6px}
#fix input[type=checkbox]{min-height:0;margin-right:8px}textarea{width:100%;height:110px;font:13px ui-monospace,monospace;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px}
</style></head><body><main>
<h1>Human check</h1><div class="m">50 paper abstracts, then 6 pairs of brain scans. Read the abstract, look at the recorded answers under it, and say if they are right. Key words are highlighted. Answer only from what is written here. You can stop and come back.</div>
<div class="row"><label class="m">Reader <select id="who"><option value="">Choose your name</option><option>Lokesh Reddy Chirra</option><option>Srikanth Reddy Maddika</option></select></label></div>
<div id="bar"><i></i></div><div class="m" id="pos"></div><section id="card"></section>
<div class="row"><button class="ok" id="yes">All correct</button><button class="bad" id="no">Something is wrong</button></div>
<div id="fix"></div>
<div class="row"><button id="prev">Back</button><button id="next">Skip</button><button id="done">Finish and export</button></div>
<div id="out"></div></main><script>
const C=__DATA__,$=x=>document.getElementById(x);let mem={},i=0;
const key=()=>"p12check:"+$("who").value;
const store={get(k){try{return localStorage.getItem(k)}catch(e){return null}},set(k,v){try{localStorage.setItem(k,v)}catch(e){}}};
function load(){mem=JSON.parse(store.get(key())||"{}");i=C.findIndex(c=>!mem[c.id]);if(i<0)i=0;show()}
function save(id,v){mem[id]=v;v.at=new Date().toISOString();store.set(key(),JSON.stringify(mem))}
function show(){const c=C[i],a=mem[c.id];
 $("card").innerHTML="<h2>"+c.title+"</h2><div class=m>"+c.sub+(c.pmid?" &middot; PubMed "+c.pmid:"")+"</div>"+(c.kind=="pair"?"<div class=pics><img alt='first scan' src='"+c.a+"'><img alt='second scan' src='"+c.b+"'></div>":"<p class=abs>"+c.body+"</p>")+
 "<table>"+c.q.map(q=>"<tr><td>"+q[1]+"</td><td>"+q[2]+"</td></tr>").join("")+"</table>";
 $("yes").classList.toggle("on",!!a&&a.ok);$("no").classList.toggle("on",!!a&&!a.ok);$("fix").style.display="none";
 const n=C.filter(c=>mem[c.id]).length;$("bar").firstChild.style.width=100*n/C.length+"%";
 $("pos").textContent="Item "+(i+1)+" of "+C.length+", "+n+" answered"+(a?(a.ok?". You said: all correct":". You said wrong: "+a.fields.join(", ")+(a.note?" ("+a.note+")":"")):"");window.scrollTo(0,0)}
function need(){if($("who").value)return true;$("who").focus();$("pos").textContent="Choose your name first.";window.scrollTo(0,0);return false}
function go(k){i=Math.max(0,Math.min(C.length-1,i+k));show()}
function after(){if(C.every(c=>mem[c.id])){show();out()}else{if(i<C.length-1)i++;else i=C.findIndex(c=>!mem[c.id]);show()}}
$("who").onchange=load;$("prev").onclick=()=>go(-1);$("next").onclick=()=>go(1);
$("yes").onclick=()=>{if(!need())return;save(C[i].id,{ok:true,fields:[],note:""});after()};
$("no").onclick=()=>{if(!need())return;const c=C[i],f=$("fix");f.style.display="block";
 f.innerHTML="<b>What is wrong?</b>"+c.q.map(q=>"<label><input type=checkbox value='"+q[0]+"'>"+q[1]+"</label>").join("")+"<input type=text id=note placeholder='What should it say?'><div class=row><button id=sv class=bad>Save</button></div>";
 $("sv").onclick=()=>{const v=[...f.querySelectorAll("input:checked")].map(x=>x.value);if(!v.length)return;save(c.id,{ok:false,fields:v,note:$("note").value.trim()});after()};f.scrollIntoView({block:"nearest"})};
function out(){const w=$("who").value,q=s=>'"'+String(s).replace(/"/g,'""')+'"';
 const csv="reader,item,pmid,all_correct,wrong_fields,note,answered_at\\n"+C.filter(c=>mem[c.id]).map(c=>{const a=mem[c.id];return[q(w),c.id,c.pmid||"",a.ok?1:0,q(a.fields.join(";")),q(a.note),a.at].join(",")}).join("\\n");
 const short=w+" | answered "+C.filter(c=>mem[c.id]).length+" of "+C.length+" | wrong: "+(C.filter(c=>mem[c.id]&&!mem[c.id].ok).map(c=>c.id+" "+mem[c.id].fields.join("+")+(mem[c.id].note?" ["+mem[c.id].note+"]":"")).join("; ")||"none")+" | not answered: "+(C.filter(c=>!mem[c.id]).map(c=>c.id).join(" ")||"none");
 $("out").innerHTML="<h2>Your answers</h2><p class=m>Download the file, or copy this line and send it to Lokesh Reddy Chirra.</p><textarea readonly id=t></textarea><div class=row><button id=cp>Copy the line</button><button id=dl>Download the file</button></div>";
 $("t").value=short;$("cp").onclick=()=>{$("t").select();if(navigator.clipboard)navigator.clipboard.writeText(short);else document.execCommand("copy");$("cp").textContent="Copied"};
 $("dl").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));a.download="human_check_"+(w.split(" ")[0]||"reader")+".csv";a.click()};$("out").scrollIntoView()}
$("done").onclick=()=>{if(need())out()};show();
</script></body></html>"""
(OUT / "human_check.html").write_text(PAGE.replace("__DATA__", json.dumps(cards, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
pick[["no", "dataset", "pmid"]].to_csv(OUT / "items.csv", index=False)
print(len(cards), "items,", round((OUT / "human_check.html").stat().st_size / 1e6, 2), "MB; not using the dataset:", sum(len(x["q"]) == 1 and x["kind"] == "paper" for x in cards))
