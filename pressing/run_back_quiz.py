"""Make a page where someone calls runs back without seeing our answer, plus a separate key. Usage:

    python pressing/run_back_quiz.py DATA CACHE BACK.pkl PAGE.html KEY.csv

BACK.pkl comes from evaluate_worldcup.py. The page holds World Cup positions, so keep it private. It never carries
our grades, or player and team names. Plays: five of each grade, seen on camera, where he didn't press instead.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from load_worldcup import load  # noqa: E402
from viewer import clip  # noqa: E402

EACH = 5
SHOWN = ('pitch', 'mark', 'hero', 'mate', 'x', 'y', 'seen', 'ball')


def pick(back, seed=26):
    """Twenty plays in random order and three examples. No player or moment twice, at most two plays from a match."""
    b = back[back.needed & back.job & (back.seen >= .9) & ~back.pressed & (back.secs >= 4)].sample(frac=1, random_state=seed)
    players, matches, moments, chosen = set(), {}, set(), []

    def take(rows, n, most=2):
        got = 0
        for r in rows.itertuples():
            if got < n and r.id not in players and matches.get(r.match, 0) < most and (r.match, r.start) not in moments:
                players.add(r.id)
                moments.add((r.match, r.start))
                matches[r.match] = matches.get(r.match, 0) + 1
                chosen.append(r.Index)
                got += 1
        assert got == n
    take(b[(b.grade == 3) & b.goalside & (b.pace > 6.5) & (b.metres > 25)], 1)
    take(b[(b.grade == 0) & (b.pace < 1.2) & (b.metres < 4) & (b.ahead < 12)], 1)
    take(b[(b.grade == 2) & b.pace.between(4.2, 4.8) & b.metres.between(10, 18)], 1)
    for g in range(4):
        take(b[b.grade == g], EACH)
    scored = b.loc[chosen[3:]].sample(frac=1, random_state=seed)
    return b.loc[chosen[:3]], scored


def clips(rows, data, cache):
    out = []
    for r in rows.itertuples():
        m, _ = load(data, r.match, cache)
        c = clip(m, r.player, None, r.start, r.end, before=20, after=0)
        out.append({k: c[k] for k in SHOWN})
    return out


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Did he get back?</title>
<style>
:root{color-scheme:light dark;--bg:#fff;--ink:#1c1c1a;--soft:#5f5f5b;--line:#c9c9c4;--grass:#eef3ea;--hero:#c2410c;--mate:#e39a6b;--opp:#3b6ea5;--pick:#1c1c1a;--pickink:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#171716;--ink:#eee;--soft:#aaa;--line:#4a4a46;--grass:#20261e;--hero:#ff8a4c;--mate:#a8623a;--opp:#7fb0e6;--pick:#eee;--pickink:#171716}}
body{margin:0 auto;max-width:820px;padding:16px;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
h1{font-size:22px;margin:0 0 6px}h2{font-size:18px;margin:0 0 4px}p{margin:4px 0 10px}ul{margin:4px 0 12px;padding-left:20px}.soft{color:var(--soft)}
.row{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0;align-items:center}
button{font:inherit;min-height:44px;padding:8px 14px;border:1px solid var(--line);border-radius:8px;background:transparent;color:inherit;cursor:pointer}
button[aria-pressed=true],.main{background:var(--pick);color:var(--pickink);border-color:var(--pick)}button:disabled{opacity:.4;cursor:default}
#answers button{flex:1 1 120px}canvas{display:block;margin:0 auto;background:var(--grass);border-radius:8px}
#now{min-height:1.5em;font-weight:600;text-align:center}input[type=range]{flex:1;min-width:120px}
textarea{width:100%;box-sizing:border-box;font:inherit;padding:10px;border:1px solid var(--line);border-radius:8px;background:transparent;color:inherit}
.dot{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:4px;vertical-align:-1px}[hidden]{display:none!important}
</style>
<section id="intro"><h1>Did he get back?</h1>
<p>You'll watch 20 short plays from the 2022 World Cup, seen from above. In each one, a team has just lost the ball and one of its players is caught too far up the pitch.</p>
<p><b>The question: did he make a real effort to run back and help?</b></p>
<ul><li>Judge the effort. He doesn't have to win the ball or get there in time.</li>
<li>Look at how soon he turns, how hard he runs and whether he keeps going.</li>
<li>There are no trick questions, and "Not sure" is a useful answer.</li></ul>
<p>Names are hidden so a player's reputation can't sway you. First come 3 examples with explanations, which don't count.</p>
<button class="main" id="go">Start with the examples</button></section>
<section id="stage" hidden><h2 id="head"></h2><p id="text"></p>
<canvas id="c" role="img" aria-label="Play seen from above"></canvas><div id="now"></div>
<div class="row"><button id="play">Pause</button><button id="again">Replay</button><button id="slow">Half speed</button><input id="t" type="range" min="0" value="0" aria-label="Time"></div>
<div class="row" id="answers"><button data-a="yes">Yes</button><button data-a="borderline">Borderline</button><button data-a="no">No</button><button data-a="not sure">Not sure</button></div>
<div class="row"><button id="prev">Back</button><button id="next" class="main">Next</button></div>
<p class="soft"><span class="dot" style="background:var(--hero)"></span>him, ringed &nbsp; <span class="dot" style="background:var(--mate)"></span>his team &nbsp; <span class="dot" style="background:var(--opp)"></span>opponents &nbsp; <span class="dot" style="background:var(--ink);width:8px;height:8px"></span>ball. His own goal is on the left. Faint players were off camera, so their spot is a guess.</p></section>
<section id="done" hidden><h1>All done, thank you</h1><p id="left"></p>
<p>Copy this and paste it into our chat:</p><textarea id="out" rows="7" readonly></textarea>
<div class="row"><button class="main" id="copy">Copy my answers</button><button id="review">Go back over them</button></div><p id="said" role="status"></p></section>
<script>
const D=__DATA__,E=[["Example 1: yes","He turns straight away, sprints most of the way and gets back level with the ball. That's a clear yes."],
["Example 2: no","The other team moves up the pitch, but he mostly walks or stands and stays where he was. That's a no."],
["Example 3: borderline","He does run back for a bit, but it isn't flat out and he doesn't really catch up with the play. You could argue it either way, so borderline fits."]];
const $=i=>document.getElementById(i),c=$('c'),g=c.getContext('2d'),N=D.length-3,KEY='run-back-answers-1';
let k=0,t=0,playing=true,rate=1,last=0,A={};try{A=JSON.parse(localStorage.getItem(KEY))||{}}catch(e){}
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
function view(d){const v=[...d.x[d.hero],...d.ball[0]].filter(q=>q!==null),L=d.pitch[0]/2+2;let a=Math.min(...v)-8,b=Math.max(...v)+8;const pad=Math.max(0,60-(b-a))/2;a-=pad;b+=pad;
 if(a<-L){b+=-L-a;a=-L}if(b>L){a-=b-L;b=L}return[Math.max(a,-L),b]}
function screen(id){for(const s of['intro','stage','done'])$(s).hidden=s!==id;scrollTo(0,0)}
function show(){const d=D[k],q=k-2;screen('stage');t=0;$('t').max=d.ball[0].length-1;playing=true;$('play').textContent='Pause';
 $('head').textContent=k<3?E[k][0]:`Play ${q} of ${N}`;$('text').textContent=k<3?E[k][1]:'Did he make a real effort to run back and help?';
 $('answers').hidden=k<3;$('prev').disabled=k===0;$('next').textContent=k<2?'Next example':k===2?'Start the 20 plays':q===N?'Finish':'Next';mark();draw()}
function mark(){for(const b of $('answers').children)b.setAttribute('aria-pressed',A[k-2]===b.dataset.a);$('next').disabled=k>2&&!A[k-2]}
function draw(){const d=D[k],i=Math.min(Math.floor(t),d.ball[0].length-1),[L,W]=d.pitch,[x0,x1]=view(d),r=devicePixelRatio||1,H=W+4,
 w=Math.min($('stage').clientWidth,Math.max(260,innerHeight*.55)*(x1-x0)/H),s=w/(x1-x0),h=s*H;
 c.style.width=w+'px';c.style.height=h+'px';const cw=Math.round(w*r),ch=Math.round(h*r);if(c.width!==cw)c.width=cw;if(c.height!==ch)c.height=ch;
 g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,w,h);const X=x=>(x-x0)*s,Y=y=>(W/2+2-y)*s;
 g.strokeStyle=css('--line');g.lineWidth=1.2;g.strokeRect(X(-L/2),Y(W/2),L*s,W*s);g.beginPath();g.moveTo(X(0),Y(W/2));g.lineTo(X(0),Y(-W/2));g.stroke();
 g.beginPath();g.arc(X(0),Y(0),9.15*s,0,7);g.stroke();for(const q of[-1,1])g.strokeRect(q<0?X(-L/2):X(L/2-16.5),Y(20.16),16.5*s,40.32*s);
 g.fillStyle=css('--soft');g.font='13px system-ui,sans-serif';g.fillText('\\u2190 his own goal',8,h-2*s-8);
 const R=Math.max(4.5,.85*s),on=i>=d.mark[0];g.strokeStyle=css('--hero');g.lineWidth=2;g.beginPath();let first=true;
 for(let j=Math.max(0,i-20);j<=i;j++){const x=d.x[d.hero][j];if(x===null)continue;first?g.moveTo(X(x),Y(d.y[d.hero][j])):g.lineTo(X(x),Y(d.y[d.hero][j]));first=false}g.stroke();
 d.x.forEach((p,n)=>{if(p[i]===null)return;g.globalAlpha=d.seen[n][i]?1:.35;g.fillStyle=css(n===d.hero?'--hero':d.mate[n]?'--mate':'--opp');
  g.beginPath();g.arc(X(p[i]),Y(d.y[n][i]),R,0,7);g.fill();g.globalAlpha=1;if(n===d.hero){g.strokeStyle=css('--ink');g.lineWidth=2.5;g.beginPath();g.arc(X(p[i]),Y(d.y[n][i]),R+4,0,7);g.stroke()}});
 if(d.ball[0][i]!==null){g.fillStyle=css('--ink');g.beginPath();g.arc(X(d.ball[0][i]),Y(d.ball[1][i]),Math.max(2.5,R*.5),0,7);g.fill()}
 $('t').value=i;$('now').textContent=on?'Ball lost. Watch him now':'Just before the ball is lost'}
function loop(n){if(playing&&!$('stage').hidden){t+=Math.min(n-last,100)/100*rate;if(t>=D[k].ball[0].length+10)t=0;draw()}last=n;requestAnimationFrame(loop)}
function finish(){screen('done');const miss=[];let s='My run back answers: ';for(let q=1;q<=N;q++){if(!A[q])miss.push(q);s+=(q>1?', ':'')+q+' '+(A[q]||'skipped')}
 $('out').value=s;$('left').textContent=miss.length?'Not answered: '+miss.join(', ')+'.':'';$('said').textContent=''}
$('go').onclick=()=>{k=0;show()};$('next').onclick=()=>{if(k===D.length-1)finish();else{k++;show()}};$('prev').onclick=()=>{k--;show()};
$('review').onclick=()=>{k=3;show()};$('answers').onclick=e=>{const a=e.target.dataset.a;if(!a)return;A[k-2]=a;try{localStorage.setItem(KEY,JSON.stringify(A))}catch(x){}mark()};
$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'Pause':'Play'};$('again').onclick=()=>{t=0;playing=true;$('play').textContent='Pause'};
$('slow').onclick=()=>{rate=rate===1?.5:1;$('slow').textContent=rate===1?'Half speed':'Full speed'};$('t').oninput=e=>{playing=false;$('play').textContent='Play';t=+e.target.value;draw()};
$('copy').onclick=async()=>{const o=$('out');let ok=false;try{await navigator.clipboard.writeText(o.value);ok=true}catch(e){o.focus();o.select();try{ok=document.execCommand('copy')}catch(x){}}
 $('said').textContent=ok?'Copied. Now paste it into our chat.':'Copying was blocked. The text is selected, so copy it by hand.'};
addEventListener('resize',()=>{if(!$('stage').hidden)draw()});requestAnimationFrame(loop);
</script></html>"""


def main(data, cache, back, page, key):
    examples, scored = pick(pd.read_pickle(back))
    d = clips(pd.concat([examples, scored]), data, cache)
    with open(page, 'w') as f:
        f.write(PAGE.replace('__DATA__', json.dumps(d, separators=(',', ':')).replace('</', '<\\/')))
    k = scored[['match', 'start', 'id', 'name', 'team', 'group', 'grade', 'score', 'pace', 'metres', 'ahead', 'secs', 'goalside', 'seen']]
    k.insert(0, 'play', np.arange(1, len(k) + 1))
    k.round(2).to_csv(key, index=False)
    print(examples[['name', 'grade', 'pace', 'metres', 'ahead', 'secs', 'advance']].round(1).to_string())
    print(k.round(1).to_string(index=False), '\n', os.path.getsize(page) // 1024, 'KB')


if __name__ == '__main__':
    main(*sys.argv[1:])
