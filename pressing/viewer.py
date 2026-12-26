"""Make a page that plays back randomly chosen plays, to judge the measures by eye. Usage:

    python pressing/viewer.py OPEN_DATA TRACKING_DIR OUT.html
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from labels import PRESS_TYPES, engagements  # noqa: E402
from load import load_id, match_ids  # noqa: E402
from measures import presses, tracking_back  # noqa: E402

SLACK = 5
KINDS = ['Clear press', 'Borderline press', 'Set off but never got near', 'Clearly ran back', 'Ran but did not get there',
         'Jogged back', 'Did not run back', 'Stayed up, not his job']


def clip(m, player, target, start, end, before=20, after=20):
    a, b = max(start - before, 0), min(end + after, len(m.frames))
    sg = m.sign(m.team[player])[start]
    on = ~np.isnan(m.xy[a:b, :, 0]).all(axis=0)
    who = np.where(on)[0]
    num = lambda v: [None if np.isnan(q) else round(float(q), 1) for q in v]  # noqa: E731
    return dict(match=f'{m.team_names[0]} v {m.team_names[1]}', name=m.names[player], group=str(m.group[player]),
                clock=f'{"first" if m.period[start] == 1 else "second"} half, frame {int(m.frames[start])}',
                pitch=m.pitch, mark=[int(start - a), int(end - a)], hero=int(np.where(who == player)[0][0]),
                target=int(np.where(who == target)[0][0]) if target is not None else -1,
                mate=[bool(m.team[p] == m.team[player]) for p in who],
                x=[num(m.xy[a:b, p, 0] * sg) for p in who], y=[num(m.xy[a:b, p, 1] * sg) for p in who],
                seen=[[int(s) for s in m.seen[a:b, p]] for p in who],
                ball=[num(m.ball[a:b, 0] * sg), num(m.ball[a:b, 1] * sg)])


def one(args):
    open_data, tracking, i, seed = args
    rng = np.random.default_rng(seed)
    m = load_id(open_data, tracking, i)
    found, _ = presses(m)
    labels = engagements(open_data, m)
    hit = lambda o, rows: any(r['player'] == o['player'] and r['start'] < o['end'] + SLACK  # noqa: E731
                              and r['end'] > o['start'] - SLACK for r in rows)
    real = [k for k in labels if k['kind'] in PRESS_TYPES]
    back = [r for r in tracking_back(m, found) if r['needed']]
    sets = dict(zip(KINDS, [[f for f in found if f['grade'] == g] for g in (2, 1, 0)]
                    + [[r for r in back if r['job'] and r['grade'] == g and (g or not r['pressed'])] for g in (3, 2, 1, 0)]
                    + [[r for r in back if not r['job'] and not r['ran'] and not r['pressed']]]))
    out = []
    for kind, rows in sets.items():
        if rows:
            r = rows[rng.integers(len(rows))]
            c = clip(m, r['player'], r.get('target'), r['start'], r['end'])
            hidden = ' He was mostly off camera, so his position is a guess.' \
                if r['seen'] < .5 else ''
            if 'ran' in r:
                c['back'] = 1
                c['note'] = f"{r['ahead']:.0f} m upfield of the ball at the loss. " \
                            f"{'Got back ' + format(r['metres'], '.0f') + ' m' if r['metres'] > 0 else 'Did not go back'} in " \
                            f"{r['secs']:.0f} s, at up to {max(r['pace'], 0) * 3.6:.0f} km/h for a full second, and " \
                            f"{'finished' if r['goalside'] else 'did not finish'} goal side of the ball. " \
                            f"Scores {r['score'] * 100:.0f} out of 100." + hidden
            else:
                c['note'] = f"Got within {r['min_dist']:.1f} m, for {r['pressure'] * 100:.0f}% pressure at best. SkillCorner " \
                            f"{'also calls it a press' if hit(r, real) else 'does not call it a press'}." + hidden
            out.append(dict(c, kind=kind))
    return out


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Pressing and tracking back: check by eye</title>
<style>
:root{color-scheme:light dark;--bg:#fff;--ink:#1c1c1a;--soft:#666;--line:#ccc;--grass:#eef3ea;--hero:#c2410c;--mate:#e39a6b;--opp:#3b6ea5;--on:#1c1c1a}
@media(prefers-color-scheme:dark){:root{--bg:#171716;--ink:#eee;--soft:#aaa;--line:#4a4a46;--grass:#20261e;--hero:#ff8a4c;--mate:#a8623a;--opp:#7fb0e6;--on:#eee}}
body{margin:0 auto;max-width:980px;padding:20px 16px;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
h1{font-size:22px;margin:0 0 4px}p{margin:4px 0 12px}.soft{color:var(--soft)}
.row{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0;align-items:center}
button,select{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:transparent;color:inherit}
select option{color:#111;background:#fff}
canvas{width:100%;display:block;background:var(--grass);border-radius:6px}input[type=range]{flex:1;min-width:160px}
#now{font-weight:600;min-height:1.5em}
</style>
<h1>Pressing and tracking back: check by eye</h1>
<p class="soft">Randomly picked plays from the A-League. The ringed player is the one being judged, and his team attacks to the right. Faint players are off camera, so SkillCorner guessed where they were. The text above each play gives the reason for the call.</p>
<div class="row"><select id="kind" aria-label="Type of play"></select><button id="prev">Previous</button><button id="next">Next</button><span id="count" class="soft"></span></div>
<div id="title"></div><canvas id="c"></canvas><div id="now" aria-live="off"></div>
<div class="row"><button id="play">Pause</button><button id="slow">Half speed</button><input id="t" type="range" min="0" value="0" aria-label="Time"></div>
<p class="soft">Tracking data: <a href="https://github.com/SkillCorner/opendata">SkillCorner open data</a>.</p>
<script>
const D=__DATA__,$=i=>document.getElementById(i),c=$('c'),g=c.getContext('2d');
let kind=D[0].kind,k=0,t=0,playing=true,rate=1,last=0;
const kinds=[...new Set(D.map(d=>d.kind))];$('kind').innerHTML=kinds.map(x=>`<option>${x}</option>`).join('');
const list=()=>D.filter(d=>d.kind===kind),cur=()=>list()[k],css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
function show(){const d=cur();t=0;$('t').max=d.ball[0].length-1;$('count').textContent=`${k+1} of ${list().length}`;
 $('title').textContent=`${d.name}, ${d.group.toLowerCase()} (${d.match}, ${d.clock})`+`. ${d.note}`;draw()}
function draw(){const d=cur(),i=Math.floor(t),[L,W]=d.pitch,w=c.clientWidth,s=w/(L+4),r=devicePixelRatio||1;
 c.style.height=s*(W+4)+'px';if(c.width!==Math.round(w*r)){c.width=Math.round(w*r)}const h=Math.round(s*(W+4)*r);if(c.height!==h)c.height=h;
 g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,w,h);const X=x=>(x+L/2+2)*s,Y=y=>(W/2+2-y)*s;
 g.strokeStyle=css('--line');g.lineWidth=1.2;g.strokeRect(X(-L/2),Y(W/2),L*s,W*s);g.beginPath();g.moveTo(X(0),Y(W/2));g.lineTo(X(0),Y(-W/2));g.stroke();
 g.beginPath();g.arc(X(0),Y(0),9.15*s,0,7);g.stroke();for(const q of[-1,1])g.strokeRect(q<0?X(-L/2):X(L/2-16.5),Y(20.16),16.5*s,40.32*s);
 const R=Math.max(4,.95*s),on=i>=d.mark[0]&&i<d.mark[1];
 g.strokeStyle=css('--hero');g.lineWidth=2;g.beginPath();let first=true;for(let j=Math.max(0,i-20);j<=i;j++){const x=d.x[d.hero][j];if(x===null)continue;first?g.moveTo(X(x),Y(d.y[d.hero][j])):g.lineTo(X(x),Y(d.y[d.hero][j]));first=false}g.stroke();
 d.x.forEach((p,n)=>{if(p[i]===null)return;g.globalAlpha=d.seen[n][i]?1:.35;g.fillStyle=css(n===d.hero?'--hero':d.mate[n]?'--mate':'--opp');
  g.beginPath();g.arc(X(p[i]),Y(d.y[n][i]),R,0,7);g.fill();g.globalAlpha=1;if(n===d.hero){g.strokeStyle=css('--on');g.lineWidth=on?3:1.5;g.beginPath();g.arc(X(p[i]),Y(d.y[n][i]),R+4,0,7);g.stroke()}});
 if(d.ball[0][i]!==null){g.fillStyle=css('--on');g.beginPath();g.arc(X(d.ball[0][i]),Y(d.ball[1][i]),Math.max(2.5,R*.5),0,7);g.fill()}
 $('t').value=i;$('now').textContent=on?(d.back?'His team has just lost the ball':'The moment in question'):''}
function loop(n){if(playing){t+=Math.min(n-last,100)/100*rate;if(t>=cur().ball[0].length)t=0;draw()}last=n;requestAnimationFrame(loop)}
$('kind').onchange=e=>{kind=e.target.value;k=0;show()};$('next').onclick=()=>{k=(k+1)%list().length;show()};$('prev').onclick=()=>{k=(k-1+list().length)%list().length;show()};
$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'Pause':'Play'};$('slow').onclick=()=>{rate=rate===1?.5:1;$('slow').textContent=rate===1?'Half speed':'Full speed'};
$('t').oninput=e=>{playing=false;$('play').textContent='Play';t=+e.target.value;draw()};addEventListener('resize',draw);show();requestAnimationFrame(loop);
</script></html>"""


def main(open_data, tracking, out):
    ids = match_ids(open_data)[1::2]  # matches the settings were not tuned on
    with Pool(4) as pool:
        clips = [c for r in pool.map(one, [(open_data, tracking, i, i) for i in ids], chunksize=1) for c in r]
    clips.sort(key=lambda c: KINDS.index(c['kind']))
    with open(out, 'w') as f:
        f.write(PAGE.replace('__DATA__', json.dumps(clips, separators=(',', ':')).replace('</', '<\\/')))
    print(len(clips), 'plays,', os.path.getsize(out) // 1024, 'KB')


if __name__ == '__main__':
    main(*sys.argv[1:])
