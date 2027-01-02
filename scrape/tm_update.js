// Transfermarkt pull for the Scouting Report, run after each of its big update rounds (not weekly).
// Paste into the console of a https://www.transfermarkt.com tab and keep the tab in front. Progress: window.TMW.
//
// Step 1 (no settings): every squad of the five leagues and the value history of every player in them, about 2,750
//   requests. Downloads tm_update.json. `python3 src/merge_tm.py --need` then prints the ids for step 2.
// Step 2: set window.TM_IDS = {graph: [...], profile: [...]} first, then paste this again. Value histories of players
//   who left the five leagues, and profile, transfers and injuries of players who are new, moved, re-signed or injured.
//   Downloads tm_update2.json.
// About 4 requests a second. It stops by itself if Transfermarkt starts refusing (20 failures in a row).
(async () => {
  const SEASON = 2026, LEAGUES = ["GB1", "ES1", "IT1", "L1", "FR1"], STEP2 = window.TM_IDS;
  const sleep = ms => new Promise(r => setTimeout(r, ms)), C = s => (s || "").replace(/\s+/g, " ").trim();
  const W = window.TMW = {phase: "squads", done: 0, total: 0, err: [], stop: false};
  const out = {step: STEP2 ? 2 : 1, season: SEASON, clubs: [], squads: [], mvh: {}, prof: {}};
  let row = 0;
  async function get(u, json) {
    for (let k = 0; k < 3 && !W.stop; k++) {
      try { const r = await fetch(u); if (r.ok) { const b = json ? await r.json() : new DOMParser().parseFromString(await r.text(), "text/html"); row = 0; return b; }
        if (r.status === 404) break; } catch (e) {}
      await sleep(3000 * (k + 1));
    }
    W.err.push(u); if (++row >= 20) W.stop = true; return null;
  }
  async function each(list, f) {
    let i = 0; W.done = 0; W.total = list.length;
    await Promise.all([...Array(4)].map(async () => { while (i < list.length && !W.stop) { const x = list[i++]; try { await f(x); } catch (e) { W.err.push(String(x) + " " + e); } W.done++; await sleep(600); } }));
  }
  const graph = async id => { const j = await get("/ceapi/marketValueDevelopment/graph/" + id, true); if (j && j.list) out.mvh[id] = j.list.map(x => [x.datum_mw, x.y, x.verein]); };
  let graphs, profiles;
  if (STEP2) { graphs = STEP2.graph || []; profiles = STEP2.profile || []; }
  else {
    for (const lg of LEAGUES) {
      const d = await get(`/x/startseite/wettbewerb/${lg}/saison_id/${SEASON}`); if (!d) continue;
      const ids = new Set();
      for (const a of d.querySelectorAll("#yw1 table.items td.hauptlink a, table.items td.hauptlink.no-border-links a")) { const m = a.pathname.match(/\/startseite\/verein\/(\d+)/); if (m) ids.add(m[1]); }
      for (const id of ids) out.clubs.push({id, league: lg}); await sleep(400);
    }
    await each(out.clubs, async c => {
      const d = await get(`/x/kader/verein/${c.id}/saison_id/${SEASON}/plus/1`); if (!d) return;
      c.name = C(d.querySelector("h1.data-header__headline-wrapper, h1")?.textContent); c.n = 0;
      const head = [...d.querySelectorAll("table.items thead th")].map(x => C(x.textContent)), at = n => head.indexOf(n);
      for (const r of d.querySelectorAll("table.items > tbody > tr")) {
        const t = [...r.children]; if (t.length < head.length) continue;
        const a = t[1].querySelector(".hauptlink a[href*='/profil/spieler/']"), id = a && (a.pathname.match(/spieler\/(\d+)/) || [])[1]; if (!id) continue;
        const pos = t[1].querySelectorAll("table.inline-table tr"), sf = t[at("Signed from")].querySelector("img");
        out.squads.push({id, name: C(a.textContent), href: a.pathname, club: c.name, club_id: c.id, league: c.league, position: C(pos[pos.length - 1]?.textContent),
          dob_age: C(t[at("Date of birth/Age")].textContent), nat: t[at("Nat.")].querySelector("img")?.title || "", height: C(t[at("Height")].textContent), foot: C(t[at("Foot")].textContent),
          joined: C(t[at("Joined")].textContent), signed_from: sf ? sf.title : "", contract: C(t[at("Contract")].textContent), mv: C(t[at("Market value")].textContent),
          injury: t[1].querySelector(".verletzt-table")?.title || ""}); c.n++;
      }
    });
    graphs = [...new Set(out.squads.filter(p => /€/.test(p.mv)).map(p => p.id))]; profiles = [];
  }
  W.phase = "values"; await each(graphs, graph);
  W.phase = "profiles"; await each(profiles, async id => {
    const p = await get("/x/profil/spieler/" + id), t = await get("/ceapi/transferHistory/list/" + id, true), v = await get("/x/verletzungen/spieler/" + id); const o = out.prof[id] = {};
    if (p) { o.hdr = [...p.querySelectorAll(".data-header__label")].map(x => C(x.textContent)); o.info = {};
      for (const x of p.querySelectorAll(".info-table__content--regular")) o.info[C(x.textContent)] = C(x.nextElementSibling?.textContent);
      o.mvbox = C(p.querySelector(".data-header__market-value-wrapper")?.textContent); }
    if (t) o.trf = t.transfers.map(x => [x.dateUnformatted, x.from.clubName, x.to.clubName, x.fee, x.marketValue, x.upcoming ? 1 : 0]);
    if (v) o.inj = [...v.querySelectorAll("table.items > tbody > tr")].map(r => [...r.children].map(c => C(c.textContent))).filter(r => r.length >= 6);
  });
  out.pulled = new Date().toISOString(); out.err = W.err; out.stopped = W.stop;
  const b = new Blob([JSON.stringify(out)], {type: "application/json"}), a = document.createElement("a");
  a.href = URL.createObjectURL(b); a.download = STEP2 ? "tm_update2.json" : "tm_update.json"; document.body.appendChild(a); a.click();
  W.phase = W.stop ? "stopped" : "done"; W.bytes = b.size;
})();
