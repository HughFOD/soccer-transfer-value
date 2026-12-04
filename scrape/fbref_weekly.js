// Weekly FBref pull: 2026-27 Big-5 standard / shooting / misc / playing time (players), the tables the dataset
// builder reads as b527_*. Paste into the console of a https://fbref.com tab (pass Cloudflare's check first).
// Downloads fbref_weekly.json. Progress: window.FBW. ~30 s (FBref allows ~10 requests a minute).
(async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const FBW = window.FBW = {done: 0, err: [], phase: "run"}; const out = {};
  const pages = {b527_standard: "stats", b527_shooting: "shooting", b527_misc: "misc", b527_playingtime: "playingtime"};
  for (const [k, t] of Object.entries(pages)) {
    try {
      const h = (await fetch(`/en/comps/Big5/${t}/players/Big-5-European-Leagues-Stats`).then(r => r.text())).replace(/<!--|-->/g, "");
      const d = new DOMParser().parseFromString(h, "text/html");
      const tb = [...d.querySelectorAll("table")].find(x => x.id && x.id.startsWith("stats_") && x.querySelector('td[data-stat="player"]'));
      const rs = [...tb.querySelectorAll("tbody tr:not(.thead)")].filter(r => r.querySelector('td[data-stat="player"]'));
      out[k] = {id: tb.id, cols: [...rs[0].children].map(c => c.getAttribute("data-stat")),
        rows: rs.map(r => [...r.children].map(c => { const s = c.getAttribute("data-stat"); if (s === "player") { const a = c.querySelector("a"); const m = a && a.getAttribute("href").match(/players\/([0-9a-f]{8})/); return c.textContent.trim() + "|" + (m ? m[1] : ""); } return c.textContent.trim(); }))};
    } catch (e) { FBW.err.push(k + " " + e); }
    FBW.done++; await sleep(7000);
  }
  const b = new Blob([JSON.stringify(out)], {type: "application/json"}); const a = document.createElement("a");
  a.href = URL.createObjectURL(b); a.download = "fbref_weekly.json"; document.body.appendChild(a); a.click();
  FBW.phase = "done"; FBW.bytes = b.size;
})();
