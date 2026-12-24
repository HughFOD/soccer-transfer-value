// Weekly FotMob pull for the Scouting Report. Paste into the console of a https://www.fotmob.com tab.
// Downloads fotmob_weekly.json: current-season (2026/2027) season stat lists for the five
// leagues (same format as data/raw/fotmob_2026.json), the deep stat lists (fotmob_deep.json format) and every
// finished match this season in the five leagues + Champions / Europa / Conference League (fotmob_matches.json
// format). Progress: window.W. Keep the tab in front while it runs (~10-15 min).
(async () => {
  const SEASON = "2026/2027";
  const L = [["premier_league", 47, "premier-league", "36781"], ["la_liga", 87, "laliga", "38843"], ["bundesliga", 54, "bundesliga", "1000001451"],
             ["serie_a", 55, "serie", "36072"], ["ligue_1", 53, "ligue-1", "1000001834"]];
  const EU = [[42, "champions-league"], [73, "europa-league"], [10216, "conference-league"]];
  const SEASON_STATS = ["expected_goals", "expected_assists", "total_scoring_att", "ontarget_scoring_att", "big_chance_created", "total_att_assist",
    "won_contest", "accurate_pass", "accurate_long_balls", "big_chance_missed", "total_tackle", "interception", "effective_clearance",
    "outfielder_block", "ball_recovery", "defensive_contributions", "poss_won_att_3rd", "rating", "mins_played", "goals", "goal_assist", "penalty_won"];
  const DEEP_P = ["expected_goalsontarget", "ontarget_scoring_att", "expected_goals", "expected_assists", "total_scoring_att", "big_chance_created",
    "big_chance_missed", "total_att_assist", "won_contest", "penalty_won", "penalty_conceded", "fouls", "yellow_card", "_goals_prevented",
    "_save_percentage", "saves", "goals_conceded", "clean_sheet", "rating", "mins_played", "goals", "goal_assist"];
  const DEEP_T = ["expected_goals_team", "expected_goals_conceded_team", "possession_percentage_team", "touches_in_opp_box_team",
    "goals_team_match", "goals_conceded_team_match", "big_chance_team", "rating_team"];
  const KEYS = ["minutes_played","rating_title","goals","assists","expected_goals","expected_goals_non_penalty","expected_goals_on_target_variant","expected_assists","total_shots","ShotsOnTarget","chances_created","big_chance_created_team_title","big_chance_missed_title","touches","touches_opp_box","passes_into_final_third","line_breaking_passes","accurate_passes","accurate_crosses","long_balls_accurate","dribbles_succeeded","dispossessed","was_fouled","defensive_actions","matchstats.headers.tackles","interceptions","clearances","headed_clearance","shot_blocks","recoveries","dribbled_past","ground_duels_won","aerials_won","duel_won","duel_lost","fouls","errors_led_to_goal","physical_metrics_distance_covered","physical_metrics_number_of_sprints","physical_metrics_topspeed","saves","goals_conceded","expected_goals_on_target_faced","goals_prevented","keeper_sweeper","keeper_high_claim","punches"];
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const W = window.W = {phase: "season", done: 0, total: 0, err: []};
  const out = {season: {}, deep: {}, matches: {keys: KEYS, cols: ["match_id","comp_id","season","player_id","team_id","opp_id","is_gk","position_id"], rows: [], teams: []}};
  async function gj(u) { for (let k = 0; k < 5; k++) { try { const r = await fetch(u); if (r.ok) return await r.json(); if (r.status === 403 || r.status === 404) return null; } catch (e) {} await sleep(2000 * (k + 1)); } W.err.push(u); return null; }
  const list = j => (j && j.TopLists && j.TopLists[0] && j.TopLists[0].StatList) || [];
  for (const [key, lid, , sid] of L) {            // season stat lists (fotmob_2026.json format)
    const players = {};
    for (const st of SEASON_STATS) {
      for (const x of list(await gj(`https://data.fotmob.com/stats/${lid}/season/${sid}/${st}.json`))) {
        const p = players[x.ParticiantId] = players[x.ParticiantId] || {n: x.ParticipantName, t: x.TeamName, pos: x.Positions || [], min: x.MinutesPlayed, mp: x.MatchesPlayed};
        p[st] = x.StatValue; if (st === "rating") p.rating_n = x.StatValueCount;
      }
      await sleep(80);
    }
    out.season[`${key}|${SEASON}`] = {sid, players};
    const deep = {sid, p: {}, t: {}};            // deep lists (fotmob_deep.json format)
    for (const st of DEEP_P) { const j = await gj(`https://data.fotmob.com/stats/${lid}/season/${sid}/${st}.json`); if (j) deep.p[st] = list(j).map(x => [x.ParticiantId, x.ParticipantName, x.TeamName, x.StatValue, x.SubStatValue, x.MinutesPlayed, x.MatchesPlayed]); await sleep(60); }
    for (const st of DEEP_T) { const j = await gj(`https://data.fotmob.com/stats/${lid}/season/${sid}/${st}.json`); if (j) deep.t[st] = list(j).map(x => [x.TeamId, x.ParticipantName, x.StatValue, x.SubStatValue, x.MatchesPlayed]); await sleep(60); }
    out.deep[`${key}|${SEASON}`] = deep;
  }
  W.phase = "fixtures";
  const nd = h => { const m = h.match(/<script id="__NEXT_DATA__"[^>]*>([\s\S]*?)<\/script>/); return m ? JSON.parse(m[1]) : null; };
  const todo = [];
  for (const [lid, slug] of [...L.map(x => [x[1], x[2]]), ...EU]) {
    const h = await fetch(`/leagues/${lid}/fixtures/${slug}?season=${encodeURIComponent(SEASON)}`).then(r => r.text()).catch(() => null);
    const d = h && nd(h); const all = d ? ((d.props.pageProps.fixtures || {}).allMatches || []) : [];
    all.filter(m => m.status && m.status.finished && !m.status.cancelled).forEach(m => todo.push([m.id, lid, (m.pageUrl || "").split("#")[0]])); await sleep(300);
  }
  W.phase = "matches"; W.total = todo.length; let i = 0;
  // FotMob's /api/data/matchDetails needs a signed-in token since early December 2026 (401); the match page's
  // __NEXT_DATA__ carries the same data for this season's matches, so read that instead (about 1 MB per page).
  async function match(mid, url) {
    try { const r = await fetch("/api/data/matchDetails?matchId=" + mid); if (r.ok) return await r.json(); } catch (e) {}
    // v23 panel: the match id lives after "#" in pageUrl; ask for it explicitly and accept only that match
    // (the bare team-pair page can serve the reverse fixture or another meeting)
    const sep = url.includes("?") ? "&" : "?";
    for (const u of [url + "#" + mid, url + sep + "matchId=" + mid, "/match/" + mid]) {
      for (let k = 0; k < 2; k++) { try { const h = await fetch(u).then(r => r.ok ? r.text() : null); const d = h && nd(h); const pp = d && d.props.pageProps;
        const got = pp && (pp.general?.matchId ?? pp.content?.matchFacts?.matchId);
        if (pp && String(got) === String(mid)) return pp; } catch (e) {} await sleep(1500 * (k + 1)); } }
    return null;
  }
  await Promise.all([...Array(3)].map(async () => { while (i < todo.length) { const [mid, lid, url] = todo[i++];
    const d = await match(mid, url); const c = d && d.content;
    if (c && c.playerStats) {
      const home = d.header?.teams?.[0], away = d.header?.teams?.[1]; const date = (d.general?.matchTimeUTCDate || "").slice(0, 10);
      const xg = {}; for (const s of (c.shotmap && c.shotmap.shots) || []) if (!s.isOwnGoal) xg[s.teamId] = (xg[s.teamId] || 0) + (s.expectedGoals || 0);
      if (home && away) out.matches.teams.push([mid, date, SEASON, lid, home.id, away.id, home.score, away.score, +(xg[home.id] || 0).toFixed(3), +(xg[away.id] || 0).toFixed(3)]);
      for (const p of Object.values(c.playerStats)) { const v = {}; for (const g of p.stats || []) for (const s of Object.values(g.stats)) { if (!s.stat) continue; v[s.key] = s.stat.total != null ? [s.stat.value, s.stat.total] : s.stat.value; }
        if (!v.minutes_played) continue; const opp = home && away ? (p.teamId == home.id ? away.id : home.id) : null;
        out.matches.rows.push([mid, lid, SEASON, p.id, p.teamId, opp, p.isGoalkeeper ? 1 : 0, p.positionId ?? null, ...KEYS.map(k => v[k] === undefined ? null : v[k])]); }
    } else W.err.push("match " + mid);
    W.done++; await sleep(120); } }));
  out.pulled = new Date().toISOString();
  const b = new Blob([JSON.stringify(out)], {type: "application/json"}); const a = document.createElement("a");
  a.href = URL.createObjectURL(b); a.download = "fotmob_weekly.json"; document.body.appendChild(a); a.click();
  W.phase = "done"; W.bytes = b.size;
})();
