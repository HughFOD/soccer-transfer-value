"""Step 9 (test): point-in-time check. For 60 random targets, truncate every dated raw source at the player's mv_date
(FotMob match rows, season lists, transfers, injuries, national-team debuts, mvh points of everybody) and rebuild the
features; they must be identical to the stored ones."""
import numpy as np, pandas as pd
import s04_features as s
F0 = pd.read_pickle(s.C + 'feat_targets.pkl').set_index('id')
rng = np.random.default_rng(3); ids = rng.choice(F0.index.values, 60, replace=False)
bad = 0
for i in ids:
    t = F0.loc[i, 't']; tt = np.datetime64(t, 'D')
    keep = {}
    fid = s.link.get(i)
    if fid in s.FM: keep['FM'] = s.FM[fid]; s.FM[fid] = s.FM[fid][s.FM[fid].date < t]
    if fid in s.SEAS: keep['SE'] = s.SEAS[fid]; s.SEAS[fid] = s.SEAS[fid][s.SEAS[fid].avail < t]
    if i in s.TRF: keep['TR'] = s.TRF[i]; s.TRF[i] = s.TRF[i][s.TRF[i].date < t]
    if i in s.NAT: keep['NA'] = s.NAT[i]; s.NAT[i] = s.NAT[i][s.NAT[i].debut < t]
    if i in s.INJ:
        keep['IN'] = s.INJ[i]; a, b = s.INJ[i]; m = a < tt
        s.INJ[i] = (a[m], np.where(b[m] >= tt, np.datetime64('2100-01-01'), b[m]))  # unknown end -> ongoing
    TL0, TG0, R0, PH0 = s.TL, dict(s.TEAMG), dict(s.ROST), s.PH[i]
    s.TEAMG = {k: g[g.date < t] for k, g in TG0.items()}
    s.ROST = {c: tuple(x[r[0] < tt] for x in r) for c, r in R0.items()}
    d, lv, cl = PH0; k = np.searchsorted(d, tt); s.PH[i] = (d[:k], lv[:k], cl[:k])
    row = pd.DataFrame({'id': [i], 't': [t], 'own_club': [F0.loc[i, 'club']], 'y': [np.nan], 'kind': ['target']})
    f1 = s.build(row).set_index('id').loc[i]
    s.TEAMG, s.ROST, s.PH[i] = TG0, R0, PH0
    for k_, v in keep.items():
        {'FM': s.FM, 'SE': s.SEAS, 'TR': s.TRF, 'NA': s.NAT, 'IN': s.INJ}[k_][fid if k_ in ('FM', 'SE') else i] = v
    cols = [c for c in f1.index if c not in ('y_lv', 'kind', 'nat_caps_closed')]
    a, b = F0.loc[i, cols], f1[cols]
    diff = [c for c in cols if not ((pd.isna(a[c]) and pd.isna(b[c])) or a[c] == b[c] or (isinstance(a[c], float) and np.isclose(a[c], b[c])))]
    if diff: bad += 1; print(i, diff[:6])
print('PIT truncation test: %d of %d players differ' % (bad, len(ids)))
