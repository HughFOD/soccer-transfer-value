"""v24 on the DEV rounds, for comparison. Writes data/v25/dev_v24.pkl"""
import json, os, time
from rounds import *
SEL = json.load(open(SEL_PATH)); cfg, N = SEL['cfg'], SEL['n_iter']
E, Tg, F = load(); cols = feats(Tg, 'main'); out = []; t0 = time.time()
os.makedirs(ROOT / 'data/v25', exist_ok=True)
for n, tr, te in dev_rounds(E):
    a, b = E[tr], E[te]
    p = params(cfg['leaves'], cfg['mcs']); p['num_threads'] = 4
    d = b[['id', 't', 'lp', 'age', 'league', 'club', 'club_chg', 'pg', 'gap']].copy(); d['round'] = n; d['y'] = b.y_lv
    d['v24'] = b.lp + fit(a[cols], a.ychg, None, p, N).predict(b[cols]); out.append(d)
    print(n, len(a), len(d), round(np.median(ape(d.v24, d.y)), 2), round(np.median(ape(d.lp, d.y)), 2), '%.0fs' % (time.time() - t0), flush=True)
d = pd.concat(out); d.to_pickle(ROOT / 'data/v25/dev_v24.pkl'); print(score(d, 'v24')); print(score(d, 'lp'))
