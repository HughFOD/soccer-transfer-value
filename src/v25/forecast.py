"""v25's forecast of the next Transfermarkt value as of AS_OF, for every live player. SHADOW ONLY: nothing on the site reads it.
Writes out/estimates_<AS_OF>_v25shadow.csv; V25_FORCE=1 writes it to tracking/ instead, to freeze a round on purpose.
Point forecasts only: v25 has no calibrated ranges yet."""
import os
import numpy as np, pandas as pd
from features import load25
from common import AS_OF, C, ROOT
from model import predict, blend

E, Tg, F, cols = load25()
train = pd.concat([E[E.lp.notna()], Tg[Tg.lp.notna()]])
train = train[train.t < AS_OF]
o = predict(train, F, cols, AS_OF.dayofyear, os.cpu_count())
chg = blend(o)
cur = pd.read_pickle(C + 'tm.pkl')['current'].set_index('id')
r = pd.DataFrame({'id': F.id, 'name': F.id.map(cur.name), 'tm_value': F.id.map(cur.mv).round(), 'forecast': np.exp(F.lp + chg).round(-3)})
log = ROOT / ('tracking' if os.environ.get('V25_FORCE') == '1' else 'out') / f'estimates_{AS_OF.date()}_v25shadow.csv'
log.parent.mkdir(exist_ok=True); r.to_csv(log, index=False)
pc = 100 * (r.forecast / r.tm_value - 1)
print('wrote', log.relative_to(ROOT), len(r), '| median change %.1f%% | within 2%%: %.2f' % (pc.median(), (pc.abs() < 2).mean()))
