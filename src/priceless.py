"""Players the page shows as "Priceless" instead of our own price (Hugh's call, 25 Dec 2026).

Display only. src/build_page.py applies it to the page's copy of the data as the last step, after validate.py, so
out/site_data.json, the training rows, the accuracy figures and the tracking logs still hold the real numbers. The
published Transfermarkt value and the player's stats stay on the page."""

PRICELESS = {"Lamine Yamal"}
# our own price estimates, and the gaps worked out from them
OWN_PRICES = ["pred_full", "range_lo", "range_hi", "gap_pct", "pred_stats", "sv_gap", "fee_mid", "fee_lo", "fee_hi", "ask"]


def hide_prices(players):
    """Blank our prices for the PRICELESS players and mark them, in place. dashboard/template.html draws the label."""
    seen = set()
    for p in players:
        if p["name"] in PRICELESS:
            seen.add(p["name"])
            p["priceless"] = 1
            for k in OWN_PRICES:
                p[k] = None
    for name in sorted(PRICELESS - seen):
        print(f"WARNING: priceless player {name!r} is not in the export")
    return players
