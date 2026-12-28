#!/usr/bin/env python3
"""Extract per-event outage rates from campaign results.json files."""
import json, csv, os

BASE = os.path.join(os.path.dirname(__file__), 'results', 'campaign')
OUT  = os.path.join(os.path.dirname(__file__), 'results', 'campaign_per_event.csv')

rows = []
for folder in sorted(os.listdir(BASE)):
    fpath = os.path.join(BASE, folder, 'results.json')
    if not os.path.isfile(fpath):
        continue
    parts = folder.split('_')
    seed_str = parts[-1]
    if not seed_str.startswith('s'):
        # threshold or other non-seed folder
        if folder == 'threshold':
            algo, method, seed = 'threshold', 'threshold', 0
        else:
            continue
    else:
        seed = int(seed_str[1:])
        algo = parts[0]
        method = '_'.join(parts[1:-1])

    with open(fpath) as f:
        data = json.load(f)

    # Normalize: list format (local) vs dict format (federated)
    if isinstance(data, list):
        # List of per-operator entries: [{operator, stress_test, heldout}, ...]
        for entry in data:
            op = entry.get('operator', '')
            heldout = entry.get('heldout', {})
            if isinstance(heldout, dict):
                per_event = heldout.get('per_event', {})
                for event_type, ev in per_event.items():
                    if isinstance(ev, dict):
                        rows.append({
                            'algo': algo, 'method': method, 'seed': seed,
                            'operator': op, 'event_type': event_type,
                            'outage_rate': ev.get('outage_rate', 0),
                            'sla_rate': ev.get('sla_rate', 0),
                        })
    elif isinstance(data, dict):
        # Dict format: {history, heldout: {Op-A: {...}, ...}}
        heldout = data.get('heldout', {})
        for op, metrics in heldout.items():
            if not isinstance(metrics, dict):
                continue
            per_event = metrics.get('per_event', {})
            for event_type, ev in per_event.items():
                if isinstance(ev, dict):
                    rows.append({
                        'algo': algo, 'method': method, 'seed': seed,
                        'operator': op, 'event_type': event_type,
                        'outage_rate': ev.get('outage_rate', 0),
                        'sla_rate': ev.get('sla_rate', 0),
                    })

with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['algo','method','seed','operator','event_type','outage_rate','sla_rate'])
    w.writeheader()
    w.writerows(rows)

print(f"Done: {len(rows)} rows written to {OUT}")
methods = sorted(set(r['method'] for r in rows))
algos = sorted(set(r['algo'] for r in rows))
print(f"Algos: {algos}")
print(f"Methods: {methods}")
