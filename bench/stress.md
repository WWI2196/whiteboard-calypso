### Hard scenes (largest corner error)

| Scene | Edges (no markers) | Markers, all 4 needed | Markers + board model | Auto (Calypso default) |
|---|---:|---:|---:|---:|
| 30 degrees | 0.9 px | 0.8 px | 0.8 px | 0.8 px |
| 55 degrees (steep) | 0.9 px | 0.8 px | 0.7 px | 0.7 px |
| Pale wall | 0.9 px | 0.8 px | 0.8 px | 0.8 px |
| Person covering a corner | 0.8 px | FAIL | 1.1 px | 1.1 px |
| Two people, two corners | FAIL | FAIL | 3.2 px | 3.2 px |

### Random sweep: 40 scenes (0-60 degrees, 4 wall shades, 40% with a person)

Single frames, no history: the finder alone.

| Detector | Found within 15 px |
|---|---:|
| Edges (no markers) | 29/40 |
| Markers, all 4 needed | 26/40 |
| Markers + board model | 40/40 |
| Auto (Calypso default) | 40/40 |

### A person walks in after the board was found (40 scenes, edges only)

Lock on a clear view, then 30 frames with a person in front.

| | Board correct after the person walks in |
|---|---:|
| Finder alone (no history) | 22/40 |
| Finder + tracker (fixed camera) | 39/40 |

### Far camera: board ever smaller in a 1920x1080 frame (no markers)

| Board width | Share of frame | Normal mode | Far mode |
|---:|---:|---:|---:|
| 700 px | 15.3% | 5/5 | 5/5 |
| 500 px | 7.8% | 5/5 | 5/5 |
| 380 px | 4.5% | 5/5 | 5/5 |
| 300 px | 2.8% | 5/5 | 5/5 |
| 240 px | 1.8% | 1/5 | 5/5 |
| 190 px | 1.1% | 0/5 | 5/5 |
| 150 px | 0.7% | 0/5 | 5/5 |
| 120 px | 0.5% | 0/5 | 5/5 |

### Busy rooms: 60 random rooms with 2-4 look-alike objects (no markers)

| Finder | Found within 15 px |
|---|---:|
| Edges, without board-likeness | 55/60 |
| Edges (Calypso) | 58/60 |

### Hard conditions, busy rooms (30 scenes each, single frames)

| Condition | Edges | Markers + model | Auto |
|---|---:|---:|---:|
| Busy room | 30/30 | 30/30 | 30/30 |
| Low light (exposure 0.35, noise 8) | 30/30 | 30/30 | 30/30 |
| Very low light (exposure 0.2, noise 10) | 30/30 | 30/30 | 30/30 |
| Motion blur 15 px | 27/30 | 0/30 | 27/30 |
| Motion blur 30 px | 14/30 | 0/30 | 14/30 |

### Dim busy room, a person walks in after the lock (30 scenes, no markers)

| | Board correct at the end |
|---|---:|
| Finder alone | 12/30 |
| Finder + tracker | 30/30 |
