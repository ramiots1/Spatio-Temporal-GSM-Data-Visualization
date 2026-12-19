# Demo script

## Time views (about 40 s, below the fold)
1. **Calendar (10 s):** "Each day against a typical day of the same weekday: teal fewer, red-orange more. Raw counts would only show that Fridays have an eighth of a Sunday's vehicles." Point at the hatched Oct-Nov block (no data) and the light diagonals of December (partial days, left out of every baseline).
2. **Weekday x hour (10 s):** "Each row sums to 100%, so we can compare shapes: Sunday to Thursday peak at 10-11 h, Friday is an evening day." Toggle *Mean min / event*: night drops last longer.
3. **Stationary vs mobile (5 s):** toggle *By hour of day*: "at night the drops are mostly moving vehicles".
4. **Top dead zones over time (10 s):** "each row against its own median; the teal stripes are weekends, i.e. fewer vehicles, not better coverage." Click a row: the map flies to the cell.
5. **Compare (5 s):** switch to *Compare periods*: "B is aligned to A by weekday; without it, March 2024 looked 12% quieter, aligned it is 5%."

## AI part (under 1 minute)
1. **Surges (10 s):** point at the pink triangles on the timeline. "4 days with abnormal outage time for their weekday, all weekends with more vehicles out, never longer drops." Click one: the map, KPIs and dead-zone list jump to that day.
2. **Anomalies (20 s):** turn on *Anomaly scores (model)* and move the slider to the top 0.1%. Hover a point to read its main reason. Then point at the card: "the model catches two thirds of the rule-flagged GPS jumps in its top 1%, and also surfaces rare night-time and long highway drops that no rule describes."
3. **Forecast (25 s):** turn on *Predicted hotspots (model)* and click the first row of *Top 10 next week*. The inspector shows the actual vs predicted curve with its p10-p90 band, then "Why this forecast": "for this cell, 2 km west of Algiers, the model's 3.66% comes mostly from the cell's size (+1.20 pp) and yesterday's share (+0.62 pp): a model explanation, not a cause of the drops." Close with the card: "12% lower error than 'same weekday last week', precision@20 0.79, tested on Feb-Mar 2024."
4. **One sentence of honesty:** "Every model learns where this fleet reports drops, not true network quality: that is why every output says *model estimate*."
