# Demo script

## AI part (under 1 minute)
1. **Surges (10 s):** point at the pink triangles on the timeline. "4 days with abnormal outage time for their weekday, all weekends with more vehicles out, never longer drops." Click one: the map, KPIs and dead-zone list jump to that day.
2. **Anomalies (20 s):** turn on *Anomaly scores (model)* and move the slider to the top 0.1%. Hover a point to read its main reason. Then point at the card: "the model catches two thirds of the rule-flagged GPS jumps in its top 1%, and also surfaces rare night-time and long highway drops that no rule describes."
3. **Forecast (25 s):** turn on *Predicted hotspots (model)* and click the first row of *Top 10 next week*. The inspector shows the actual vs predicted curve with its p10-p90 band. Close with the card: "12% lower error than 'same weekday last week', precision@20 0.79, tested on Feb-Mar 2024."
4. **One sentence of honesty:** "Every model learns where this fleet reports drops, not true network quality: that is why every output says *model estimate*."
