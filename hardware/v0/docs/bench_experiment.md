# First bench experiment: one joint, one bar, one dial indicator

**Proposed hardware • unbuilt. This test has not been run.** Powered motion needs your go-ahead. It answers three questions before any arm is printed: how much the joint floats, how far it droops, and whether it overheats.

## Setup

- One STS3215 clamped to a heavy block, axis horizontal, driving a stiff aluminium bar about 320 mm long.
- Holes at 100, 200 and 300 mm for hanging weights. Weigh the bar.
- Supply, bus board, fuse, relay and stop button as in the BOM. Padded rest 20 mm below the bar.
- **Independent measurement:** a dial indicator with 0.01 mm divisions on a separate stand, touching the bar at 300 mm. Do not judge position from the servo's own encoder. Log the encoder alongside for comparison.
- Before starting, put a second indicator on the servo block. If the block moves, fix the clamping first.

Bar torque counts. Torque (N·m) = 9.81 × [added mass (kg) × 0.300 + bar mass (kg) × distance to its centre (m)].

## Part A: backlash

1. Hang the bar straight down, so gravity adds almost no torque. Hold position.
2. Pull the bar sideways at 300 mm with a string over a pulley: 0, 50, 100, 150, 200, 150 … 0 g. Repeat in the other direction. Do three full loops.
3. Plot dial reading against torque. Fit a straight line to each loaded side.
4. **Backlash** = the gap between the two lines at zero torque. **Stiffness** = their slope.
5. Compare with the encoder. If the dial moves and the encoder does not, the backlash is invisible to the servo.

Expected if the 0.5° limit is accurate: up to 2.6 mm at 300 mm.

## Part B: position under load

1. Hold the bar horizontal. Total torque levels: 0.3, 0.5 and 0.8 N·m.
2. At each level, move to the same target 30 times from 10° above and 30 times from 10° below, in shuffled blocks. Wait 2 s, then read the dial.
3. Report the spread from each side, the difference between the two sides, and the droop relative to the lightest load.

## Part C: heat

1. Hold 0.5 N·m for 20 minutes, cool to room temperature, then 0.8 N·m, then 0.98 N·m (the full rating).
2. Every minute, log servo temperature, current and dial reading.
3. **Stop at 55 °C**, on any smell, or if the bar drifts more than 2 mm.

## What the result decides

| Result at 300 mm | Decision |
|---|---|
| Same-side spread ≤ 1.5 mm, and both-sides difference ≤ 2.6 mm | Continue with the 4-axis arm and one-sided approaches |
| Both-sides difference > 2.6 mm | Add output-side encoders or a preload spring before building |
| Droop > 2 mm between the lightest and 0.8 N·m loads | Add integral gain or load compensation, then repeat Part B |
| Temperature still rising after 20 min at 0.8 N·m | Lower the working torque or add a spring. Do not rely on the catalogue rating |

The thresholds are my choices, set so that yaw, shoulder and elbow together can still fit 5 mm. Repeat Part C on the STS3250 when one is available, because the shoulder depends on it.

Measuring gear (dial indicators, stand, scale, weights) is not in the BOM. Check the makerspace first.
