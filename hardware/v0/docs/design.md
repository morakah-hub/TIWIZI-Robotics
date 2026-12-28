# Design notes, v0

**Proposed hardware • unbuilt.** Prepared 2026-12-28. Simulation reference: `TIWIZI-Robotics` at commit `4916d7f`.

## Decision

Build a **4-axis arm: base yaw, shoulder, elbow, wrist pitch**, with a bolt-on tool interface. Links are 165 + 165 mm and the tool is 130 mm from wrist to grasp centre. The shoulder uses one Feetech STS3250. The other three joints and the gripper use STS3215 servos.

## Goals tested against loads and prices

| Provisional goal | Result | Verdict |
|---|---|---|
| 300 mm reach to grasp centre | 113 to 329 mm with the tool vertical | Keep. Links must total 330 mm because the wrist sits directly above the part |
| 100 g object plus gripper | 98% of the shoulder's rated torque at 300 mm, with motion and worst-case mass error included | Keep as a limit, not a comfortable working point. At 80% of rating the reach is 247 mm |
| 5 mm repeatability | Estimate 4.6 mm if gravity keeps shoulder and elbow gears on one side; 6.2 mm if every joint floats | Keep as a target. Not shown until measured |
| US$500 parts | $378.87, or $454.64 with 20% contingency, **before shipping and tax** | Reasonable, but shipping, tax and duty could take it past $500 |

## 4, 5 or 6 axes

Shoulder load at the 300 mm pick, on the same STS3250:

| Layout | Holding still | With motion and mass error | What it adds |
|---|---|---|---|
| **4-axis (chosen)** | 1.16 N·m, 74% | 1.54 N·m, 98% | Position plus tool pitch |
| 5-axis, adds tool roll | 1.38 N·m, 88% | 1.84 N·m, 117% | Turn a part to any angle |
| 6-axis, adds a second wrist axis | 1.61 N·m, 102% | 2.12 N·m, 135% | Full tool orientation |

Each added axis puts about 75 g (assumed) near the 300 mm radius. With the roll module fitted, the object limit at 300 mm falls to about 20 g on this shoulder.

**What the 4-axis arm cannot do**

- It cannot turn a part independently. A part picked at one base angle and placed at another ends up rotated by the difference. Use radial fixtures or round parts first.
- It cannot tilt the tool sideways, reach around an obstacle with the hand held level, or reproduce the Panda's redundant motions.
- It cannot run the simulation's torque controllers (see below).
- It cannot lift the v0.6 objects at 300 mm. The lightest, 150 g, needs 110% of the shoulder rating.

**Tool interface.** Two 46 × 46 × 6 mm plates, 32 mm away from the wrist axis: four M3 screws on a 32 mm square, two 3 mm dowels 32 mm apart, a 14 mm centre hole for the 3-wire servo cable. A gripper, roll module or probe bolts to the same pattern.

## Joint loads

Model: point masses, gravity, plus 5 rad/s² joint acceleration with everything outboard moving as one rigid body. "Design" is static + acceleration + every mass error in the bad direction at once.

| Pose | Joint | Static N·m | Acceleration | Mass error | Design N·m | Rated N·m | Static / design |
|---|---|---|---|---|---|---|---|
| Pick, 300 mm, tool down | Shoulder | 1.16 | 0.17 | ±0.21 | 1.54 | 1.57 | 74% / 98% |
| Pick, 300 mm, tool down | Elbow | 0.47 | 0.06 | ±0.08 | 0.61 | 0.98 | 48% / 62% |
| **Full extension, straight out to 460 mm** | Shoulder | 1.48 | 0.27 | ±0.26 | **2.01** | 1.57 | 94% / **128%** |
| **Full extension, straight out to 460 mm** | Elbow | 0.71 | 0.08 | ±0.11 | 0.91 | 0.98 | 72% / 92% |

Full extension with a 100 g object is therefore **not allowed** in continuous use. Software should limit the horizontal moment, not only the joint angles.

A single STS3215 at the shoulder would need 119% of its rating just to hold the pick pose.

### Masses used

| Item | Grams | Basis |
|---|---|---|
| Upper-arm link | 75 ± 25 | Estimate. CAD at 100% PETG: 77 |
| Forearm link | 50 ± 18 | Estimate. CAD at 100% PETG: 56 |
| Elbow, wrist, gripper servos | 55 ± 2 each | From memory of this servo class, not looked up. Weigh one first |
| Elbow bearing and screws / wrist bracket | 20 ± 8 / 15 ± 6 | Estimate |
| Cables | 25 ± 10 | Estimate, placed at the elbow |
| Tool plates / gripper body and jaws | 25 ± 8 / 45 ± 15 | Estimate |
| Object | 100 ± 10 | Requirement |

Not modelled: gear friction, printed-link bending, screw and horn slip, impact loads, cable drag.

## Servo ratings and unknowns

| | STS3250 | STS3215 (12 V) |
|---|---|---|
| Rated torque | 16 kgf·cm = 1.57 N·m | 10 kgf·cm = 0.98 N·m |
| Stall torque | 50 kgf·cm | 30 kgf·cm |
| Rated / stall current | 1.4 / 4.2 A | 0.9 / 2.7 A |
| Backlash, maximum | 0.5° | 0.5° |
| **Duty cycle for the rated torque** | **Not found** | **Not found** |

- No page I read says how long the rated torque can be held, at what temperature, or with what cooling. Treat 1.57 N·m as a ceiling until the heat test is done.
- The default overload trip is 80% of maximum torque for 2 s. That is far above the rated torque, so it does **not** protect against slow overheating. Set the torque and current limits lower, and log temperature.
- The STS3250 was listed as sold out, on pre-order.
- Supply: rated currents add to 5.0 A and stall currents to 15.0 A, against an 8.5 A supply. Software torque limits are required.

## Feedback and control modes

| Supported by the servo | Not supported |
|---|---|
| Position mode with adjustable P, I, D | Torque or constant-current mode |
| Constant-speed mode, open-loop PWM mode, step mode | A current setpoint. There is an upper torque limit, which is not the same thing |
| Read back: position (0.088°), speed, load as motor duty, voltage, temperature, current (6.5 mA steps) | Measured joint torque |

What this means for the existing software:

- The v0.1 PID and v0.2 MPC layers command joint position servos, so they are the closest match. Gains and timing would need to be redone.
- Computed-torque control, torque MPC and the disturbance observer (v0.3 onward) need joint torque commands. **They cannot run on this arm as written.**
- v0.6 found that without a disturbance estimate, sag grows with object mass. This arm starts in that situation: the integral gain defaults to 0, so expect the shoulder to droop under load. The amount is unknown and is what the bench test measures.

## Positioning estimate at the 300 mm pick

| Joint | Distance to grasp centre | Movement from 0.5° of backlash |
|---|---|---|
| Yaw | 300 mm | 2.62 mm |
| Shoulder | 325 mm | 2.84 mm |
| Elbow | 248 mm | 2.16 mm |
| Wrist | 130 mm | 1.13 mm |

- Gravity should hold the shoulder and elbow gears against one side. Yaw has no gravity load, and with the tool vertical neither does the wrist, so those two can float: 2.9 mm. Adding the default ±1-count dead zone on all joints gives 4.6 mm.
- Always approach from the same yaw direction. That is the cheapest improvement available.
- The yaw bearing's own tilt play and printed-link bending are not included.

**Reserve if the shoulder runs hot:** a spring giving 0.3 N·m of assist would bring the pick from 98% to 79% of rating. It should not exceed about 0.4 N·m, because the empty arm needs only 0.42 N·m at 180 mm and the gears would unload.

## Checks actually run

| Check | Result |
|---|---|
| Joint limits | Pass. 67 points along pick, lift, travel, place; smallest margin 16° at the wrist |
| Solid overlap, all part pairs | None in 6 poses: pick, lift, place at 60° yaw, full extension, tightest fold, wrist limit. None in 17 more points along the path |
| Can the check fail? | Yes. A deliberately bad pose was flagged |
| Table clearance | 11 mm under the fingertips at the pick and place poses |
| Nearest gap between parts not joined at the same joint | 41 mm, gripper to base plate at the place pose. Neighbouring links have 2 mm side clearance by design |
| Tipping, base not bolted | Stable at the pick by only 1.28 to 1. **Tips at full extension (0.88)**. Clamp or bolt it down |
| Bolt load at full extension | About 7 N per rear bolt, small |
| Cable length | Shoulder to elbow needs about 214 mm with a loop. The supplied 150 mm lead is too short, so 300 mm cables are in the BOM |
| Loads against CAD mass centres | Shoulder and elbow agree within 0.01 N·m |

**Not checked:** link stress or stiffness, screw access, print tolerances, cable snagging in 3D, vibration, heat, control timing. The gripper is a size envelope: its jaw drive is not designed.

## Stop and power

- The stop button opens a relay that cuts 12 V to the servos. The button's listed rating is AC, so it switches only the relay coil.
- **Cutting power can let the arm fall.** There are no brakes. Use a padded rest under the arm and keep hands out from under it. Test how fast it drops with the object removed first.
- This is a bench stop, not a certified safety function. Food service is a future application only and is not addressed here.

## Open decisions

1. Accept "98% of rating" for v0, or work at 250 mm until the heat test is done? I suggest 250 mm.
2. Wait for the STS3250 or test with an STS3215 first? I suggest the STS3215: the bench test needs only one.
3. Is a part turning with the base acceptable for the first research task? If not, the 5-axis version needs a stronger shoulder.
4. Gripper jaw drive: rack and pinion, or a ready-made design.
5. Bolt to a board, or clamp to the bench?

## Question for Professor Youcef-Toumi

> For a low-cost arm whose servos accept only position commands and have up to 0.5° of backlash, would you put the next $100 into output-side joint encoders and estimate the load disturbance through position commands, or into one shoulder actuator with true torque control?

It decides whether v1 stays a position-controlled arm or can run the torque-based work already in the simulation. His MIT doctoral thesis was on direct-drive manipulators.

## Sources, read 2026-12-28

- STS3250 rating, current, backlash, weight, price: <https://openelab.com/products/feetech-sts3250-c001-ttl-servo>
- STS3215 rating, current, backlash: <https://docs.waveshare.com/ST3215_Servo>
- Control modes, feedback, protection defaults: <https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation>
- STS3215 lead length (15 cm): <https://robotshop.com/products/feetech-12v-30kgcm-magnetic-encoding-servo-sts3215>
- Professor Youcef-Toumi's thesis: CV, May 2025, <https://bpb-us-e1.wpmucdn.com/sites.mit.edu/dist/6/480/files/2025/05/Youcef-Toumi_Kamal_CV_May_2025-1.pdf>
- Payload study: `TIWIZI-Robotics/docs/research/v0.6-results.md`
- Prices: links in `bom/bom.csv`
