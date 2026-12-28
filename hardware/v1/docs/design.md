# TIWIZI Hardware v1: design notes

**Proposed hardware • unbuilt.** Every number below is calculated, simulated or quoted. Nothing has been bought, printed, wired, powered or measured. 28 December 2026.

## 1. What changed from v0

| v0 problem | v1 answer | Status |
|---|---|---|
| Shoulder at 98 % of an STS3250's rating at 300 mm | STS3215 shoulder with a gravity spring, 250 mm working radius, 270 mm limit | Resolved on paper: 71 % at 250 mm, 78 % at 270 mm |
| Gripper not actuated | One moving jaw screwed straight to the horns of a sixth STS3215 | Resolved on paper |
| Generic screws | Every joint has a named screw, hole and thread (section 5) | Resolved in CAD |
| Servo faces guessed | Seats redrawn from the STS3215 model published with the SO-100 | Resolved in CAD, confirm on the fit coupon |
| No tolerances | Fit table and a printable fit coupon | Values are starting points until you print the coupon |
| 4 axes | 5 axes plus gripper, in the same joint order as the SO-101 | Changed, because imitation learning and hand-offs both need the roll axis |

**The 300 mm goal is not met with the baseline parts.** At 300 mm with 100 g the shoulder needs 92 % of its rating. An STS3250 shoulder ($99, pre-order when checked) with the same spring brings that to 57 %, but its mounting holes are not verified.

## 2. Shoulder torque

"Design torque" = holding torque + 5 rad/s² of acceleration + a 15 % mass error. My limit is 80 % of the catalogue rating.

| Pick with 100 g | Gravity | Spring gives back | Servo holds | Hold, % of 0.98 N·m | Design, % |
|---|---|---|---|---|---|
| 180 mm | 0.66 N·m | 0.42 | 0.23 | 24 | 37 |
| **250 mm** | 0.98 N·m | 0.54 | 0.44 | **45** | **67** (71 while lifting) |
| 300 mm | 1.21 N·m | 0.59 | 0.61 | 62 | 92, not allowed |
| Straight out, 470 mm | 1.62 N·m | 0.57 | 1.05 | 107 | 152, not allowed |

- **Spring:** Zoro 1NAN1, 3 in long, 0.66 N/mm, from a mast behind the shoulder to a pin 96 mm along the upper arm. It stays in tension over the whole range, 15 to 35 N. Its starting force (14.2 N) is inferred from the load rating, so weigh it.
- **Elbow:** 70 % at worst, without a spring.
- **If the spring breaks,** the shoulder needs about twice the holding torque at 250 mm. That is at its rating, not beyond it. Stop and replace the spring.
- **The rating is a catalogue number.** I found no duty cycle for it, so the heat test still decides.
- **Power loss drops the arm.** The spring carries about half the load, not all of it.

## 3. Gripper and tools

- Fixed jaw plus one moving jaw. The faces are parallel only at a 30 mm opening. At 20 mm they are 10.5° off, at 50 mm 20.8° off. Use 12 to 70 mm parts, 25 to 40 mm for good data.
- Needed grip for 100 g: 4.4 N (friction 0.4, safety factor 3), 25 % of the servo's rating. At full rating the jaw presses with about 18 N, so set a torque limit.
- **Tool change:** flange A stays on the arm. Every tool is built on the same 46 mm plate: four M3 screws on a 32 mm square and two 3 mm dowels. The blank, pointer and tag tools are included. It is a screwdriver change, not an automatic one, and has no electrical connector.

## 4. Positioning

At 250 mm, the servos' 0.5° backlash limit moves the tip by up to:

| Yaw | Shoulder | Elbow | Wrist | All floating | Gravity holds shoulder and elbow to one side |
|---|---|---|---|---|---|
| 2.2 mm | 2.2 mm | 2.3 mm | 1.2 mm | 5.7 mm | 4.2 mm |

- **5 mm repeatability is plausible, not shown.** It needs gravity to keep the joints seated. With an empty gripper near 180 mm the spring cancels almost all the weight, so the shoulder can float there.
- Absolute error before calibration: 4.2 mm typical, 7.7 mm for 95 % of random builds.
- **Largest unknown: servo stiffness.** Two values are in use for the same servo in SO-101 models. One predicts 9 mm of sag at 250 mm with 100 g, the other 0.2 mm. Only a bench test can settle this.

## 5. Fasteners and fits

| Joint | Fastener | Grip |
|---|---|---|
| Link to servo horn, both sides | 4x M3x6 per horn | 3.6 mm of plastic under the head, 2.4 mm into the metal horn |
| Servo case to print | M2x6 self-tapping, 4 on the horn side and 2 on the back (yaw and roll: 4) | 2.4 mm under the head, 3.6 mm into the case |
| Tray to housing, mast to turret, tool to flange | 4x M3x10 into M3x4 heat-set inserts | |
| Camera bracket | 2x M3x8 into inserts | |
| Spring | M4x30 pin at the mast, M4x50 at the arm, lock nuts | |
| Arm to board | 4x M6x25 into T-nuts, 2x 6 mm dowels | |
| Modules and tiles to board | M6x20 into T-nuts, 2x 6 mm dowels on modules | |

| Fit (mm) | Part | Hole or slot in the print |
|---|---|---|
| Servo case across the shaft | 31.8 | 32.1, the gap closes on the back plate |
| Yaw bearing outside / inside | 65 / 50 | 65.1 / 49.9 |
| M3 insert, M3 clearance, M3 head | | 4.0, 3.4, 6.0 |
| M2 clearance, M2 head | | 2.4, 4.4 |
| 3 mm dowel, 6 mm dowel | | 3.1, 6.1 |
| 30 mm block in the nest | 30 | 31 |
| Insertion test | 30 | 31.5, 31.0, 30.6, 30.3 |

These are common starting points for a tuned printer, not measurements. Print `station/step/part_fit_coupon.step`, pick what fits, change `FIT` in `params.py`, and export again.

## 6. Workstation

- **Board:** 900 x 600 x 18 mm, M6 every 50 mm, 187 positions. Arms and modules share one pattern: four M6 at ±50 mm and two offset dowels, so nothing fits rotated by mistake.
- **World frame:** centre of the board's top. x runs from S1 to S2, y away from you, z up. All poses are in `station/frames.json`, which the CAD, simulation and drawings all read.
- **Modules:** part nest, bin, transfer pad with baton stand, insertion test, blank plate.
- **Cameras:** overhead at 620 mm, one side camera on the right upright, one on each wrist. Height slides, tilt clicks in 15° steps.
- **Markers:** six 60 mm AprilTags (36h11, IDs 0 to 5) on the board, one 40 mm tag (ID 10) as a tool.

### Two arms

| Spacing | Shared table area with 100 g, tool down | Use |
|---|---|---|
| 400 mm | 304 cm² | Most shared table |
| 450 mm | 180 cm² | |
| **500 mm (default)** | **53 cm²**, x ±20, y ±100 mm | Transfer pad and a level hand-off in the air |
| 550 mm | none | Air hand-off only |

- The second arm is identical, not mirrored. It turns 180° at S2, and has its own USB bus, supply and arm ID.
- **Air hand-off** at (0, 120, 183) mm: a 30 mm round baton held at two heights, 54 mm apart. With 50 g, arm A's joints reach 53 % and arm B's 76 % of rating. A square bar does not work, because the arms approach at ±25.6°.
- **Only one arm may be inside x = ±85 mm,** except during the hand-off. That rule needs software, which does not exist yet.

## 7. Imitation learning and sim-to-real

**Helps already**
- Joint order and bus IDs 1 to 6 match LeRobot's SO-101, and all six servos are the same model. LeRobot already has two-arm types that treat a pair as one 12-value robot.
- Nests and dowels put parts back in the same place, so resets are repeatable. Change the module, and the task changes while the frames stay put.
- MuJoCo models of the one-arm and two-arm stations use the same frames file as the CAD.

**Missing**
- **A leader arm.** You need one to record demonstrations. An SO-101 leader is the cheap choice, but its links differ from v1's, so copied joint angles will not put both grippers in the same place. Untested.
- LeRobot has not been run with this arm or this model.
- Servo stiffness, friction, backlash and delay in simulation are guesses until the shoulder module is measured. Measure those first, then randomise around the measured values.
- Camera delay and hand-eye calibration are not done. The simulated tag test recovered the camera position within 0.8 mm, with perfect images.

## 8. Buy an SO-101 instead?

**For imitation learning now: yes.** Buy an SO-101 leader and follower kit and bolt the follower to this workstation with the adapter plate. Build the v1 arm only if arm design itself is the research.

| | v1 arm | SO-101 |
|---|---|---|
| Exists | Design only | Built and used by many people |
| Price | $317.60 for one arm with camera, supply and stop relay | $259 for leader, follower and camera, unassembled (WowRobo, as listed by openrobotkits.com). Seeed's own page shows $295 to $299 |
| Leader for demonstrations | Not included, about $155 more | Included |
| Software | Same IDs and order, untested | Built into LeRobot |
| Shared datasets and policies | None fit its geometry | Many |
| Axes | 5 + gripper | 5 + gripper |
| Shoulder holding 100 g at 250 mm, same method for both | **45 %** of rating | **87 %** on 12 V, 173 % on 7.4 V |
| Same at 270 mm | 51 % | 97 % on 12 V |
| Farthest reach | 470 mm, 270 mm allowed with 100 g | 441 mm, 150 g rated payload (figures from Robonine, a maker of a rival arm) |
| Measured bending | None | 7.5 mm at full extension with 300 g (Robonine) |
| Positioning error | 4 to 6 mm calculated | No figure from the project. Same servo and backlash, so expect the same order |
| Tool change, dowelled base, known world frame | Yes | Base through the adapter. No standard tool plate |
| Risk | Printing, fitting, tuning, unknown stiffness | Low |

**v1's real advantage is shoulder margin, and it is unproven.** Its positioning is probably not better, because it uses the same servos.

**Also look at the SO-ARM 102.** Its maker, Robonine, reports 483 mm of reach, a 300 g payload and about half the SO-101's bending, with the SO-101 joint layout for LeRobot. The parts estimate is about $388 for leader and follower. If these claims hold, it covers most of the reason to build the v1 arm. They are the maker's own figures, and I have not checked its base against the adapter.

| Setup, before shipping and tax | Parts | With 20 % contingency |
|---|---|---|
| **Workstation + one SO-101 kit** | **$568** | **$682** |
| Workstation + one v1 arm (no leader) | $627 | $752 |
| Workstation + one v1 arm + SO-101 leader | $782 | $938 |
| Workstation + two SO-101 kits | $827 | $993 |
| Workstation + two v1 arms (no leaders) | $944 | $1,133 |

## 9. Checks

**Run**
- 12 arm poses, a 31-point path, all module picks and the hand-off: joint limits kept and no solid overlaps. Each printed part is one valid solid.
- Every servo and link was slid along its fitting direction in 12 steps. None is blocked by the part that holds it.
- All 30 STEP files were read back as valid solids. Both MuJoCo models load and run.
- All results were rebuilt from the scripts in a clean copy, and came out identical.
- A deliberate crash (both arms to the centre) was detected. With each arm held at its own side of the ±85 mm strip there was no overlap.
- Gravity torque from MuJoCo agrees with the load calculation within 0.03 N·m.
- A scripted pick in simulation lifted a 97 g block 94 mm. Overhead and side cameras each saw four tags.
- SO-101 loads calculated from its own published model with the same method.

**Not run**
- Stress in the printed parts, heat, vibration, fatigue. I estimate about 1 mm of link bending, roughly.
- Real print tolerances, screw pull-out, bearing play, cable snagging.
- STS3250 hole pattern. Camera hole spacing (28 mm assumed).
- LeRobot software, two-arm timing, the one-arm-at-a-time rule, wiring.
- Any hardware test.

## 10. Your decisions

1. **Arm:** SO-101 kit now, v1 arm, or both. I recommend the kit plus this workstation, and the v1 shoulder module as a separate experiment.
2. **Reach:** accept 250 mm, or wait for an STS3250 to reach 300 mm.
3. **Permission for a powered test** of the shoulder module (assembly instructions, step 4). It decides stiffness, heat and backlash.

## Sources

- STS3215 rating, current, backlash: <https://docs.waveshare.com/ST3215_Servo>. Control modes: <https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation>
- STS3250: <https://openelab.com/products/feetech-sts3250-c001-ttl-servo>
- SO-100 and SO-101 CAD, MuJoCo model and parts list (Apache-2.0, commit 141aea7): <https://github.com/TheRobotStudio/SO-ARM100>
- SO-101 kit prices: <https://openrobotkits.com/> (24 December 2026), <https://www.seeedstudio.com/SO-101-Low-Cost-AI-Arm-Kit-Pro-p-6427.html>, <https://forgemotionlabs.com/products/so-101-follower-arm-kit>
- SO-101 reach, payload and bending, and all SO-ARM 102 claims: <https://github.com/roboninecom/SO-ARM102>. Cost estimate: <https://3dboma.com/en/news/so-arm102-an-open-source-3d-printed-robot-arm-pair-you-can-build-for-about-388>
- LeRobot with two arms: <https://wiki.seeedstudio.com/lerobot_double_arm_so_arm_training/>
- Other prices: links in `bom/bom.csv`
