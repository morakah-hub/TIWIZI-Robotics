"""Writes bom/bom.csv. Prices read from the listed pages on 2026-12-28. 'allowance' = my estimate. No orders placed."""
import csv, pathlib
S = "https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html"; Z = "https://www.zoro.com/"
A = [ # per arm: item, qty, unit, basis, url, note
 ("Servo STS3215-C047, 12 V, 10 kgf.cm rated (six joints incl. gripper)", 6, 22.00, "sourced", S, "Price from the search listing; the page did not load"),
 ("Waveshare Bus Servo Adapter (A)", 1, 4.99, "sourced", "https://www.waveshare.com/product/modules/bus-servo-adapter-a.htm", "Signal only; servo 12 V is fed separately"),
 ("5264 3-pin cables, 3x 300 mm + 3x 900 mm", 1, 2.99, "sourced", "https://www.waveshare.com/sr-cable-5264-3pin.htm?sku=34322", ""),
 ("Mean Well GST120A12-R7B, 12 V 8.5 A", 1, 44.70, "sourced", "https://www.jameco.com/z/GST120A12-R7B-MEAN-WELL-12-Volt-8500mA-102-Watt-3-Wire-Regulated-Switching-Desktop-Power-Adapter-DIN4-Plug-Level-VI_2223582.html", "One supply per arm"),
 ("Mains cord C13; DIN-4 socket; 7.5 A fuse and holder; wire", 1, 18.00, "allowance", "", ""),
 ("Relay 12 V 30 A (PC782-1C-12S-R-X) with socket and coil diode", 1, 7.50, "part sourced", "https://www.digikey.com/en/products/detail/picker-components/PC782-1C-12S-R-X/12352866", "Relay $2.48; socket and diode allowance $5.02"),
 ("Yaw bearing 61810-ZZ, 50 x 65 x 7 mm", 1, 14.99, "sourced", Z+"tritan-radial-ball-bearing-ps-50mm-61810zz-61810-zz-prx/i/G2727719/", ""),
 ("Extension spring 1NAN1, 3 in x 3/8 in, 3.77 lb/in (pack of 3)", 1, 7.89, "sourced", Z+"zoro-select-ext-spring-utility-3-oal-38-od-pk3-1nan1/i/G0630323/", "One used, two spares"),
 ("PETG, 1 kg (arm prints about 0.7 kg solid)", 1, 20.99, "sourced", "https://www.matterhackers.com/store/c/3d-printer-filament/175mm-petg", ""),
 ("M3 x 4 mm heat-set inserts, 50 pack", 1, 5.95, "sourced", "https://www.adafruit.com/products/4255", ""),
 ("Screws: M3x6, M3x8, M3x10, M2x6 self-tapping, M4x30 and M4x50 spring pins with nuts, 3 mm and 6 mm dowels, cable clips, grip pads", 1, 20.00, "allowance", "", "M3x6 horn screws and M2 screws may come with the servos"),
 ("Wrist camera, 32 x 32 mm USB UVC, 1080p", 1, 37.60, "sourced", "https://www.neweggbusiness.com/p/9B-1EF-023U-000J7", "Cheaper modules exist; check the four-hole spacing (28 mm assumed)"),
]
W = [ # shared workstation
 ("Birch plywood 3/4 in, 2 x 4 ft (cut to 900 x 600 mm)", 1, 38.27, "sourced", "https://homedepot.com/p/Falken-Design-3-4-in-x-2-ft-x-4-ft-Birch-Plywood-Project-Panel-FALKENDESIGN-PW-Birch-D4-3-4-2448/319137367", "Nominal 3/4 in is 18 to 19 mm"),
 ("M6 four-prong T-nuts, 100 pack", 1, 31.05, "sourced", "https://www.aftfasteners.com/m6-4-prong-zinc-tee-nut-100-pkg/", "Fill the nodes you use; 187 nodes in all"),
 ("20 x 20 mm slot extrusion, 1000 mm", 3, 14.00, "allowance", "https://us.openbuilds.com/v-slot-20x20-linear-rail", "Page shows $3.29 as the starting price; the 1000 mm price was not visible"),
 ("Corner brackets, M5 screws and T-nuts", 1, 18.00, "allowance", "", ""),
 ("Overhead and side cameras, USB UVC, 1080p", 2, 37.60, "sourced", "https://www.neweggbusiness.com/p/9B-1EF-023U-000J7", ""),
 ("Powered USB 3 hub", 1, 25.00, "allowance", "", "Four or more cameras can exceed one USB 2 bus"),
 ("Emergency stop, latching, 1 NC (Dayton 30G257)", 1, 17.79, "sourced", Z+"dayton-emergency-stop-push-button-22-mm-1nc-red-30g257/i/G4982871/", "One button drops the relays of both arms"),
 ("PETG for modules, markers and camera mounts, 2 kg", 2, 20.99, "sourced", "https://www.matterhackers.com/store/c/3d-printer-filament/175mm-petg", ""),
 ("M6 x 20 (40) and M6 x 25 (8) screws, 6 mm dowels, 6 rubber feet, tag paper and film", 1, 20.00, "allowance", "", ""),
]
SO = [("SO-101 kit, leader + follower + camera, unassembled (WowRobo)", 1, 259.00, "sourced", "https://openrobotkits.com/", "Price list dated 24 Dec 2026"), ("SO-101 Pro kit, leader + follower, assembled (Seeed)", 1, 269.10, "sourced", "https://openrobotkits.com/", "Alternative to the line above"),
      ("SO-101 follower arm kit only (Forge Motion Labs)", 1, 184.99, "sourced", "https://forgemotionlabs.com/products/so-101-follower-arm-kit", "Backordered 2 to 3 weeks")]
tot = lambda L: sum(q*u for _, q, u, *_ in L); c = 1.20; a, w = tot(A), tot(W); wc = 2*37.60
if __name__ == "__main__":
    f = open(pathlib.Path(__file__).parent/"bom.csv", "w", newline="", encoding="utf-8"); o = csv.writer(f); o.writerow(["section", "item", "qty", "unit_usd", "line_usd", "price_basis", "url", "note"])
    for sec, L in (("one arm", A), ("shared workstation", W)):
        for i, q, u, b, l, n in L: o.writerow([sec, i, q, f"{u:.2f}", f"{q*u:.2f}", b, l, n])
        o.writerow([sec, "SUBTOTAL", "", "", f"{tot(L):.2f}", "", "", ""]); o.writerow([])
    for n, v in (("Workstation + one v1 arm", w+a), ("Workstation + two v1 arms", w+2*a), ("Workstation + one v1 arm + an SO-101 leader arm (155, derived: 339.99 full kit less 184.99 follower kit)", w+a+155), ("Workstation + one SO-101 leader and follower kit", w+259), ("Workstation + two SO-101 leader and follower kits", w+2*259)):
        o.writerow(["scenario", n, "", "", f"{v:.2f}", "", "", f"with 20% contingency: ${v*c:.2f}"]); print(f"{n:80s} {v:8.2f}  +20% {v*c:8.2f}")
    o.writerow([])
    for i, q, u, b, l, n in SO: o.writerow(["buy instead", i, q, f"{u:.2f}", f"{q*u:.2f}", b, l, n])
    o.writerow([])
    for i, u, l, n in (("Feetech STS3250 for the shoulder, raises the 100 g reach from 270 to 300 mm", 99.00, "https://openelab.com/products/feetech-sts3250-c001-ttl-servo", "Out of stock, pre-order. Mounting holes not verified against the STS3215"),): o.writerow(["option", i, 1, f"{u:.2f}", f"{u:.2f}", "sourced", l, n])
    for x in ("Shipping, sales tax, duty", "PC with GPU for training", "3D printer, CNC router time, soldering iron, hand tools", "Dial indicators, stand, scale, weights for the bench tests", "Leader arm for teleoperation, unless an SO-101 kit is bought", "Labour"): o.writerow(["excluded", x])
    f.close(); print(f"arm {a:.2f}, workstation {w:.2f}")
