"""Writes bom/bom.csv. Prices read from the listed pages on 2026-12-28; no orders placed. 'allowance' = my estimate, no source."""
import csv, pathlib
CONT = 0.20
R = [ # item, part, qty, unit, basis, url, note
 ("Actuators","Shoulder servo Feetech STS3250-C001 (12 V, 16 kgf.cm rated)",1,99.00,"sourced","https://openelab.com/products/feetech-sts3250-c001-ttl-servo","Sold out, pre-order; page says duties included"),
 ("Actuators","Yaw, elbow, wrist and gripper servo Feetech STS3215-C047 (12 V, 10 kgf.cm rated)",4,22.00,"sourced","https://www.seeedstudio.com/STS3215-30KG-Serial-Servo-p-6340.html","Price from search listing; page itself did not load. Duties not confirmed"),
 ("Electronics","Waveshare Bus Servo Adapter (A), USB/UART bus driver, 9-12.6 V",1,4.99,"sourced","https://www.waveshare.com/product/modules/bus-servo-adapter-a.htm","Board current limit not found; servo power is fed separately"),
 ("Electronics","5264 3-pin servo cables, 3x 300 mm + 3x 900 mm",1,2.99,"sourced","https://www.waveshare.com/sr-cable-5264-3pin.htm?sku=34322","Supplied 150 mm leads are too short for the arm"),
 ("Power","Mean Well GST120A12-R7B, 12 V 8.5 A desktop supply",1,44.70,"sourced","https://www.jameco.com/z/GST120A12-R7B-MEAN-WELL-12-Volt-8500mA-102-Watt-3-Wire-Regulated-Switching-Desktop-Power-Adapter-DIN4-Plug-Level-VI_2223582.html","Mains cord sold separately"),
 ("Power","Mains cord, C13",1,7.00,"allowance","",""),
 ("Stop","Emergency stop button, latching, 1 NC (Dayton 30G257)",1,17.79,"sourced","https://www.zoro.com/dayton-emergency-stop-push-button-22-mm-1nc-red-30g257/i/G4982871/","Switches the relay coil only; its listed rating is AC"),
 ("Stop","Relay 12 V 30 A SPDT (Picker PC782-1C-12S-R-X)",1,2.48,"sourced","https://www.digikey.com/en/products/detail/picker-components/PC782-1C-12S-R-X/12352866","Breaks the servo 12 V line"),
 ("Stop","Relay socket, 7.5 A fuse and holder, coil diode, wire, terminals, DIN-4 socket, enclosure",1,22.00,"allowance","",""),
 ("Structure","6061 plate 8 x 8 x 1/4 in for the base",1,17.99,"sourced","https://zoro.com/zoro-select-aluminum-plate-6061-8-in-overall-l-2427188/i/G005373953","Sale price; makerspace scrap may replace it"),
 ("Structure","Yaw bearing 61810-ZZ, 50 x 65 x 7 mm",1,14.99,"sourced","https://www.zoro.com/tritan-radial-ball-bearing-ps-50mm-61810zz-61810-zz-prx/i/G2727719/",""),
 ("Fabrication","PETG filament, 1 kg (about 0.6 kg used, including one reprint)",1,20.99,"sourced","https://www.matterhackers.com/store/c/3d-printer-filament/175mm-petg","Printing on your own machine"),
 ("Hardware","M3 x 4 mm heat-set inserts, 50 pack (Adafruit 4255)",1,5.95,"sourced","https://www.adafruit.com/products/4255",""),
 ("Hardware","M3 and M6 screws, washers, 3 mm dowel pins, 2 table clamps, grip pads, cable clips",1,30.00,"allowance","",""),
]
root = pathlib.Path(__file__).resolve().parent; sub = sum(q*u for _, _, q, u, *_ in R); src = sum(q*u for _, _, q, u, b, *_ in R if b == "sourced"); c = round(sub*CONT, 2)
with open(root/"bom.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["group","item","qty","unit_usd","line_usd","price_basis","url","note"])
    for g, i, q, u, b, l, n in R: w.writerow([g, i, q, f"{u:.2f}", f"{q*u:.2f}", b, l, n])
    w.writerow([]); w.writerow(["","Subtotal","","",f"{sub:.2f}","",""," of which sourced $%.2f, allowances $%.2f" % (src, sub-src)])
    w.writerow(["","Contingency 20%","","",f"{c:.2f}","","","Reprints, one spare STS3215, price drift"]); w.writerow(["","Total before shipping and tax","","",f"{sub+c:.2f}","","",""])
    w.writerow([]);
    for x in ["Shipping, sales tax and any import duty (several overseas and small orders)","PC, 3D printer, soldering iron and hand tools","Measuring gear for the bench test: dial indicators, stand, scale, calibration weights","Gravity-assist spring and brackets, if the bench test calls for it","Roll module (fifth axis): one more STS3215 and a bracket","Labour and makerspace fees"]: w.writerow(["excluded", x, "", "", "", "", "", ""])
print(f"subtotal {sub:.2f} (sourced {src:.2f}, allowances {sub-src:.2f}); contingency {c:.2f}; total {sub+c:.2f}; share STS3250 {99/sub:.0%}")
