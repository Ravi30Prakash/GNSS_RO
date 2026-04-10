import serial
import serial.tools.list_ports
import csv
import time
import sys
import os

# ===== CONFIG =====
BAUD_RATE    = 9600
OUTPUT_FILE  = time.strftime("%d%m_%H%M") + ".csv"     # CSV File
# ==================

def find_arduino():
    ports = serial.tools.list_ports.comports()
    for p in ports:
        desc = p.description.upper()
        if "USB" in desc or "ARDUINO" in desc or "CH340" in desc or "CP210" in desc:
            return p.device
    return None

# Find port
port = find_arduino()
if port is None:
    print("ERROR: Arduino not found. Check USB connection.")
    sys.exit(1)
print(f"Arduino found on: {port}")

# Open serial
ser = serial.Serial(port, BAUD_RATE, timeout=5)
time.sleep(2)
ser.reset_input_buffer()
print(f"Logging to: {OUTPUT_FILE}\n")

# Open CSV
csv_file = open(OUTPUT_FILE, "a", newline="")
writer   = csv.writer(csv_file)

# Write header only on new file
if os.path.getsize(OUTPUT_FILE) == 0:
    writer.writerow([
        "Date",
        "Time",
        "BMP_Temp(C)",
        "BMP_Press(hPa)",
        "SHT45_Temp(C)",
        "SHT45_Humidity(%)",
        "BME_Temp(C)",
        "BME_Press(hPa)",
        "BME_Humidity(%)",
        "Heater_Status"
    ])
    csv_file.flush()

print("=" * 60)
print(f"{'Date':<12} {'Time':<10} {'BT':>6} {'BP':>8} {'ST':>6} {'SH':>6} {'ET':>6} {'EP':>8} {'EH':>6} {'HTR':>4}")
print("=" * 60)

try:
    while True:
        line = ser.readline().decode("utf-8", errors="replace").strip()

        if not line or not line.startswith("DATA,"):
            continue

        parts = line.split(",")
        if len(parts) != 9:          # DATA + 8 values
            continue

        try:
            b1t  = float(parts[1])   # BMP Temp
            b1p  = float(parts[2])   # BMP Press
            s45t = float(parts[3])   # SHT45 Temp
            s45h = float(parts[4])   # SHT45 Humidity
            bet  = float(parts[5])   # BME Temp
            bep  = float(parts[6])   # BME Press
            beh  = float(parts[7])   # BME Humidity
            htr  = int(parts[8])     # Heater

        except ValueError:
            continue

        # Real timestamp from PC
        date_str = time.strftime("%Y-%m-%d")
        time_str = time.strftime("%H:%M:%S")

        # Write to CSV
        writer.writerow([
            date_str, time_str,
            round(b1t,  2), round(b1p,  2),
            round(s45t, 2), round(s45h, 2),
            round(bet,  2), round(bep,  2),
            round(beh,  2), htr
        ])
        csv_file.flush()

        # Print to terminal
        htr_str = "ON" if htr else "OFF"
        print(f"{date_str:<12} {time_str:<10} "
              f"{b1t:>6.1f} {b1p:>8.1f} "
              f"{s45t:>6.1f} {s45h:>6.1f} "
              f"{bet:>6.1f} {bep:>8.1f} "
              f"{beh:>6.1f} {htr_str:>4}")

except KeyboardInterrupt:
    print("\n\nStopped by user.")

finally:
    ser.close()
    csv_file.close()
    print(f"CSV saved: {OUTPUT_FILE}")

'''
powershell "Get-Process | Where-Object {$_.Modules.FileName -like '*serial*'}"
powershell "Stop-Process -Name 'serial-discovery' -Force; Stop-Process -Name 'serial-monitor' -Force"
'''