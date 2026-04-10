#Rpi GNSS Receiver
"""
Command to copy rpi data to laptop:
 scp -r navsat@192.168.7.164:/home/navsat/GNSS_Rpi_Receiver/Results C:\Users\Admin\Downloads\GNSS_RO_Project\GNSS_Receiver_Results
"""
import serial
import os
import struct
import time
from datetime import datetime

# ===== CONFIG =====
PORT     = '/dev/serial0'
BAUD     = 115200
LOG_DIR  = '/home/pi/gnss_logs'
# ==================

os.makedirs(LOG_DIR, exist_ok=True)

session   = datetime.now().strftime("%Y%m%d_%H%M%S")
sbf_file  = os.path.join(LOG_DIR, f"{session}.sbf")
nmea_file = os.path.join(LOG_DIR, f"{session}.nmea")
obs_file  = os.path.join(LOG_DIR, f"{session}.obs")
nav_file  = os.path.join(LOG_DIR, f"{session}.nav")
log_file  = os.path.join(LOG_DIR, f"{session}.log")  # session info

print(f"{'='*55}")
print(f"Session    : {session}")
print(f"SBF        : {sbf_file}")
print(f"NMEA       : {nmea_file}")
print(f"RINEX OBS  : {obs_file}")
print(f"RINEX NAV  : {nav_file}")
print(f"{'='*55}\n")

# ── Verify files don't already exist ──────────────────
for fpath in [sbf_file, nmea_file, obs_file, nav_file]:
    if os.path.exists(fpath):
        print(f"WARNING: {fpath} already exists — will overwrite")

# ── Open ALL log files FIRST ───────────────────────────
# 'wb' / 'w' = fresh file every session
# Session timestamp in filename guarantees no collision
sbf_f  = open(sbf_file,  'wb')   # binary — SBF packets
nmea_f = open(nmea_file, 'w')    # text   — NMEA sentences
obs_f  = open(obs_file,  'w')    # text   — RINEX observations
nav_f  = open(nav_file,  'w')    # text   — RINEX navigation
log_f  = open(log_file,  'w')    # text   — session metadata

# Write session metadata to log file
log_f.write(f"Session Start : {session}\n")
log_f.write(f"Port          : {PORT}\n")
log_f.write(f"Baud          : {BAUD}\n")
log_f.write(f"SBF file      : {sbf_file}\n")
log_f.write(f"NMEA file     : {nmea_file}\n")
log_f.write(f"OBS file      : {obs_file}\n")
log_f.write(f"NAV file      : {nav_file}\n")
log_f.flush()

# ── Open serial port ───────────────────────────────────
try:
    ser = serial.Serial(PORT, BAUD, timeout=1)
except Exception as e:
    print(f"ERROR: Cannot open {PORT}: {e}")
    for f in [sbf_f, nmea_f, obs_f, nav_f, log_f]:
        f.close()
    exit(1)

print("Serial port opened — logging started immediately\n")

# ── Send config commands ───────────────────────────────
config_cmds = [
    b'setSBFOutput,Stream1,COM1,'
    b'MeasEpoch+MeasExtra+'
    b'PVTCartesian+PVTGeodetic+'
    b'ReceiverTime+EndOfPVT+'
    b'VelCovCartesian+'
    b'SatVisibility,'
    b'msec100\n',

    b'setNMEAOutput,Stream2,COM1,'
    b'GGA+RMC+GSV+GSA+GLL+VTG,'
    b'sec1\n',

    b'setRINEXOutput,Stream3,COM1,'
    b'Observations+Navigation,'
    b'sec1\n',

    b'setPPSParameters,sec1,0,0\n',
    b'setElevationMask,5\n',
]

print("Configuring mosaic-X5...")
for cmd in config_cmds:
    ser.write(cmd)
    time.sleep(0.3)
    resp = ser.read(512).decode('utf-8', errors='ignore').strip()
    print(f"  ► {cmd.decode().strip()[:65]}")
    if resp:
        print(f"  ◄ {resp[:80]}")
    log_f.write(f"CMD: {cmd.decode().strip()}\n")
    log_f.write(f"ACK: {resp[:80]}\n")
    log_f.flush()

print(f"\n=== Logging active — Ctrl+C to stop ===\n")

# Stats counters
sbf_bytes   = 0
nmea_lines  = 0
rinex_lines = 0
meas_epochs = 0
pvt_epochs  = 0
start_time  = time.time()
last_stat   = 0
buffer      = b''

# RINEX header tracking
obs_header_done = False
nav_header_done = False

try:
    while True:
        data = ser.read(4096)
        if not data:
            continue

        buffer += data
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        while b'\n' in buffer:
            line, buffer = buffer.split(b'\n', 1)
            line = line.strip()
            if not line:
                continue

            try:
                text = line.decode('ascii', errors='strict')

                # ── NMEA ──────────────────────────────────
                if (text.startswith('$GP') or
                    text.startswith('$GN') or
                    text.startswith('$GL') or
                    text.startswith('$GA') or
                    text.startswith('$GB')):

                    nmea_f.write(f"{ts},{text}\n")
                    nmea_f.flush()
                    nmea_lines += 1

                    if 'GGA' in text:
                        p   = text.split(',')
                        fix = p[6] if len(p)>6 else '0'
                        sat = p[7] if len(p)>7 else '0'
                        alt = p[9] if len(p)>9 else '?'
                        print(f"[{ts}] Fix:{fix} Sats:{sat} Alt:{alt}m")

                # ── RINEX OBS ─────────────────────────────
                elif (text.startswith('>') or
                      'RINEX' in text or
                      'END OF HEADER' in text or
                      (len(text)>3 and
                       text[0] in 'GREJCIS' and
                       text[1:3].strip().isdigit())):

                    # Separate header from data
                    if 'RINEX' in text or \
                       'END OF HEADER' in text or \
                       not obs_header_done:
                        obs_f.write(f"{text}\n")
                        obs_f.flush()
                        if 'END OF HEADER' in text:
                            obs_header_done = True
                    else:
                        obs_f.write(f"{text}\n")
                        obs_f.flush()
                    rinex_lines += 1

                # ── RINEX NAV ─────────────────────────────
                elif ('NAVIGATION' in text or
                      (not nav_header_done and
                       'END OF HEADER' in text)):
                    nav_f.write(f"{text}\n")
                    nav_f.flush()
                    if 'END OF HEADER' in text:
                        nav_header_done = True

                # ── X5 responses ──────────────────────────
                elif text.startswith('$R'):
                    print(f"  ACK: {text[:80]}")

            except UnicodeDecodeError:
                # ── SBF binary ────────────────────────────
                raw = line + b'\n'
                sbf_f.write(raw)
                sbf_f.flush()
                sbf_bytes += len(raw)

                # Count block types
                for j in range(len(line)-5):
                    if line[j:j+2] == b'\x24\x40':
                        try:
                            id_ = struct.unpack_from(
                                '<H', line, j+4)[0] & 0x1FFF
                            if id_ == 4027: meas_epochs += 1
                            if id_ == 4007: pvt_epochs  += 1
                        except:
                            pass

        # Stats every 5 seconds
        elapsed = int(time.time() - start_time)
        if elapsed > 0 and elapsed != last_stat and elapsed % 5 == 0:
            last_stat = elapsed
            stat_line = (
                f"[{elapsed:>5}s] "
                f"SBF:{sbf_bytes/1024:>8.1f}KB | "
                f"Meas:{meas_epochs:>6} | "
                f"PVT:{pvt_epochs:>6} | "
                f"NMEA:{nmea_lines:>5} | "
                f"RINEX:{rinex_lines:>5}"
            )
            print(stat_line)
            log_f.write(f"STAT: {stat_line}\n")
            log_f.flush()

except KeyboardInterrupt:
    print("\n\nStopped by user.")

except Exception as e:
    print(f"\nERROR: {e}")
    log_f.write(f"ERROR: {e}\n")

finally:
    elapsed = int(time.time() - start_time)

    # Write session summary to log
    summary = (
        f"\nSession End    : {datetime.now().strftime('%Y%m%d_%H%M%S')}\n"
        f"Duration       : {elapsed} seconds\n"
        f"SBF size       : {sbf_bytes/1024:.1f} KB\n"
        f"MeasEpochs     : {meas_epochs}\n"
        f"PVT epochs     : {pvt_epochs}\n"
        f"NMEA lines     : {nmea_lines}\n"
        f"RINEX lines    : {rinex_lines}\n"
    )
    log_f.write(summary)

    # Close all files
    for f in [sbf_f, nmea_f, obs_f, nav_f, log_f]:
        f.close()
    ser.close()

    print(f"\n{'='*55}")
    print(summary)
    print(f"All files saved in: {LOG_DIR}")
    print(f"{'='*55}")