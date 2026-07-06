import psutil, time

prev = psutil.disk_io_counters()
while True:
    time.sleep(1)
    curr = psutil.disk_io_counters()
    write_kb = (curr.write_bytes - prev.write_bytes) / 1024
    read_kb  = (curr.read_bytes  - prev.read_bytes)  / 1024
    print(f"Write: {write_kb:.1f} KB/s   Read: {read_kb:.1f} KB/s")
    prev = curr