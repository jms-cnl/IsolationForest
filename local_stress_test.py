import argparse
import multiprocessing as mp
import os
import socket
import tempfile
import threading
import time
from urllib import request


def run_tcp_sink(host, port, stop_event):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen()
    server.settimeout(0.5)

    def handle_client(conn):
        with conn:
            while not stop_event.is_set():
                try:
                    data = conn.recv(65536)
                    if not data:
                        break
                except OSError:
                    break

    while not stop_event.is_set():
        try:
            conn, _ = server.accept()
        except socket.timeout:
            continue
        threading.Thread(target=handle_client, args=(conn,), daemon=True).start()

    server.close()


def tcp_worker(host, port, payload, stop_event, totals, lock, index):
    sent = 0
    while not stop_event.is_set():
        try:
            with socket.create_connection((host, port), timeout=1) as conn:
                conn.settimeout(1)
                while not stop_event.is_set():
                    conn.sendall(payload)
                    sent += len(payload)
                    with lock:
                        totals[index] = sent
        except OSError:
            time.sleep(0.05)
    with lock:
        totals[index] = sent


def http_worker(url, stop_event, totals, lock, index):
    count = 0
    while not stop_event.is_set():
        try:
            request.urlopen(f"{url}?stress={time.time_ns()}", timeout=1).read(1024)
            count += 1
            with lock:
                totals[index] = count
        except Exception:
            time.sleep(0.05)
    with lock:
        totals[index] = count


def udp_worker(host, port, payload, sleep_s, stop_event, totals, lock, index):
    sent = 0
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if host in {"255.255.255.255", "<broadcast>"}:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    try:
        while not stop_event.is_set():
            try:
                sock.sendto(payload, (host, port))
                sent += len(payload)
                with lock:
                    totals[index] = sent
                if sleep_s > 0:
                    time.sleep(sleep_s)
            except OSError:
                time.sleep(0.02)
    finally:
        sock.close()
    with lock:
        totals[index] = sent


def disk_worker(stop_event, totals, lock, index, payload_kb):
    """Legacy burst-style disk stress worker."""
    payload = b"X" * (payload_kb * 1024)
    written = 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=".stress") as tf:
        tmp_path = tf.name
    try:
        while not stop_event.is_set():
            with open(tmp_path, "wb") as f:
                for _ in range(32):
                    if stop_event.is_set():
                        break
                    f.write(payload)
                    written += len(payload)
                    f.flush()
                    os.fsync(f.fileno())
            with lock:
                totals[index] = written
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    with lock:
        totals[index] = written


def disk_sustained_worker(stop_event, totals, lock, index, payload_kb, flush_every, max_file_mb):
    """Sustained write workload with fewer gaps than the legacy disk mode.

    The file is kept open and rewritten in place after it reaches max_file_mb.
    This gives the dashboard a steadier Disk_Write_KB signature and avoids the
    old open-write-fsync-close loop that could look delayed or bursty.
    """
    payload = b"Z" * (payload_kb * 1024)
    flush_every = max(1, flush_every)
    max_file_bytes = max(payload_kb * 1024 * flush_every, max_file_mb * 1024 * 1024)
    written = 0
    chunks_since_flush = 0
    file_pos = 0

    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{index}.stress") as tf:
        tmp_path = tf.name

    try:
        with open(tmp_path, "wb") as f:
            while not stop_event.is_set():
                if file_pos >= max_file_bytes:
                    f.seek(0)
                    f.truncate(0)
                    file_pos = 0

                f.write(payload)
                written += len(payload)
                file_pos += len(payload)
                chunks_since_flush += 1

                if chunks_since_flush >= flush_every:
                    f.flush()
                    os.fsync(f.fileno())
                    chunks_since_flush = 0
                    with lock:
                        totals[index] = written
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    with lock:
        totals[index] = written


def cpu_process(stop_event, total, index):
    """CPU-bound process used instead of threads so the GIL does not hide load."""
    ops = 0
    value = 0.137 + index
    while not stop_event.is_set():
        for i in range(200_000):
            value = ((value * 1.000001) + (i % 251)) % 1_000_003.0
        ops += 200_000
        total.value = ops
    total.value = ops


def clamp_cpu_workers(requested_workers):
    cpu_count = os.cpu_count() or 2
    return max(1, min(requested_workers, cpu_count))


def start_disk_sustained_threads(args, stop_event, lock, threads, n_workers):
    totals = [0 for _ in range(n_workers)]
    for index in range(n_workers):
        thread = threading.Thread(
            target=disk_sustained_worker,
            args=(
                stop_event,
                totals,
                lock,
                index,
                args.payload_kb,
                args.flush_every,
                args.max_file_mb,
            ),
            daemon=True,
        )
        threads.append(thread)
        thread.start()
    return totals


def start_cpu_processes(args, stop_event, processes, n_workers):
    totals = [mp.Value("Q", 0, lock=False) for _ in range(n_workers)]
    for index in range(n_workers):
        process = mp.Process(target=cpu_process, args=(stop_event, totals[index], index), daemon=True)
        processes.append(process)
        process.start()
    return totals


def start_udp_threads(args, stop_event, lock, threads, n_workers):
    totals = [0 for _ in range(n_workers)]
    udp_payload_kb = max(1, min(args.udp_payload_kb, 60))
    payload = b"N" * (udp_payload_kb * 1024)
    sleep_s = max(0.0, args.udp_sleep_ms / 1000.0)
    for index in range(n_workers):
        thread = threading.Thread(
            target=udp_worker,
            args=(args.udp_host, args.udp_port, payload, sleep_s, stop_event, totals, lock, index),
            daemon=True,
        )
        threads.append(thread)
        thread.start()
    return totals


def sum_shared_values(values):
    return sum(item.value for item in values)


def main():
    parser = argparse.ArgumentParser(
        description="Local-only telemetry stress test for the Isolation Forest dashboard."
    )
    parser.add_argument(
        "--mode",
        choices=["tcp", "http", "udp", "disk", "disk-sustained", "cpu", "mixed"],
        default="mixed",
        help=(
            "tcp: loopback TCP flood; "
            "http: HTTP request flood against Dash; "
            "udp: LAN-visible UDP egress; "
            "disk: legacy bursty disk writes; "
            "disk-sustained: steady write-heavy disk workload; "
            "cpu: CPU-only workload; "
            "mixed: CPU plus sustained disk writes plus UDP egress"
        ),
    )
    parser.add_argument("--duration", type=int, default=75)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--payload-kb", type=int, default=4096)
    parser.add_argument("--flush-every", type=int, default=1,
                        help="Disk-sustained mode: fsync after this many chunks.")
    parser.add_argument("--max-file-mb", type=int, default=2048,
                        help="Disk-sustained mode: rewrite each temp file after this size.")
    parser.add_argument("--network-workers", type=int, default=2,
                        help="Mixed/udp mode: UDP sender workers.")
    parser.add_argument("--udp-host", default="255.255.255.255",
                        help="Mixed/udp mode: UDP target. Default is LAN broadcast.")
    parser.add_argument("--udp-port", type=int, default=9,
                        help="Mixed/udp mode: UDP target port.")
    parser.add_argument("--udp-payload-kb", type=int, default=32,
                        help="Mixed/udp mode: UDP datagram payload, capped at 60 KB.")
    parser.add_argument("--udp-sleep-ms", type=float, default=1.0,
                        help="Mixed/udp mode: sleep between UDP sends per worker.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9099)
    parser.add_argument("--url", default="http://127.0.0.1:8050/")
    args = parser.parse_args()

    thread_stop = threading.Event()
    process_stop = mp.Event()
    lock = threading.Lock()
    threads = []
    processes = []
    byte_totals = []
    udp_totals = []
    request_totals = []
    cpu_totals = []
    target = ""

    if args.mode == "tcp":
        request_workers = max(1, args.workers)
        byte_totals = [0 for _ in range(request_workers)]
        sink = threading.Thread(target=run_tcp_sink, args=(args.host, args.port, thread_stop), daemon=True)
        sink.start()
        time.sleep(0.3)
        payload = b"x" * (args.payload_kb * 1024)
        for index in range(request_workers):
            thread = threading.Thread(
                target=tcp_worker,
                args=(args.host, args.port, payload, thread_stop, byte_totals, lock, index),
                daemon=True,
            )
            threads.append(thread)
            thread.start()
        target = f"tcp://{args.host}:{args.port}"
        print(
            "TCP mode note: loopback traffic may not appear in Windows adapter counters, "
            "and it usually produces balanced RX/TX rather than exfiltration-like TX dominance."
        )

    elif args.mode == "http":
        request_workers = max(1, args.workers)
        request_totals = [0 for _ in range(request_workers)]
        for index in range(request_workers):
            thread = threading.Thread(
                target=http_worker,
                args=(args.url, thread_stop, request_totals, lock, index),
                daemon=True,
            )
            threads.append(thread)
            thread.start()
        target = args.url

    elif args.mode == "udp":
        udp_workers = max(1, args.network_workers)
        udp_totals = start_udp_threads(args, thread_stop, lock, threads, udp_workers)
        target = f"udp://{args.udp_host}:{args.udp_port}"
        print(
            "UDP mode: adapter-visible outbound traffic. "
            "This is stronger than loopback TCP for the dashboard network counters."
        )

    elif args.mode == "disk":
        disk_workers = max(1, min(args.workers, 4))
        byte_totals = [0 for _ in range(disk_workers)]
        for index in range(disk_workers):
            thread = threading.Thread(
                target=disk_worker,
                args=(thread_stop, byte_totals, lock, index, args.payload_kb),
                daemon=True,
            )
            threads.append(thread)
            thread.start()
        target = "legacy temp-file bursts"
        print("Legacy disk mode: useful for comparison, but disk-sustained is better for model validation.")

    elif args.mode == "disk-sustained":
        disk_workers = max(1, min(args.workers, 4))
        byte_totals = start_disk_sustained_threads(args, thread_stop, lock, threads, disk_workers)
        target = "sustained temp-file writes"
        print(
            "Disk-sustained mode: this is the preferred disk anomaly test. "
            "Calibrate the dashboard first, then start this workload."
        )

    elif args.mode == "cpu":
        cpu_workers = clamp_cpu_workers(args.workers)
        cpu_totals = start_cpu_processes(args, process_stop, processes, cpu_workers)
        target = "local CPU processes"
        print("CPU mode: multiprocessing workload, useful for checking CPU anomaly sensitivity.")

    else:  # mixed
        disk_workers = max(4, min(6, args.workers // 2))
        network_workers = max(1, args.network_workers)
        remaining_workers = max(1, args.workers - disk_workers)
        cpu_workers = clamp_cpu_workers(remaining_workers)
        byte_totals = start_disk_sustained_threads(args, thread_stop, lock, threads, disk_workers)
        udp_totals = start_udp_threads(args, thread_stop, lock, threads, network_workers)
        cpu_totals = start_cpu_processes(args, process_stop, processes, cpu_workers)
        target = "CPU plus sustained disk writes plus UDP egress"
        print(
            "Mixed mode: preferred live-demo stress test. "
            "It combines stable Disk_Write_KB, real CPU pressure, and adapter-visible Net_TX."
        )

    print(
        f"Stress test started: mode={args.mode}, target={target}, "
        f"threads={len(threads)}, processes={len(processes)}, duration={args.duration}s"
    )

    start = time.time()
    try:
        while time.time() - start < args.duration:
            elapsed = max(time.time() - start, 1)
            with lock:
                bytes_total = sum(byte_totals)
                udp_total = sum(udp_totals)
                requests_total = sum(request_totals)
            cpu_ops = sum_shared_values(cpu_totals)

            if args.mode == "tcp":
                print(f"{elapsed:5.1f}s | sent={bytes_total / (1024 * 1024):8.1f} MB")
            elif args.mode == "udp":
                print(f"{elapsed:5.1f}s | udp_sent={udp_total / (1024 * 1024):8.1f} MB")
            elif args.mode in {"disk", "disk-sustained"}:
                print(f"{elapsed:5.1f}s | written={bytes_total / (1024 * 1024):8.1f} MB")
            elif args.mode == "http":
                print(f"{elapsed:5.1f}s | requests={requests_total}")
            elif args.mode == "cpu":
                print(f"{elapsed:5.1f}s | cpu_ops={cpu_ops / 1_000_000:8.1f} M")
            else:
                print(
                    f"{elapsed:5.1f}s | written={bytes_total / (1024 * 1024):8.1f} MB "
                    f"| udp_sent={udp_total / (1024 * 1024):8.1f} MB "
                    f"| cpu_ops={cpu_ops / 1_000_000:8.1f} M"
                )
            time.sleep(2)
    except KeyboardInterrupt:
        print("Stopping early...")
    finally:
        thread_stop.set()
        process_stop.set()
        for thread in threads:
            thread.join(timeout=1)
        for process in processes:
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)

    print("Stress test finished.")


if __name__ == "__main__":
    main()
