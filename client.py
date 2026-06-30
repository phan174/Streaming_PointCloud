import socket
import numpy as np
import zstandard as zstd
from vispy import app, scene
from vispy.scene import visuals
import time
import threading
import queue
import csv

SERVER_IP = '192.168.253.128' 
PORT = 65432

# ── Cấu hình ─────────────────────────────────────────────
QUEUE_SIZE = 2
RECV_CHUNK = 131072    

POINT_SIZE_NEAR = 2
POINT_SIZE_FAR  = 4
DISTANCE_NEAR   = 500
DISTANCE_FAR    = 2000
# ──────────────────────────────────────────────────────────


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), RECV_CHUNK))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def adaptive_point_size(distance):
    t = (distance - DISTANCE_NEAR) / (DISTANCE_FAR - DISTANCE_NEAR)
    t = max(0.0, min(1.0, t))
    return POINT_SIZE_NEAR + t * (POINT_SIZE_FAR - POINT_SIZE_NEAR)


class PointCloudStreamer:
    def __init__(self):
        # ── UI ────────────────────────────────────────────
        self.canvas = scene.SceneCanvas(
            keys='interactive', show=True,
            title="Point Cloud Stream | Scroll=Zoom | Drag=Rotate",
            size=(1280, 720), bgcolor='#1a1a1a'
        )
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = 'turntable'
        self.view.camera.fov = 45

        self.scatter = visuals.Markers(antialias=1)
        self.view.add(self.scatter)

        # ── Double buffer ─────────────────────────────────
        self.decode_buffer = None
        self.buffer_lock = threading.Lock()
        self.has_new_frame = False

        # ── Queue ─────────────────────────────────────────
        self.data_queue = queue.Queue(maxsize=QUEUE_SIZE)
        self.running = True

        # ── Metrics FPS ───────────────────────────────────
        self.fps_counter = 0
        self.fps_timer = time.time()
        self.camera_set = False
        self.last_point_size = POINT_SIZE_NEAR

        # ── Metrics Bitrate 
        self.bytes_received = 0
        self.bitrate_lock = threading.Lock()
        self.current_bitrate = 0.0
        self.last_bitrate_time = time.time()  

        # ── File Log CSV ───────────────────────────────────
        self.log_filename = f"client_log_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.log_file = open(self.log_filename, 'w', newline='', encoding='utf-8')
        self.log_writer = csv.writer(self.log_file)
        self.log_writer.writerow([
            "Time", "FPS", "Bitrate_Mbps", "Points", "Camera_Dist", "Point_Size"
        ])
        print(f"Dang ghi log Client vao file: {self.log_filename}")

        # ── Threads ───────────────────────────────────────
        threading.Thread(target=self.receive_worker, daemon=True).start()
        threading.Thread(target=self.decode_worker, daemon=True).start()

        self.render_timer = app.Timer('auto', connect=self.on_render, start=True)
        self.size_timer = app.Timer(0.1, connect=self.on_update_size, start=True)
        self.bitrate_timer = app.Timer(1.0, connect=self.on_update_bitrate, start=True)

    def receive_worker(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)

        try:
            sock.connect((SERVER_IP, PORT))
            print(f"Da ket noi toi {SERVER_IP}:{PORT}")

            while self.running:
                raw_header = recv_exact(sock, 4)
                if not raw_header:
                    break
                msg_size = int.from_bytes(raw_header, 'big')

                payload = recv_exact(sock, msg_size)
                if not payload:
                    break

                with self.bitrate_lock:
                    self.bytes_received += (4 + msg_size)

                if self.data_queue.full():
                    try:
                        self.data_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.data_queue.put(payload)

        except Exception as e:
            print(f"Loi nhan data: {e}")
        finally:
            sock.close()
            self.running = False

    def decode_worker(self):
        dctx = zstd.ZstdDecompressor()

        while self.running:
            try:
                payload = self.data_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                raw = dctx.decompress(payload)
                num_points = len(raw) // 24
                all_data = np.frombuffer(raw, dtype=np.float32)

                pos = all_data[:num_points * 3].reshape(-1, 3)
                colors = all_data[num_points * 3:].reshape(-1, 3)

                if colors.max() > 1.0:
                    colors = colors / 255.0
                colors = np.power(np.clip(colors, 0, 1), 0.85)

                with self.buffer_lock:
                    self.decode_buffer = (pos, colors)
                    self.has_new_frame = True

            except Exception as e:
                print(f"Loi giai nen: {e}")

    def on_update_bitrate(self, event):
        now = time.time()
        elapsed = now - self.last_bitrate_time
        self.last_bitrate_time = now

        with self.bitrate_lock:
            total_bytes = self.bytes_received
            self.bytes_received = 0

        if elapsed > 0:
            self.current_bitrate = (total_bytes * 8) / 1_000_000 / elapsed
        else:
            self.current_bitrate = 0.0

    def on_render(self, event):
        if not self.has_new_frame:
            return

        with self.buffer_lock:
            if not self.has_new_frame:
                return
            pos, colors = self.decode_buffer
            self.has_new_frame = False

        if not self.camera_set and len(pos) > 0:
            center = np.mean(pos, axis=0)
            span = np.linalg.norm(np.max(pos, axis=0) - np.min(pos, axis=0))
            if span == 0 or np.isnan(span): span = 10.0
            self.view.camera.center = center
            self.view.camera.distance = span * 1.2
            self.camera_set = True

        self.scatter.set_data(
            pos,
            edge_color=None,
            face_color=colors,
            size=self.last_point_size,
            symbol='o'
        )

        self.fps_counter += 1
        now = time.time()
        if now - self.fps_timer >= 1.0:
            fps = self.fps_counter / (now - self.fps_timer)
            dist = getattr(self.view.camera, 'distance', 0)

            self.log_writer.writerow([
                time.strftime('%H:%M:%S'),
                round(fps, 1),
                round(self.current_bitrate, 2),
                len(pos),
                round(dist, 0),
                round(self.last_point_size, 1)
            ])
            self.log_file.flush()

            print(
                f"[CLIENT] FPS: {fps:.1f} | "
                f"Bitrate: {self.current_bitrate:.1f} Mbps | "
                f"Points: {len(pos):,} | "
                f"Dist: {dist:.0f}mm | "
                f"PtSize: {self.last_point_size:.1f}"
            )
            self.fps_counter = 0
            self.fps_timer = now

    def on_update_size(self, event):
        if not self.camera_set:
            return
        dist = getattr(self.view.camera, 'distance', DISTANCE_NEAR)
        new_size = adaptive_point_size(dist)
        if abs(new_size - self.last_point_size) > 0.1:
            self.last_point_size = new_size

    def close_log(self):
        self.log_file.close()


if __name__ == '__main__':
    streamer = PointCloudStreamer()
    try:
        app.run()
    finally:
        streamer.close_log()
        print("Da dong file log an toan.")