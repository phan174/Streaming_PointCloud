import socket
import time
import zstandard as zstd
import os
import open3d as o3d
import numpy as np
from multiprocessing import Pool, cpu_count
import threading

HOST = '0.0.0.0'
PORT = 65432
DATA_FOLDER = "/home/phan/PC_Streaming/data"

# ── Cấu hình 
VOXEL_SIZE = 1.5        
COMPRESSION_LEVEL = 1   
TARGET_FPS = 20
FRAME_INTERVAL = 1.0 / TARGET_FPS



def load_and_compress_file(args):
    path, voxel_size, compression_level = args
    try:
        cctx = zstd.ZstdCompressor(level=compression_level)
        pcd = o3d.io.read_point_cloud(path)

        if len(pcd.points) == 0:
            return None

        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)

        pts = np.asarray(pcd.points, dtype=np.float32)
        clr = np.asarray(pcd.colors, dtype=np.float32)

        if clr.size == 0:
            clr = np.ones((len(pts), 3), dtype=np.float32) * 0.5

        raw_bytes = pts.tobytes() + clr.tobytes()
        compressed = cctx.compress(raw_bytes)

        print(f"  ✓ {os.path.basename(path)}: {len(pts):,} pts | "
              f"{len(raw_bytes)//1024}KB → {len(compressed)//1024}KB")
        return compressed

    except Exception as e:
        print(f"  ✗ {os.path.basename(path)}: {e}")
        return None


def preload_frames_parallel(ply_files):
    num_workers = max(1, cpu_count() - 1)
    print(f"Dùng {num_workers} CPU cores để load song song...")
    args = [(p, VOXEL_SIZE, COMPRESSION_LEVEL) for p in ply_files]
    with Pool(processes=num_workers) as pool:
        results = pool.map(load_and_compress_file, args)
    return [r for r in results if r is not None]


def send_frames(conn, cached_frames):
    frame_idx = 0
    total = len(cached_frames)

    while True:
        frame = cached_frames[frame_idx % total]
        frame_idx += 1
        t_start = time.perf_counter()

        try:
            conn.sendall(len(frame).to_bytes(4, 'big'))
            conn.sendall(frame)
        except (BrokenPipeError, ConnectionResetError):
            print("Client ngắt kết nối.")
            break

        elapsed = time.perf_counter() - t_start
        sleep_time = FRAME_INTERVAL - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)


def start_server():
    print("═" * 55)
    print("  SERVER — Voxel 1.5mm + Multiprocess + Zstd")
    print("═" * 55)

    if not os.path.exists(DATA_FOLDER):
        print(f"Lỗi: Không tìm thấy {DATA_FOLDER}")
        return

    ply_files = sorted([
        os.path.join(DATA_FOLDER, f)
        for f in os.listdir(DATA_FOLDER) if f.endswith('.ply')
    ])
    if not ply_files:
        print("Không tìm thấy file .ply!")
        return

    print(f"\nTìm thấy {len(ply_files)} files | Voxel: {VOXEL_SIZE}mm\n")
    t0 = time.time()
    cached_frames = preload_frames_parallel(ply_files)
    print(f"\nLoad xong {len(cached_frames)} frames ({time.time()-t0:.1f}s)")
    print(f"RAM: {sum(len(f) for f in cached_frames)/1024/1024:.1f} MB")
    print(f"Target FPS: {TARGET_FPS}\n")
    print("Đang chờ kết nối...\n")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2 * 1024 * 1024)
        s.bind((HOST, PORT))
        s.listen(1)

        while True:
            conn, addr = s.accept()
            print(f"Kết nối: {addr}")
            t = threading.Thread(
                target=send_frames, args=(conn, cached_frames), daemon=True
            )
            t.start()
            t.join()
            conn.close()
            print("Chờ client mới...\n")


if __name__ == "__main__":
    start_server()