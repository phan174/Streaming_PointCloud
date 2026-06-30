import socket
import numpy as np
import time
import threading
import open3d as o3d

SERVER_IP = "192.168.253.128"
SERVER_PORT = 65432

shared = {"points": None, "colors": None, "new_frame": False}
lock = threading.Lock()


def recvall(sock, n):
    data = bytearray()
    while len(data) < n:
        packet = sock.recv(min(n - len(data), 65536))
        if not packet:
            return None
        data.extend(packet)
    return bytes(data)


def receive_worker(client_socket):
    try:
        while True:
            header = recvall(client_socket, 4)
            if not header:
                print("\n[CLIENT] Server da dong ket noi.")
                break
            total_bytes = int.from_bytes(header, byteorder='big')

            data_buffer = recvall(client_socket, total_bytes)
            if not data_buffer:
                break

            # Fix: host dùng hstack → format xen kẽ [x,y,z,r,g,b]
            flat_data = np.frombuffer(data_buffer, dtype=np.float32)
            data_matrix = flat_data.reshape(-1, 6)
            points = data_matrix[:, :3].copy()
            colors = data_matrix[:, 3:].copy()

            if colors.size > 0 and colors.max() > 1.0:
                colors = colors / 255.0

            with lock:
                shared["points"] = points
                shared["colors"] = colors
                shared["new_frame"] = True

    except Exception as e:
        print(f"\n[CLIENT] Loi Mang: {e}")


class Open3DStreamViewer:
    def __init__(self):
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name="Open3D RAW Stream", width=1024, height=768)

        opt = self.vis.get_render_option()
        opt.background_color = np.asarray([0.1, 0.1, 0.1])
        opt.point_size = 2.0

        self.current_pcd = o3d.geometry.PointCloud()
        self.vis.add_geometry(self.current_pcd)
        self.camera_set = False

    def run(self):
        print("[CLIENT] Dang khoi dong vong lap Render 3D...")
        while self.vis.poll_events():
            has_new = False

            with lock:
                if shared["new_frame"]:
                    pts  = shared["points"]
                    cols = shared["colors"]
                    shared["new_frame"] = False
                    has_new = True

            if has_new and pts is not None and len(pts) > 0:
                print(f"[RENDER] Dang ve {len(pts):,} diem...")

                self.vis.remove_geometry(self.current_pcd, reset_bounding_box=False)

                new_pcd = o3d.geometry.PointCloud()
                new_pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
                if cols is not None and len(cols) > 0:
                    new_pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float64))

                self.vis.add_geometry(new_pcd, reset_bounding_box=not self.camera_set)
                self.current_pcd = new_pcd
                self.camera_set = True

            
            self.vis.update_renderer()

    def close(self):
        self.vis.destroy_window()


def main():
    print(f"[CLIENT] Dang ket noi toi {SERVER_IP}:{SERVER_PORT}...")

    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        client_socket.connect((SERVER_IP, SERVER_PORT))
        print("[CLIENT] Da ket noi thanh cong!")
    except Exception as e:
        print(f"[CLIENT] Loi ket noi: {e}")
        return

    t = threading.Thread(target=receive_worker, args=(client_socket,), daemon=True)
    t.start()

    viewer = Open3DStreamViewer()
    try:
        viewer.run()
    finally:
        viewer.close()
        client_socket.close()


if __name__ == "__main__":
    main()