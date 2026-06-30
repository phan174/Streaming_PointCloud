# 1. Kích hoạt môi trường ảo
.\venv\Scripts\activate

#2 Chạy script host
python host.py

# 2. Chạy  client
python host.py

export render_device=$(ls /dev/dri/renderD* | head -n 1)
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
