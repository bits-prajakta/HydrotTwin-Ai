import os
import time
import subprocess

port = 8503
chrome_exe = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "docs", "screenshots")
os.makedirs(out_dir, exist_ok=True)

# Start Streamlit server
server_cmd = [
    os.path.join(os.path.dirname(os.path.dirname(__file__)), ".venv", "Scripts", "streamlit.exe"),
    "run",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "hydrotwin_twin.py"),
    f"--server.port={port}",
    "--server.headless=true",
    "--browser.gatherUsageStats=false"
]

print("Starting Streamlit test server on port", port)
proc = subprocess.Popen(server_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

try:
    time.sleep(6)  # Wait for server to boot
    url = f"http://localhost:{port}"
    print("Navigating to", url)
    
    # Take full dashboard screenshot
    snap_path = os.path.join(out_dir, "tab1_system_overview.png")
    cmd = [
        chrome_exe,
        "--headless",
        "--disable-gpu",
        "--hide-scrollbars",
        "--window-size=1680,1200",
        f"--screenshot={snap_path}",
        url
    ]
    subprocess.run(cmd, check=True)
    print("Saved:", snap_path)
    
finally:
    proc.terminate()
    proc.kill()
    print("Streamlit test server stopped.")
