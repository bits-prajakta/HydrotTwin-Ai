import os
import time
import json
import base64
import subprocess
import urllib.request
import asyncio
import websockets

chrome_exe = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
out_dir = r"C:\Users\Admin\OneDrive\Desktop\hydrotwin_ai\docs\screenshots"
os.makedirs(out_dir, exist_ok=True)

temp_profile = r"C:\Users\Admin\AppData\Local\Temp\chrome_shot_prof"
os.makedirs(temp_profile, exist_ok=True)

port = 8507
debug_port = 9334

tab_files = [
    "tab1_system_overview.png",
    "tab2_water_chemistry.png",
    "tab3_predictive_ml.png",
    "tab4_policy_comparison.png",
    "tab5_recommender.png",
    "tab6_provenance_explorer.png",
]

async def run():
    print("Launching Streamlit...")
    st_proc = subprocess.Popen([
        r".venv\Scripts\streamlit.exe", "run", "hydrotwin_twin.py",
        f"--server.port={port}", "--server.headless=true", "--browser.gatherUsageStats=false"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    print("Launching Chrome...")
    ch_proc = subprocess.Popen([
        chrome_exe,
        "--headless=new",
        "--disable-gpu",
        f"--user-data-dir={temp_profile}",
        f"--remote-debugging-port={debug_port}",
        "--window-size=1680,1150",
        f"http://localhost:{port}"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    try:
        await asyncio.sleep(6)  # Wait for startup
        
        # Discover target page
        req = urllib.request.urlopen(f"http://localhost:{debug_port}/json")
        targets = json.loads(req.read().decode())
        page_target = next((t for t in targets if t.get("type") == "page" and f"{port}" in t.get("url", "")), targets[0])
        ws_url = page_target["webSocketDebuggerUrl"]
        print("Connected to:", ws_url)
        
        async with websockets.connect(ws_url, max_size=25*1024*1024) as ws:
            msg_id = 1
            async def send_cmd(method, params=None):
                nonlocal msg_id
                cid = msg_id
                msg_id += 1
                await ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
                while True:
                    raw = await ws.recv()
                    data = json.loads(raw)
                    if data.get("id") == cid:
                        return data.get("result")

            await send_cmd("Page.enable")
            await send_cmd("Runtime.enable")
            
            # Wait for Streamlit to render initial dashboard
            print("Waiting for Streamlit initial render...")
            for _ in range(8):
                res = await send_cmd("Runtime.evaluate", {
                    "expression": "document.querySelectorAll('button[data-baseweb=\"tab\"]').length"
                })
                num_tabs = res.get("result", {}).get("value", 0) if res else 0
                if num_tabs >= 6:
                    print(f"Detected {num_tabs} tabs!")
                    break
                await asyncio.sleep(1)

            await asyncio.sleep(3)  # Allow graphs to render

            for idx, fname in enumerate(tab_files):
                print(f"Switching to Tab {idx + 1} ({fname})...")
                click_js = f"""
                (() => {{
                    const tabs = document.querySelectorAll('button[data-baseweb=\"tab\"]');
                    if (tabs && tabs[{idx}]) {{
                        tabs[{idx}].scrollIntoView();
                        tabs[{idx}].click();
                        return true;
                    }}
                    return false;
                }})()
                """
                await send_cmd("Runtime.evaluate", {"expression": click_js})
                await asyncio.sleep(3.5)  # Wait for tab DOM update and Plotly charts
                
                shot = await send_cmd("Page.captureScreenshot", {"format": "png"})
                if shot and "data" in shot:
                    b = base64.b64decode(shot["data"])
                    dest = os.path.join(out_dir, fname)
                    with open(dest, "wb") as f:
                        f.write(b)
                    print(f"Successfully saved {fname}: {len(b):,} bytes")
                else:
                    print(f"Failed to capture {fname}")

    finally:
        ch_proc.terminate()
        ch_proc.kill()
        st_proc.terminate()
        st_proc.kill()
        print("Servers stopped cleanly.")

if __name__ == "__main__":
    asyncio.run(run())
