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

port = 8506
debug_port = 9222

tab_names = [
    "tab1_system_overview.png",
    "tab2_water_chemistry.png",
    "tab3_predictive_ml.png",
    "tab4_policy_comparison.png",
    "tab5_recommender.png",
    "tab6_provenance_explorer.png",
]

async def capture():
    # Start Streamlit
    print("Starting Streamlit...")
    st_proc = subprocess.Popen([
        r".venv\Scripts\streamlit.exe", "run", "hydrotwin_twin.py",
        f"--server.port={port}", "--server.headless=true", "--browser.gatherUsageStats=false"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    # Start Chrome with remote debugging
    print("Starting Headless Chrome with DevTools Protocol...")
    ch_proc = subprocess.Popen([
        chrome_exe,
        "--headless=new",
        "--disable-gpu",
        f"--remote-debugging-port={debug_port}",
        "--window-size=1680,1100",
        f"http://localhost:{port}"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    try:
        await asyncio.sleep(6)  # Wait for Streamlit to load
        
        # Get websocket URL
        ver_url = f"http://localhost:{debug_port}/json"
        req = urllib.request.urlopen(ver_url)
        tabs = json.loads(req.read().decode())
        ws_url = tabs[0]["webSocketDebuggerUrl"]
        print("Connected to Chrome CDP:", ws_url)
        
        async with websockets.connect(ws_url, max_size=20*1024*1024) as ws:
            msg_id = 1
            async def send_cmd(method, params=None):
                nonlocal msg_id
                cid = msg_id
                msg_id += 1
                payload = {"id": cid, "method": method, "params": params or {}}
                await ws.send(json.dumps(payload))
                while True:
                    resp = json.loads(await ws.recv())
                    if resp.get("id") == cid:
                        return resp.get("result")

            await send_cmd("Page.enable")
            await send_cmd("Runtime.enable")
            await asyncio.sleep(4)  # Wait for charts to hydrate
            
            # Loop over all 6 tabs
            for i, fname in enumerate(tab_names):
                print(f"Clicking Tab {i + 1}...")
                click_js = f"""
                (() => {{
                    const tabs = document.querySelectorAll('button[data-baseweb="tab"]');
                    if (tabs && tabs[{i}]) {{
                        tabs[{i}].click();
                        return true;
                    }}
                    return false;
                }})()
                """
                await send_cmd("Runtime.evaluate", {"expression": click_js})
                await asyncio.sleep(2)  # Wait for tab render
                
                # Take screenshot
                res = await send_cmd("Page.captureScreenshot", {"format": "png"})
                if res and "data" in res:
                    img_bytes = base64.b64decode(res["data"])
                    target_path = os.path.join(out_dir, fname)
                    with open(target_path, "wb") as f:
                        f.write(img_bytes)
                    print(f"Saved {fname} ({len(img_bytes)} bytes)")
                else:
                    print(f"Failed to capture {fname}")
                    
    finally:
        ch_proc.terminate()
        ch_proc.kill()
        st_proc.terminate()
        st_proc.kill()
        print("All processes cleaned up.")

if __name__ == "__main__":
    asyncio.run(capture())
