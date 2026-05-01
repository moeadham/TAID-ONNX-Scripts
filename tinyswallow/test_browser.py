"""Manually launch chrome under xvfb, then connect playwright via CDP. Avoids playwright's
launch path which auto-adds --enable-unsafe-swiftshader (conflicts with --use-vulkan)."""
import asyncio, sys, subprocess, os, signal, time
from playwright.async_api import async_playwright

CHROME = "/usr/bin/google-chrome"

async def main():
    # Start chrome ourselves with exactly the flags we want
    profile_dir = "/tmp/chr_test_browser"
    if os.path.exists(profile_dir):
        subprocess.run(["rm", "-rf", profile_dir])
    os.makedirs(profile_dir)

    chrome_proc = subprocess.Popen([
        CHROME,
        "--no-sandbox",
        "--enable-unsafe-webgpu",
        "--enable-features=Vulkan,WebGPU",
        "--use-vulkan",
        "--ignore-gpu-blocklist",
        "--disable-dev-shm-usage",
        "--user-data-dir=" + profile_dir,
        "--remote-debugging-port=9333",
        "--no-first-run",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"chrome pid: {chrome_proc.pid}; waiting for CDP port...")
    # Wait for CDP port
    import urllib.request
    for _ in range(20):
        try:
            with urllib.request.urlopen("http://127.0.0.1:9333/json/version", timeout=1) as r:
                ver = r.read()
                print(f"  CDP up: {ver[:80]}")
                break
        except Exception:
            await asyncio.sleep(1)
    else:
        print("CDP port never came up!")
        chrome_proc.terminate()
        return 1

    async with async_playwright() as p:
        browser = await p.chromium.connect_over_cdp("http://127.0.0.1:9333")
        ctx = browser.contexts[0] if browser.contexts else await browser.new_context()
        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
        console = []
        page.on("console", lambda m: console.append(f"[{m.type}] {m.text}"))
        page.on("pageerror", lambda e: console.append(f"[pageerror] {e}"))

        await page.goto("http://127.0.0.1:8000/", wait_until="domcontentloaded")
        adapter = await page.evaluate("""async () => {
            try {
              const a = await navigator.gpu.requestAdapter();
              if (!a) return { ok: false, err: 'null adapter' };
              const i = a.info ?? (a.requestAdapterInfo && await a.requestAdapterInfo()) ?? {};
              return { ok: true, vendor: i.vendor, arch: i.architecture, desc: i.description };
            } catch (e) { return { ok: false, err: String(e) }; }
        }""")
        print("adapter:", adapter)
        if not adapter.get("ok"):
            print("\n--- console (last 30) ---")
            for line in console[-30:]: print(line[:200])
            chrome_proc.terminate()
            return 1

        await page.click("#load")
        print("clicked Load. polling...")
        last = ""
        for _ in range(180):
            await asyncio.sleep(2)
            s = (await page.locator("#status").text_content() or "").strip()
            if s != last:
                print(f"  {s[:120]}")
                last = s
            if "Ready" in s or "Model loaded" in s: break
            if "failed" in s.lower(): break
        if "Ready" in last or "Model loaded" in last:
            print("running 12-token greedy gen")
            await page.evaluate("() => { document.getElementById('maxtok').value='12'; document.getElementById('temp').value='0'; document.getElementById('prompt').value='Respond with pong'; }")
            await page.click("#run")
            for _ in range(120):
                await asyncio.sleep(2)
                s = (await page.locator("#status").text_content() or "").strip()
                out = (await page.locator("#out").text_content() or "").strip()
                if "Generated" in s or "tok/s" in s or "error" in s.lower():
                    print(f"  status: {s[:200]}")
                    print(f"  output: {out!r}")
                    break
        print("\n--- console (last 20) ---")
        for line in console[-20:]: print(line[:200])
        await browser.close()
    chrome_proc.terminate()
    chrome_proc.wait(timeout=10)
    return 0

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
