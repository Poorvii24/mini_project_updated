"""Windows packet capture agent for SENTINEL CORE. Run this on your Windows PC.

Install: pip install scapy requests
Windows also requires Npcap: https://npcap.com/#download
Run PowerShell as Administrator, set LIVE_API_URL and LIVE_AGENT_TOKEN,
then: python windows_capture_agent.py
"""
import os, time, threading
from collections import defaultdict
from datetime import datetime
import requests
from scapy.all import sniff, IP, TCP, UDP, get_if_list

API_URL = os.environ.get("LIVE_API_URL", "").rstrip("/")
TOKEN = os.environ.get("LIVE_AGENT_TOKEN", "")
IFACE = os.environ.get("LIVE_INTERFACE", "")
BATCH_SIZE = 50
FLUSH_SECONDS = 3

if not API_URL or not TOKEN:
    raise SystemExit("Set LIVE_API_URL and LIVE_AGENT_TOKEN environment variables first.")

flows = defaultdict(lambda: {"start": time.time(), "last": time.time(), "pkts": 0, "bytes": 0, "src_bytes": 0})
ready = []
lock = threading.Lock()

def packet_callback(pkt):
    if IP not in pkt:
        return
    proto = "tcp" if TCP in pkt else ("udp" if UDP in pkt else "icmp")
    sport = int(pkt[TCP].sport) if TCP in pkt else (int(pkt[UDP].sport) if UDP in pkt else 0)
    dport = int(pkt[TCP].dport) if TCP in pkt else (int(pkt[UDP].dport) if UDP in pkt else 0)
    key = (pkt[IP].src, pkt[IP].dst, sport, dport, proto)
    now = time.time()
    with lock:
        item = flows[key]
        item["last"] = now; item["pkts"] += 1; item["bytes"] += len(pkt)
        item["src_bytes"] += len(pkt)
        # Emit an updated observation for the model's existing flow schema.
        ready.append({"StartTime": datetime.fromtimestamp(item["start"]).strftime("%Y/%m/%d %H:%M:%S.%f"),
            "Dur": round(max(item["last"]-item["start"], 0.000001), 6), "Proto": proto,
            "SrcAddr": key[0], "Sport": sport, "Dir": "->", "DstAddr": key[1],
            "Dport": dport, "State": "CON", "sTos": 0, "dTos": 0,
            "TotPkts": item["pkts"], "TotBytes": item["bytes"],
            "SrcBytes": item["src_bytes"], "Label": "flow=Background"})

def sender():
    headers = {"Authorization": f"Bearer {TOKEN}"}
    while True:
        time.sleep(FLUSH_SECONDS)
        with lock:
            batch = ready[:BATCH_SIZE]
            del ready[:BATCH_SIZE]
        if not batch:
            continue
        try:
            r = requests.post(f"{API_URL}/live/flows", json={"flows": batch}, headers=headers, timeout=15)
            r.raise_for_status()
            print(f"Sent {len(batch)} flow observations")
        except requests.RequestException as exc:
            print(f"Relay error: {exc}")
            with lock:
                ready[:0] = batch

if __name__ == "__main__":
    interfaces = get_if_list()
    if not IFACE:
        print("Available interfaces:")
        for i in interfaces: print(" -", i)
        IFACE = input("Enter the interface name to capture: ").strip()
    if IFACE not in interfaces:
        raise SystemExit(f"Interface not found: {IFACE}")
    threading.Thread(target=sender, daemon=True).start()
    print(f"Capturing on {IFACE}. Press Ctrl+C to stop.")
    sniff(iface=IFACE, prn=packet_callback, store=False)
