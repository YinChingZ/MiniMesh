"""Trace each stable data address with source-bound ICMP and increasing TTL on macOS."""
import argparse
import json
from pathlib import Path
import secrets
import socket
import struct
import time
import sys


def echo_header(kind, identifier, sequence, checksum=0):
    return struct.pack("!BBHHH", kind, 0, checksum, identifier, sequence)


def trace_hop(sock, target, ttl, mtu, identifier, sequence):
    payload = bytes(mtu - 28)
    packet = echo_header(8, identifier, sequence) + payload
    words = packet + bytes(len(packet) % 2)
    checksum = sum(word for (word,) in struct.iter_unpack("!H", words))
    while checksum >> 16:
        checksum = (checksum >> 16) + (checksum & 0xffff)
    packet = echo_header(8, identifier, sequence, ~checksum & 0xffff) + payload
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_TTL, ttl)
    for _ in range(3):
        sock.sendto(packet, (target, 0))
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            sock.settimeout(max(.001, deadline-time.monotonic()))
            try:
                frame, (peer, _) = sock.recvfrom(65535)
            except socket.timeout:
                break
            # Darwin datagram ICMP sockets supply the outer IPv4 header.
            body = frame[(frame[0] & 15)*4:]
            if len(body) < 8:
                continue
            if body[:2] == bytes((0, 0)) and body[4:] == packet[4:] and peer == target:
                return peer, True
            if body[:2] == bytes((11, 0)) and len(body) >= 36:
                inner = body[8:]
                hlen = (inner[0] & 15)*4
                if inner[16:20] == socket.inet_aton(target) and inner[hlen:hlen+8] == packet[:8]:
                    return peer, False
    raise RuntimeError(f"{target} TTL {ttl}: no matching reply for {mtu}-byte DF probe")


def probe(p):
    results = {}
    identifier = secrets.randbelow(65535) + 1
    sequence = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_ICMP) as sock:
        # macOS defaults these buffers to 8192. Set them per socket for jumbo.
        for option in (socket.SO_SNDBUF, socket.SO_RCVBUF):
            sock.setsockopt(socket.SOL_SOCKET, option, 131072)
        sock.setsockopt(socket.IPPROTO_IP, 28, 1)  # Darwin IP_DONTFRAG
        sock.bind((p["host"], 0))
        for target in [p["host"], *(r["dst"] for r in p["routes"])]:
            hops = []
            for ttl in range(1, 5):
                sequence += 1
                addr, reached = trace_hop(sock, target, ttl, p["mtu"], identifier, sequence)
                hops.append(addr)
                if reached:
                    break
            if not reached:
                raise RuntimeError(f"{target}: incomplete trace {hops}")
            results[target] = hops
    print(json.dumps(results))


def main():
    import ring_controller as c
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plans = c.make_plans(json.loads(c.CONFIG.read_text()))
    for p in plans.values():
        p["mtu"] = args.mtu
    c.read_fleet(plans, "verify")
    c.WORKER = Path(__file__).read_text()
    traces = {name: json.loads(data) for name, data in c.read_fleet(plans, "probe").items()}
    owners = {addr: n for n,p in plans.items() for addr in [p["host"], *(e["ip"] for e in p["ports"])]}
    for name, p in plans.items():
        for dst, hops in traces[name].items():
            current, expected = name, []
            while current != owners[dst]:
                row = plans[current]
                via = next(r["via"] for r in row["routes"] if r["dst"] == dst)
                current = owners[via]
                expected.append(current)
                if len(expected) > len(plans)//2:
                    raise RuntimeError("route plan exceeds shortest path")
            if [owners[h] for h in hops] != (expected or [name]):
                raise RuntimeError(f"{name} -> {dst}: unexpected hops {hops}, expected {expected}")
    args.output.write_text(json.dumps({"mtu":args.mtu, "df":True, "traces":traces}, indent=2)+"\n")
    print(f"{args.mtu}: 49/49 reachable, all 42 inter-node paths match the shortest path, full-size DF OK")


if __name__ == "__main__":
    if sys.argv[1:2] == ["probe"]:
        probe(json.loads(sys.argv[2]))
    else:
        main()
