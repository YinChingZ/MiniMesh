"""Gate 8A macOS node worker. The controller sends this file over management SSH."""
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import time

PORTS = {"en2": "Thunderbolt 1", "en3": "Thunderbolt 2", "en4": "Thunderbolt 4"}
MASK = "255.255.255.252"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(*args, input_text=None):
    result = subprocess.run(args, input=input_text, text=True, capture_output=True, timeout=45)
    if result.returncode:
        raise RuntimeError(f"{args}: {result.stdout.strip()} {result.stderr.strip()}")
    return result.stdout.strip()


def route(address):
    output = run("route", "-n", "get", address)
    return dict(re.findall(r"^\s*(\w+):\s*(\S+)", output, re.M))


def default_path():
    current = route("default")
    return [current.get("gateway"), current["interface"]]


def if_addrs(text):
    return dict(re.findall(r"^\s*inet ([\d.]+) netmask (0x[0-9a-f]+)", text, re.M))


def service_map():
    text = run("networksetup", "-listnetworkserviceorder")
    pairs = re.findall(r"^\([\d*]+\) (.+)\n\(Hardware Port: [^\n]*?, Device: ([^)]*)\)", text, re.M)
    require(any(dev == "en0" for _, dev in pairs), "cannot parse service bindings")
    return dict(pairs)


def guard(p):
    name = p["name"]
    n = int(name[-2:])
    require(re.fullmatch(r"mini0[1-7]", name) and socket.gethostname().split(".")[0] == name, "host identity")
    require(run("ipconfig", "getifaddr", "en0") == p["ssh"], "wrong en0 address")
    control_if = "lo0" if n == 1 else "en0"
    require(route(p["source_ip"])["interface"] == control_if, "management return route")
    require(p["host"] == f"172.30.0.{n}", "unexpected loopback IP")
    hw = run("networksetup", "-listallhardwareports")
    require(run("networksetup", "-getnetworkserviceenabled", "Thunderbolt Bridge") == "Disabled", "bridge enabled")
    if "bridge0" in run("ifconfig", "-l").split():
        require("member:" not in run("ifconfig", "bridge0"), "bridge0 has live members")
    require(run("sysctl", "-n", "net.inet.ip.forwarding") == "1", "IPv4 forwarding is off")
    require(run("sysctl", "-n", "iogpu.wired_limit_mb") == "12800", "wired_limit changed")
    require(len(p["ports"]) == len({e["dev"] for e in p["ports"]}) == 2, "expected two distinct ports")
    for e in p["ports"]:
        dev = e["dev"]
        require(dev in PORTS and f"Hardware Port: {PORTS[dev]}\nDevice: {dev}\n" in hw, f"unsafe device {dev}")
        require(re.fullmatch(r"172\.30\.[1-7]\.[12]", e["ip"]), "invalid link IP")
        net = ipaddress.ip_network(e["ip"] + "/30", strict=False)
        require({e["ip"], e["via"]} == set(map(str, net.hosts())), "invalid link gateway")
    if "default" in p:
        require(default_path() == p["default"], "default gateway/interface changed")


def inventory(p):
    hardware = json.loads(run("system_profiler", "SPThunderboltDataType", "-json"))
    links = {}
    buses = hardware["SPThunderboltDataType"]
    for bus in buses:
        port = bus["receptacle_1_tag"]
        if port["receptacle_status_key"] != "receptacle_connected":
            continue
        dev = next(d for d, label in PORTS.items() if label == "Thunderbolt " + port["receptacle_id_key"])
        peers = bus.get("_items", [])
        require(len(peers) == 1 and port["current_speed_key"] == "40 Gb/s", f"{dev}: peer or speed changed")
        links[dev] = [bus["domain_uuid_key"], peers[0]["domain_uuid_key"]]
    require(set(links) == {e["dev"] for e in p["ports"]}, "cabling differs from the measured ring")
    ranges = []
    for dev in links:
        limits = run("networksetup", "-listvalidMTUrange", dev)
        match = re.search(r"(\d+)\s*-\s*(\d+)", limits)
        require(match, f"unknown MTU range: {limits}")
        ranges.append([int(match[1]), int(match[2])])
    return dict(links=links, ranges=ranges, default=default_path())


def service_name(e):
    return "MiniMesh-TB-" + e["dev"]


def check_ownership(p):
    local = {}
    for block in re.split(r"(?=^\w+: flags=)", run("ifconfig", "-a"), flags=re.M):
        for addr, mask in if_addrs(block).items():
            if addr.startswith("172.30."):
                local[addr] = (block.split(":")[0], mask)
    allowed = {p["host"]: ("lo0", "0xffffffff")}
    services = service_map()
    for e in p["ports"]:
        dev = e["dev"]
        allowed[e["ip"]] = (dev, "0xfffffffc")
        # Never displace another port's address or edit a pre-existing unrelated service.
        existing = if_addrs(run("ifconfig", dev))
        name = service_name(e)
        # A newly created manual service may still have its temporary link-local
        # address if a previous invocation stopped between creation and setup.
        foreign = [ip for ip in existing if ip != e["ip"] and not
                   (services.get(name) == dev and ipaddress.IPv4Address(ip).is_link_local)]
        require(not foreign, f"{dev} already has another IPv4 address: {foreign}")
        require(name not in services or services[name] == dev, f"{name} belongs to another device")
        require(all(d != dev or s == name for s, d in services.items()), f"{dev} has another service")
    require(all(allowed.get(ip) == value for ip, value in local.items()
                if re.fullmatch(r"172\.30\.[0-7]\.\d+", ip)), f"conflicting local addresses: {local}")
    for item in p["routes"]:
        current = route(item["dst"])
        if "HOST" in current.get("flags", "").strip("<>").split(",") and current["destination"] == item["dst"]:
            require((current.get("gateway"), current["interface"]) == (item["via"], item["dev"]),
                    f"conflicting host route to {item['dst']}")


def mtu(text):
    return int(re.search(r"\bmtu (\d+)", text)[1])


def configure_links(p):
    for e in p["ports"]:
        dev = e["dev"]
        info = run("ifconfig", dev)
        if e["ip"] not in if_addrs(info):
            run("ifconfig", dev, "inet", e["ip"], "netmask", MASK, "alias")
        if mtu(info) != p["mtu"]:
            run("ifconfig", dev, "mtu", str(p["mtu"]))
        run("ifconfig", dev, "up")


def prefs(commands):
    return run("scutil", "--prefs", input_text=commands + "\nquit\n")


def manual_service(e):
    dev, name = e["dev"], service_name(e)
    if name not in service_map():
        run("networksetup", "-createnetworkservice", name, PORTS[dev])
    require(service_map().get(name) == dev, f"service binding failed for {dev}")
    # networksetup requires a router argument on some releases. Configure a manual
    # IPv4 dictionary with no Router key on this exact service, then enable it.
    ids = re.findall(r"/NetworkServices/([A-Fa-f0-9-]{36})$", prefs("list /NetworkServices"), re.M)
    matches = []
    for sid in ids:
        path = "/NetworkServices/" + sid
        service = prefs("get " + path + "\nd.show")
        if (re.search(r"^  UserDefinedName : " + re.escape(name) + "$", service, re.M)
                and re.search(r"^  DeviceName : " + dev + "$", prefs("get " + path + "/Interface\nd.show"), re.M)):
            matches.append(path)
    require(len(matches) == 1, f"cannot identify unique preferences for {name}")
    path = matches[0] + "/IPv4"
    result = prefs(f"d.init\nd.add ConfigMethod Manual\nd.add Addresses * {e['ip']}\n"
                   f"d.add SubnetMasks * {MASK}\nset {path}\ncommit\napply")
    require(not result, f"{name} IPv4 update: {result}")
    run("networksetup", "-setv6linklocal", name)
    run("networksetup", "-setnetworkserviceenabled", name, "on")
    actual = prefs("get " + path + "\nd.show")
    require("ConfigMethod : Manual" in actual and f"0 : {e['ip']}\n" in actual and
            f"0 : {MASK}\n" in actual and "Router :" not in actual and
            run("networksetup", "-getnetworkserviceenabled", name) == "Enabled",
            f"{name}: manual IP service verification failed")


def active(info):
    return bool(re.search(r"^\s*status: active$", info, re.M))


def needs_service(e, info, services):
    if not active(info):
        return True
    name = service_name(e)
    if name not in services:
        return False
    # Resume a previously interrupted service creation even if the port came up.
    config = run("networksetup", "-getinfo", name).splitlines()
    return not (run("networksetup", "-getnetworkserviceenabled", name) == "Enabled" and
                "Manual Configuration" in config and f"IP address: {e['ip']}" in config and
                f"Subnet mask: {MASK}" in config)


def wake(p):
    services = service_map()
    for e in p["ports"]:
        if needs_service(e, run("ifconfig", e["dev"]), services):
            print(f"{p['name']} {e['dev']}: enabling manual service {service_name(e)}", flush=True)
            manual_service(e)
            run("ifconfig", e["dev"], "up")
        # Applying SystemConfiguration preferences can restore the default MTU.
        if mtu(run("ifconfig", e["dev"])) != p["mtu"]:
            run("ifconfig", e["dev"], "mtu", str(p["mtu"]))


def link_ready(p):
    problems = []
    for e in p["ports"]:
        dev = e["dev"]
        info = run("ifconfig", dev)
        if not (active(info) and mtu(info) == p["mtu"] and if_addrs(info).get(e["ip"]) == "0xfffffffc"
                and route(e["via"])["interface"] == dev):
            problems.append(f"{dev} {e['ip']}/30 -> {e['via']}: {info}")
    return problems


def install_routes(p):
    require(not link_ready(p), "TB link state changed before installing routes")
    if p["host"] not in if_addrs(run("ifconfig", "lo0")):
        run("ifconfig", "lo0", "inet", p["host"], "netmask", "255.255.255.255", "alias")
    for item in p["routes"]:
        dst, via, dev = item["dst"], item["via"], item["dev"]
        require(re.fullmatch(r"172\.30\.0\.[1-7]", dst) and dst != p["host"], "invalid /32 destination")
        require(any(e["via"] == via and e["dev"] == dev for e in p["ports"]), "invalid next hop")
        if not qualified_route(dst, via, dev):
            run("route", "-n", "add", "-host", dst, via)
            require(qualified_route(dst, via, dev), f"route readback failed: {dst} via {via} on {dev}")


def qualified_route(dst, via, dev):
    r = route(dst)
    flags = set(r.get("flags", "").strip("<>").split(","))
    return r["destination"] == dst and r.get("gateway") == via and r["interface"] == dev and {"HOST", "STATIC", "GATEWAY"} <= flags


def main(mode, p):
    guard(p)
    if mode == "audit":
        check_ownership(p)
        print(json.dumps(inventory(p)))
        return
    if mode == "needs_wake":
        services = service_map()
        for e in p["ports"]:
            info = run("ifconfig", e["dev"])
            if needs_service(e, info, services) or mtu(info) != p["mtu"]:
                print("true")
                return
        print("false")
        return
    if mode == "mtu":
        require(os.geteuid() == 0, "operator sudo required")
        check_ownership(p)
        require(if_addrs(run("ifconfig", "lo0")).get(p["host"]) == "0xffffffff", "missing local /32")
        for item in p["routes"]:
            require(qualified_route(item["dst"], item["via"], item["dev"]), f"route mismatch: {item}")
        for e in p["ports"]:
            dev = e["dev"]
            info = run("ifconfig", dev)
            require(active(info) and if_addrs(info).get(e["ip"]) == "0xfffffffc", f"{dev}: existing ring required")
            if mtu(info) != p["mtu"]:
                run("ifconfig", dev, "mtu", str(p["mtu"]))
        guard(p)
        return
    if mode in {"links", "wake", "routes"}:
        require(os.geteuid() == 0, "operator sudo required")
        check_ownership(p)
        {"links": configure_links, "wake": wake, "routes": install_routes}[mode](p)
        guard(p)
    elif mode in {"active", "verify"}:
        deadline = time.monotonic() + 12
        while True:
            problems = link_ready(p)
            if not problems:
                break
            require(time.monotonic() < deadline, "TB port validation failed:\n" + "\n".join(problems))
            time.sleep(1)
        if mode == "verify":
            require(if_addrs(run("ifconfig", "lo0")).get(p["host"]) == "0xffffffff", "missing lo0 /32")
            for item in p["routes"]:
                require(qualified_route(item["dst"], item["via"], item["dev"]), f"route mismatch: {item}")
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    os.environ.update(PATH="/usr/bin:/bin:/usr/sbin:/sbin", LC_ALL="C")
    try:
        main(sys.argv[1], json.loads(sys.argv[2]))
    except Exception as exc:
        sys.exit(f"STOP {socket.gethostname()} {sys.argv[1]}: {exc}")
