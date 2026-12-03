"""Bridge one stock ring edge over an outbound TCP connection from mini04.

Left accepts the preceding stock rank on loopback and a physical-link socket.
Right dials that physical socket and the stock listener on its own loopback.
All other ring links remain direct. Report this baseline separately from direct.
"""

import argparse
import socket
import threading
import time
from contextlib import ExitStack


def connect(addr):
    for _ in range(600):
        try:
            return socket.create_connection(addr, timeout=2)
        except ConnectionRefusedError:
            time.sleep(0.1)
    raise TimeoutError(addr)


def listen(stack, addr):
    sock = stack.enter_context(socket.socket())
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(addr)
    sock.listen(1)
    sock.settimeout(120)
    return sock


def copy(src, dst):
    try:
        while chunk := src.recv(262144):
            dst.sendall(chunk)
    finally:
        dst.shutdown(socket.SHUT_WR)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("side", choices=("left", "right"))
    p.add_argument("left_address")
    p.add_argument("port", type=int)
    args = p.parse_args()
    loop = ("127.0.0.1", args.port)
    physical = (args.left_address, args.port + 10)
    with ExitStack() as stack:
        if args.side == "left":
            local = listen(stack, loop)
            link = listen(stack, physical)
            b = stack.enter_context(link.accept()[0])
            a = stack.enter_context(local.accept()[0])
        else:
            b = stack.enter_context(connect(physical))
            a = stack.enter_context(connect(loop))
        for s in (a, b):
            s.settimeout(None)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        t = threading.Thread(target=copy, args=(a, b))
        t.start()
        copy(b, a)
        t.join()


if __name__ == "__main__":
    main()
