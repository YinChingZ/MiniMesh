"""Persistent, framed full-duplex exchange for a fixed pair of tensor-parallel lanes."""
import select
import socket
from struct import Struct
from time import monotonic

from minimesh.core.protocol import FrameHeader, MsgType, QuantMode


class PairSocket:
    def __init__(self, net, peer, local_ip, peer_ip, capacity, timeout):
        self.net, self.peer, self.timeout = net, peer, timeout
        self.buffer = bytearray(capacity + 64)
        step, kind = 790, MsgType.WORKER_PULSE
        if net.rank < peer:
            msg = net.recv(peer, step, msg_type=kind).result(timeout)
            port, = Struct("!H").unpack(net.backend.to_bytes(msg, "uint8"))
            sock = socket.create_connection((peer_ip, port), timeout=timeout, source_address=(local_ip, 0))
        else:
            with socket.create_server((local_ip, 0), backlog=1) as listener:
                listener.settimeout(timeout)
                blob = Struct("!H").pack(listener.getsockname()[1])
                net.send(net.backend.from_bytes(blob, (2,), "uint8"), peer, step, QuantMode.RAW,
                         msg_type=kind).result(timeout)
                sock, _ = listener.accept()
        try:
            if (sock.getsockname()[0], sock.getpeername()[0]) != (local_ip, peer_ip):
                raise ConnectionError("dedicated pair socket connected on the wrong interface")
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setblocking(False)
            self.sock = sock
        except BaseException:
            sock.close()
            raise

    def settings(self):
        sock = self.sock
        return dict(local=sock.getsockname()[0], peer=sock.getpeername()[0],
                    sndbuf=sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF),
                    rcvbuf=sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF),
                    mss=sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG),
                    nodelay=sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))

    def close(self):
        self.sock.close()

    def exchange(self, partial, step):
        """Pump both directions so even multi-MiB frames can exceed kernel buffers."""
        net = self.net
        header = FrameHeader.from_layout(MsgType.TP_REDUCE, net.rank, step, partial.shape, "bfloat16", QuantMode.BF16)
        expected = FrameHeader.from_layout(MsgType.TP_REDUCE, self.peer, step, partial.shape, "bfloat16", QuantMode.BF16).pack()
        if header.wire_size > len(self.buffer):
            raise ValueError("TP reduction exceeds its admitted frame capacity")
        views = [memoryview(header.pack()), net.backend.bf16_wire_view(partial)]
        target = memoryview(self.buffer)[:header.wire_size]
        unread = target
        deadline = monotonic() + self.timeout
        meta = dict(peer=self.peer, bytes=header.wire_size, shape=list(partial.shape),
                    step=step, msg_type="TP_REDUCE", mode="BF16", dedicated=True)
        with net._span("net_send", **meta), net._span("net_recv", **meta):
            while views or unread:
                wrote = got = 0
                if views:
                    try:
                        wrote = self.sock.sendmsg(views)
                        if not wrote:
                            raise ConnectionError("closed TP sender")
                        count = wrote
                        while views and count >= len(views[0]):
                            count -= len(views.pop(0))
                        if count:
                            views[0] = views[0][count:]
                    except BlockingIOError:
                        pass
                if unread:
                    try:
                        got = self.sock.recv_into(unread)
                        if not got:
                            raise ConnectionError("closed TP receiver")
                        unread = unread[got:]
                    except BlockingIOError:
                        pass
                if not (wrote or got):
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError("TP frame exchange timed out")
                    select.select([self.sock] if unread else [], [self.sock] if views else [], [], remaining)
        if target[:len(expected)] != expected:
            raise ValueError("mismatched TP frame rank, step, shape, dtype or mode")
        return net.backend.from_bytes(target[len(expected):], partial.shape, "bfloat16")
