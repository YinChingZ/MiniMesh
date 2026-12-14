"""Persistent, full-duplex peer sockets with a packer and independent I/O workers."""

from __future__ import annotations

import socket
import struct
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

from minimesh.core.backend import NumpyBackend
from minimesh.core.protocol import Frame, FrameHeader, MsgType, QuantMode, decode_tensor, encode_tensor, resolve_wire_mode
from minimesh.transport.base import ConsumerFuture, TransportBackend, combine, pending

_HELLO = struct.Struct("!4sBB")


class _BF16Packet:
    """Header plus an immutable producer-owned MLX buffer until send completion."""

    def __init__(self, header, payload):
        self.header = header.pack()
        self.payload = memoryview(payload).cast("B")

    def __len__(self):
        return len(self.header) + len(self.payload)

    def write(self, sock):
        buffers = [memoryview(self.header), self.payload]
        while buffers:
            count = sock.sendmsg(buffers)
            if count <= 0:
                raise ConnectionError("peer closed during BF16 tensor send")
            while buffers and count >= len(buffers[0]):
                count -= len(buffers.pop(0))
            if count:
                buffers[0] = buffers[0][count:]


def _read_exact(sock, size):
    if size == 0:
        return b""
    chunk = sock.recv(size)
    if len(chunk) == size:
        return chunk
    data = bytearray(chunk)
    while chunk and len(data) < size:
        chunk = sock.recv(size - len(data))
        data.extend(chunk)
    if len(data) != size:
        raise ConnectionError("peer closed the connection mid-stream")
    return bytes(data)


def _remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("timed out starting the MiniMesh TCP pool")
    return seconds


def mesh_order(outbound_only):
    """Higher position dials lower. Only one node may lack a listening path in a full mesh."""
    if sum(outbound_only) > 1:
        raise ValueError("two outbound-only nodes cannot form a direct TCP mesh")
    return sorted(range(len(outbound_only)), key=lambda rank: (outbound_only[rank], rank))


def _dial(address, deadline, source_host=None):
    source = (source_host, 0) if source_host else None
    backoff = 0.02
    while True:
        timeout = _remaining(deadline)
        try:
            return socket.create_connection(address, timeout=min(3.0, timeout), source_address=source)
        except (ConnectionRefusedError, TimeoutError):
            time.sleep(min(backoff, _remaining(deadline)))
            backoff = min(0.5, 2 * backoff)


def _open_pool(rank, endpoints, server, timeout, dial_order=None, source_host=None, one_mss_peers=(), peer_routes=None, connected_peers=None):
    size = len(endpoints)
    peers = {}
    deadline = time.monotonic() + timeout
    hello = _HELLO.pack(b"MMH1", rank, size)
    try:
        order = tuple(range(size) if dial_order is None else dial_order)
        if len(order) != size or set(order) != set(range(size)):
            raise ValueError("TCP dial order must be a permutation of the ranks")
        if connected_peers is not None:
            order = tuple(peer for peer in order if peer == rank or peer in connected_peers)
        position = order.index(rank)
        incoming = set(order[position+1:])
        for index in range(len(order) - 1):
            outbound = index < position
            if outbound:
                peer = order[index]
                host, port = endpoints[peer]
                local = source_host
                if peer_routes is not None:
                    local, host = peer_routes[peer]
                sock = _dial((host, port), deadline, local)
            else:
                server.settimeout(_remaining(deadline))
                sock, _ = server.accept()
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(_remaining(deadline))
                if outbound:
                    sock.sendall(hello)
                magic, peer, world = _HELLO.unpack(_read_exact(sock, _HELLO.size))
                valid_peer = peer == order[index] if outbound else peer in incoming
                if magic != b"MMH1" or world != size or not valid_peer or peer in peers:
                    raise ValueError("incompatible rank handshake")
                if peer_routes is not None:
                    actual = (sock.getsockname()[0], sock.getpeername()[0])
                    if actual != tuple(peer_routes[peer]):
                        raise ValueError(f"rank {peer} connected on unexpected fabric {actual}")
                if endpoints[peer][0] in one_mss_peers:
                    # Darwin Thunderbolt forwarding stalls with the automatic send buffer on this fabric.
                    mss = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG)
                    if mss <= 0:
                        raise ValueError("TCP socket has no negotiated MSS")
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, mss)
                if not outbound:
                    sock.sendall(hello)
                sock.settimeout(None)
                peers[peer] = sock
            except BaseException:
                sock.close()
                raise
        return peers
    except BaseException:
        for sock in peers.values():
            sock.close()
        raise
    finally:
        server.close()


class _Inbox:
    """FIFO for repeated keys, independent matching for different keys."""

    def __init__(self):
        self._lock = threading.Lock()
        self._arrived = defaultdict(deque)
        self._waiting = defaultdict(deque)
        self._error = None

    @staticmethod
    def _pop(mapping, key):
        queue = mapping[key]
        item = queue.popleft()
        if not queue:
            del mapping[key]
        return item

    def recv(self, key):
        future = pending()
        with self._lock:
            if key in self._arrived:
                future.set_result(self._pop(self._arrived, key))
            elif self._error is not None:
                future.set_exception(self._error)
            else:
                self._waiting[key].append(future)
        return future

    def check_connected(self):
        with self._lock:
            if self._error is not None:
                raise ConnectionError("peer connection is closed") from self._error

    def deliver(self, key, value):
        with self._lock:
            if self._error is not None:
                return
            if key not in self._waiting:
                self._arrived[key].append(value)
                return
            future = self._pop(self._waiting, key)
        future.set_result(value)

    def fail(self, exc):
        with self._lock:
            if self._error is not None:
                return
            self._error = exc
            waiters = self._waiting
            self._waiting = {}
        for queue in waiters.values():
            for future in queue:
                future.set_exception(exc)


class TCPTransport(TransportBackend):
    """Construct concurrently on all ranks with the same ordered (host, port) table.

    An optional already-listening socket transfers ownership to this constructor.
    One packer prepares the next immutable frame while each peer writer transmits
    the previous one. Two encoded frames per destination may be in flight.
    """

    def __init__(self, rank, endpoints, *, backend=None, tracer=None, listener=None,
                 connect_timeout=30.0, dial_order=None, source_host=None, one_mss_peers=(), peer_routes=None, connected_peers=None):
        super().__init__(rank, len(endpoints), backend, tracer)
        bind = ("0.0.0.0", endpoints[rank][1]) if peer_routes is not None else endpoints[rank]
        server = listener if listener is not None else socket.create_server(bind)
        self._sockets = _open_pool(
            rank, endpoints, server, connect_timeout, dial_order, source_host,
            one_mss_peers, peer_routes, connected_peers,
        )
        self._state_lock = threading.Lock()
        self._closing = threading.Event()
        self._inboxes = [_Inbox() for _ in endpoints]
        self._slots = [threading.BoundedSemaphore(2) for _ in endpoints]
        self._packing_backend = NumpyBackend() if self.backend.thread_local_graphs else self.backend
        self._packer = ThreadPoolExecutor(1, thread_name_prefix=f"pack-{rank}")
        self._writers = [ThreadPoolExecutor(1, thread_name_prefix=f"send-{rank}-{peer}")
                         for peer in range(self.world_size)]
        self._readers = []
        for peer in self._sockets:
            thread = threading.Thread(target=self._read_loop, args=(peer,), daemon=True,
                                      name=f"recv-{rank}-{peer}")
            self._readers.append(thread)
            thread.start()

    def _reserve_send(self, peer, nbytes):
        """Optional simulated time of last-byte arrival."""
        return None

    def _pace_receive(self, nbytes):
        """Hook for simulated ingress contention."""

    def _wait_until(self, deadline):
        if deadline is not None and self._closing.wait(max(0, deadline - time.monotonic())):
            raise ConnectionError("transport closed during transmission")

    def _encode(self, backend, value, peers, step, mode, kind, group_size, feedback):
        value = backend.array(value)
        mode = resolve_wire_mode(mode, value.shape, backend.dtype(value))
        with self._span("quantize", step=step, mode=mode.name, msg_type=kind.name):
            if (kind == MsgType.TP_REDUCE and mode == QuantMode.BF16 and feedback is None
                    and backend.thread_local_graphs and backend.dtype(value) == "bfloat16" and self.rank not in peers):
                backend.eval(value)
                if memoryview(value).c_contiguous:
                    header = FrameHeader.from_layout(kind, self.rank, step, value.shape, "bfloat16", mode)
                    return _BF16Packet(header, value), header.shape, mode
            frame = encode_tensor(value, rank_src=self.rank, step_id=step, mode=mode,
                                  msg_type=kind, group_size=group_size, feedback=feedback,
                                  stream=(self.rank, peers, kind), backend=backend)
            return frame.to_bytes(), frame.header.shape, mode

    def _pack(self, value, peers, step, mode, kind, group_size, feedback, encoded):
        for peer in peers:
            self._slots[peer].acquire()
        if self._closing.is_set():
            raise ConnectionError("transport closed before packing")
        for peer in peers:
            self._inboxes[peer].check_connected()
        if encoded is None:
            encoded = self._encode(self._packing_backend, value, peers, step, mode, kind,
                                   group_size, feedback)
        packet, shape, mode = encoded
        deadlines = {peer: self._reserve_send(peer, len(packet)) for peer in peers
                     if peer != self.rank}
        return packet, deadlines, shape, mode

    def _send_many(self, value, peers, step_id, mode, msg_type, group_size, feedback):
        kind = MsgType(msg_type)
        for peer in peers:
            self._check_connection(peer)
        with self._state_lock:
            if self._closing.is_set():
                raise ConnectionError("transport is closed")
            encoded = None
            if self.backend.thread_local_graphs:
                try:
                    if self.backend.dtype(self.backend.array(value)) == "bfloat16":
                        # Preserve BF16 bits and run any INT8 conversion on the producer's Metal stream.
                        encoded = self._encode(self.backend, value, peers, step_id, mode,
                                               kind, group_size, feedback)
                        value = feedback = None
                    else:
                        value = self.backend.host_view(value)
                except Exception as exc:
                    failed = pending()
                    failed.set_exception(exc)
                    return failed
            packet = self._packer.submit(self._pack, value, peers, step_id, mode, kind,
                                         group_size, feedback, encoded)
            writes = [self._writers[p].submit(self._write, p, packet, step_id, kind)
                      for p in peers]
        return combine(writes, lambda _: None)

    def _write(self, peer, packed, step, kind):
        try:
            packet, deadlines, shape, mode = packed.result()
            if peer == self.rank:
                self._deliver(Frame.from_bytes(packet))
                return
            with self._span("net_send", peer=peer, bytes=len(packet), shape=shape, step=step,
                            msg_type=kind.name, mode=mode.name):
                self._wait_until(deadlines[peer])
                try:
                    if isinstance(packet, _BF16Packet):
                        packet.write(self._sockets[peer])
                    else:
                        self._sockets[peer].sendall(packet)
                except OSError as exc:
                    self._disconnect(peer, exc)
                    raise
        finally:
            self._slots[peer].release()

    def _check_connection(self, peer):
        if peer != self.rank and peer not in self._sockets:
            raise ValueError(f"rank {peer} is outside the configured TCP topology")

    def recv(self, src, step_id, *, msg_type=MsgType.DATA):
        self._check_rank(src)
        self._check_connection(src)
        received = self._inboxes[src].recv((MsgType(msg_type), step_id))
        if self.backend.thread_local_graphs:
            return ConsumerFuture(received, self._decode)
        return received

    def _decode(self, frame):
        h = frame.header
        with self._span("dequantize", peer=h.rank_src, step=h.step_id,
                        msg_type=h.msg_type.name, mode=h.quant_mode.name):
            value = decode_tensor(frame, backend=self.backend)
            self.backend.eval(value)
        return value

    def _deliver(self, frame):
        h = frame.header
        value = frame if self.backend.thread_local_graphs else self._decode(frame)
        self._inboxes[h.rank_src].deliver((h.msg_type, h.step_id), value)

    def _read_loop(self, peer):
        sock = self._sockets[peer]
        try:
            while True:
                header = FrameHeader.read(lambda n: _read_exact(sock, n))
                if header.rank_src != peer:
                    raise ValueError("frame source differs from rank handshake")
                with self._span("net_recv", peer=peer, bytes=header.wire_size, shape=header.shape, step=header.step_id,
                                msg_type=header.msg_type.name, mode=header.quant_mode.name):
                    frame = Frame(header, _read_exact(sock, header.payload_size))
                    self._pace_receive(header.wire_size)
                self._deliver(frame)
        except Exception as exc:
            self._disconnect(peer, exc)

    def _disconnect(self, peer, exc):
        self._inboxes[peer].fail(exc)
        try:
            self._sockets[peer].shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def close(self):
        with self._state_lock:
            if self._closing.is_set():
                return
            self._closing.set()
        error = ConnectionError("transport closed")
        self._inboxes[self.rank].fail(error)
        for peer in self._sockets:
            self._disconnect(peer, error)
        self._packer.shutdown(wait=True)
        for writer in self._writers:
            writer.shutdown(wait=True)
        for reader in self._readers:
            reader.join()
        for sock in self._sockets.values():
            sock.close()
