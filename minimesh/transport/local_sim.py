"""Localhost TCP with a full-duplex simulated NIC at each rank."""

import math
import socket
import threading
import time
from contextlib import ExitStack, contextmanager
from typing import NamedTuple

from minimesh.transport.base import validate_world
from minimesh.transport.tcp_async import TCPTransport


class LinkProfile(NamedTuple):
    rtt_ms: float
    bandwidth_mbps: float


GIGE_1G = LinkProfile(0.35, 940)
TB4_BRIDGE = LinkProfile(0.15, 18000)


@contextmanager
def local_listeners(world_size):
    """Reserve race-free ephemeral addresses. Pass one listener to each spawned rank."""
    validate_world(world_size)
    with ExitStack() as stack:
        yield tuple(stack.enter_context(socket.create_server(("127.0.0.1", 0)))
                    for _ in range(world_size))


class LocalSimTransport(TCPTransport):
    """Charge the complete framed byte count against shared per-rank TX/RX budgets.

    An idle one-way transfer costs half the RTT plus one serialization. Frames
    can propagate concurrently. Overlapping arrivals queue at the receiving
    NIC. Python scheduling, codec work, and loopback TCP add real overhead.
    """

    def __init__(self, rank, endpoints, *, profile=GIGE_1G, **kwargs):
        rtt_ms, mbps = profile
        if not math.isfinite(rtt_ms) or rtt_ms < 0 or not math.isfinite(mbps) or mbps <= 0:
            raise ValueError("link profile requires finite RTT >= 0 and bandwidth > 0")
        self._one_way = rtt_ms / 2000
        self._seconds_per_byte = 8 / (mbps * 1_000_000)
        self._tx_free = 0.0
        self._rx_free = 0.0
        self._rx_lock = threading.Lock()
        super().__init__(rank, endpoints, **kwargs)

    def _reserve_send(self, peer, nbytes):
        # The single packer reserves serialization before peer writers wait for arrival.
        self._tx_free = max(time.monotonic(), self._tx_free) + nbytes * self._seconds_per_byte
        return self._tx_free + self._one_way

    def _pace_receive(self, nbytes):
        now = time.monotonic()
        duration = nbytes * self._seconds_per_byte
        with self._rx_lock:
            # An uncontended frame has already paid for serialization at the sender.
            self._rx_free = max(now - duration, self._rx_free) + duration
            deadline = self._rx_free
        self._wait_until(deadline)
