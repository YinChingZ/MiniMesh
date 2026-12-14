"""Trusted prelude for the isolated standard-library interpreter."""
import math
import resource
import sys
from xml.sax.saxutils import escape


def plot_bars(values, labels=None, width=480, height=240):
    """Save a self-contained SVG bar chart in the tool's output directory."""
    values = [float(v) for v in values]
    if not 1 <= len(values) <= 64 or not all(math.isfinite(v) for v in values):
        raise ValueError("plot_bars requires 1–64 finite values")
    labels = list(labels) if labels is not None else [str(i+1) for i in range(len(values))]
    if len(labels) != len(values):
        raise ValueError("provide one label per bar")
    width, height = int(width), int(height)
    if not 80 <= width <= 2000 or not 50 <= height <= 1200:
        raise ValueError("chart dimensions are out of range")
    low, high = min(0,*values), max(0,*values)
    scale = (height-32)/(high-low or 1)
    zero = 8+high*scale
    slot = (width-16)/len(values)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>']
    for i,(value,label) in enumerate(zip(values,labels)):
        x = 8+i*slot
        y = zero-max(0,value)*scale
        svg.append(f'<rect x="{x+slot*.1:.2f}" y="{y:.2f}" width="{slot*.8:.2f}" '
                   f'height="{abs(value)*scale:.2f}" fill="#287754"><title>{value:g}</title></rect>')
        svg.append(f'<text x="{x+slot/2:.2f}" y="{height-5}" text-anchor="middle" '
                   f'font-size="11" fill="#182623">{escape(str(label)[:48])}</text>')
    with open("output.svg","w",encoding="utf-8") as dest:
        dest.write("".join(svg)+"</svg>")


def persistent_worker():
    import json
    import os
    import socket
    import traceback

    channel = socket.socket(fileno=int(sys.argv[1]))
    source = channel.makefile("rb")
    sys.path.append(sys.argv[2])
    scope = {"__name__": "__main__", "plot_bars": plot_bars}
    for key, size in [(resource.RLIMIT_FSIZE, 2**20), (resource.RLIMIT_NOFILE, 64), (resource.RLIMIT_CORE, 0)]:
        resource.setrlimit(key, (size, size))
    for line in source:
        try:
            os.chdir(sys.argv[3])
            exec(compile(json.loads(line), "<run_python>", "exec"), scope)
            status = b"0"
        except Exception:
            traceback.print_exc()
            status = b"1"
        sys.stdout.flush()
        sys.stderr.flush()
        channel.sendall(status)


if __name__ == "__main__" and len(sys.argv) > 1:
    persistent_worker()
elif __name__ == "__main__":
    for key, size in [(resource.RLIMIT_CPU, 8), (resource.RLIMIT_FSIZE, 524288),
                      (resource.RLIMIT_NOFILE, 40), (resource.RLIMIT_CORE, 0)]:
        resource.setrlimit(key, (size, size))
    exec(compile(sys.stdin.read(), "<run_python>", "exec"),
         {"__name__":"__main__", "plot_bars":plot_bars})
