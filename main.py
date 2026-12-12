import os
from heapq import heappop, heappush, heapreplace


class _Ctx:
    # Context protocol for _json.make_scanner; class attributes are
    # enough, the scanner only reads them (memo is for strings, of
    # which the input has none).
    object_hook = None
    object_pairs_hook = None
    parse_float = float
    parse_int = int
    parse_constant = None
    strict = True
    memo = {}


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = os.listdir(indir)[0]
    with open(os.path.join(indir, name), "rb") as f:
        data = f.read()

    # Fast C-level int parsing: turn separators into commas and let the
    # _json C scanner read the whole stream as one JSON array of ints.
    try:
        from _json import make_scanner

        body = data.translate(_TBL)
        if body[-1:] == b",":
            body = body[:-1]
        it = make_scanner(_Ctx())("[" + body.decode() + "]", 0)[0]
    except Exception:
        it = list(map(int, data.split()))

    n, m, q = it[0], it[1], it[2]
    ans = [-1] * q
    e_end = 3 + 3 * m

    if m == 0:
        qi = iter(it[3:])
        for i, (s, t) in enumerate(zip(qi, qi)):
            if s == t:
                ans[i] = 0
    else:
        # Packed adjacency: edge = (v << 40) | w  (w <= 1e12 < 2^40).
        adj = [[] for _ in range(n)]
        ei = iter(it[3:e_end])
        for u, v, w in zip(ei, ei, ei):
            adj[u].append((v << 40) | w)

        # Group queries by source; pack (target, index) into one int.
        groups = {}
        qi = iter(it[e_end:])
        for i, (s, t) in enumerate(zip(qi, qi)):
            if s == t:
                ans[i] = 0
            elif s in groups:
                groups[s].append((t << 16) | i)
            else:
                groups[s] = [(t << 16) | i]

        inf = 1 << 62
        mask = (1 << 40) - 1
        mark = [0] * n
        stamp = 0
        pop = heappop
        push = heappush
        replace = heapreplace

        # Two measured regimes. Few sources: a fresh dist list per
        # source (C-speed fill) beats tracking/resetting touched
        # nodes, and packed-int heap entries win. Many sources over
        # small reaches: touched-list reset avoids O(sources * n),
        # and plain tuple heap entries win on the small heaps.
        # Both stop as soon as every distinct target has settled,
        # and defer the pop: the first improvement replaces the
        # heap root (one sift-down instead of pop + push).
        if len(groups) * n <= 300000:
            for s, lst in groups.items():
                stamp += 1
                rem = 0
                for p in lst:
                    t = p >> 16
                    if mark[t] != stamp:
                        mark[t] = stamp
                        rem += 1
                dist = [inf] * n
                dist[s] = 0
                # Heap entries packed as (d << 15) | node.
                h = [s]
                while h:
                    x = h[0]
                    u = x & 32767
                    d = x >> 15
                    if d != dist[u]:
                        pop(h)
                        continue
                    if mark[u] == stamp:
                        rem -= 1
                        if rem == 0:
                            break
                    first = True
                    for e in adj[u]:
                        v = e >> 40
                        nd = d + (e & mask)
                        if nd < dist[v]:
                            dist[v] = nd
                            if first:
                                replace(h, (nd << 15) | v)
                                first = False
                            else:
                                push(h, (nd << 15) | v)
                    if first:
                        pop(h)
                for p in lst:
                    dv = dist[p >> 16]
                    if dv != inf:
                        ans[p & 65535] = dv
        else:
            dist = [inf] * n
            for s, lst in groups.items():
                stamp += 1
                rem = 0
                for p in lst:
                    t = p >> 16
                    if mark[t] != stamp:
                        mark[t] = stamp
                        rem += 1
                touched = [s]
                dist[s] = 0
                h = [(0, s)]
                while h:
                    d, u = h[0]
                    if d != dist[u]:
                        pop(h)
                        continue
                    if mark[u] == stamp:
                        rem -= 1
                        if rem == 0:
                            break
                    first = True
                    for e in adj[u]:
                        v = e >> 40
                        nd = d + (e & mask)
                        if nd < dist[v]:
                            if dist[v] == inf:
                                touched.append(v)
                            dist[v] = nd
                            if first:
                                replace(h, (nd, v))
                                first = False
                            else:
                                push(h, (nd, v))
                    if first:
                        pop(h)
                for p in lst:
                    dv = dist[p >> 16]
                    if dv != inf:
                        ans[p & 65535] = dv
                for v in touched:
                    dist[v] = inf

    out = ("\n".join(map(str, ans)) + "\n").encode()
    base = name.rsplit(".", 1)[0] if "." in name else name
    fd = os.open(os.path.join(outdir, base + ".out"),
                 os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    mv = memoryview(out)
    while mv:
        mv = mv[os.write(fd, mv):]
    os.close(fd)
    os._exit(0)


_TBL = bytes.maketrans(b" \n", b",,")

main()
