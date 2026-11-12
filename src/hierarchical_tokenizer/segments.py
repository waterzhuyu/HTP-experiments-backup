import numpy as np

# 16 positive duration bins. Zero is represented by the EMPTY block, not a bin.
DURATION_EDGES = np.geomspace(1.0, 3600.0, 17)


def duration_bin(seconds):
    if seconds <= 0:
        raise ValueError("Nonempty blocks must have positive support duration")
    return int(np.clip(np.searchsorted(DURATION_EDGES, seconds, side="right") - 1, 0, 15))


def duration_seconds(code):
    if not 0 <= int(code) < 16:
        raise ValueError("Duration code must be in [0,15]")
    return float(np.sqrt(DURATION_EDGES[code] * DURATION_EDGES[code + 1]))


def assign_occurrences(opath, cpath):
    """Monotone assignment; repeated visits separated by another road advance.

    Consecutive duplicate cpath IDs are intrinsically ambiguous and rejected.
    A return to an earlier occurrence is not silently reassigned.
    """
    opath, cpath = np.asarray(opath, dtype=np.int64), np.asarray(cpath, dtype=np.int64)
    if not len(opath) or not len(cpath):
        raise ValueError("Empty observed path or route")
    if np.any(cpath[1:] == cpath[:-1]):
        raise ValueError("Adjacent duplicate route occurrences are ambiguous")
    out = np.empty(len(opath), dtype=np.int64)
    pos, prev = 0, None
    for i, road in enumerate(opath):
        if prev is not None and road != prev:
            pos += 1
        while pos < len(cpath) and cpath[pos] != road:
            pos += 1
        if pos == len(cpath):
            raise ValueError("Observed path is not a monotone subsequence of route")
        out[i] = pos
        prev = road
    return out


def boundaries(record, mode="road", fixed_points=8, stop_speed=0.5, speed_jump=5.0):
    """Return (road occurrence, point indices), including empty route occurrences.

    Inputs are already prefix-truncated when used for prefix tasks. Rule boundaries
    at point i use only (i-1,i), so no future point determines an earlier boundary.
    """
    occurrence = record["occurrence"]
    result = []
    for j, _ in enumerate(record["cpath"]):
        idx = np.flatnonzero(occurrence == j)
        if not len(idx):
            result.append((j, idx))
            continue
        cuts = [0]
        if mode == "road8":
            cuts += list(range(fixed_points, len(idx), fixed_points))
        elif mode == "rule":
            speed = record["speed"][idx]
            for k in range(1, len(idx)):
                # The trip's first speed is a placeholder without a past interval.
                if idx[k-1]==0:continue
                if ((speed[k] <= stop_speed) != (speed[k-1] <= stop_speed)
                        or abs(speed[k] - speed[k-1]) >= speed_jump):
                    cuts.append(k)
        elif mode != "road":
            raise ValueError(mode)
        cuts.append(len(idx))
        result.extend((j, idx[a:b]) for a, b in zip(cuts[:-1], cuts[1:]))
    return result


def truncate_record(record, n):
    """Crop raw aligned observations before segmentation/encoding.

    Do not carry the full route's terminal empty roads into a prefix example.
    """
    if not 1 <= n <= len(record["gps"]):
        raise ValueError("Invalid prefix length")
    r = dict(record)
    for key in ("gps", "time", "opath", "occurrence", "fraction", "dxy_m", "speed"):
        r[key] = record[key][:n].copy()
    last = int(r["occurrence"][-1])
    r["cpath"] = record["cpath"][:last+1].copy()
    return r


def serialize_blocks(roads, codes, durations):
    parts = ["<traj>"]
    for road, code, dur in zip(roads, codes, durations, strict=True):
        parts.extend(["<seg>", f"<road_{int(road)}>"])
        if code is None:
            parts.append("<empty>")
        else:
            parts.extend(f"<{prefix}_{int(value)}>" for prefix, value in zip("abcd", code, strict=True))
            parts.append(f"<dur_{int(dur)}>")
    parts.append("<end>")
    return "".join(parts)


def parse_blocks(text):
    import re
    tokens = re.findall(r"<[^>]+>", text)
    if "".join(tokens) != text or tokens[0] != "<traj>" or tokens[-1] != "<end>":
        raise ValueError("Invalid trajectory envelope")
    result, i = [], 1
    while i < len(tokens)-1:
        if tokens[i] != "<seg>" or not re.fullmatch(r"<road_\d+>", tokens[i+1]):
            raise ValueError("Invalid road block")
        road = int(tokens[i+1][6:-1])
        i += 2
        if tokens[i] == "<empty>":
            result.append((road, None, None))
            i += 1
            continue
        code = []
        for prefix, size in zip("abcd", (32, 64, 128, 256)):
            if not re.fullmatch(f"<{prefix}_\\d+>", tokens[i]):
                raise ValueError("Invalid RQ code")
            value = int(tokens[i][3:-1])
            if value >= size:
                raise ValueError("RQ code out of range")
            code.append(value)
            i += 1
        if not re.fullmatch(r"<dur_\d+>", tokens[i]):
            raise ValueError("Missing duration")
        dur = int(tokens[i][5:-1])
        duration_seconds(dur)
        result.append((road, code, dur))
        i += 1
    return result

