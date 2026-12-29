"""Atomic progress and summary files, readable during long evaluations."""

import csv
import gzip
import io
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from math import isfinite
from pathlib import Path


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".partial-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_write(
        path, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    )


def iter_xes_traces(path, activity_key="concept:name"):
    """Stream XES traces without reordering events or retaining the XML tree.

    Only direct event attributes define activity labels. XES global event
    defaults are respected. Missing labels without a default are errors.
    """
    stack, sequence = [], None
    default = None
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    with opener(path, "rb") as stream:
        for action, element in ET.iterparse(stream, events=("start", "end")):
            tag = element.tag.rsplit("}", 1)[-1]
            if action == "start":
                if not stack and tag != "log":
                    raise ValueError("Expected an XES log root")
                stack.append(element)
                if tag == "trace" and len(stack) == 2:
                    sequence = []
                continue
            parent = stack[-2] if len(stack) > 1 else None
            parent_tag = parent.tag.rsplit("}", 1)[-1] if parent is not None else None
            if tag == "global" and parent_tag == "log" and element.get("scope") == "event":
                for attribute in element:
                    if attribute.get("key") == activity_key:
                        default = attribute.get("value")
            elif tag == "event" and parent_tag == "trace":
                label = default
                for attribute in element:
                    if attribute.get("key") == activity_key:
                        label = attribute.get("value")
                if label is None:
                    raise ValueError(f"Event missing activity attribute {activity_key!r}")
                sequence.append(label)
            elif tag == "trace" and parent_tag == "log":
                yield sequence
                sequence = None
            # Keep event/global attributes until their enclosing element ends.
            if parent_tag in ("log", "trace"):
                parent.remove(element)
                element.clear()
            stack.pop()


def json_value(value):
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def write_csv(path, fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json_value(row.get(k)) for k in fields})
    atomic_write(path, stream.getvalue().encode("utf-8"))


def read_pnml(path):
    """Read the net and its initial and final markings."""
    from pm4py.objects.petri_net.importer import importer

    return importer.apply(str(path))
