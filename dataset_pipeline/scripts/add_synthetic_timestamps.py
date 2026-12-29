#!/usr/bin/env python3
"""Add deterministic, within-trace synthetic timestamps to an XES event log.

The input log's trace/event order is preserved exactly.  Each trace starts at
the same fixed instant and its events advance by one second; this supports
control-flow discovery only and must not be used for temporal analysis.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import xml.etree.ElementTree as ET


XES_NS = "http://www.xes-standard.org/"
TIMESTAMP_KEY = "time:timestamp"


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def tag_with_namespace(element: ET.Element, name: str) -> str:
    if element.tag.startswith("{"):
        return element.tag.split("}", 1)[0] + "}" + name
    return name


def timestamp(event_index: int) -> str:
    base = datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (base + timedelta(seconds=event_index)).isoformat(timespec="milliseconds")


def add_timestamps(source: Path, destination: Path) -> tuple[int, int]:
    tree = ET.parse(source)
    root = tree.getroot()
    traces = 0
    events = 0
    for trace in root:
        if local_name(trace.tag) != "trace":
            continue
        traces += 1
        event_index = 0
        for event in trace:
            if local_name(event.tag) != "event":
                continue
            event_index += 1
            events += 1
            # Replace rather than duplicate a timestamp, so the script is idempotent.
            for attribute in list(event):
                if attribute.attrib.get("key") == TIMESTAMP_KEY:
                    event.remove(attribute)
            ET.SubElement(event, tag_with_namespace(event, "date"), {
                "key": TIMESTAMP_KEY,
                "value": timestamp(event_index),
            })
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination, encoding="UTF-8", xml_declaration=True)
    return traces, events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    traces, events = add_timestamps(args.source, args.destination)
    print(f"Wrote {args.destination}: {traces} traces, {events} events; timestamps are synthetic.")


if __name__ == "__main__":
    main()
