"""Extract Porto POI nodes whose saved OSM version predates trajectory collection."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path

import osmium


SOURCE_URL = 'https://download.geofabrik.de/europe/portugal-140101.osm.pbf'
BOX = (-8.705, 41.125, -8.540, 41.200)
CUTOFF = datetime(2013, 7, 1, tzinfo=timezone.utc)
KEYS = ('amenity', 'shop', 'tourism', 'leisure', 'office', 'healthcare')


class Nodes(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.poi = []
        self.counts = Counter()
        self.classes = Counter()

    def node(self, node):
        if not BOX[0] <= node.lon <= BOX[2] or not BOX[1] <= node.lat <= BOX[3]:
            return
        tags = [k for k in KEYS if node.tags.get(k) not in (None, '', 'no')]
        if not tags or not node.visible:
            return
        self.counts['matching_visible_nodes_in_box'] += 1
        if node.timestamp.year <= 1970 or node.version < 1:
            self.counts['missing_proven_timestamp_or_version'] += 1
            return
        if node.timestamp >= CUTOFF:
            self.counts['newer_versions_excluded'] += 1
            return
        self.classes.update(tags)
        self.poi.append(dict(id=node.id, lon=node.lon, lat=node.lat, keys=tags,
                             version=node.version, timestamp=node.timestamp.isoformat()))
        self.counts['selected_pre_cutoff_nodes'] += 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pbf', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    with a.pbf.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    extractor_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    handler = Nodes()
    handler.apply_file(a.pbf, locations=False)
    if not handler.poi or len({row['id'] for row in handler.poi}) != len(handler.poi):
        raise ValueError('Expected unique, timestamped historical POI nodes')
    obj = dict(kind='porto_d6_geofabrik_pre_cutoff_poi_nodes', status='completed',
               source_url=SOURCE_URL, source_pbf_sha256=digest, source_pbf_bytes=a.pbf.stat().st_size,
               extractor_osmium=importlib.metadata.version('osmium'), extractor_sha256=extractor_sha,
               bounding_box_wgs84=BOX, cutoff_exclusive_utc=CUTOFF.isoformat(), tag_keys=KEYS,
               counts=dict(handler.counts), tag_counts=dict(handler.classes),
               nodes=sorted(handler.poi, key=lambda r: r['id']),
               scope='Only visible tagged nodes retained in the 2014 archive whose last edit predates the cutoff. '
                     'No contributor metadata. Areas and nodes subsequently changed or removed are excluded.')
    with a.output.open('x') as file:
        json.dump(obj, file, separators=(',', ':'), allow_nan=False)
    print(json.dumps(dict(counts=obj['counts'], tag_counts=obj['tag_counts'], source_pbf_sha256=digest)))


if __name__ == '__main__':
    main()
