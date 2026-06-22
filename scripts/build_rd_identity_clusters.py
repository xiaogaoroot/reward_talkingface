#!/usr/bin/env python3
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hallo2_lrm_reward.data.hdtf_pair_dataset import _read_manifest, _resolve_path, _to_float_tensor


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, index: int) -> int:
        parent = self.parent[index]
        if parent != index:
            self.parent[index] = self.find(parent)
        return self.parent[index]

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def _identity_from_row(row: dict) -> str:
    clip_id = str(row.get("clip_id") or Path(row["video_path"]).stem)
    return str(row.get("identity_key") or clip_id.rsplit("_", 1)[0])


def _clip_id_from_row(row: dict) -> str:
    return str(row.get("clip_id") or Path(row["video_path"]).stem)


def _load_embedding(row: dict) -> torch.Tensor:
    path = _resolve_path(Path.cwd(), row["face_emb_path"])
    emb = _to_float_tensor(torch.load(path, map_location="cpu")).view(-1)
    return F.normalize(emb.float(), dim=0)


def _stats(values):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "min": values[0],
        "max": values[-1],
        "mean": sum(values) / len(values),
        "median": values[len(values) // 2],
    }


def build_clusters(args):
    rows = _read_manifest(Path(args.manifest).resolve(), int(args.limit_rows))
    rd_rows = [row for row in rows if _identity_from_row(row).startswith(str(args.rd_prefix))]
    if not rd_rows:
        raise ValueError(f"No RD rows found with prefix {args.rd_prefix!r}")

    clip_ids = [_clip_id_from_row(row) for row in rd_rows]
    raw_identities = [_identity_from_row(row) for row in rd_rows]
    embeddings = torch.stack([_load_embedding(row) for row in rd_rows], dim=0)
    sim = embeddings @ embeddings.T
    count = sim.shape[0]
    sim.fill_diagonal_(-1.0)

    top_k = min(max(1, int(args.reciprocal_top_k)), max(1, count - 1))
    top_indices = torch.topk(sim, k=top_k, dim=1).indices.tolist()
    top_sets = [set(indices) for indices in top_indices]

    uf = UnionFind(count)
    merge_edges = []
    for left in range(count):
        for right in range(left + 1, count):
            value = float(sim[left, right])
            strong = value >= float(args.strong_merge_threshold)
            reciprocal = left in top_sets[right] and right in top_sets[left]
            if strong or (value >= float(args.merge_threshold) and reciprocal):
                uf.union(left, right)
                merge_edges.append(
                    {
                        "left_clip_id": clip_ids[left],
                        "right_clip_id": clip_ids[right],
                        "left_identity": raw_identities[left],
                        "right_identity": raw_identities[right],
                        "cosine": value,
                        "reason": "strong" if strong else "reciprocal_topk",
                    }
                )

    root_to_indices = defaultdict(list)
    for index in range(count):
        root_to_indices[uf.find(index)].append(index)

    components = sorted(root_to_indices.values(), key=lambda indices: min(clip_ids[index] for index in indices))
    clip_to_effective_identity = {}
    cluster_members = {}
    effective_to_raw = {}
    raw_to_effective = defaultdict(set)
    for cluster_index, indices in enumerate(components, start=1):
        effective_identity = f"{args.cluster_prefix}{cluster_index:04d}"
        members = []
        raw_set = set()
        for index in sorted(indices, key=lambda item: clip_ids[item]):
            clip_id = clip_ids[index]
            raw_identity = raw_identities[index]
            clip_to_effective_identity[clip_id] = effective_identity
            raw_to_effective[raw_identity].add(effective_identity)
            raw_set.add(raw_identity)
            members.append({"clip_id": clip_id, "raw_identity": raw_identity})
        cluster_members[effective_identity] = members
        effective_to_raw[effective_identity] = sorted(raw_set)

    quarantined_pairs = set()
    quarantine_examples = []
    for left in range(count):
        left_cluster = clip_to_effective_identity[clip_ids[left]]
        for right in range(left + 1, count):
            right_cluster = clip_to_effective_identity[clip_ids[right]]
            if left_cluster == right_cluster:
                continue
            value = float(sim[left, right])
            if value >= float(args.quarantine_threshold):
                pair = tuple(sorted((left_cluster, right_cluster)))
                quarantined_pairs.add(pair)
                if len(quarantine_examples) < int(args.max_quarantine_examples):
                    quarantine_examples.append(
                        {
                            "left_clip_id": clip_ids[left],
                            "right_clip_id": clip_ids[right],
                            "left_raw_identity": raw_identities[left],
                            "right_raw_identity": raw_identities[right],
                            "left_effective_identity": left_cluster,
                            "right_effective_identity": right_cluster,
                            "cosine": value,
                        }
                    )

    cluster_sizes = [len(members) for members in cluster_members.values()]
    multi_raw_clusters = {
        cluster: raw_ids for cluster, raw_ids in effective_to_raw.items() if len(raw_ids) > 1
    }
    split_raw_identities = {
        raw: sorted(effective_ids) for raw, effective_ids in raw_to_effective.items() if len(effective_ids) > 1
    }

    result = {
        "version": "rd_identity_clusters_v1",
        "params": {
            "manifest": str(Path(args.manifest).resolve()),
            "rd_prefix": str(args.rd_prefix),
            "merge_threshold": float(args.merge_threshold),
            "strong_merge_threshold": float(args.strong_merge_threshold),
            "quarantine_threshold": float(args.quarantine_threshold),
            "reciprocal_top_k": int(args.reciprocal_top_k),
            "cluster_prefix": str(args.cluster_prefix),
        },
        "stats": {
            "num_rd_clips": len(rd_rows),
            "num_raw_rd_identities": len(set(raw_identities)),
            "num_effective_rd_identities": len(cluster_members),
            "num_merge_edges": len(merge_edges),
            "num_quarantined_effective_identity_pairs": len(quarantined_pairs),
            "cluster_size": _stats(cluster_sizes),
            "num_multi_raw_clusters": len(multi_raw_clusters),
            "num_split_raw_identities": len(split_raw_identities),
        },
        "clip_to_effective_identity": dict(sorted(clip_to_effective_identity.items())),
        "clip_to_raw_identity": dict(sorted(zip(clip_ids, raw_identities))),
        "cluster_members": dict(sorted(cluster_members.items())),
        "effective_identity_to_raw_identities": dict(sorted(effective_to_raw.items())),
        "raw_identity_to_effective_identities": dict(sorted(split_raw_identities.items())),
        "multi_raw_clusters": dict(sorted(multi_raw_clusters.items())),
        "quarantined_effective_identity_pairs": [list(pair) for pair in sorted(quarantined_pairs)],
        "merge_edges_top": sorted(merge_edges, key=lambda item: item["cosine"], reverse=True)[: int(args.max_edges)],
        "quarantine_examples_top": sorted(
            quarantine_examples, key=lambda item: item["cosine"], reverse=True
        )[: int(args.max_quarantine_examples)],
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="hallo2/dataset/HDTF/metadata/hdtf_stage2.jsonl")
    parser.add_argument("--output", default="hallo2_lrm_reward/outputs/identity_mining/rd_identity_clusters_v1.json")
    parser.add_argument("--rd-prefix", default="RD_")
    parser.add_argument("--cluster-prefix", default="RDID_")
    parser.add_argument("--merge-threshold", type=float, default=0.65)
    parser.add_argument("--strong-merge-threshold", type=float, default=0.75)
    parser.add_argument("--quarantine-threshold", type=float, default=0.45)
    parser.add_argument("--reciprocal-top-k", type=int, default=10)
    parser.add_argument("--limit-rows", type=int, default=-1)
    parser.add_argument("--max-edges", type=int, default=200)
    parser.add_argument("--max-quarantine-examples", type=int, default=200)
    args = parser.parse_args()

    result = build_clusters(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["stats"], indent=2, ensure_ascii=False))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
