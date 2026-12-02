"""Group anonymous face vectors so an operator can name or ignore recurring visitors.

Clustering is on-demand and uses hierarchical average-linkage clustering (with a
fast centroid-updating greedy fallback), bounding memory and CPU on a Raspberry Pi.
"""

import logging
from typing import Any, Dict, List
from collections import defaultdict
import numpy as np

logger = logging.getLogger(__name__)

MAX_CLUSTER_INPUT = 1200
DEFAULT_CLUSTER_THRESHOLD = 0.38


def _normalized(vector: np.ndarray) -> np.ndarray:
    if vector is None:
        return np.empty(0, dtype=np.float32)
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0:
        return np.empty(0, dtype=np.float32)
    return vector / norm


def _cluster_scipy(dim_entries: List[Dict[str, Any]], threshold: float,
                   min_sightings: int) -> List[Dict[str, Any]]:
    from scipy.spatial.distance import pdist
    from scipy.cluster.hierarchy import linkage, fcluster

    mat = np.stack([e['_vector'] for e in dim_entries])
    dists = pdist(mat, metric='cosine')
    np.nan_to_num(dists, copy=False, nan=1.0, posinf=1.0, neginf=0.0)
    np.clip(dists, 0.0, 2.0, out=dists)
    Z = linkage(dists, method='average')
    cutoff = max(0.01, min(1.5, 1.0 - threshold))
    labels = fcluster(Z, t=cutoff, criterion='distance')

    grouped = defaultdict(list)
    for idx, label in enumerate(labels):
        grouped[label].append(idx)

    clusters = []
    for member_indices in grouped.values():
        count = len(member_indices)
        if count < max(1, min_sightings):
            continue
        cluster_items = [dim_entries[i] for i in member_indices]
        if count == 1:
            e = cluster_items[0]
            clusters.append({
                'representative_id': e['person_id'],
                'subject_ids': [e['person_id']],
                'member_count': 1,
                'first_seen': float(e.get('first_seen') or 0),
                'last_seen': float(e.get('last_seen') or 0),
                'camera_ids': sorted(set(e.get('camera_ids') or [])),
                'confidence': 1.0,
            })
            continue

        # Multi-member cluster: pick medoid exemplar (highest mean similarity to others)
        sub_mat = np.stack([item['_vector'] for item in cluster_items])
        sims = sub_mat @ sub_mat.T
        mean_sims = np.mean(sims, axis=1)
        best_idx = int(np.argmax(mean_sims))
        rep = cluster_items[best_idx]

        all_cams = set()
        first_seen = float('inf')
        last_seen = float('-inf')
        subj_ids = []
        for item in sorted(cluster_items, key=lambda x: float(x.get('last_seen') or 0), reverse=True):
            subj_ids.append(item['person_id'])
            all_cams.update(item.get('camera_ids') or [])
            fs = float(item.get('first_seen') or 0)
            if fs > 0:
                first_seen = min(first_seen, fs)
            ls = float(item.get('last_seen') or 0)
            if ls > 0:
                last_seen = max(last_seen, ls)

        if count > 1:
            mask = ~np.eye(count, dtype=bool)
            conf = float(np.mean(sims[mask]))
        else:
            conf = 1.0

        clusters.append({
            'representative_id': rep['person_id'],
            'subject_ids': subj_ids,
            'member_count': count,
            'first_seen': first_seen if first_seen != float('inf') else 0.0,
            'last_seen': last_seen if last_seen != float('-inf') else 0.0,
            'camera_ids': sorted(all_cams),
            'confidence': round(conf, 4),
        })
    return clusters


def _cluster_greedy(dim_entries: List[Dict[str, Any]], threshold: float,
                    min_sightings: int) -> List[Dict[str, Any]]:
    clusters = []
    for entry in dim_entries:
        vector = entry['_vector']
        best_sim = -1.0
        best_cluster = None
        for c in clusters:
            sim = float(c['_centroid'] @ vector)
            if sim > best_sim:
                best_sim = sim
                best_cluster = c

        if best_cluster is not None and best_sim >= threshold:
            best_cluster['items'].append(entry)
            fs = float(entry.get('first_seen') or 0)
            if fs > 0:
                best_cluster['first_seen'] = min(best_cluster['first_seen'], fs) if best_cluster['first_seen'] > 0 else fs
            ls = float(entry.get('last_seen') or 0)
            if ls > 0:
                best_cluster['last_seen'] = max(best_cluster['last_seen'], ls)
            best_cluster['camera_ids'].update(entry.get('camera_ids') or [])
            best_cluster['_similarity_total'] += best_sim
            best_cluster['_vectors'].append(vector)
            mean_vec = np.mean(best_cluster['_vectors'], axis=0)
            best_cluster['_centroid'] = _normalized(mean_vec)
        else:
            clusters.append({
                'items': [entry],
                'first_seen': float(entry.get('first_seen') or 0),
                'last_seen': float(entry.get('last_seen') or 0),
                'camera_ids': set(entry.get('camera_ids') or []),
                '_similarity_total': 1.0,
                '_centroid': vector,
                '_vectors': [vector],
            })

    result = []
    for cluster in clusters:
        items = cluster['items']
        count = len(items)
        if count < max(1, min_sightings):
            continue
        if count == 1:
            e = items[0]
            result.append({
                'representative_id': e['person_id'],
                'subject_ids': [e['person_id']],
                'member_count': 1,
                'first_seen': cluster['first_seen'],
                'last_seen': cluster['last_seen'],
                'camera_ids': sorted(cluster['camera_ids']),
                'confidence': 1.0,
            })
            continue

        # Medoid exemplar: member closest to the running centroid
        vectors = np.stack(cluster['_vectors'])
        sims_to_centroid = vectors @ cluster['_centroid']
        best_idx = int(np.argmax(sims_to_centroid))
        rep = items[best_idx]

        sorted_items = sorted(items, key=lambda x: float(x.get('last_seen') or 0), reverse=True)
        subj_ids = [it['person_id'] for it in sorted_items]

        result.append({
            'representative_id': rep['person_id'],
            'subject_ids': subj_ids,
            'member_count': count,
            'first_seen': cluster['first_seen'],
            'last_seen': cluster['last_seen'],
            'camera_ids': sorted(cluster['camera_ids']),
            'confidence': round(float(np.mean(sims_to_centroid)), 4),
        })
    return result


def cluster_face_vectors(entries: List[Dict[str, Any]], threshold: float = DEFAULT_CLUSTER_THRESHOLD,
                         min_sightings: int = 1) -> List[Dict[str, Any]]:
    """Cluster anonymous face entries to group multiple sightings of the same person.

    Each entry must have ``person_id``, ``vector``, ``first_seen``,
    ``last_seen`` and optionally ``camera_ids``.
    """
    usable = []
    for entry in entries:
        vector = _normalized(entry.get('vector'))
        if vector.size == 0:
            continue
        usable.append({**entry, '_vector': vector})
    if not usable:
        return []

    usable.sort(key=lambda item: float(item.get('last_seen') or 0), reverse=True)

    by_dim = {}
    for item in usable:
        dim = int(item['_vector'].shape[0])
        by_dim.setdefault(dim, []).append(item)

    all_clusters = []
    for dim, dim_entries in by_dim.items():
        if len(dim_entries) == 1:
            if min_sightings <= 1:
                e = dim_entries[0]
                all_clusters.append({
                    'representative_id': e['person_id'],
                    'subject_ids': [e['person_id']],
                    'member_count': 1,
                    'first_seen': float(e.get('first_seen') or 0),
                    'last_seen': float(e.get('last_seen') or 0),
                    'camera_ids': sorted(set(e.get('camera_ids') or [])),
                    'confidence': 1.0,
                })
            continue

        try:
            clusters = _cluster_scipy(dim_entries, threshold, min_sightings)
        except Exception as err:
            logger.warning(f"[UnknownClusters] SciPy clustering failed, falling back to greedy: {err}")
            clusters = _cluster_greedy(dim_entries, threshold, min_sightings)
        all_clusters.extend(clusters)

    all_clusters.sort(key=lambda item: (item['member_count'], item['last_seen']), reverse=True)
    return all_clusters
