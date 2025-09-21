"""Preflight validation and optional graph health checks.
Checks:
    - Seed presence
    - Route file exists and matches manifest if manifest present
    - Network file hash recorded
    - Objective parameter validity
Optional (SUMO graph):
    - Graph structural stats (nodes/edges/degree)
    - Self-loop presence in static graph (model adds at runtime anyway)
    - Reciprocity (approximate undirectedness)
    - World <-> Graph ID coverage
    - Neighbor samples vs sumolib ground truth
Emits structured dict of findings and raises only on hard failures.
"""
from __future__ import annotations
import os, json, hashlib, re
from typing import Dict, Any, List, Tuple

def _norm_id(x: str) -> str:
    return x[3:] if x and x.startswith('GS_') else x

def _sha256(path:str)->str:
    h=hashlib.sha256();
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8192), b''): h.update(chunk)
    return h.hexdigest()

def load_manifest(route_dir:str):
    mf_path = os.path.join(route_dir,'manifest.json')
    if os.path.exists(mf_path):
        try:
            with open(mf_path) as f: return json.load(f)
        except Exception:
            return None
    return None

def validate(config:dict, world_setting:dict, route_tag: str | None = None)->dict:
    report = { 'errors': [], 'warnings': [], 'info': [] }
    seed = config.get('seed') or config.get('trainer',{}).get('seed')
    if seed is None:
        report['warnings'].append('Seed not explicitly set (using process/global default).')
    # route/net
    dir_root = world_setting.get('dir','')
    roadnet = world_setting.get('roadnetFile')
    flow = world_setting.get('flowFile')
    net_path = os.path.join(dir_root, roadnet) if roadnet else None
    flow_path = os.path.join(dir_root, flow) if flow else None
    if not (flow_path and os.path.exists(flow_path)):
        report['errors'].append(f'Route file missing: {flow_path}')
    if not (net_path and os.path.exists(net_path)):
        report['errors'].append(f'Network file missing: {net_path}')
    # manifest cross-check
    if flow_path and os.path.exists(flow_path):
        manifest = load_manifest(os.path.dirname(flow_path))
        if manifest:
            target = os.path.basename(flow_path)
            entry = None
            for f in manifest.get('files',[]):
                if f.get('file')==target:
                    entry = f; break
            if entry:
                actual = _sha256(flow_path)
                if actual != entry.get('sha256'):
                    report['errors'].append(f'Route hash mismatch manifest:{entry.get("sha256")} actual:{actual}')
                else:
                    report['info'].append('Route hash matches manifest.')
            else:
                report['warnings'].append(f'Route {target} not listed in manifest.')
        else:
            report['warnings'].append('No manifest.json alongside routes.')
        # infer tag from filename if pattern matches
        m = re.search(r'most_(\d+)\.rou\.xml$', os.path.basename(flow_path))
        inferred_tag = m.group(1) if m else None
        if route_tag and inferred_tag and route_tag != inferred_tag:
            report['warnings'].append(f"route_tag CLI ({route_tag}) != filename tag ({inferred_tag})")
        if route_tag and not inferred_tag:
            report['warnings'].append('route_tag provided but filename not in most_<tag>.rou.xml pattern')
        if route_tag:
            report['info'].append(f'route_tag={route_tag}')
    elif route_tag:
        report['errors'].append(f'route_tag={route_tag} specified but route file missing')

    # model objective
    obj = config.get('model',{}).get('objective','queue')
    if obj not in {'queue','delay','hybrid'}:
        report['errors'].append(f'Invalid objective {obj}')
    return report


# ---------------- Graph health (SUMO) -----------------
def _graph_stats(graph: dict) -> Dict[str, Any]:
    """Compute basic stats from LibSignal graph dict."""
    node_idx2id = graph.get('node_idx2id', {})
    node_list = graph.get('node_list')  # list of incoming neighbor idx per node
    sparse_adj = graph.get('sparse_adj')  # ndarray [[src,tgt], ...]
    node_count = len(node_idx2id)
    edge_count = int(sparse_adj.shape[0]) if getattr(sparse_adj, 'shape', None) else 0
    # degrees from node_list if present else from sparse_adj
    if isinstance(node_list, list) and len(node_list) == node_count:
        degrees = [len(v) for v in node_list]
    else:
        # in-degree
        degrees = [0]*node_count
        try:
            for _, v in sparse_adj:
                degrees[int(v)] += 1
        except Exception:
            pass
    deg_min = min(degrees) if degrees else 0
    deg_max = max(degrees) if degrees else 0
    deg_mean = (sum(degrees)/len(degrees)) if degrees else 0.0
    # self-loops present in static graph?
    has_self_loops = False
    try:
        for u, v in sparse_adj:
            if int(u) == int(v):
                has_self_loops = True
                break
    except Exception:
        pass
    # reciprocity ratio
    recip = 0.0
    try:
        es = {(int(u), int(v)) for u, v in sparse_adj}
        if es:
            match = sum(1 for (u, v) in es if (v, u) in es)
            recip = match/len(es)
    except Exception:
        pass
    return {
        'node_count': node_count,
        'edge_count': edge_count,
        'degree_min': deg_min,
        'degree_max': deg_max,
        'degree_mean': deg_mean,
        'has_self_loops_in_graph': has_self_loops,
        'reciprocity_ratio': recip,
        'degrees_sample_first10': degrees[:10],
    }


def _sumo_tls_in_neighbors_from_net(net, tls_norm_ids: List[str]) -> Dict[str, List[str]]:
    """Build ground-truth incoming TLS neighbors for each TLS node using sumolib graph."""
    tls_set = set(tls_norm_ids)
    incoming = {n: set() for n in tls_norm_ids}
    for e in net.getEdges():
        u = _norm_id(e.getFromNode().getID())
        v = _norm_id(e.getToNode().getID())
        if u in tls_set and v in tls_set:
            incoming[v].add(u)
    return {k: sorted(list(v)) for k, v in incoming.items()}


def graph_health_sumo(graph: dict, net_path: str, sample_k: int = 5) -> Dict[str, Any]:
    """Return health report for SUMO TLS graph vs sumolib ground truth."""
    report: Dict[str, Any] = { 'errors': [], 'warnings': [], 'info': [] }
    try:
        import sumolib  # type: ignore
    except Exception as e:
        report['errors'].append(f'sumolib import failed: {e}')
        return report
    try:
        net = sumolib.net.readNet(net_path)
    except Exception as e:
        report['errors'].append(f'readNet failed: {e}')
        return report
    stats = _graph_stats(graph)
    report['stats'] = stats
    # Build TLS id universe (normalized)
    tls_norm_ids = [_norm_id(tl.getID()) for tl in net.getTrafficLights()]
    graph_node_idx2id = graph.get('node_idx2id', {})
    graph_ids = [graph_node_idx2id[i] for i in range(len(graph_node_idx2id))]
    # Coverage
    missing_in_graph = sorted(list(set(tls_norm_ids) - set(graph_ids)))
    missing_in_net = sorted(list(set(graph_ids) - set(tls_norm_ids)))
    if missing_in_graph:
        report['warnings'].append(f'{len(missing_in_graph)} TLS ids missing in graph (first 5): {missing_in_graph[:5]}')
    if missing_in_net:
        report['warnings'].append(f'{len(missing_in_net)} graph ids not found in sumo TLS (first 5): {missing_in_net[:5]}')
    report['coverage'] = {
        'sumo_tls_count': len(tls_norm_ids),
        'graph_node_count': len(graph_ids),
        'missing_in_graph': missing_in_graph,
        'missing_in_sumo_tls': missing_in_net,
    }
    # Neighbor samples
    gt_incoming = _sumo_tls_in_neighbors_from_net(net, tls_norm_ids)
    # choose deterministic first K nodes existing in both
    common = [nid for nid in graph_ids if nid in gt_incoming][:sample_k]
    samples = []
    node_list = graph.get('node_list', [])
    node_id_by_idx = graph_node_idx2id
    idx_by_id = {v: k for k, v in graph.get('node_id2idx', {}).items()}
    for nid in common:
        idx = idx_by_id.get(nid, None)
        if idx is None:
            continue
        g_nei_idx = node_list[idx] if 0 <= idx < len(node_list) else []
        g_nei_ids = [node_id_by_idx.get(int(j), None) for j in g_nei_idx]
        g_nei_ids = [x for x in g_nei_ids if x is not None]
        gt_ids = gt_incoming.get(nid, [])
        miss = sorted(list(set(gt_ids) - set(g_nei_ids)))
        extra = sorted(list(set(g_nei_ids) - set(gt_ids)))
        samples.append({
            'node': nid,
            'graph_in_neighbors': sorted(g_nei_ids),
            'gt_in_neighbors': sorted(gt_ids),
            'diff_missing_in_graph': miss,
            'diff_extra_in_graph': extra,
        })
    report['samples'] = samples
    return report


def world_graph_alignment(world, graph: dict) -> Dict[str, Any]:
    """Check coverage between active world intersections and graph nodes."""
    try:
        world_ids = [getattr(x, 'id', None) for x in getattr(world, 'intersections', [])]
        world_ids = [_norm_id(x) for x in world_ids if x is not None]
    except Exception:
        world_ids = []
    g_ids = [graph.get('node_idx2id', {}).get(i) for i in range(len(graph.get('node_idx2id', {})))]
    g_ids = [x for x in g_ids if x is not None]
    missing_in_graph = sorted(list(set(world_ids) - set(g_ids)))
    missing_in_world = sorted(list(set(g_ids) - set(world_ids)))
    return {
        'world_intersections': len(world_ids),
        'graph_nodes': len(g_ids),
        'missing_in_graph': missing_in_graph,
        'missing_in_world': missing_in_world,
    }
