import os, sys
import threading
from pathlib import Path
import time
from typing import Tuple
from PIL import Image
import numpy as np
import torch
import osmnx as ox
import networkx as nx
import cv2
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
from spotter.io.utils import load_pkl, parse_feature_filename, print_timings, load_image
from spotter.geo import latlon_to_utm, utm_to_latlon
from spotter.geometry import analyze_rotation, filter_matches_per_reference, latlonalt_to_pts3d, load_camera_intrinsics
from spotter.geo import haversine_distance
from typing import Optional
from spotter.viz import plot_gsv_graph, plot_osm_localization, plot_osm_with_features
from spotter.paths import DATA
from spotter.offline.osm import osm_retry
from lightglue import SuperPoint, LightGlue, viz2d


"""
Main Code File for SPOTTER: 
Single-image PnP-based localization with LightGlue matching to GSV references.
"""

class Spotter:
    """
    Holds all heavy persistent state (models, database, OSM cache).
 
    Usage
    -----
    engine = SpotterEngine()
    engine.load_database()          # call once before the loop
 
    for entry in frames:
        result = engine.run()
    """
    # How many metres the query must move before we re-fetch OSM tiles.
    OSM_CACHE_RADIUS_M: float = 350.0

    def __init__(
        self,
        features_folder: str,  # folder containing all GSV feature pickles
        building_restriction: bool = False, # if to use OSM building footprints to restrict candidate references
        building_seg: bool = False, # if to apply building segmentation to the query image
        use_netvlad: bool = False, # use NetVLAD global descriptor (or mean-pool descriptor)
        detection_threhold: float = 0.1, # keypoint detection threshold
        filter_threshold: float = 0.1, # matcher threshold. Float value between 0 and 1
        n_io_workers: int = 4, # number of threads for parallel database loading
        force_cpu: bool = False, # force CPU even if CUDA is available
        ):

        self.features_folder = features_folder
        self.building_restriction = building_restriction
        self.building_seg = building_seg
        self.filter_threshold = filter_threshold
        self.n_io_workers = n_io_workers
        self._netvlad = None
        self._use_netvlad = use_netvlad
 
        self.force_cpu = force_cpu
        self._use_cuda = torch.cuda.is_available() and not force_cpu
        self.device = torch.device("cuda" if self._use_cuda else "cpu")
        print(f"Using device: {self.device}")

        # Enable TF32 for faster matmuls on Ampere+ GPUs (attribute names vary by PyTorch version)
        if self._use_cuda:
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except AttributeError:
                pass

        # Batch size for 4090 (24GB VRAM)
        self.batch_size = 64

        # Feature extractor & matcher
        self._sp_ort = None  # ONNX Runtime session (CPU path)
        if force_cpu:
            print("Loading SuperPoint (Compiled) + FAISS …")
            self.extractor = (
                SuperPoint(max_num_keypoints=1024, detection_threshold=detection_threhold)
                .eval()
            )
            self.matcher = None
            self._init_cpu_backend()
        else:
            print("Loading SuperPoint + LightGlue …")
            self.extractor = (
                SuperPoint(max_num_keypoints=1024, detection_threshold=detection_threhold)
                .eval()
                .to(self.device)
            )
            self.matcher = LightGlue(
                features="superpoint",
                filter_threshold=filter_threshold,
                mp=self._use_cuda,
            ).eval().to(self.device)

        # Optional: LangSAM for building segmentation
        self.langsam = None
        if building_seg:
            from lang_sam import LangSAM
            print("Loading LangSAM …")
            self.langsam = LangSAM(sam_type="sam2.1_hiera_large")
 
        # OSM / GSV exploitation (building_restriction) — imported lazily to avoid
        # pulling in mapanything when building_restriction is False.
        self.gsv_exploiter = None
        if building_restriction:
            from spotter.offline.build import GSV_exploitation
            self.gsv_exploiter = GSV_exploitation(cache_dir=str(DATA / "GSV_related") + "/")

        # OSM cache state
        self._osm_cache_center: Optional[tuple] = None   # (lat, lon)
        self._osm_cache_radius: float = 0.0
        self._osm_lock = threading.Lock()
 
        # Reference database (populated by load_database) 
        self._database: list[dict] = []   # list of dicts from load_pkl
        self._db_lock = threading.Lock()

        # Built by load_database
        self._db_coords:     Optional[np.ndarray] = None   # [N, 2] float64
        self._db_headings:   Optional[np.ndarray] = None   # [N]    float64
        self._db_neighbours: dict[int, list[int]] = {}
        self._db_path_to_idx: dict[str, int]      = {}
        self._global_descs:  Optional[np.ndarray] = None   # [N, D] global descriptors (CPU)
        self._global_descs_t: Optional["torch.Tensor"] = None  # same, pinned on GPU

        # Camera intrinsics
        self.K = None
        self.distCoeffs = None

        # Early exit parameters
        self.early_exit_candidates = 3
        self.early_exit_min_matches = 15 # can be auto-calibrated
        self.pnp_reproj_error = 12.0     # PnP RANSAC threshold (px); the live runner sets these from its Params
        self.pnp_iterations = 150
        self.prefilter_gap = 0.03        # NetVLAD prefilter: cut at the first similarity gap above this
        self.prefilter_min_keep = 5
        self.min_matches_threshold = 10  # can be auto-calibrated

        # Neighbour boosting
        self.neighbour_boosting = False

        # Graph stuff
        self._gsv_graph = None
        self._gsv_node_utm = None
        self._gsv_node_to_records = {}
        self._pkl_to_gsv_node = {}
        self._graph_root_latlon = None
        self._prior_reliability = 1
        self._recent_predictions = None

    # Database loading 
    def _build_gsv_graph(self, gsv_graph_radius_m: float, osm_center, osm_area: int) -> None:
        """Street graph of the panorama positions (edges where a road connects them), for the road-graph
        spatial filter of GPS-free tracking. Downloads the OSM roads of the area (cached on disk)."""
        # ── GSV street graph ──────────────────────────────────────────────
        print(f"Building GSV street graph (connection radius={gsv_graph_radius_m}m) ...")

        # Get UTM coords for every panorama position
        # Panoramas share a position across headings — deduplicate by rounding
        # We work at the record level: every unique (lat, lon) becomes one node
        # Multiple pkl files (headings) at the same position map to the same node

        # Build position array (one entry per unique lat/lon)
        pos_to_node: dict[tuple, int] = {}   # (rounded_lat, rounded_lon) → node_id
        node_to_records: dict[int, list[dict]] = {}  # node_id → [rec, ...]
        node_utm: list[tuple] = []           # node_id → (easting, northing)

        unique_latlons: list[tuple] = []  # (lat, lon) per node, in insertion order

        for rec in self._database:
            parsed = parse_feature_filename(Path(rec["pkl_path"]).name)
            if parsed:
                lat, lon = parsed[0], parsed[1]
            else:
                info = rec["image_info"]
                lat  = float(info.get("lat", 0))
                lon  = float(info.get("lon", 0))

            # Round to ~1m precision to group headings at same panorama position
            key = (round(lat, 5), round(lon, 5))

            if key not in pos_to_node:
                node_id = len(pos_to_node)
                pos_to_node[key] = node_id
                node_to_records[node_id] = []
                unique_latlons.append((lat, lon))

            node_id = pos_to_node[key]
            node_to_records[node_id].append(rec)

        # Batch-convert all unique positions to UTM in one Transformer call
        from pyproj import Transformer as _ProjTransformer
        _lats = np.array([ll[0] for ll in unique_latlons])
        _lons = np.array([ll[1] for ll in unique_latlons])
        _zone0 = int((_lons[0] + 180) / 6) + 1
        _hemi0 = 'north' if _lats[0] >= 0 else 'south'
        _proj_str = f"+proj=utm +zone={_zone0} +{_hemi0} +ellps=WGS84 +datum=WGS84 +units=m +no_defs"
        _tfm = _ProjTransformer.from_crs("epsg:4326", _proj_str, always_xy=True)
        _es, _ns = _tfm.transform(_lons, _lats)
        node_utm = list(zip(_es.tolist(), _ns.tolist()))

        node_utm_arr = np.array(node_utm, dtype=np.float64)  # [M, 2]
        M = len(node_utm_arr)
        print(f"  {len(self._database)} pkl records → {M} unique panorama positions")

        # ── Get OSM road geometry for connectivity check ──────────────────
        if osm_center is None:
            osm_center = (
                float(self._db_coords[:, 0].mean()),
                float(self._db_coords[:, 1].mean()),
            )

        print(f"  Fetching OSM road network ...")
        G_osm = osm_retry(ox.graph_from_point, osm_center, dist=osm_area, network_type='drive')
        G_osm_proj = ox.project_graph(G_osm)
        _, osm_edges = ox.graph_to_gdfs(G_osm_proj)
        osm_road_union = osm_edges.geometry.union_all()  # single MultiLineString
        # Buffer road by 8m to account for GPS noise in GSV positions
        osm_road_buffered = osm_road_union.buffer(12.0)
        self._osm_road_buffered = osm_road_buffered  # cache for debugging

        # ── Connect panoramas within radius if midpoint lies on a road ────
        print(f"  Connecting panorama nodes ...")
        from shapely.geometry import LineString

        gsv_graph = nx.Graph()
        gsv_graph.add_nodes_from(range(M))

        # Vectorised pairwise distance (only compute upper triangle)
        # For M=300 this is 300*300/2 = 45k pairs — fast
        ex = node_utm_arr[:, 0]
        ny = node_utm_arr[:, 1]
        diff_e = ex[:, None] - ex[None, :]   # [M, M]
        diff_n = ny[:, None] - ny[None, :]
        dist_mat = np.sqrt(diff_e**2 + diff_n**2)

        # Candidate pairs: within radius, upper triangle only
        i_idx, j_idx = np.where(
            (dist_mat < gsv_graph_radius_m) & 
            (np.triu(np.ones((M, M), dtype=bool), k=1))
        )

        edges_added = 0
        for i, j in zip(i_idx, j_idx):
            # Check midpoint of the segment lies on a road
            mid_e = (node_utm_arr[i, 0] + node_utm_arr[j, 0]) / 2
            mid_n = (node_utm_arr[i, 1] + node_utm_arr[j, 1]) / 2
            from shapely.geometry import Point
            if osm_road_buffered.contains(Point(mid_e, mid_n)):
                dist = float(dist_mat[i, j])
                gsv_graph.add_edge(i, j, weight=dist)
                edges_added += 1

        print(f"  GSV graph: {M} nodes, {edges_added} edges")

        # ── Bridge via OSM road topology ──────────────────────────────────
        # Strategy: snap every GSV node to its nearest OSM edge, then
        # connect GSV nodes that share the same OSM edge (or OSM-adjacent
        # edges) in order along the road geometry.  This is robust to GPS
        # offset and to gaps slightly beyond gsv_graph_radius_m.
        print(f"  Bridging via OSM road topology ...")
        from collections import defaultdict
        from shapely.geometry import Point

        # Snap each GSV node to its nearest OSM edge
        nearest_edges = ox.nearest_edges(
            G_osm_proj,
            node_utm_arr[:, 0],
            node_utm_arr[:, 1],
        )  # list of (u, v, key) length M

        # Build per-OSM-edge geometry lookup (projected graph)
        def _edge_geom(u, v, k):
            # OSMnx stores directed edges; try both directions
            if v in G_osm_proj[u] and k in G_osm_proj[u][v]:
                data = G_osm_proj[u][v][k]
            elif u in G_osm_proj[v] and k in G_osm_proj[v][u]:
                data = G_osm_proj[v][u][k]
            else:
                data = {}
            if "geometry" in data:
                return data["geometry"]
            ud, vd = G_osm_proj.nodes[u], G_osm_proj.nodes[v]
            return LineString([(ud["x"], ud["y"]), (vd["x"], vd["y"])])

        # Group GSV node ids by undirected OSM edge key
        edge_to_gsv: dict[tuple, list[int]] = defaultdict(list)
        gsv_to_osm_edge: list[tuple] = []
        for gsv_id, (u, v, k) in enumerate(nearest_edges):
            ekey = (min(u, v), max(u, v), k)
            edge_to_gsv[ekey].append(gsv_id)
            gsv_to_osm_edge.append(ekey)

        # Pass 1 — connect GSV nodes on the *same* OSM edge in road order
        topo_edges = 0
        for ekey, gsv_nodes in edge_to_gsv.items():
            if len(gsv_nodes) < 2:
                continue
            u, v, k = ekey[0], ekey[1], ekey[2]
            geom = _edge_geom(u, v, k)
            positions = [geom.project(Point(node_utm_arr[n])) for n in gsv_nodes]
            sorted_nodes = [n for _, n in sorted(zip(positions, gsv_nodes))]
            for a, b in zip(sorted_nodes[:-1], sorted_nodes[1:]):
                if not gsv_graph.has_edge(a, b):
                    d = float(np.linalg.norm(node_utm_arr[a] - node_utm_arr[b]))
                    gsv_graph.add_edge(a, b, weight=d)
                    topo_edges += 1

        print(f"  Pass 1 (same OSM edge): +{topo_edges} edges")

        # Pass 2 — bridge remaining gaps between different components whose
        # nearest OSM edges *share an OSM node* (i.e., are adjacent on the road
        # network).  This covers corners and short transitions between edges.
        # Build adjacency: OSM edge → set of neighbouring OSM edges
        osm_node_to_edges: dict[int, list[tuple]] = defaultdict(list)
        for ekey in edge_to_gsv:
            u, v, _ = ekey
            osm_node_to_edges[u].append(ekey)
            osm_node_to_edges[v].append(ekey)

        def osm_edges_adjacent(ek1, ek2):
            u1, v1, _ = ek1
            u2, v2, _ = ek2
            return bool({u1, v1} & {u2, v2})

        bridge_edges = 0
        changed = True
        while changed:
            changed = False
            components = list(nx.connected_components(gsv_graph))
            if len(components) <= 1:
                break

            comp_set = [set(c) for c in components]
            comp_list = [list(c) for c in components]

            best = None  # (dist, ni, nj)
            for ci in range(len(comp_list)):
                for cj in range(ci + 1, len(comp_list)):
                    # Only attempt bridge if at least one pair of their OSM
                    # edges is adjacent in the OSM road network
                    edges_ci = {gsv_to_osm_edge[n] for n in comp_list[ci]}
                    edges_cj = {gsv_to_osm_edge[n] for n in comp_list[cj]}
                    if not any(osm_edges_adjacent(ei, ej)
                               for ei in edges_ci for ej in edges_cj):
                        continue

                    utm_i = node_utm_arr[comp_list[ci]]
                    utm_j = node_utm_arr[comp_list[cj]]
                    diff  = utm_i[:, None, :] - utm_j[None, :, :]
                    dists = np.sqrt((diff ** 2).sum(axis=2))
                    flat  = np.argmin(dists)
                    ii, jj = np.unravel_index(flat, dists.shape)
                    d = float(dists[ii, jj])
                    ni, nj = comp_list[ci][ii], comp_list[cj][jj]

                    if best is None or d < best[0]:
                        best = (d, ni, nj)

            if best is not None:
                d, ni, nj = best
                gsv_graph.add_edge(ni, nj, weight=d)
                bridge_edges += 1
                changed = True

        print(f"  Pass 2 (OSM-adjacent edges): +{bridge_edges} bridge(s)")

        # Store on instance
        self._gsv_graph = gsv_graph
        self._gsv_node_utm = node_utm_arr          # [M, 2] UTM
        self._gsv_node_to_records = node_to_records # node_id → [rec]
        self._pkl_to_gsv_node: dict[str, int] = {}  # pkl_path → node_id
        for key, node_id in pos_to_node.items():
            for rec in node_to_records[node_id]:
                self._pkl_to_gsv_node[rec["pkl_path"]] = node_id

        n_connected = sum(1 for n in gsv_graph.nodes 
                        if gsv_graph.degree(n) > 0)
        print(f"  {n_connected}/{M} panorama nodes have ≥1 connection.")

        # components = list(nx.connected_components(self._gsv_graph))
        # print(f"Connected components: {len(components)}")
        # print(f"Largest component: {max(len(c) for c in components)} nodes")
        # print(f"Component sizes: {sorted([len(c) for c in components], reverse=True)[:10]}")

        # degrees = [d for _, d in self._gsv_graph.degree()]
        # print(f"Degree distribution: min={min(degrees)}, max={max(degrees)}, mean={np.mean(degrees):.1f}")
        # print(f"Nodes with degree 1 (dead ends): {degrees.count(1)}")
        # print(f"Nodes with degree 2 (straight street): {degrees.count(2)}")
        # print(f"Nodes with degree 3+ (intersections): {sum(1 for d in degrees if d >= 3)}")

        # # Sanity check: flag any long edges
        # long_edges = [(i, j, d) for i, j, d in gsv_graph.edges(data='weight') 
        #             if d > 20.0]
        # print(f"  Long edges (>20m): {len(long_edges)}")
        # for i, j, d in sorted(long_edges, key=lambda x: -x[2])[:5]:
        #     print(f"    node {i} → node {j}: {d:.1f}m")

        #plot_gsv_graph(self)

    def load_database(
        self,
        neighbour_radius_m: float = 20.0,
        neighbour_max_heading_deg: float = 45.0,
        gsv_graph_radius_m: float = 18.0,      
        osm_center: tuple = None,
        osm_area: int = 750,
        build_graph: bool = True,
        ) -> int:
        """
        Load all pkl files into RAM in parallel, then build:
          _db_coords        [N, 2] lat/lon array
          _db_headings      [N]    heading array
          _db_neighbours    index → list[neighbour indices]  (O(N²) once)
          _db_path_to_idx   pkl_path → index  (O(1) lookups)
        """

        all_files = [
            os.path.join(self.features_folder, f)
            for f in os.listdir(self.features_folder)
            if f.endswith(".pkl")
        ]
        print(f"Loading {len(all_files)} pkl files into RAM …")

        loaded = []
        with ThreadPoolExecutor(max_workers=self.n_io_workers) as ex:
            futures = {ex.submit(load_pkl, p): p for p in all_files}
            for fut in as_completed(futures):
                result = fut.result()
                if result is not None:
                    loaded.append(result)

        self._database = loaded
        
        # Pre-build coordinate array for vectorised proximity filter
        coords, headings = [], []
        for rec in self._database:
            parsed = parse_feature_filename(Path(rec["pkl_path"]).name)
            if parsed:
                coords.append([parsed[0], parsed[1]])
            else:
                info = rec["image_info"]
                coords.append([float(info.get("lat", 0)), float(info.get("lon", 0))])
            headings.append(float(rec["image_info"].get("heading", 0)))
        self._db_coords = np.array(coords, dtype=np.float64)  # [N, 2]
        self._db_headings = np.array(headings, dtype=np.float64)   # [N]

        # Neighbour index
        self._db_path_to_idx = {
            rec["pkl_path"]: i for i, rec in enumerate(self._database)
        }

        print(f"Building neighbour index "
              f"(radius={neighbour_radius_m}m, "
              f"heading±{neighbour_max_heading_deg}°) …")
 
        N    = len(self._database)
        lats = np.radians(self._db_coords[:, 0])   # [N]
        lons = np.radians(self._db_coords[:, 1])   # [N]
 
        # Pairwise haversine via broadcasting  [N, N]
        dlat = lats[:, None] - lats[None, :]       # [N, N]
        dlon = lons[:, None] - lons[None, :]
        a    = (np.sin(dlat / 2) ** 2
                + np.cos(lats[:, None]) * np.cos(lats[None, :])
                * np.sin(dlon / 2) ** 2)
        dist_mat = 6_371_000.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))  # [N, N]
 
        # Pairwise heading difference  [N, N]
        hdiff_mat = np.abs(
            (self._db_headings[:, None] - self._db_headings[None, :] + 180) % 360 - 180
        )
 
        # Mask: within radius AND heading tolerance, excluding self
        mask_mat = (
            (dist_mat <= neighbour_radius_m)
            & (hdiff_mat <= neighbour_max_heading_deg)
        )
        np.fill_diagonal(mask_mat, False)
 
        # Store neighbours pre-sorted by distance so _get_neighbours is O(1)
        self._db_neighbours = {}
        for i in range(N):
            idxs = np.where(mask_mat[i])[0]
            if len(idxs):
                order = np.argsort(dist_mat[i, idxs])
                self._db_neighbours[i] = idxs[order].tolist()
            else:
                self._db_neighbours[i] = []

        n_with_nb = sum(1 for v in self._db_neighbours.values() if v)
        print(f"Database ready: {N} references, {n_with_nb} have ≥1 neighbour.")
        
        # ── GSV street graph (only for the road-graph spatial filter) ──────
        if build_graph:
            self._build_gsv_graph(gsv_graph_radius_m, osm_center, osm_area)
        else:
            self._gsv_graph = None
            print("Road graph skipped (Euclidean spatial filter).")

        # ── Pre-compute global descriptors for fast pre-filtering ─────────
        # Mean-pool each reference's SuperPoint descriptors → [256] unit vector.
        # Used in run() to rank spatial candidates by visual similarity before
        # running LightGlue, reducing the matching load 
        print("Pre-computing global descriptors …")
        # Prefer stored NetVLAD descriptors (4096-D, place-recognition trained).
        # Fall back to mean-pooled SuperPoint (256-D) for older pkl files.
 
        use_netvlad = self._use_netvlad and any(rec.get("netvlad") is not None for rec in self._database)
        if use_netvlad:
            # Load NetVLAD model so query-time describe() is available
            if self._netvlad is None:
                from spotter.netvlad import NetVLADExtractor
                self._netvlad = NetVLADExtractor(device=self.device)
            global_descs = []
            for rec in self._database:
                d = rec.get("netvlad")
                if d is None:
                    d = np.zeros(self._netvlad.OUTPUT_DIM, dtype=np.float32)
                global_descs.append(d.astype(np.float32))
            print("  Using stored NetVLAD descriptors.")
        else:
            global_descs = []
            for rec in self._database:
                desc = rec["ref_desc"]  # [1, N, 256] or [N, 256]
                d = desc.squeeze()
                if d.ndim == 1:
                    d = d.reshape(1, -1)
                g = d.mean(axis=0)
                norm = np.linalg.norm(g)
                global_descs.append(g / norm if norm > 1e-6 else g)
            print("  Using mean-pooled SuperPoint descriptors (no netvlad in pkl).")
        self._global_descs = np.stack(global_descs, axis=0).astype(np.float32)
        if self._use_cuda:
            self._global_descs_t = torch.from_numpy(self._global_descs).to(self.device)
        print(f"Global descriptor index built: {self._global_descs.shape}")

        return

    def _collect_match_counts(self, indices: np.ndarray) -> list:
        """Run neighbor-pair matching for a set of database indices, return flat match counts."""
        all_counts = []
        for idx in indices:
            rec = self._database[idx]
            neighbors = self._db_neighbours.get(idx, [])
            if not neighbors:
                continue
            try:
                kpts = rec["ref_kpts"].squeeze()
                if kpts.ndim == 1:
                    kpts = kpts.reshape(-1, 2)
                scores = rec["ref_scores"].squeeze()
                desc = rec["ref_desc"].squeeze()
                if desc.ndim == 1:
                    desc = desc.reshape(-1, desc.shape[-1])
                q_feats = {
                    "keypoints":       torch.from_numpy(kpts.astype(np.float32)).unsqueeze(0).to(self.device),
                    "keypoint_scores": torch.from_numpy(scores.astype(np.float32)).unsqueeze(0).to(self.device),
                    "descriptors":     torch.from_numpy(desc.astype(np.float32)).unsqueeze(0).to(self.device),
                }
            except Exception:
                continue
            neighbor_recs = [self._database[n] for n in neighbors[:6]]
            for num_m, *_ in self._match_batch(neighbor_recs, q_feats):
                all_counts.append(num_m)
        return all_counts

    def _thresholds_from_counts(self, counts: np.ndarray, percentile_exit: float):
        """Derive (min_matches, early_exit) from a match-count array."""
        new_exit = max(12, int(np.percentile(counts, percentile_exit)))
        return new_exit

    def calibrate_thresholds(
        self,
        n_samples: int = 200,
        percentile_exit: float = 65.0,
        verbose: bool = True,
        ) -> dict:
        """
        Calibrate min_matches_threshold and early_exit_min_matches from the database.

        Samples neighbor pairs (already computed by load_database), runs LightGlue
        matching on them, and sets thresholds as percentiles of the resulting match
        count distribution.

        Args:
            n_samples:      number of reference records to use as calibration queries
            percentile_exit: percentile of match distribution → early_exit_min_matches
            verbose:        print calibration summary
        """
        assert self._database, "Call load_database() first."

        candidates_with_neighbors = [
            i for i, nbrs in self._db_neighbours.items() if nbrs
        ]
        if len(candidates_with_neighbors) < 2:
            if verbose:
                print("Calibration: not enough neighbor pairs, keeping defaults.")
            return {}

        arr = np.array(candidates_with_neighbors)
        rng = np.random.default_rng(42)

        n = min(n_samples, len(arr))
        strata = np.array_split(arr, n)
        sample_indices = np.array([rng.choice(s) for s in strata if len(s) > 0])

        match_counts = self._collect_match_counts(sample_indices)
        if not match_counts:
            if verbose:
                print("Calibration: no match pairs found, keeping defaults.")
            return {}

        match_counts = np.array(match_counts)
        new_exit = self._thresholds_from_counts(match_counts, percentile_exit)

        self.early_exit_min_matches = new_exit

        if verbose:
            print(f"Calibration: {len(match_counts)} neighbor pairs sampled")
            print(f"  Match distribution: min={match_counts.min()}, "
                  f"median={int(np.median(match_counts))}, max={match_counts.max()}")
            print(f"  → early_exit_min_matches = {new_exit} (P{percentile_exit:.0f})")

        return {
            "match_counts": match_counts,
            "early_exit_min_matches": new_exit,
        }

    def get_graph_distance(self, from_latlon: tuple, to_latlon: tuple) -> float:
        """Shortest path distance along the GSV graph between two positions."""
        if self._gsv_graph is None:
            return haversine_distance(*from_latlon, *to_latlon)

        from_e, from_n, _, _ = latlon_to_utm(from_latlon[0], from_latlon[1])
        to_e, to_n, _, _ = latlon_to_utm(to_latlon[0], to_latlon[1])

        dists_from = np.hypot(self._gsv_node_utm[:, 0] - from_e,
                            self._gsv_node_utm[:, 1] - from_n)
        dists_to   = np.hypot(self._gsv_node_utm[:, 0] - to_e,
                            self._gsv_node_utm[:, 1] - to_n)

        root = int(np.argmin(dists_from))
        goal = int(np.argmin(dists_to))

        try:
            return nx.shortest_path_length(
                self._gsv_graph, root, goal, weight='weight'
            )
        except nx.NetworkXNoPath:
            # Disconnected — fall back to haversine
            return haversine_distance(*from_latlon, *to_latlon)
        
    # OSM context (cached) ───
    def _maybe_refresh_osm(self, lat: float, lon: float, verbose: bool):
        """Re-fetch OSM tiles only when the query has moved far enough."""
        if self.gsv_exploiter is None:
            return
 
        with self._osm_lock:
            if self._osm_cache_center is not None:
                dist = haversine_distance(
                    lat, lon,
                    self._osm_cache_center[0], self._osm_cache_center[1],
                )
                if dist < self.OSM_CACHE_RADIUS_M:
                    return   # still within the cached tile
 
            if verbose:
                print("Extracting OSM context …")
            self.gsv_exploiter.extract_osm_context(lat, lon, self.OSM_CACHE_RADIUS_M, verbose)
            self._osm_cache_center = (lat, lon)
            self._osm_cache_radius = self.OSM_CACHE_RADIUS_M

    # Single-frame localisation
    def run(
        self,
        query_img_path: str,
        query_img_tensor=None,  # pre-loaded [3,H,W] float32 tensor; skips disk load when provided
        prior_location: Optional[tuple] = None,
        sequential: bool = False,
        search_radius_meters: float = 50.0,
        expected_advanced_m: float = 0,
        topK: int = 40,
        use_nearby_images: bool = False,
        nearby_max_images: int = 8,
        geometric_validation: bool = False,
        remove_outliers: bool = False,
        frame_meta: Optional[dict] = None,
        plot: bool = False,
        verbose: bool = True,
        global_prefilter_k: int = 25,
        recent_predictions: list = None,
        is_in_street: bool = None,
        prior_heading: Optional[float] = None,
        heading_tolerance: float = 120.0,
        ) -> dict:
        """
        Localise a single query image. 
        
        Args:
            query_img_path: path to the query image (to localize)
            prior_location: (lat, lon) tuple to filter candidate reference images by proximity
            sequential: if True, strategy for a sequential pipeline with temporal consistency 
            search_radius_meters: radius for filtering candidate reference images around the prior location
            expected_advanced_m: distance expected from prior location
            topK: select topK matches based on their scores (per reference image)
            use_nearby_images: if True, aggregate matches from images near the best match
            nearby_distance_meters: distance threshold for considering images as "nearby"
            nearby_max_images: maximum number of nearby images to use for aggregation
            geometric_validation: if True, apply a validation to candidates to solve PnP anr reproject. Normally not needed.
            remove_outliers: if True, remove 3D outliers from the aggregated correspondences before PnP
            frame_meta: Optional dict with per-frame metadata.  Supports Mapillary entries
                (with 'camera_parameters' key) and KITTI entries (with 'K' / 'distCoeffs' keys).
                Both must provide 'latitude', 'longitude', and 'compass_angle'.
            plot: if True, show debugging plots and OSM map
            verbose: if True, print detailed logs about the process

        Returns:
            dict with localization result plus info about which reference was used.
            If no good match is found, returns {'ok': False, 'reason': ...}
        """

        _t = {}  # timing dict
        _t0_total = time.perf_counter()
        
        # OSM refresh (no-op if location unchanged)
        _t0 = time.perf_counter()
        if self.building_restriction and prior_location:
            self._maybe_refresh_osm(
                prior_location[0], 
                prior_location[1],
                verbose,)
        _t['osm_refresh_ms'] = (time.perf_counter() - _t0) * 1000

        # Building segmentation msk
        _t0 = time.perf_counter()
        if self.building_seg and self.langsam is not None:
            mask = self._build_seg_mask(query_img_path)
        else:
            mask = None
        _t['building_seg_ms'] = (time.perf_counter() - _t0) * 1000

        # Load & extract query features
        q_feats, lat_gt, lon_gt, gt_yaw, raw_q_img = self._extract_query_features(
            query_img_path, frame_meta, mask, _t, verbose, query_img_tensor=query_img_tensor
        )

        # Filter database by proximity, then refine with global descriptors
        _t0 = time.perf_counter()
        if prior_location and search_radius_meters > 0:
            if sequential and self._gsv_graph is not None:
                candidates_db = self._filter_by_graph(
                    prior_location,
                    expected_advanced_m,
                    search_radius_meters,
                    recent_predictions=recent_predictions,
                    is_in_street=is_in_street,
                )
            else:
                candidates_db = self._filter_by_radius(
                    prior_location,
                    search_radius_meters,
                    expected_advanced_m)
            if verbose:
                print(f"Proximity filter: {len(candidates_db)}/{len(self._database)} "
                      f"refs within {search_radius_meters:.0f}m")
        else:
            candidates_db = list(self._database)
        _t['proximity_filter_ms'] = (time.perf_counter() - _t0) * 1000

        # Heading filter: discard references facing more than heading_tolerance°
        # away from our travel direction.  No-op when prior_heading is None.
        candidates_db = self._apply_heading_filter(
            candidates_db, prior_heading, heading_tolerance, is_in_street, _t, verbose
        )

        # Global descriptor re-ranking: keeps top-K by sim score, with an
        # adaptive early cut when the score gap signals a confident top set.
        candidates_db = self._apply_global_prefilter(
            candidates_db, query_img_path, raw_q_img, q_feats, global_prefilter_k, _t, verbose
        )

        _t0 = time.perf_counter()
        candidates = self._match_with_early_exit(
            candidates_db,
            q_feats,
            batch_size=self.batch_size,
            verbose=verbose,
        )
        if not candidates:
            return {"ok": False, "reason": "No candidates passed matching threshold"}

        _t['matching_loop_ms'] = (time.perf_counter() - _t0) * 1000
        _t['matching_loop_n'] = len(candidates_db)
        _t['candidates_found'] = len(candidates)
        # Merge sub-timers from _match_batch
        if hasattr(self, '_last_batch_timings'):
            _t.update(self._last_batch_timings)

        # Expand candidates to include neighbors (also batched now)
        if self.neighbour_boosting:
            _t0_expand = time.perf_counter()
            # Expand candidates to include neighbors (also batched now)
            seed_candidates = sorted(candidates, key=lambda c: c[0], reverse=True)
            expanded_candidates = self._expand_candidates_with_neighbors(
                seed_candidates,
                q_feats,
                batch_size=self.batch_size
            )
            # Re-add non-seed candidates that passed matching (without re-matching)
            seed_paths = {c[1] for c in expanded_candidates}
            for c in candidates:
                if c[1] not in seed_paths:
                    expanded_candidates.append(c)
            
            if verbose:
                print(f"Expanded candidates: {len(candidates)} → {len(expanded_candidates)} "
                        f"(+{len(expanded_candidates) - len(candidates)} neighbors)")
            
            candidates = expanded_candidates
            _t['neighbour_expansion_ms'] = (time.perf_counter() - _t0_expand) * 1000

        # Score & geometric validation
        _t0 = time.perf_counter()
        scored = self._score_candidates(candidates)
        _t['scoring_ms'] = (time.perf_counter() - _t0) * 1000

        if not scored:
            match_counts = [c[0] for c in candidates]
            print(f"[PnP-debug] No scorable candidates — "
                  f"{len(candidates)} raw candidates, match counts: {sorted(match_counts, reverse=True)[:10]}")
            return {"ok": False, "reason": "No candidates passed matching threshold"}

        if geometric_validation:
            _t0 = time.perf_counter()
            best_geo = self._geometric_validation(
                scored, self.K, self.distCoeffs, 5, verbose
            )['candidate_data']
            _t['geo_validation_ms'] = (time.perf_counter() - _t0) * 1000
            if best_geo is None:
                return {"ok": False, "reason": "All top candidates failed geometric verification"}
        else:
            best_geo = scored[0]
        
         # Unpack winner
        (best_combined_score, best_num_matches, best_avg_score,
         best_ref_path, best_q_kpts, best_r_kpts, best_matches,
         best_scores, best_info, best_ref_world) = best_geo
        
        # Build best_feature_data for OSM plotting.
        # Reconstruct a features_3d-style list from the numpy arrays in the loaded record.
        if plot:
            _best_db_rec = next(
                (r for r in self._database if r["pkl_path"] == best_ref_path), None
            )
            if _best_db_rec is not None:
                _rw = _best_db_rec["ref_world"]   # [N, 3]
                if best_matches is not None and len(best_matches) > 0:
                    idxs = best_matches[:, 1].detach().cpu().numpy()
                    _rw = _rw[idxs]
                _f3d = [{"world_coords": {"lat": float(r[0]), "lon": float(r[1]), "alt": float(r[2])}}
                        for r in _rw]
                best_feature_data = {"image_info": _best_db_rec["image_info"], "features_3d": _f3d}
            else:
                best_feature_data = {"image_info": best_info, "features_3d": []}

        # Aggregate matches (best + optional nearby)
        _t0 = time.perf_counter()
        q_xy, r_latlonalt, r_xy_final, final_sources, all_scores_arr, total_matches = \
            self._aggregate_matches(
                candidates, best_geo,
                use_nearby_images, nearby_max_images, topK,
                remove_outliers, verbose)
        _t['aggregation_ms'] = (time.perf_counter() - _t0) * 1000

        # Build UTM frame & run PnP
        _t0 = time.perf_counter()
        pnp_result = self._run_pnp(
            q_xy, 
            r_latlonalt, 
            self.K, 
            self.distCoeffs,
            verbose)
        _t['pnp_ms'] = (time.perf_counter() - _t0) * 1000

        if pnp_result is None:
            return {
                "ok": False,
                "reason": "PnP failed",
                "reference_matches": int(best_num_matches),
                "matches": int(total_matches),
                "best_candidate_lat": float(best_info.get("lat", float("nan"))),
                "best_candidate_lon": float(best_info.get("lon", float("nan"))),
                "best_candidate_heading": float(best_info.get("heading", float("nan"))),
            }

        rvec, tvec, inliers, pts3d_pnp, centroid, zone, north = pnp_result
        inlier_mask = np.zeros(len(q_xy), dtype=bool)
        inlier_mask[inliers.ravel()] = True
        R, _ = cv2.Rodrigues(rvec)
        yaw, pitch, roll = analyze_rotation(R)
        C_centered = -R.T @ tvec.reshape(3, 1)
        C_world = C_centered.ravel() + centroid
        lat_est, lon_est = utm_to_latlon(C_world[0], C_world[1], zone, northern=bool(north))
 
        raw_lat, raw_lon, raw_alt = lat_est, lon_est, C_world[2]

        # Initial reprojection RMSE
        proj, _ = cv2.projectPoints(pts3d_pnp, rvec, tvec, self.K, self.distCoeffs)
        proj = proj.reshape(-1, 2)
        inl = inliers.ravel()
        err = np.linalg.norm(proj[inl] - q_xy[inl], axis=1)
        rmse = float(np.sqrt(np.mean(err ** 2))) if len(err) else float("inf")
        num_inliers = len(inliers)
        sidewalk_candidates_ll = []

        # Building restriction refinement
        _t0 = time.perf_counter()
        if self.building_restriction and self.gsv_exploiter is not None:
            lat_est, lon_est, C_world, rmse, sidewalk_candidates_ll = \
                self._building_refine(
                    C_world, inl, q_xy, pts3d_pnp, rvec, R,
                    centroid, self.K, self.distCoeffs, zone, north,
                    lat_est, lon_est, rmse, verbose,
                )
        _t['building_refine_ms'] = (time.perf_counter() - _t0) * 1000

        # Final results
        error_d = (
            haversine_distance(lat_est, lon_est, lat_gt, lon_gt)
            if lat_gt is not None else None
        )
        if verbose and error_d is not None:
            print(f"Error: {error_d:.2f}m")
 
        if verbose:
            print(f"Heading={yaw:.1f}° Pitch={pitch:.1f}° Roll={roll:.1f}°")

        res = {
            "ok": True,
            "lat": float(lat_est), "lon": float(lon_est),
            "raw_lat": float(raw_lat), "raw_lon": float(raw_lon), "raw_alt": float(raw_alt),
            "gt_lat": float(lat_gt) if lat_gt is not None else None,
            "gt_lon": float(lon_gt) if lon_gt is not None else None,
            "gt_yaw": float(gt_yaw) if gt_yaw is not None else None,
            "error_d": float(error_d) if error_d is not None else None,
            "yaw": float(yaw), "pitch": float(pitch), "roll": float(roll),
            "sidewalk_candidates": sidewalk_candidates_ll,
            "alt": float(C_world[2]),
            "zone": int(zone), "is_northern": bool(north),
            "matches": int(total_matches),
            "inliers": num_inliers,
            "debug_q_inliners": q_xy[inlier_mask],
            "debug_q_outliners": q_xy[~inlier_mask],
            "debug_q_xy": q_xy, "debug_r_xy": r_xy_final,          # matches (query 512-px frame / reference image px)
            "debug_sources": list(final_sources), "debug_inlier_mask": inlier_mask,
            "reproj_rmse_px": rmse,
            "combined_score": float(best_combined_score), # score based on match quality, number of matches, and neighbourhood consistency
            "confidence_score": rmse/num_inliers**2, # rmse/len(inliers)^2
            "C_utm": [float(C_world[0]), float(C_world[1]), float(C_world[2])],
            "reference_file": best_ref_path,
            "reference_matches": int(best_num_matches),
            "reference_info": best_info,
            "matched_refs": [c[1] for c in candidates],
            "timings_ms": _t,
        }

        _t["total_ms"] = (time.perf_counter() - _t0_total) * 1000
        if verbose:
            print_timings(_t)

        if plot:
            self._plot(
                res=res,
                query_img_path=query_img_path,
                q_xy=q_xy,
                r_xy_final=r_xy_final,
                all_scores=all_scores_arr,
                final_sources=final_sources,
                best_ref_path=best_ref_path,
                best_info=best_info,
                best_feature_data=best_feature_data,
                pts3d_pnp=pts3d_pnp,
                rvec=rvec,
                tvec=tvec,
                K=self.K,
                distCoeffs=self.distCoeffs,
                inliers=inliers,
                zone=zone,
                topK=topK,
            )
 
        return res
        
    # ─────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _compute_node(self, latlon: Tuple):

        # Compute node from location
        e, n, _, _ = latlon_to_utm(latlon[0], latlon[1])
        dists = np.hypot(
            self._gsv_node_utm[:, 0] - e,
            self._gsv_node_utm[:, 1] - n,
        )
        node = int(np.argmin(dists))

        return node

    # ── CPU backend: SuperPoint (compiled) + FAISS ───────────────────────────
    # NOTE: ONNX export of LightGlue's SuperPoint is not viable — the NMS step
    # calls F.max_pool2d on a 3D [C,H,W] tensor, which PyTorch treats as 2D
    # spatial pooling but ONNX MaxPool treats as 1D pooling.  torch.compile()
    # avoids that incompatibility and still gives a meaningful CPU speedup.

    def _init_cpu_backend(self):
        """Compile SuperPoint with torch.compile and verify faiss is available."""
        import importlib
        if importlib.util.find_spec("faiss") is None:
            raise ImportError("faiss-cpu not installed. Run: pip install faiss-cpu")

        try:
            self.extractor = torch.compile(self.extractor)
            print("[CPU] SuperPoint compiled with torch.compile.")
        except Exception as e:
            print(f"[CPU] torch.compile unavailable ({e}), running SuperPoint in eager mode.")

    def _match_batch_faiss(self, recs: list, q_feats: dict) -> list:
        """FAISS MNN matching for CPU path. Returns same tuple format as _match_batch."""
        import faiss

        if not recs:
            return []

        RATIO_THRESH = 0.9

        _t_tensor_ms = _t_match_ms = _t_homo_ms = 0.0
        results = []

        q_desc = q_feats["descriptors"].squeeze(0).cpu().numpy().astype(np.float32)
        q_kpts = q_feats["keypoints"].squeeze(0)   # [Nq, 2] tensor
        faiss.normalize_L2(q_desc)

        # Build query index once for all pairs
        q_index = faiss.IndexFlatIP(q_desc.shape[1])
        q_index.add(q_desc)

        for rec in recs:
            _t0 = time.perf_counter()
            r_desc = rec["ref_desc"].squeeze().copy().astype(np.float32)
            r_kpts = torch.from_numpy(rec["ref_kpts"].squeeze().astype(np.float32))
            if r_desc.ndim == 1:
                r_desc = r_desc.reshape(1, -1)
            if r_kpts.ndim == 1:
                r_kpts = r_kpts.reshape(-1, 2)
            faiss.normalize_L2(r_desc)
            Nr = r_desc.shape[0]
            _t_tensor_ms += (time.perf_counter() - _t0) * 1000

            _t0 = time.perf_counter()
            r_index = faiss.IndexFlatIP(r_desc.shape[1])
            r_index.add(r_desc)
            top_k = min(2, Nr)
            D_qr, I_qr = r_index.search(q_desc, top_k)   # [Nq, 2]
            _, I_rq = q_index.search(r_desc, 1)            # [Nr, 1]
            _t_match_ms += (time.perf_counter() - _t0) * 1000

            _t0 = time.perf_counter()
            valid_q, valid_r, valid_s = [], [], []
            for qi in range(len(q_desc)):
                ri = int(I_qr[qi, 0])
                if ri < 0:
                    continue
                if top_k == 2 and D_qr[qi, 1] > 1e-6:
                    if D_qr[qi, 0] / D_qr[qi, 1] < RATIO_THRESH:
                        continue
                if int(I_rq[ri, 0]) != qi:  # mutual nearest neighbour
                    continue
                valid_q.append(qi)
                valid_r.append(ri)
                valid_s.append(float(D_qr[qi, 0]))

            if len(valid_q) <= 15:
                _t_homo_ms += (time.perf_counter() - _t0) * 1000
                continue

            matches = torch.tensor(list(zip(valid_q, valid_r)), dtype=torch.long)
            scores  = torch.tensor(valid_s, dtype=torch.float32)

            curr_q = q_kpts[matches[:, 0]].numpy()
            curr_r = r_kpts[matches[:, 1]].numpy()
            if len(matches) >= 8:
                _, h_inliers = cv2.findHomography(curr_q, curr_r, cv2.USAC_MAGSAC, 4.0)
                if h_inliers is not None:
                    h_mask = h_inliers.ravel().astype(bool)
                    matches = matches[h_mask]
                    scores  = scores[h_mask]
            _t_homo_ms += (time.perf_counter() - _t0) * 1000
            if len(matches) == 0:
                continue

            results.append((
                len(matches),
                rec["pkl_path"],
                q_kpts,            # [Nq, 2]
                r_kpts,            # [Nr, 2]
                matches,           # [M, 2]
                scores,            # [M]
                rec["image_info"],
                rec["ref_world"],
            ))

        self._last_batch_timings = {
            "match_tensor_build_ms": _t_tensor_ms,
            "match_lightglue_ms":    _t_match_ms,
            "match_homography_ms":   _t_homo_ms,
        }
        return results

    # ── end CPU backend ───────────────────────────────────────────────────────

    def _extract_query_features(
        self,
        query_img_path: str,
        frame_meta: Optional[dict],
        mask,
        _t: dict,
        verbose: bool,
        query_img_tensor=None,
    ):
        """Load the query image, resolve camera intrinsics, and run SuperPoint.

        Updates self.K / self.distCoeffs in-place.
        Returns (q_feats, lat_gt, lon_gt, gt_yaw, raw_q_img).
        """
        _t0 = time.perf_counter()
        with torch.no_grad():
            _t0_sub = time.perf_counter()
            if query_img_tensor is not None:
                raw_q_img = query_img_tensor
                _t["feat_image_load_ms"] = 0.0
            else:
                raw_q_img = load_image(query_img_path, resize=512)
                _t["feat_image_load_ms"] = (time.perf_counter() - _t0_sub) * 1000

            _t0_sub = time.perf_counter()
            if frame_meta is not None:
                if self.K is None or self.distCoeffs is None:
                    if "K" in frame_meta:
                        K_raw = frame_meta["K"].astype(np.float32)
                        if "K_hw" in frame_meta:
                            h_cal, w_cal = frame_meta["K_hw"]
                            _, h_img, w_img = raw_q_img.shape
                            if (h_img, w_img) != (h_cal, w_cal):
                                sx = w_img / w_cal
                                sy = h_img / h_cal
                                K_raw = K_raw.copy()
                                K_raw[0, 0] *= sx;  K_raw[0, 2] *= sx
                                K_raw[1, 1] *= sy;  K_raw[1, 2] *= sy
                        self.K          = K_raw
                        self.distCoeffs = frame_meta.get("distCoeffs", np.zeros(5, dtype=np.float32))
                    else:
                        self.K, self.distCoeffs = load_camera_intrinsics("RIGHT_CAM_HD")
                        _, h_img, w_img = raw_q_img.shape
                        if (h_img, w_img) != (720, 1280):
                            sx = w_img / 1280;  sy = h_img / 720
                            self.K[0, 0] *= sx;  self.K[0, 2] *= sx
                            self.K[1, 1] *= sy;  self.K[1, 2] *= sy
                lat_gt = frame_meta["gt_lat"] if "gt_lat" in frame_meta else frame_meta.get("latitude")
                lon_gt = frame_meta["gt_lon"] if "gt_lon" in frame_meta else frame_meta.get("longitude")
                _ca = frame_meta.get("compass_angle") or frame_meta.get("heading")
                gt_yaw = float(_ca) if _ca is not None else None
            else:
                if self.K is None or self.distCoeffs is None:
                    self.K, self.distCoeffs = load_camera_intrinsics("RIGHT_CAM_HD")
                lat_gt = lon_gt = gt_yaw = None
            if verbose:
                print(f"K: fx={self.K[0,0]:.1f}, cx={self.K[0,2]:.1f}, cy={self.K[1,2]:.1f}")
            _t["feat_intrinsics_ms"] = (time.perf_counter() - _t0_sub) * 1000

            _t0_sub = time.perf_counter()
            if mask is not None:
                mask_t = torch.from_numpy(mask).float().unsqueeze(0).expand_as(raw_q_img)
                q_img = (raw_q_img * mask_t)
            else:
                q_img = raw_q_img
            q_feats = self.extractor.extract(q_img.to(self.device))
            _t["feat_superpoint_ms"] = (time.perf_counter() - _t0_sub) * 1000

        _t["feature_extract_ms"] = (time.perf_counter() - _t0) * 1000
        return q_feats, lat_gt, lon_gt, gt_yaw, raw_q_img

    def _apply_heading_filter(
        self,
        candidates_db: list,
        prior_heading: Optional[float],
        heading_tolerance: float,
        is_in_street,
        _t: dict,
        verbose: bool,
    ) -> list:
        """Discard references whose heading differs from prior_heading by more
        than heading_tolerance degrees.  No-op when prior_heading is None or
        is_in_street is False (intersections accept any heading).
        """
        if prior_heading is None or self._db_headings is None or is_in_street is False:
            return candidates_db
        _t0 = time.perf_counter()
        filtered = [
            r for r in candidates_db
            if self._db_path_to_idx.get(r["pkl_path"]) is not None
            and abs((self._db_headings[self._db_path_to_idx[r["pkl_path"]]]
                     - prior_heading + 180) % 360 - 180) <= heading_tolerance
        ]
        if filtered:
            candidates_db = filtered
        _t["heading_filter_ms"] = (time.perf_counter() - _t0) * 1000
        if verbose:
            print(f"Heading filter (±{heading_tolerance:.0f}° from {prior_heading:.0f}°): "
                  f"{len(candidates_db)} candidates kept")
        return candidates_db

    def _apply_global_prefilter(
        self,
        candidates_db: list,
        query_img_path: str,
        raw_q_img,
        q_feats,
        global_prefilter_k: Optional[int],
        _t: dict,
        verbose: bool,
        sim_gap_threshold: Optional[float] = None,    # None: self.prefilter_gap
        min_keep: Optional[int] = None,               # None: self.prefilter_min_keep
    ) -> list:
        """Rank candidates by global descriptor similarity and keep a confident
        top set.

        Selection strategy (applied in order):
          1. Sort all candidates by cosine sim descending.
          2. Find the first large sim gap (≥ sim_gap_threshold) in the top-K
             region — this is the natural boundary between a confident cluster
             and the rest.  Keep everything above the gap.
          3. If no gap is found, fall back to keeping the hard top-K.
          4. Always keep at least min_keep candidates.

        No-op when global_prefilter_k is None or the index is unavailable.
        """
        if global_prefilter_k is None or self._global_descs is None:
            return candidates_db
        sim_gap_threshold = self.prefilter_gap if sim_gap_threshold is None else sim_gap_threshold
        min_keep = self.prefilter_min_keep if min_keep is None else min_keep
        _t0 = time.perf_counter()
        cand_idxs = np.array([
            self._db_path_to_idx[r["pkl_path"]]
            for r in candidates_db
            if r["pkl_path"] in self._db_path_to_idx
        ])
        if len(cand_idxs) > global_prefilter_k:
            if self._netvlad is not None:
                q_global = self._netvlad.describe_tensor(raw_q_img)
            else:
                q_desc_np = q_feats["descriptors"].squeeze().cpu().numpy()
                q_global = q_desc_np.mean(axis=0)
            q_norm = np.linalg.norm(q_global)
            if q_norm > 1e-6:
                q_global /= q_norm
                if self._global_descs_t is not None and len(cand_idxs) > 128:
                    cand_t = self._global_descs_t[torch.from_numpy(cand_idxs).to(self.device)]
                    q_t = torch.from_numpy(q_global).to(self.device)
                    sims = torch.mv(cand_t, q_t).cpu().numpy()
                else:
                    sims = self._global_descs[cand_idxs] @ q_global

                # Sort descending by similarity
                sorted_pos = np.argsort(sims)[::-1]
                sorted_sims = sims[sorted_pos]

                # Look for the first score gap within the top-K window
                top_window = min(global_prefilter_k, len(sorted_sims))
                cut = top_window  # default: keep full top-K
                for i in range(1, top_window):
                    if (sorted_sims[i - 1] - sorted_sims[i]) >= sim_gap_threshold:
                        cut = max(i, min_keep)
                        break

                top_k = sorted_pos[:cut]
                keep = set(cand_idxs[top_k].tolist())
                candidates_db = [r for r in candidates_db
                                  if self._db_path_to_idx.get(r["pkl_path"]) in keep]
                if verbose:
                    print(f"Global desc pre-filter: {len(keep)}/{len(cand_idxs)} kept "
                          f"(top sim={sorted_sims[0]:.3f}, cut sim={sorted_sims[cut-1]:.3f})")
        _t["global_prefilter_ms"] = (time.perf_counter() - _t0) * 1000
        return candidates_db

    def _filter_by_radius(self, prior: tuple, radius_m: float, expected_advanced_m: float) -> list:
        if len(self._db_coords) == 0:
            return list(self._database)

        lat0 = np.radians(prior[0])
        lon0 = np.radians(prior[1])

        lats = np.radians(self._db_coords[:, 0])
        lons = np.radians(self._db_coords[:, 1])

        dlat = lats - lat0
        dlon = lons - lon0

        a = np.sin(dlat / 2) ** 2 + np.cos(lat0) * np.cos(lats) * np.sin(dlon / 2) ** 2
        dists = 6_371_000.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

        # Filter within radius
        within = np.where(dists <= radius_m)[0]

        # Sort by closeness to expected_advanced_m
        sort_idx = np.argsort(np.abs(dists[within] - expected_advanced_m))
        sorted_within = within[sort_idx]

        return [self._database[i] for i in sorted_within]
    
    def _filter_by_graph(
        self,
        prior: tuple,
        expected_advanced_m: float,
        search_radius_m: float,
        prior_reliability: float = 1.0,
        recent_predictions: list = None,
        is_in_street: bool = None,
    ) -> list:
        """
        Graph-aware candidate filtering with street continuity detection.

        Parameters
        ----------
        recent_predictions : list of (lat, lon, node_id) tuples
            Recent successful predictions (last 3-5 frames).
        is_in_street : bool or None
            Pre-computed street/intersection classification. If provided,
            skips the internal _detect_street_segment call.
        """

        prior_node = self._compute_node(prior)

        # Use pre-computed result if available, otherwise detect now
        if is_in_street is not None:
            is_street_segment = is_in_street
            street_path = None  # will be recomputed below if needed
            if is_street_segment:
                _, street_path = self._detect_street_segment(prior_node, recent_predictions)
        else:
            is_street_segment, street_path = self._detect_street_segment(
                prior_node, recent_predictions
            )

        if is_street_segment and street_path is not None:
            # STREET MODE: Restrict search to the current street segment
            candidates = self._filter_along_street(
                street_path,
                prior_node,
                expected_advanced_m,
                search_radius_m,
            )
            if len(candidates) > 5:  # Sufficient candidates found <-- This can be adjusted
                return candidates
            # Fall through to intersection mode if too few candidates

        # INTERSECTION MODE: Use adaptive Dijkstra with recent context
        return self._filter_by_adaptive_dijkstra(
            prior,
            expected_advanced_m,
            search_radius_m,
            prior_reliability,
        )

    def _detect_street_segment(
        self,
        current_node: int,
        recent_predictions: list,
        min_history: int = 3,
    ) -> tuple[bool, Optional[list]]:
        """
        Detect if we're at an intersection or on a street.
        
        Intersection: current node has degree ≥ 3 OR is connected to a node with degree ≥ 3
        Street: otherwise
        
        Returns
        -------
        is_street : bool
            True if on a street segment (not at/near intersection)
        street_path : list of node IDs or None
            The extended street segment if detected
        """
        
        # Check if current node is an intersection
        current_degree = self._gsv_graph.degree(current_node)
        if current_degree >= 3:
            return False, None
        
        # Check if current node is connected to an intersection
        for neighbor in self._gsv_graph.neighbors(current_node):
            if self._gsv_graph.degree(neighbor) >= 3:
                return False, None
        
        # Without enough history we cannot confirm street tracking — fall back to intersection mode
        if recent_predictions is None or len(recent_predictions) < min_history:
            return False, None
        
        recent_nodes = [node_id for _, _, node_id in recent_predictions[-min_history:]]
        recent_nodes.append(current_node)
        
        street_path = self._extend_street_path(recent_nodes)
        return True, street_path
    
    def _extend_street_path(
        self,
        seed_nodes: list,
        max_extend_m: float = 100.0,
    ) -> list:
        """
        Extend a path along nodes with degree <= 2 (street segments).
        Stops at intersections (degree >= 3).
        
        Returns a list of nodes forming the extended street segment.
        """
        path = list(seed_nodes)
        
        # Extend forward from the last seed node
        current = path[-1]
        accumulated_dist = 0.0
        visited = set(path)
        
        while accumulated_dist < max_extend_m:
            degree = self._gsv_graph.degree(current)
            
            # Stop at intersections
            if degree >= 3:
                break
            
            neighbors = list(self._gsv_graph.neighbors(current))
            # Remove already visited nodes
            neighbors = [n for n in neighbors if n not in visited]
            
            if len(neighbors) == 0:
                break
            
            # If multiple unvisited neighbors, we're at a fork - stop
            if len(neighbors) > 1:
                break
            
            # Continue along the street
            next_node = neighbors[0]
            edge_dist = self._gsv_graph[current][next_node]['weight']
            accumulated_dist += edge_dist
            path.append(next_node)
            visited.add(next_node)
            current = next_node
        
        # Extend backward from the first seed node
        current = seed_nodes[0]
        accumulated_dist = 0.0
        backward_path = []
        
        while accumulated_dist < max_extend_m:
            degree = self._gsv_graph.degree(current)
            
            # Stop at intersections
            if degree >= 3:
                break
            
            neighbors = list(self._gsv_graph.neighbors(current))
            neighbors = [n for n in neighbors if n not in visited]
            
            if len(neighbors) == 0:
                break
            
            if len(neighbors) > 1:
                break
            
            next_node = neighbors[0]
            edge_dist = self._gsv_graph[current][next_node]['weight']
            accumulated_dist += edge_dist
            backward_path.insert(0, next_node)
            visited.add(next_node)
            current = next_node
        
        return backward_path + path

    def _filter_along_street(
        self,
        street_path: list,
        prior_node: int,
        expected_advanced_m: float,
        search_radius_m: float,
    ) -> list:
        """
        Filter candidates along a detected street segment.
        """
        # Compute path distances from prior_node
        path_distances = {}
        try:
            # Distances along the street path
            prior_idx = street_path.index(prior_node)
            
            # Forward from prior
            cumulative = 0.0
            for i in range(prior_idx, len(street_path) - 1):
                cumulative += self._gsv_graph[street_path[i]][street_path[i+1]]['weight']
                path_distances[street_path[i+1]] = cumulative
            
            # Backward from prior
            cumulative = 0.0
            for i in range(prior_idx, 0, -1):
                cumulative += self._gsv_graph[street_path[i]][street_path[i-1]]['weight']
                path_distances[street_path[i-1]] = -cumulative
            
            path_distances[prior_node] = 0.0
            
        except (ValueError, KeyError, nx.NetworkXError):
            return []
        
        # Filter nodes within search radius along the path
        candidates = []
        for node_id, path_dist in path_distances.items():
            # Only consider nodes in the expected direction and within radius
            if abs(path_dist - expected_advanced_m) <= search_radius_m:
                # Sort key: prioritize nodes close to expected advancement
                sort_key = abs(path_dist - expected_advanced_m)
                
                for rec in self._gsv_node_to_records[node_id]:
                    candidates.append((rec, sort_key))
        
        candidates.sort(key=lambda x: x[1])
        return [rec for rec, _ in candidates]

    def _filter_by_adaptive_dijkstra(
        self,
        prior: tuple,
        expected_advanced_m: float,
        search_radius_m: float,
        prior_reliability: float = 1.0
    ) -> list:
        """
        Adaptive Dijkstra that uses the PRIOR as the root (not first fix).
        This allows the search to advance with the camera.
        """
        prior_node = self._compute_node(prior)
        prior_e, prior_n, _, _ = latlon_to_utm(prior[0], prior[1])
        try:
            path_lengths = nx.single_source_dijkstra_path_length(
                self._gsv_graph, prior_node,
                cutoff=search_radius_m,
                weight='weight',
            )
        except nx.NodeNotFound:
            # Fallback to radius if node not in graph
            return self._filter_by_radius(prior, search_radius_m, expected_advanced_m)

        node_ids   = np.fromiter(path_lengths.keys(),   dtype=np.intp, count=len(path_lengths))
        path_dists = np.fromiter(path_lengths.values(), dtype=np.float64, count=len(path_lengths))
        node_utms  = self._gsv_node_utm[node_ids]          # [K, 2]
        dists_to_prior = np.hypot(node_utms[:, 0] - prior_e, node_utms[:, 1] - prior_n)
        sort_keys = (prior_reliability * dists_to_prior
                     + (1.0 - prior_reliability) * np.abs(path_dists - expected_advanced_m))

        candidates = []
        for i, node_id in enumerate(node_ids.tolist()):
            sk = float(sort_keys[i])
            for rec in self._gsv_node_to_records[node_id]:
                candidates.append((rec, sk))

        if not candidates:
            return self._filter_by_radius(prior, search_radius_m, expected_advanced_m)

        candidates.sort(key=lambda x: x[1])
        result = [rec for rec, _ in candidates]
        return result

    def _get_neighbours(self, pkl_path: str) -> list[dict]:
        """
        Return the neighbour records for a given database record.

        Parameters
        ----------
        rec : dict
            A record from self._database (as returned by _filter_by_radius
            or any other access to self._database).

        Returns
        -------
        list of neighbour dicts from self._database, sorted by distance.
        Empty list if the record is not in the database or has no neighbours.
        """
        idx = self._db_path_to_idx.get(pkl_path)
        if idx is None:
            return []
        # Neighbour indices are pre-sorted by distance at init time
        neighbour_indices = self._db_neighbours.get(idx, [])
        return [self._database[i] for i in neighbour_indices]

    # Building segmentation 
    def _build_seg_mask(self, query_img_path: str) -> np.ndarray:
        """Use LangSAM to get a building segmentation mask for the query image."""
        image = cv2.cvtColor(cv2.imread(query_img_path), cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image)
        with torch.no_grad():
            b_res = self.langsam.predict([image_pil], ["building"])[0]
            v_res = self.langsam.predict([image_pil], ["vegetation"], text_threshold=0.9)[0]
            t_res = self.langsam.predict([image_pil], ["tree"],       text_threshold=0.9)[0]
 
        b_mask = np.any(b_res["masks"], axis=0)
        v_mask = np.any(v_res["masks"], axis=0)
        t_mask = np.any(t_res["masks"], axis=0)
        mask_u8 = (b_mask & ~(v_mask | t_mask)).astype(np.uint8) * 255
        k = np.ones((5, 5), np.uint8)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN,  k)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)
        return mask_u8 > 0

    def _match_batch(
        self,
        recs: list,
        q_feats: dict,
        batch_size: int = 32,
        ) -> list:
        """
        Batched matching with keypoint masks to exclude zero-padded slots.
        Masks fix quality loss from padding noise. Point pruning (width_confidence)
        is disabled because it has a batch-size-1 assumption in this LightGlue
        version (ind0/ind1 shape (1,N) crashes on k>=1). Depth pruning stays on.
        """
        if not recs:
            return []
        if self.force_cpu:
            return self._match_batch_faiss(recs, q_feats)

        device = self.device
        results = []

        # Disable only point pruning — broken for batch > 1 in this LightGlue version
        original_width = self.matcher.conf.width_confidence
        self.matcher.conf.width_confidence = -1

        # Sub-timers accumulated across all batches in this call
        _t_tensor_ms = 0.0
        _t_lightglue_ms = 0.0
        _t_homography_ms = 0.0

        try:
            q_kpts_clean = q_feats["keypoints"].squeeze()
            q_scores_clean = q_feats["keypoint_scores"].squeeze()
            q_desc_clean = q_feats["descriptors"].squeeze()

            if q_kpts_clean.ndim == 1:
                q_kpts_clean = q_kpts_clean.unsqueeze(0)
            if q_desc_clean.ndim == 1:
                q_desc_clean = q_desc_clean.unsqueeze(0)

            n_q_kpts = q_kpts_clean.shape[0]

            for batch_start in range(0, len(recs), batch_size):
                batch_recs = recs[batch_start:batch_start + batch_size]
                actual_batch_size = len(batch_recs)

                # ── Tensor construction ───────────────────────────────────
                _t0_sub = time.perf_counter()
                max_kpts = max(
                    rec["ref_kpts"].shape[1] if rec["ref_kpts"].ndim == 3 else rec["ref_kpts"].shape[0]
                    for rec in batch_recs
                )
                desc_dim = batch_recs[0]["ref_desc"].shape[-1]

                batch_kpts = np.zeros((actual_batch_size, max_kpts, 2), dtype=np.float32)
                batch_scores = np.zeros((actual_batch_size, max_kpts), dtype=np.float32)
                batch_desc = np.zeros((actual_batch_size, max_kpts, desc_dim), dtype=np.float32)
                batch_mask = np.zeros((actual_batch_size, max_kpts), dtype=bool)

                for i, rec in enumerate(batch_recs):
                    ref_kpts = rec["ref_kpts"].squeeze() if rec["ref_kpts"].ndim == 3 else rec["ref_kpts"]
                    ref_scores = rec["ref_scores"].squeeze() if rec["ref_scores"].ndim > 1 else rec["ref_scores"]
                    ref_desc = rec["ref_desc"].squeeze() if rec["ref_desc"].ndim == 3 else rec["ref_desc"]

                    if ref_kpts.ndim == 1:
                        ref_kpts = ref_kpts.reshape(-1, 2)
                    if ref_desc.ndim == 1:
                        ref_desc = ref_desc.reshape(-1, desc_dim)

                    n_kpts = ref_kpts.shape[0]
                    batch_kpts[i, :n_kpts, :] = ref_kpts
                    batch_scores[i, :n_kpts] = ref_scores
                    batch_desc[i, :n_kpts, :] = ref_desc
                    batch_mask[i, :n_kpts] = True

                r_feats_batch = {
                    "keypoints": torch.from_numpy(batch_kpts).to(device),
                    "scores": torch.from_numpy(batch_scores).to(device),
                    "descriptors": torch.from_numpy(batch_desc).to(device),
                    "mask": torch.from_numpy(batch_mask).to(device),
                }

                q_mask = torch.ones(actual_batch_size, n_q_kpts, dtype=torch.bool, device=device)
                q_feats_batch = {
                    "keypoints": q_kpts_clean.unsqueeze(0).expand(actual_batch_size, -1, -1),
                    "scores": q_scores_clean.unsqueeze(0).expand(actual_batch_size, -1),
                    "descriptors": q_desc_clean.unsqueeze(0).expand(actual_batch_size, -1, -1),
                    "mask": q_mask,
                }
                _t_tensor_ms += (time.perf_counter() - _t0_sub) * 1000

                # ── LightGlue forward ─────────────────────────────────────
                _t0_sub = time.perf_counter()
                with torch.no_grad():
                    matches_batch = self.matcher({
                        "image0": q_feats_batch,
                        "image1": r_feats_batch
                    })
                if self._use_cuda:
                    torch.cuda.synchronize()
                _t_lightglue_ms += (time.perf_counter() - _t0_sub) * 1000

                # ── Post-processing + homography ──────────────────────────
                _t0_sub = time.perf_counter()
                with torch.no_grad():
                    for i, rec in enumerate(batch_recs):
                        raw_matches = matches_batch["matches"][i]
                        raw_scores = matches_batch["scores"][i]

                        score_mask = raw_scores > self.filter_threshold
                        matches = raw_matches[score_mask]
                        scores = raw_scores[score_mask]

                        if len(matches) <= 10:
                            continue

                        q_kpts_i = q_feats_batch["keypoints"][i]
                        r_kpts_i = r_feats_batch["keypoints"][i]

                        curr_q = q_kpts_i[matches[:, 0]].cpu().numpy()
                        curr_r = r_kpts_i[matches[:, 1]].cpu().numpy()

                        if len(matches) >= 8:
                            H, h_inliers = cv2.findHomography(
                                curr_q, curr_r, cv2.USAC_MAGSAC, 4.0
                            )
                            if h_inliers is not None:
                                h_mask = h_inliers.ravel().astype(bool)
                                matches = matches[h_mask]
                                scores = scores[h_mask]

                        num_matches = len(matches)

                        result = (
                            num_matches,
                            rec["pkl_path"],
                            q_feats_batch["keypoints"][i],
                            r_feats_batch["keypoints"][i],
                            matches,
                            scores,
                            rec["image_info"],
                            rec["ref_world"],
                        )
                        results.append(result)
                _t_homography_ms += (time.perf_counter() - _t0_sub) * 1000

        finally:
            self.matcher.conf.width_confidence = original_width

        # Store sub-timers so run() can pick them up
        self._last_batch_timings = {
            "match_tensor_build_ms": _t_tensor_ms,
            "match_lightglue_ms":    _t_lightglue_ms,
            "match_homography_ms":   _t_homography_ms,
        }

        return results

    def _match_with_early_exit(
        self,
        candidates_db: list,
        q_feats: dict,
        batch_size: int = 8,
        verbose: bool = True,
        ) -> list:
        """
        Match candidates in batches with early exit when enough strong matches found.
        """
        candidates = []
        processed = 0
        _acc = {"match_tensor_build_ms": 0.0, "match_lightglue_ms": 0.0, "match_homography_ms": 0.0}

        for batch_start in range(0, len(candidates_db), batch_size):
            batch_end = min(batch_start + batch_size, len(candidates_db))
            batch_recs = candidates_db[batch_start:batch_end]

            # Process this batch
            batch_results = self._match_batch(
                batch_recs,
                q_feats,
                batch_size=len(batch_recs),
            )

            # Accumulate sub-timings across ALL batches (not just the last)
            for k in _acc:
                _acc[k] += getattr(self, "_last_batch_timings", {}).get(k, 0.0)

            candidates.extend(batch_results)
            processed = batch_end

            # Check for early exit after each batch
            strong = sum(1 for c in candidates if c[0] >= self.early_exit_min_matches)
            if strong >= self.early_exit_candidates:
                if verbose:
                    print(f"Early exit: {strong} strong candidates found after processing {processed} refs "
                        f"({len(candidates_db) - processed} skipped)")
                break

        self._last_batch_timings = _acc
        return candidates
    

    def _expand_candidates_with_neighbors(
        self,
        candidates: list,
        q_feats: dict,
        batch_size: int = 8,
    ) -> list:
        """
        Expand candidates with neighbors using batch matching.
        """
        existing_paths = {cand[1] for cand in candidates}
        expanded = list(candidates)
        
        # Collect all unique neighbors
        neighbors_to_match = []
        for cand in candidates:
            pkl_path = cand[1]
            neighbors = self._get_neighbours(pkl_path)
            
            for nb_rec in neighbors:
                nb_path = nb_rec["pkl_path"]
                if nb_path not in existing_paths:
                    existing_paths.add(nb_path)
                    neighbors_to_match.append(nb_rec)
        
        # Match all neighbors in batches
        if neighbors_to_match:
            neighbor_results = self._match_batch(
                neighbors_to_match,
                q_feats,
                batch_size=batch_size,
            )
            expanded.extend(neighbor_results)
        
        return expanded

    # Scoring
    def _score_candidates(self, candidates: list) -> list:
        """
        Score candidates using match quality boosted by neighbour agreement.

        A candidate scores higher if its GSV neighbours (from the database
        neighbour index) also appear in the candidate list with good scores.
        This rewards candidates that are part of a consistent local cluster
        of matches, and penalises isolated candidates that matched well but
        have no corroborating nearby evidence.
        """

         # Compute raw score for every candidate first
        raw_scores: dict[str, float] = {}
        candidate_by_path: dict[str, tuple] = {}

        for cand in candidates:
            num_matches, pkl_path, q_kpts, r_kpts, matches, scores, info, ref_world = cand
            if num_matches == 0 or len(scores) == 0:
                continue
            avg_score = float(scores.mean().item())
            raw = num_matches * avg_score ** 2
            raw_scores[pkl_path] = raw
            candidate_by_path[pkl_path] = cand
        
        if not raw_scores:
            return []

        # Normalise raw scores to [0, 1] so neighbour boost is scale-independent
        max_raw = max(raw_scores.values())
        norm_scores = {p: s / max_raw for p, s in raw_scores.items()}
        
        # Build the final scored list with neighbour boost
        scored = []
        for pkl_path, cand in candidate_by_path.items():
            num_matches, _, q_kpts, r_kpts, matches, scores, info, ref_world = cand
            avg_score  = float(scores.mean().item())
            raw = raw_scores[pkl_path]

            neighbour_score = 0.0
            n_neighbours_in_candidates = 0
           
            neighbours = self._get_neighbours(pkl_path)   # sorted by distance
            for nb_rec in neighbours:
                nb_path = nb_rec["pkl_path"]
                if nb_path in norm_scores:
                    neighbour_score += norm_scores[nb_path]
                    n_neighbours_in_candidates += 1

            # Neighbour boost: average normalised score of neighbours
            # that also matched the query. Zero if no neighbours matched.
            if n_neighbours_in_candidates > 0:
                neighbour_boost = neighbour_score / n_neighbours_in_candidates
            else:
                neighbour_boost = 0.0

            # Combined score: own score + weighted neighbour agreement
            # Alpha controls how much neighbours influence the ranking.
            alpha    = 0.4
            combined = raw * (1.0 + alpha * neighbour_boost)

            scored.append((
                combined,
                num_matches,
                avg_score,
                pkl_path,
                q_kpts,
                r_kpts,
                matches,
                scores,
                info,
                ref_world,
            ))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored
    
    # Geometric validation
    def _geometric_validation(
        self,
        scored: list,
        K: np.ndarray,
        distCoeffs: np.ndarray,
        top_n: int,
        verbose: bool,
        ) -> Optional[dict]:
        """
        For the top candidates, run PnP and return the one with 
        the best final score.
        """
        rmse_results = []
        for i, cand in enumerate(scored[:top_n]):
            (_, _, _, pkl_path, q_kpts_c, _, matches_c, _, info, ref_world_arr) = cand
            m_idx = matches_c.detach().cpu().numpy()
            if m_idx.ndim == 1:
                m_idx = m_idx.reshape(-1, 2)

            try:
                curr_q_xy      = q_kpts_c[m_idx[:, 0]].detach().cpu().numpy()
                curr_r_llalt   = ref_world_arr[m_idx[:, 1]]
            except IndexError:
                continue

            # Vectorised UTM conversion
            pts3d, zone_v, _ = latlonalt_to_pts3d(curr_r_llalt)
            if pts3d is None:
                continue

            centroid = pts3d.mean(axis=0)
            pts3d_c  = (pts3d - centroid).astype(np.float32)

            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                objectPoints=pts3d_c,
                imagePoints=curr_q_xy.astype(np.float32),
                cameraMatrix=K,
                distCoeffs=distCoeffs,
                flags=cv2.SOLVEPNP_SQPNP,
                reprojectionError=self.pnp_reproj_error,
                iterationsCount=self.pnp_iterations,
                confidence=0.99
            )

            if success and inliers is not None and len(inliers) >= 8:
                proj, _ = cv2.projectPoints(pts3d_c, rvec, tvec, K, distCoeffs)
                proj = proj.reshape(-1, 2)
                inl  = inliers.ravel()
                err  = np.linalg.norm(proj[inl] - curr_q_xy[inl], axis=1)
                rmse = float(np.sqrt(np.mean(err ** 2)))
                confidence_score = rmse/len(inliers)**2
                rmse_results.append({
                    "rmse": rmse,
                    "inlier_count": len(inliers),
                    "confidence_score": confidence_score,
                    "candidate_data": cand,
                })

        if not rmse_results:
            return None

       # Normalise each metric across candidates so they're comparable
        rmses = np.array([r["rmse"] for r in rmse_results], dtype=float)
        inliers = np.array([r["inlier_count"] for r in rmse_results], dtype=float)
        combined = np.array([r["candidate_data"][0] for r in rmse_results], dtype=float)

        def safe_norm(arr, higher_is_better: bool) -> np.ndarray:
            """Normalise to [0, 1]. If all values equal, return 0.5 for all."""
            span = arr.max() - arr.min()
            if span < 1e-9:
                return np.full_like(arr, 0.5)
            normed = (arr - arr.min()) / span
            return normed if higher_is_better else (1.0 - normed)

        rmse_norm    = safe_norm(rmses,    higher_is_better=False)  # lower RMSE → 1
        inlier_norm  = safe_norm(inliers,  higher_is_better=True)   # more inliers → 1
        combined_norm = safe_norm(combined, higher_is_better=True)  # higher combined → 1

        # Weighted final score
        WEIGHT_RMSE     = 0.40
        WEIGHT_INLIERS  = 0.30
        WEIGHT_COMBINED = 0.30

        final_scores = (
            WEIGHT_RMSE     * rmse_norm
            + WEIGHT_INLIERS  * inlier_norm
            + WEIGHT_COMBINED * combined_norm
        )

        for j, r in enumerate(rmse_results):
            r["final_score"] = float(final_scores[j])

        rmse_results.sort(key=lambda x: x["final_score"], reverse=True)  # higher = better

        if verbose:
            print(f"\n  Ranking (higher final_score = better):")
            for r in rmse_results:
                print(f"    {Path(r['candidate_data'][3]).name}: "
                    f"final={r['final_score']:.3f} "
                    f"rmse={r['rmse']:.1f}px "
                    f"inliers={r['inlier_count']} "
                    f"combined={r['candidate_data'][0]:.2f}",
                    f"confidence={r['confidence_score']:.2f}")

        return rmse_results[0]
    
    # Match aggrefation
    def _aggregate_matches(
        self,
        candidates: list,
        best_cand_data: tuple,
        use_nearby_images: bool,
        nearby_max_images: int,
        topK: int,
        remove_outliers: bool,
        verbose: bool,
        ):
        """
        Aggregate matches from the best candidate and optionally from nearby candidates.
        Returns the final set of query keypoints, reference lat/lon/alt, reference pixel coordinates,
        sources, scores, and total match count.
        """
        (best_combined_score, best_num_matches, best_avg_score,
         best_ref_path, best_q_kpts, best_r_kpts,
         best_matches, best_scores, best_info, best_ref_world) = best_cand_data
 
        agg_q, agg_r_xy, agg_r_lll, agg_sources, agg_scores = [], [], [], [], []

        # Include best candidate matches first
        q_xy_b  = best_q_kpts[best_matches[..., 0]].detach().cpu().numpy()
        r_idx_b = best_matches[..., 1].cpu().numpy()
        r_xy_b  = best_r_kpts[best_matches[..., 1]].detach().cpu().numpy()
        r_lll_b = best_ref_world[r_idx_b]
 
        agg_q.append(q_xy_b)
        agg_r_xy.append(r_xy_b)
        agg_r_lll.append(r_lll_b)
        agg_sources.extend(["best"] * len(q_xy_b))
        agg_scores.extend(best_scores.detach().cpu().float().numpy())

        # Nearby images
        nearby_used = 0
        if use_nearby_images:
            cand_by_path = {
                pkl_path: (num_m, pkl_path, q_kpts, r_kpts, matches, scores, info, ref_world)
                for num_m, pkl_path, q_kpts, r_kpts, matches, scores, info, ref_world in candidates
            }
            
            # Look up the best candidate's database record and get its neighbours
            # directly from the pre-built index — no distance computation needed
            best_db_idx = self._db_path_to_idx.get(best_ref_path)
            db_neighbours = (
                self._get_neighbours(best_ref_path)
                if best_db_idx is not None else []
            )            
            for nb_rec in db_neighbours:
                if nearby_used >= nearby_max_images:
                    break

                nb_path = nb_rec["pkl_path"]

                # Only use this neighbour if it also matched the query
                if nb_path not in cand_by_path:
                    continue

                num_m, _, q_kpts, r_kpts, matches, scores, info, ref_world = \
                    cand_by_path[nb_path]

                if num_m < 3:
                    continue

                q_xy_n  = q_kpts[matches[..., 0]].detach().cpu().numpy()
                r_xy_n  = r_kpts[matches[..., 1]].detach().cpu().numpy()
                r_lll_n = ref_world[matches[..., 1].cpu()]

                agg_q.append(q_xy_n)
                agg_r_xy.append(r_xy_n)
                agg_r_lll.append(r_lll_n)
                agg_sources.extend([Path(nb_path).name] * len(q_xy_n))
                agg_scores.extend(scores.detach().cpu().float().numpy())
                nearby_used += 1
                if verbose:
                    nb_db_idx = self._db_path_to_idx.get(nb_path)
                    dist = "?" 
                    if nb_db_idx is not None:
                        nb_coord  = self._db_coords[nb_db_idx]
                        best_coord = self._db_coords[best_db_idx]
                        dist = haversine_distance(
                            best_coord[0], best_coord[1],
                            nb_coord[0],   nb_coord[1],
                        )
                        dist = f"{dist:.1f}m"
                    print(f"  Nearby: {Path(nb_path).name} ({dist}, {num_m} matches)")

        # Stack and filter
        all_q    = np.vstack(agg_q)
        all_r_xy = np.vstack(agg_r_xy)
        all_lll  = np.vstack(agg_r_lll)
        all_sc   = np.array(agg_scores)
        total    = len(all_q)

        # Top-K filtering
        if 0 < topK < len(all_sc):
            top_idx   = np.argsort(all_sc)[-topK:][::-1]
            all_q     = all_q[top_idx]
            all_r_xy  = all_r_xy[top_idx]
            all_lll   = all_lll[top_idx]
            final_src = [agg_sources[i] for i in top_idx]
        else:
            final_src = agg_sources

        # Optional: Remove 3D outliers from the aggregated set before PnP
        if remove_outliers:
            all_q, all_lll = filter_matches_per_reference(all_q, all_lll)
 
        return all_q, all_lll, all_r_xy, final_src, all_sc, total

    # PnP
    def _run_pnp(
        self,
        q_xy: np.ndarray,
        r_latlonalt: np.ndarray,
        K: np.ndarray,
        distCoeffs: np.ndarray,
        verbose: bool,
        ):
        """
        Run PnP on the given 2D-3D correspondences.
        Returns None if it fails or has too few inliers.
        """
        # Build UTM frame
        pts3d, zone, hemisphere = latlonalt_to_pts3d(r_latlonalt)
        if pts3d is None:
            print(f"[PnP] FAILED — latlonalt_to_pts3d returned None "
                  f"(r_latlonalt len={len(r_latlonalt) if r_latlonalt is not None else 'None'})")
            return None
        north = hemisphere == "north"

        centroid = pts3d.mean(axis=0)
        pts3d_c  = (pts3d - centroid).astype(np.float32)

        # Spread of 3D points in the XY plane (metres) — useful for degeneracy check
        if verbose: spread_xy = float(np.std(pts3d_c[:, :2]))

        # Solving PnP with RANSAC
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=pts3d_c,
            imagePoints=q_xy.astype(np.float32),
            cameraMatrix=K,
            distCoeffs=distCoeffs,
            flags=cv2.SOLVEPNP_SQPNP,
            reprojectionError=self.pnp_reproj_error,
            iterationsCount=self.pnp_iterations,
            confidence=0.99,
        )

        if not success or inliers is None:
            if verbose:
                print(f"[PnP] FAILED — solver returned success={success}, inliers={inliers} | "
                  f"pts={len(q_xy)}  3d_spread_xy={spread_xy:.1f}m  "
                  f"K=({K[0,0]:.0f},{K[1,1]:.0f},{K[0,2]:.0f},{K[1,2]:.0f})")
            return None
        if len(inliers) < 4:
            if verbose:
                print(f"[PnP] FAILED — too few inliers {len(inliers)}/4 | "
                  f"pts={len(q_xy)}  3d_spread_xy={spread_xy:.1f}m  "
                  f"K=({K[0,0]:.0f},{K[1,1]:.0f},{K[0,2]:.0f},{K[1,2]:.0f})")
            return None

        if verbose:
            print(f"[PnP] {len(inliers)}/{len(q_xy)} inliers "
                  f"({len(inliers)/len(q_xy)*100:.1f}%)  spread_xy={spread_xy:.1f}m")

        return rvec, tvec, inliers, pts3d_c, centroid, zone, north

    # Building restriction refinement
    def _building_refine(
        self,
        C_world, inl, q_xy, pts3d_pnp, rvec, R,
        centroid, K, distCoeffs, zone, north,
        lat_est, lon_est, rmse, verbose,
        ):
        sidewalk_candidates_ll = []
        try:
            walkable_gdf  = self.gsv_exploiter.osm_data.get("walkable_area")
            buildings_gs  = self.gsv_exploiter.osm_data.get("building_area")
            if walkable_gdf is None or buildings_gs is None:
                return lat_est, lon_est, C_world, rmse, sidewalk_candidates_ll
 
            from shapely.geometry import Point
            camera_pt = Point(C_world[0], C_world[1])
            containing = buildings_gs[buildings_gs.contains(camera_pt)]
 
            if containing.empty:
                return lat_est, lon_est, C_world, rmse, sidewalk_candidates_ll
 
            if verbose:
                print("Predicted location inside building — snapping to facade …")

            # Get the specific building we are inside
            building    = containing.geometry.iloc[0]
            facade_line = building.boundary
            proj_dist   = facade_line.project(camera_pt)

            # Build spatial index once for fast point-in-polygon queries
            sindex = buildings_gs.sindex

            cand_utm = []
            for l_off in np.linspace(-7.5, 7.5, 5):
                p_wall = facade_line.interpolate(proj_dist + l_off)
                p_prev = facade_line.interpolate(proj_dist + l_off - 0.1)
                dx, dy = p_wall.x - p_prev.x, p_wall.y - p_prev.y
                mag = np.hypot(dx, dy)
                if mag == 0:
                    continue
                nx, ny = dy / mag, -dx / mag
                for r_off in np.linspace(0.5, 10.0, 5):
                    p = np.array([p_wall.x + nx * r_off, p_wall.y + ny * r_off])
                    pt = Point(p)
                    if building.contains(pt):
                        p = np.array([p_wall.x - nx * r_off, p_wall.y - ny * r_off])
                        pt = Point(p)
                    # Use sindex to narrow candidates before exact contains check
                    hits = list(sindex.query(pt))
                    if not any(buildings_gs.geometry.iloc[h].contains(pt) for h in hits):
                        cand_utm.append(p)

            # Candidate scoring
            for cu in cand_utm:
                c_lat, c_lon = utm_to_latlon(cu[0], cu[1], zone, northern=bool(north))
                sidewalk_candidates_ll.append((c_lat, c_lon))
 
            if not cand_utm:
                # No road-facing facade candidate found — snap directly to nearest road point
                if hasattr(self, "_osm_road_union") and self._osm_road_union is not None:
                    from shapely.ops import nearest_points
                    _, snapped_pt = nearest_points(self._osm_road_union, camera_pt)
                    cand_utm.append(np.array([snapped_pt.x, snapped_pt.y]))
                    if verbose:
                        print("  No road-facing facade found — using nearest road point as fallback")
                else:
                    return lat_est, lon_est, C_world, rmse, sidewalk_candidates_ll
 
            pts_inl = pts3d_pnp[inl]
            img_inl = q_xy[inl]
            best_C, min_rmse = None, float("inf")
 
            for cu in cand_utm:
                test_C = np.array([cu[0], cu[1], C_world[2]])
                new_t  = -R @ (test_C - centroid).reshape(3, 1)
                proj_c, _ = cv2.projectPoints(pts_inl, rvec, new_t, K, distCoeffs)
                errs = np.linalg.norm(proj_c.reshape(-1, 2) - img_inl, axis=1)
                cand_rmse = float(np.sqrt(np.mean(errs ** 2)))
                if cand_rmse < min_rmse:
                    min_rmse, best_C = cand_rmse, test_C
 
            if best_C is not None:
                C_world  = best_C
                lat_est, lon_est = utm_to_latlon(C_world[0], C_world[1], zone, northern=bool(north))
                rmse = min_rmse
                if verbose:
                    print(f"Refinement done. RMSE={rmse:.2f}px")
 
        except Exception as e:
            if verbose:
                print(f"Warning: building refinement failed: {e}")
 
        return lat_est, lon_est, C_world, rmse, sidewalk_candidates_ll

    # Plotting
    def _plot(
        self,
        res: dict,
        query_img_path: str,
        q_xy: np.ndarray,
        r_xy_final: np.ndarray,
        all_scores: np.ndarray,
        final_sources: list,
        best_ref_path: str,
        best_info: dict,
        best_feature_data: dict,
        pts3d_pnp: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray,
        K: np.ndarray,
        distCoeffs: np.ndarray,
        inliers: np.ndarray,
        zone: int,
        topK: int,
        ):
        import matplotlib.pyplot as plt
 
        inlier_mask = np.zeros(len(q_xy), dtype=bool)
        inlier_mask[inliers.ravel()] = True
        num_inliers = inlier_mask.sum()
 
        features_folder_path = Path(self.features_folder)
        images_folder = features_folder_path.parent / "images"
 
        # 1) Feature correspondences per source image
        try:
            q_disp = load_image(query_img_path, resize = 512)
            unique_sources = sorted(set(final_sources), key=lambda x: 0 if x == "best" else 1)

            for src_name in unique_sources:
                if src_name == "best":
                    ref_pkl_path = (
                        Path(best_ref_path)
                        if src_name == "best"
                        else features_folder_path / src_name
                    )
                    ref_img_name = ref_pkl_path.stem.replace("features_", "") + ".jpg"
                    ref_path_plot = images_folder / ref_img_name
    
                    if not ref_path_plot.exists():
                        print(f"Warning: reference image not found at {ref_path_plot}")
                        continue
    
                    r_disp = load_image(str(ref_path_plot))
                    src_indices = [i for i, v in enumerate(final_sources) if v == src_name]
    
                    viz2d.plot_images([q_disp, r_disp])
                    viz2d.plot_matches(
                        q_xy[src_indices],
                        r_xy_final[src_indices],
                        color="lime" if src_name == "best" else "cyan",
                        lw=0.2,
                    )
                    label = "Best" if src_name == "best" else "Nearby"
                    viz2d.add_text(0, f"{label} reference\nMatches in TopK: {len(src_indices)}", fs=16)
                    plt.show()
 
        except Exception as e:
            print("Warning: unable to plot feature correspondences:", e)
 
        # 2) OSM features with matched keypoints
        plot_osm_with_features(best_feature_data, zone_number=zone)
 
        # 3) Inliers vs outliers on query image
        try:
            q_img_t   = load_image(query_img_path, resize = 512)   # (3, H, W) in [0, 1]
            q_img_rgb = (q_img_t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            plt.figure(figsize=(12, 8))
            plt.imshow(q_img_rgb)
            plt.scatter(q_xy[~inlier_mask, 0], q_xy[~inlier_mask, 1],
                        c="red",  s=10, label="Outliers")
            plt.scatter(q_xy[inlier_mask,  0], q_xy[inlier_mask,  1],
                        c="lime", s=15, edgecolors="black", label="Inliers")
            proj_all, _ = cv2.projectPoints(pts3d_pnp, rvec, tvec, K, distCoeffs)
            proj_all = proj_all.reshape(-1, 2)
            plt.scatter(proj_all[inlier_mask, 0], proj_all[inlier_mask, 1],
                        c="blue", marker="x", s=20, label="Projected inliers")
            plt.title(f"PnP: {num_inliers} inliers (green) vs outliers (red)")
            plt.legend()
            plt.show()
        except Exception as e:
            print("Warning: unable to plot inliers vs outliers:", e)
 
        # 4) OSM localisation map
        try:
            plot_osm_localization(gsv_info=best_info, query_result=res, zone_number=zone)
        except Exception as e:
            print("Warning: unable to plot OSM map:", e)
 
        # 5) Match score histogram
        try:
            plt.figure(figsize=(6, 4))
            plt.hist(all_scores, bins=30, alpha=0.5, color="gray",  label="All candidates")
            top_scores = (
                all_scores[np.argsort(all_scores)[-topK:][::-1]]
                if 0 < topK < len(all_scores)
                else all_scores
            )
            plt.hist(top_scores, bins=30, alpha=0.8, color="green", label="Selected TopK")
            plt.title(f"Score distribution — {len(q_xy)} selected matches")
            plt.xlabel("Confidence score")
            plt.ylabel("Frequency")
            plt.legend()
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.show()
        except Exception as e:
            print("Warning: unable to plot score histogram:", e)
