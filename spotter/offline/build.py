import argparse
import os, sys
from pyproj import Proj
from shapely import MultiLineString
from pathlib import Path
from spotter.paths import REPO_ROOT as _REPO_ROOT, DATA
from spotter.apikeys import get_api_key
from spotter.offline.osm import osm_retry

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Union
import requests
import cv2
import tqdm
import geopandas as gpd
import osmnx as ox
import pandas as pd
from shapely.geometry import Point
import torch
from PIL import Image
import json
import hashlib
import pickle

from spotter.geo import latlon_to_utm
from spotter.offline.georef import build_views, locate_features_with_mapanything, optimize_altitude_via_pnp, select_nearby_views
from spotter.geometry import save_pointcloud_ply
from spotter.viz import plot_feature_extraction_summary, plot_gsv_tile, plot_segmentation_result

base_dir = str(_REPO_ROOT)

"""
Script for exploiting Google StreetView API based
feature matching and OSM map integration.

The process includes:
- Extracting GSV images for the map tile area with GPS and metadata
- Segmenting buildings and permanent structures
- Feature extraction and OSM localization
"""
    
class GSV_exploitation:
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.osm_data = None
        self.zone_number = None
        self._netvlad = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Create cache directory structure
        os.makedirs(cache_dir, exist_ok=True)

    @property
    def api_key(self) -> str:
        """Google Cloud key (Street View Static + Geocoding); only needed by the download stage."""
        return get_api_key("GOOGLE_CLOUD_API_KEY")

    def geocode_address(self, address: str) -> Tuple[float, float]:
        """
        Convert address to coordinates using Google Geocoding API
        """
        geocode_url = "https://maps.googleapis.com/maps/api/geocode/json"
        params = {
            'address': address,
            'key': self.api_key
        }
        
        response = requests.get(geocode_url, params=params)
        if response.status_code == 200:
            data = response.json()
            if data['status'] == 'OK':
                location = data['results'][0]['geometry']['location']
                return location['lat'], location['lng']
        
        raise ValueError(f"Could not geocode address: {address}")

    def extract_osm_context(self, center_lat: float, center_lon: float, area: int = 750, verbose: bool = True):
        """
        Extract OSM context with caching based on location hash.
        If cached data exists, load it; otherwise compute, save, and return.
        """

        # Create cache directory if it doesn't exist
        cache_dir = Path(base_dir + "/data/cached_osm")
        cache_dir.mkdir(parents=True, exist_ok=True)
        initial_point = (center_lat, center_lon)

        # Generate a unique hash for the location, area, and network type
        cache_key_str = f"{round(center_lat, 3)}_{round(center_lon, 3)}_{area}_drive_ext"
        cache_hash = hashlib.md5(cache_key_str.encode()).hexdigest()
        cache_file = cache_dir / f"osm_data_{cache_hash}.pkl"

        # Check if cache exists
        if cache_file.exists():
            if verbose: print(f"Loading cached OSM data for {center_lat}, {center_lon}, area={area}...")
            with open(cache_file, 'rb') as f:
                self.osm_data = pickle.load(f)
            return self.osm_data
        
        # Compute OSM data if not cached
        if verbose: print(f"Computing OSM data for {center_lat}, {center_lon}, area={area}...")
        initial_point = (center_lat, center_lon)

        if not hasattr(self, 'zone_utm'):
            _, _, zone_number, _ = latlon_to_utm(center_lat, center_lon)
            self.zone_utm = f"+proj=utm +zone={zone_number} +ellps=WGS84 +datum=WGS84 +units=m +no_defs"

        edges, road_area, walkable_area_gdf, building_area, crossings_area = self.street_segmentation(
            initial_point, self.zone_utm, area
        )

        self.osm_data = {
            'edges': edges,
            'road_area': road_area,
            'walkable_area': walkable_area_gdf,
            'building_area': building_area,
            'crossings_area': crossings_area,
            'center_point': initial_point
        }

        # Save to cache
        with open(cache_file, 'wb') as f:
            pickle.dump(self.osm_data, f)
        if verbose: print(f"Saved OSM data to cache: {cache_file.name}")

        return self.osm_data

    def street_segmentation(self, initial_point, zone, area=750):
        """
        Adrià's existing street_segmentation function integrated.

        Simpler than geo.street_segmentation (more optimal)
        """
        _gsv_filter = ('["highway"~"motorway|trunk|primary|secondary|tertiary|'
                       'unclassified|residential|service|living_street|road"]')
        G = osm_retry(ox.graph_from_point, (initial_point[0], initial_point[1]), dist=area,
                      network_type='drive', custom_filter=_gsv_filter)
        edges = ox.graph_to_gdfs(G, nodes=False, edges=True)
        edges = edges.to_crs(zone)
        
        edges['lanes'] = pd.to_numeric(edges['lanes'], errors='coerce').fillna(1)
        edges['buffer_size'] = edges['lanes'] * 3.5
        road_buffer = edges.geometry.buffer(edges['buffer_size'])
        road_area = gpd.GeoSeries(road_buffer, crs=edges.crs)
        
        buildings = osm_retry(ox.features_from_point, initial_point, tags={"building": True}, dist=area)
        buildings = buildings.to_crs(zone)
        # Morphological closing fills enclosed courtyards, then road buffer is
        # subtracted back to restore any narrow streets/pedestrian roads that
        # were absorbed — only truly enclosed non-road voids remain filled.
        closing_r = 15.0  # metres — tune to typical courtyard opening width
        building_union = buildings.geometry.union_all()
        building_filled = building_union.buffer(closing_r).buffer(-closing_r)
        building_filled = building_filled.difference(road_buffer.union_all())
        building_area = gpd.GeoSeries(building_filled, crs=edges.crs)
        convex_hull = buildings.geometry.union_all().convex_hull
        total_area = gpd.GeoSeries([convex_hull], crs=buildings.crs)
        
        crossings = osm_retry(ox.features_from_point, initial_point, tags={"highway": "crossing"}, dist=area)
        crossings = crossings.to_crs(zone)
        crossings = gpd.sjoin(crossings, edges[['geometry', 'buffer_size']], how='left', predicate='intersects')
        crossings['buffer_size'] = crossings['buffer_size'].fillna(5)
        crossings_buffer = crossings.geometry.buffer(crossings['buffer_size']*1.4)
        crossings_area = gpd.GeoSeries(crossings_buffer.union_all(), crs=edges.crs)
        
        walkable_area = total_area.difference(building_area)
        unified_road = gpd.GeoSeries(road_buffer.union_all(), crs=edges.crs)
        walkable_area = walkable_area.difference(unified_road)
        walkable_area_gdf = gpd.GeoDataFrame(geometry=walkable_area, crs=edges.crs)
        
        return edges, road_area, walkable_area_gdf, building_area, crossings_area

    # Strategic GSV Coordinate Generation and Image Retrieval
    def is_intersection(self, point_lat: float, point_lon: float, edges_gdf, threshold: float = 20.0) -> bool:
        """
        Exhaustive intersection detection - only returns True for actual crossroads.
        
        A point is considered an intersection if:
        1. It's very close to multiple distinct road segments (3+), AND
        2. Those roads have significantly different directions (not just a curve), AND
        3. The point is near the actual junction of those roads (not just near parallel roads)
        
        Args:
            point_lat: Latitude of the sampling point
            point_lon: Longitude of the sampling point
            edges_gdf: GeoDataFrame with all road edges
            threshold: Distance threshold in meters (increased to 20m for better detection)
            
        Returns:
            True only if point is at a real intersection
        """
        # Convert point to UTM
        point_wgs84 = Point(point_lon, point_lat)
        point_gdf = gpd.GeoDataFrame(geometry=[point_wgs84], crs='EPSG:4326').to_crs(self.zone_utm)
        point_utm = point_gdf.geometry.iloc[0]
        
        # Find edges within threshold and calculate their properties
        nearby_edges = []
        
        for _, edge in edges_gdf.iterrows():
            distance = edge.geometry.distance(point_utm)
            
            if distance <= threshold:
                # Get road direction at the closest point on this edge
                closest_point_on_edge = edge.geometry.interpolate(edge.geometry.project(point_utm))
                
                # Get local direction at this point (use 20m segment)
                dist_on_line = edge.geometry.project(closest_point_on_edge)
                segment_len = 20
                
                p1 = edge.geometry.interpolate(max(0, dist_on_line - segment_len))
                p2 = edge.geometry.interpolate(min(edge.geometry.length, dist_on_line + segment_len))
                
                dx = p2.x - p1.x
                dy = p2.y - p1.y
                
                # Skip very short segments
                if abs(dx) < 0.1 and abs(dy) < 0.1:
                    continue
                
                azimuth = np.degrees(np.arctan2(dx, dy)) % 360
                
                nearby_edges.append({
                    'distance': distance,
                    'azimuth': azimuth,
                    'geometry': edge.geometry,
                    'closest_point': closest_point_on_edge
                })
        
        # Need at least 3 edges to be an intersection
        if len(nearby_edges) < 3:
            return False
        
        # Sort by distance to prioritize closest roads
        nearby_edges.sort(key=lambda x: x['distance'])
        
        # Take only the 4 closest edges (for crossroad analysis)
        nearby_edges = nearby_edges[:4]
        
        # Check if these roads have truly different directions
        # Group roads by similar direction (within 20 degrees)
        direction_groups = []
        
        for edge in nearby_edges:
            azimuth = edge['azimuth']
            
            # Check if this azimuth is similar to any existing group
            added_to_group = False
            for group in direction_groups:
                # Check angle difference (considering 360° wraparound)
                for group_azimuth in group:
                    angle_diff = abs(azimuth - group_azimuth)
                    angle_diff = min(angle_diff, 360 - angle_diff)
                    
                    if angle_diff < 20:  # Similar direction (within 20°)
                        group.append(azimuth)
                        added_to_group = True
                        break
                
                if added_to_group:
                    break
            
            if not added_to_group:
                direction_groups.append([azimuth])
        
        # For a true intersection, we need at least 3 distinct direction groups
        num_distinct_directions = len(direction_groups)
        
        if num_distinct_directions < 3:
            return False
        
        # Additional check: verify the point is actually AT the junction, not just nearby
        # Calculate if the point is within the "junction zone" (where roads actually meet)
        # This is done by checking if the point is close to where multiple roads intersect each other
        
        # For each pair of nearby roads, check if they actually intersect near our point
        from itertools import combinations
        
        intersection_found = False
        for edge1, edge2 in combinations(nearby_edges[:3], 2):  # Check closest 3 edges
            # Check if these two roads intersect
            intersection = edge1['geometry'].intersection(edge2['geometry'])
            
            if not intersection.is_empty:
                # Check if intersection point is close to our sampling point
                if intersection.geom_type == 'Point':
                    dist_to_intersection = point_utm.distance(intersection)
                    if dist_to_intersection < threshold:
                        intersection_found = True
                        break
                elif intersection.geom_type == 'MultiPoint':
                    for pt in intersection.geoms:
                        dist_to_intersection = point_utm.distance(pt)
                        if dist_to_intersection < threshold:
                            intersection_found = True
                            break
        
        # Must have distinct directions AND be near actual road intersection
        return num_distinct_directions >= 3 and intersection_found

    def get_sidewalk_headings(self, point_lat: float, point_lon: float, edge_geometry, 
                            edges_gdf=None, force_all_headings: bool = False) -> List[int]:
        """
        Calculate optimal headings based on location type.
        - At intersections: Returns all 8 headings (360° coverage)
        - On regular roads: Returns 4 headings (perpendicular + diagonal)
        
        Args:
            point_lat: Latitude of the sampling point
            point_lon: Longitude of the sampling point  
            edge_geometry: LineString geometry of the road edge in UTM
            edges_gdf: GeoDataFrame with all edges (for intersection detection)
            force_all_headings: If True, returns all 8 headings regardless of location
            
        Returns:
            List of headings (4 or 8 depending on location)
        """
        # All available headings
        all_headings = [0, 45, 90, 135, 180, 225, 270, 315]
        
        # Check if this is an intersection
        at_intersection = False
        if edges_gdf is not None:
            at_intersection = self.is_intersection(point_lat, point_lon, edges_gdf)
        
        # At intersections, capture all 8 directions for complete coverage
        if at_intersection or force_all_headings:
            return all_headings
        
        # For regular road segments, use optimized 4 headings
        # Convert point to UTM
        point_wgs84 = Point(point_lon, point_lat)
        point_gdf = gpd.GeoDataFrame(geometry=[point_wgs84], crs='EPSG:4326').to_crs(self.zone_utm)
        point_utm = point_gdf.geometry.iloc[0]
        
        # Find the closest point on the road edge to our sampling point
        closest_point_on_line = edge_geometry.interpolate(edge_geometry.project(point_utm))
        
        # Get a small segment around this point to determine road direction
        distance_on_line = edge_geometry.project(closest_point_on_line)
        segment_length = 10  # meters
        
        # Get two points on the line to determine direction
        point1 = edge_geometry.interpolate(max(0, distance_on_line - segment_length))
        point2 = edge_geometry.interpolate(min(edge_geometry.length, distance_on_line + segment_length))
        
        # Calculate road direction (azimuth) in degrees from North
        dx = point2.x - point1.x
        dy = point2.y - point1.y
        road_azimuth = np.degrees(np.arctan2(dx, dy)) % 360
        
        # Generate 4 headings:
        # - 2 perpendicular (90° from road)
        # - 2 diagonal (45° from perpendicular = 135° from road)
        heading_perp_left = (road_azimuth + 90) % 360
        heading_perp_right = (road_azimuth - 90) % 360
        heading_diag_1 = (road_azimuth + 135) % 360  # 45° from perpendicular
        heading_diag_2 = (road_azimuth - 135) % 360  # 45° from perpendicular
        
        def round_to_nearest_45(angle):
            """Round angle to nearest 45° increment."""
            return min(all_headings, key=lambda x: min(abs(angle - x), abs(angle - x + 360), abs(angle - x - 360)))
        
        sidewalk_headings = [
            round_to_nearest_45(heading_perp_left),
            round_to_nearest_45(heading_perp_right),
            round_to_nearest_45(heading_diag_1),
            round_to_nearest_45(heading_diag_2)
        ]
        
        # Remove duplicates while preserving order
        seen = set()
        unique_headings = []
        for h in sidewalk_headings:
            if h not in seen:
                seen.add(h)
                unique_headings.append(h)
        
        return unique_headings


    def get_strategic_gsv_coordinates(self, center_lat: float, center_lon: float,
                                    radius_km: float = 0.3, intervals_m: float = 30) -> List[Tuple[float, float]]:
        """
        Generate strategic coordinates for GSV capture based on OSM road network. 
        Given a center point (lat, lon) and a radius in kilometers, this function
        samples points along the road edges within the specified radius.

        Now returns coordinates with their optimal headings:
        - 8 headings at intersections (full coverage)
        - 4 headings on regular roads (perpendicular to road)

        Returns:
            List of tuples: (lat, lon, [headings], edge_geometry)
        """
        if self.osm_data is None:
            self.extract_osm_context(center_lat, center_lon)
        
        # Create center point for distance filtering
        center_point = gpd.GeoSeries([Point(center_lon, center_lat)], crs='EPSG:4326').to_crs(self.zone_utm)
        center_geom = center_point.iloc[0]
        radius_m = radius_km * 1000

        # Sample points along road edges for better coverage
        edges = self.osm_data['edges']
        coordinates = []
        
        # Sample points along each road edge
        for _, edge in tqdm.tqdm(edges.iterrows(), total=len(edges)):
            line = edge.geometry
            # Sample points along the line at "intervals_m" intervals
            num_points = max(2, int(line.length / intervals_m))
            
            for i in range(num_points):
                point = line.interpolate(i / num_points, normalized=True)
                
                # Check if point is within the specified radius
                distance = center_geom.distance(point)
                if distance <= radius_m:
                    point_latlon = gpd.GeoSeries([point], crs=edges.crs).to_crs('EPSG:4326')
                    lat, lon = point_latlon.iloc[0].y, point_latlon.iloc[0].x

                    # Calculate optimal headings for this point (4 or 8 depending on location)
                    optimal_headings = self.get_sidewalk_headings(lat, lon, line, edges, force_all_headings=False)
                    
                    coordinates.append((lat, lon, optimal_headings, line))
            
        return coordinates
    
    def street_view_retrieval(self, coordinates: List[Tuple[float, float]],
                             output_dir: str, size: str = '640x640',
                             pitch: str = '0', fov: str = '90',
                             expected_total: int = 0) -> List[Dict]:
        """
        Street view image retrieval with metadata. Now uses optimized headings that only
        point towards sidewalks (perpendicular to road direction).

        It also check if the images have already been downloaded before.This may save some money!
        """
        # Load existing metadata if it exists
        metadata_filepath = os.path.join(Path(output_dir).parent, "metadata/metadata.json")
        existing_metadata = []
        if os.path.exists(metadata_filepath):
            try:
                with open(metadata_filepath, 'r') as f:
                    existing_metadata = json.load(f)
                print(f"📂 Loaded {len(existing_metadata)} existing metadata entries")
            except json.JSONDecodeError:
                print("⚠️  Warning: metadata.json is corrupted, starting fresh")
                existing_metadata = []
        else:
            os.makedirs(os.path.dirname(metadata_filepath), exist_ok=True)
            print("📂 No existing metadata file found, starting fresh")

        # Load query cache: (lat, lon, heading) → API response dict (or None if no panorama)
        # Avoids re-calling the metadata API for already-queried coordinates on re-runs.
        query_cache_file = os.path.join(Path(output_dir).parent, "metadata", "query_cache.pkl")
        query_cache = {}
        if os.path.exists(query_cache_file):
            with open(query_cache_file, 'rb') as f:
                query_cache = pickle.load(f)
            print(f"📂 Loaded {len(query_cache):,} cached API responses — will skip metadata calls for these")

        # Build lookup from metadata entries that exist on disk
        existing_files_dict = {}
        for metadata in existing_metadata:
            if os.path.exists(metadata['filepath']):
                filename = os.path.basename(metadata['filepath'])
                existing_files_dict[filename] = metadata

        # Scan output directory for files downloaded in a previous run that ended
        # before metadata.json was written. Reconstruct metadata from the filename
        # pattern: image_{lat}_{lon}_{heading}_{date}.jpg
        reconstructed_entries = []
        if os.path.isdir(output_dir):
            for fname in os.listdir(output_dir):
                if not fname.endswith('.jpg') or fname in existing_files_dict:
                    continue
                try:
                    stem = fname[len("image_"):-len(".jpg")]
                    tokens = stem.split("_")
                    # tokens: [lat_integer, lat_decimal, lon_integer, lon_decimal, heading, date]
                    # date is last token (YYYY-MM), heading is second-to-last (integer)
                    date = tokens[-1]
                    heading = int(tokens[-2])
                    lat = float(tokens[0])
                    lon = float("_".join(tokens[1:-2]))  # handles negative lon like -122.xxx
                    rec = {
                        'filepath': os.path.join(output_dir, fname),
                        'lat': lat, 'lon': lon,
                        'heading': heading, 'pitch': float(pitch),
                        'fov': float(fov), 'date': date,
                        'pano_id': '', 'size': size,
                    }
                    existing_files_dict[fname] = rec
                    reconstructed_entries.append(rec)
                except Exception:
                    existing_files_dict[fname] = {'filepath': os.path.join(output_dir, fname)}

        if reconstructed_entries:
            print(f"📂 Reconstructed metadata for {len(reconstructed_entries)} images found on disk without metadata")

        print(f"📊 Found {len(existing_files_dict)} existing images on disk")

        skipped_count = 0
        downloaded_count = 0
        meta_ok_count = 0
        meta_fail_count = 0
        image_metadata = []  # Will contain ALL metadata (existing + new)

        # Start with existing metadata, then add reconstructed entries
        image_metadata.extend(existing_metadata)
        image_metadata.extend(reconstructed_entries)
        
        for _, (lat, lon, headings, _) in tqdm.tqdm(enumerate(coordinates), total=len(coordinates),
                                                    desc="Extracting GSV images"):
            # Only use the optimized headings that point to sidewalks
            for heading in headings:

                base_url = 'https://maps.googleapis.com/maps/api/streetview'
                params = {
                    'size': size,
                    'location': f'{lat},{lon}',
                    'heading': str(heading),
                    'pitch': pitch,
                    'fov': fov,
                    'key': self.api_key,
                    'return_error_code': 'true'
                }
                
                # Resolve actual panorama coordinates — use cache to avoid redundant API calls
                cache_key = (round(lat, 7), round(lon, 7), heading)
                if cache_key in query_cache:
                    cached = query_cache[cache_key]
                    if cached is None:  # Previously returned no panorama at this location
                        continue
                    actual_lat = cached['actual_lat']
                    actual_lon = cached['actual_lon']
                    date       = cached['date']
                    pano_id    = cached['pano_id']
                else:
                    metadata_response = requests.get(base_url + '/metadata', params=params)
                    if metadata_response.status_code != 200:
                        query_cache[cache_key] = None
                        meta_fail_count += 1
                        if meta_fail_count == 1:
                            print(f"\n[DEBUG] First metadata HTTP error: {metadata_response.status_code} — {metadata_response.text[:200]}")
                        continue
                    metadata = metadata_response.json()
                    if metadata.get('status') != 'OK':
                        query_cache[cache_key] = None
                        meta_fail_count += 1
                        if meta_fail_count == 1:
                            print(f"\n[DEBUG] First metadata non-OK: status={metadata.get('status')!r} full={metadata}")
                        continue
                    meta_ok_count += 1
                    actual_lat = metadata['location']['lat']
                    actual_lon = metadata['location']['lng']
                    date       = metadata.get('date', 'unknown')
                    pano_id    = metadata.get('pano_id', '')
                    query_cache[cache_key] = {
                        'actual_lat': actual_lat, 'actual_lon': actual_lon,
                        'date': date, 'pano_id': pano_id,
                    }

                filename = f'image_{actual_lat}_{actual_lon}_{heading}_{date}.jpg'
                filepath = os.path.join(output_dir, filename)

                image_data = {
                    'filepath': filepath,
                    'lat': actual_lat,
                    'lon': actual_lon,
                    'heading': heading,
                    'pitch': float(pitch),
                    'fov': float(fov),
                    'date': date,
                    'pano_id': pano_id,
                    'size': size
                }

                # Check if file already exists
                if filename in existing_files_dict:
                    skipped_count += 1
                    # Ensure it's in metadata even if this run didn't download it
                    if not any(m.get('filepath') == filepath for m in image_metadata):
                        image_metadata.append(image_data)
                        with open(metadata_filepath, 'w') as f:
                            json.dump(image_metadata, f, indent=2)
                    continue

                # File doesn't exist, download it
                image_response = requests.get(base_url, params=params)
                if image_response.status_code == 200:
                    with open(filepath, 'wb') as file:
                        file.write(image_response.content)

                    image_metadata.append(image_data)
                    existing_files_dict[filename] = image_data
                    downloaded_count += 1
                    # Flush metadata after every successful download
                    with open(metadata_filepath, 'w') as f:
                        json.dump(image_metadata, f, indent=2)
                else:
                    print(f"Failed to download image for coordinates ({lat}, {lon}) with heading {heading}. "
                        f"Status code: {image_response.status_code}")

        # Final flush (catches any edge cases)
        with open(metadata_filepath, 'w') as f:
            json.dump(image_metadata, f, indent=2)

        # Persist query cache so future re-runs skip metadata API calls
        with open(query_cache_file, 'wb') as f:
            pickle.dump(query_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        files_on_disk = len([f for f in os.listdir(output_dir) if f.endswith('.jpg')])
        coverage = f"{files_on_disk}/{expected_total}" if expected_total else str(files_on_disk)
        pct = f" ({100*files_on_disk/expected_total:.1f}%)" if expected_total else ""
        print(f"\n📊 Summary:")
        print(f"   Metadata OK / no-panorama: {meta_ok_count} / {meta_fail_count}")
        print(f"   Downloaded: {downloaded_count} new images")
        print(f"   Skipped: {skipped_count} existing images")
        print(f"   Images on disk: {coverage}{pct}")
        print(f"   Total in metadata.json: {len(image_metadata)}")
        print(f"   Saved to: {metadata_filepath}")

        return image_metadata
    
    def get_street_view_images(self, prior_address: tuple, radius_km: float = 0.3,
                               gt_positions=None) -> Dict:
        """
        MAIN FUNCTION

        Given a center (lat, lon), compute the coordinates of the roads using OSM inside
        a defined radius, and retrieve the GSV images and metadata.

        gt_positions: optional list of (lat, lon) tuples drawn on the tile plot as a
                      GT trajectory (e.g. from an Argoverse sequence).
        """

        # Geocode address
        center_lat, center_lon = prior_address
        self.prior_address = prior_address
        _, _, self.zone_number, _ = latlon_to_utm(self.prior_address[0], self.prior_address[1])
        self.zone_utm = f"+proj=utm +zone={self.zone_number} +ellps=WGS84 +datum=WGS84 +units=m +no_defs"
        print(f"Center coordinates: {center_lat}, {center_lon}")
        
        # Extract OSM context
        print("Extracting OSM context...")
        self.extract_osm_context(center_lat, center_lon, area= radius_km * 1500)
        
        # Get strategic coordinates for GSV with optimized headings
        print("Generating strategic coordinates with optimized headings...")
        coordinates = self.get_strategic_gsv_coordinates(center_lat, center_lon, radius_km, intervals_m=15)
        
        # Calculate total number of images and statistics
        total_num = sum(len(headings) for _, _, headings, _ in coordinates)
        intersection_points = sum(1 for _, _, headings, _ in coordinates if len(headings) == 8)
        regular_points = len(coordinates) - intersection_points
        
        print(f"\n📍 Generated {len(coordinates)} locations:")
        print(f"   - {intersection_points} at intersections (8 headings each)")
        print(f"   - {regular_points} on regular roads (4 headings each)")
        print(f"   - Total images: {total_num}")
            
        # Plot the strategic coordinates for GSV
        plot_gsv_tile(center_lat, center_lon, [(lat, lon) for lat, lon, _, _ in coordinates],
                      self.osm_data, radius_km, gt_positions=gt_positions)

        confirmation = input(f"ATENTION: {total_num} images are going to be downloaded."+
                             f" This will cost about {total_num*0.007:.0f}€!\nAre you sure you want to continue? (y/n)")
        if confirmation in ["y", "Y"]:
            # Extract GSV images
            image_output_dir = os.path.join(self.cache_dir, 'images')
            os.makedirs(image_output_dir, exist_ok=True)
            image_metadata = self.street_view_retrieval(coordinates, image_output_dir,
                                                        expected_total=total_num)
        
        else:
            print("Extraction cancelled!")
            return
        
        print(f"Processing complete!")

        return image_metadata

    # Building Segmentation with LangSAM
    def get_building_segmentation(self, model_seg: str = "LangSAM", plot_results: bool = False, 
                             skip_existing: bool = True):
        """        
        Building segmentation using LangSAM.
        NOTE: LangSAM performs better and faster than FastSAM!
        
        Args:
            - model_seg: The segmentation model to use, currently only "LangSAM" is supported
            - plot_results: Whether to plot segmentation results for visualization
            - skip_existing: If True, skip images that already have masks (default: True)

        """
        if model_seg == "LangSAM":
            from lang_sam import LangSAM
            # Load the model
            self.langsam = LangSAM(sam_type="sam2.1_hiera_large")
        else:
            raise TypeError("Error! Wrong segmentation model.")

        # Load the image metadata
        metadata_file_path = os.path.join(self.cache_dir, "metadata", "metadata.json")
        with open(metadata_file_path, 'r') as f:
            image_metadata = json.load(f) 
        
        # Create output directories
        masks_dir = os.path.join(self.cache_dir, "building_masks")
        os.makedirs(masks_dir, exist_ok=True)
        
        if plot_results:
            plots_dir = os.path.join(self.cache_dir, "segmentation_plots")
            os.makedirs(plots_dir, exist_ok=True)
        
        # Check for existing masks if skip_existing is enabled
        existing_masks = set()
        if skip_existing:
            # Get all existing mask files
            if os.path.exists(masks_dir):
                existing_masks = {f for f in os.listdir(masks_dir) if f.endswith('.npy')}
                print(f"📂 Found {len(existing_masks)} existing masks")
        
        successful_segmentations = 0
        failed_segmentations = 0
        skipped_segmentations = 0
        
        print(f"Processing {len(image_metadata)} images for building segmentation...")
        
        for idx, metadata in tqdm.tqdm(enumerate(image_metadata), total=len(image_metadata), 
                                desc="Segmentation on buildings"):
            try:
                # Load the image
                image_path = metadata['filepath']
                if not os.path.exists(image_path):
                    print(f"Warning: Image not found at {image_path}")
                    failed_segmentations += 1
                    continue
                
                # Generate mask filename
                image_filename = os.path.basename(image_path)
                mask_filename = f"mask_{image_filename.replace('.jpg', '.npy')}"
                mask_path = os.path.join(masks_dir, mask_filename)
                
                # Check if mask already exists
                if skip_existing and mask_filename in existing_masks:
                    # Verify the file is readable
                    if os.path.exists(mask_path):
                        try:
                            # Quick check that the file is valid
                            np.load(mask_path)
                            skipped_segmentations += 1
                            continue
                        except:
                            # File exists but is corrupted, re-process
                            print(f"⚠️  Corrupted mask found for {image_filename}, re-processing...")
                
                # Read image
                image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
                
                # Load the image into PIL format
                image_pil = Image.fromarray(image)
                
                if image_pil is None:
                    print(f"Warning: Could not read image {image_path}")
                    failed_segmentations += 1
                    continue
                
                with torch.no_grad():
                    building_results = self.langsam.predict(
                    [image_pil],
                    ["building"])[0]

                    vegetation_results = self.langsam.predict(
                    [image_pil],
                    ["vegetation"],
                    text_threshold=0.9
                    )[0]

                    car_results = self.langsam.predict(
                    [image_pil],
                    ["car"],
                    text_threshold=0.9
                    )[0]

                    person_results = self.langsam.predict(
                    [image_pil],
                    ["person"],
                    text_threshold=0.9
                    )[0]

                    trees_results = self.langsam.predict(
                    [image_pil],
                    ["tree"],
                    text_threshold=0.9
                    )[0]

                b_mask = np.any(building_results["masks"], axis=0)
                v_mask = np.any(vegetation_results["masks"], axis=0)
                c_mask = np.any(car_results["masks"], axis=0)
                p_mask = np.any(person_results["masks"], axis=0)
                t_mask = np.any(trees_results["masks"], axis=0)

                # Combine masks: building minus vegetation and trees
                mask = b_mask & ~ (v_mask | c_mask | p_mask | t_mask)
                
                # Save mask
                np.save(mask_path, mask)  # Saved as boolean array
                existing_masks.add(mask_filename)  # Track for this session
                
                successful_segmentations += 1
                
                # Plot results if requested (every 100 images)
                if plot_results and (idx % 100 == 0):
                    plot_segmentation_result(image, mask, metadata, model_seg, plots_dir)
        
            except Exception as e:
                print(f"Error processing {metadata.get('filepath', 'unknown')}: {str(e)}")
                failed_segmentations += 1
                continue
        
        # Print summary
        print(f"\n📊 Building Segmentation Summary:")
        print(f"   Total images: {len(image_metadata)}")
        print(f"   Successful segmentations: {successful_segmentations}")
        if skip_existing:
            print(f"   Skipped (already exist): {skipped_segmentations}")
        print(f"   Failed segmentations: {failed_segmentations}")
        
        total_processed = successful_segmentations + skipped_segmentations
        if total_processed > 0:
            print(f"   Success rate: {(total_processed/len(image_metadata)*100):.2f}%")
        
        print(f"\n📁 Output:")
        print(f"   Masks saved to: {masks_dir}")
        
        if plot_results:
            print(f"   Plots saved to: {plots_dir}")

        # Release LangSAM: the next stage (MapAnything + SuperPoint + NetVLAD) needs the GPU memory.
        self.langsam = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        return

    def apply_mask_to_image(self, image: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
        """
        Apply mask to image by setting non-mask regions to zero
        
        Args:
            image: torch tensor of shape (C, H, W) or (H, W)
            mask: numpy boolean array of shape (H, W)
        
        Returns:
            masked_image: torch tensor with same shape as input
        """
        # Convert mask to torch tensor
        mask_tensor = torch.from_numpy(mask).float()
        
        # Ensure image is on CPU for masking operation
        device = image.device
        image_cpu = image.cpu()
        
        if image_cpu.dim() == 3:  # Color image (C, H, W)
            # Expand mask to match image channels
            mask_expanded = mask_tensor.unsqueeze(0).expand_as(image_cpu)
            masked_image = image_cpu * mask_expanded
        else:  # Grayscale image (H, W)
            masked_image = image_cpu * mask_tensor
        
        return masked_image.to(device)
    
    # Feature Extraction and Post-processing
    def align_features_to_osm_facades(
        self,
        feature_data: dict,
        max_translation_m: float = 25.0,
        angle_tolerance_deg: float = 30.0,
        verbose: bool = True,
        debug_plot: bool = True,
        ):
        """
        Helper function to align extracted features to OSM building facades using ray–facade intersection.
        This is a post-processing step to correct any misalignments in the feature extraction.
        NOT USED IN THE CURRENT PIPELINE, but can be called after feature extraction if needed."""

        features = feature_data.get("features_3d", [])
        osm_buildings = self.osm_data.get("building_area")
        image_info = feature_data.get("image_info", {})

        if not features or osm_buildings is None or osm_buildings.empty:
            return feature_data

        proj_utm = Proj(self.zone_utm)

        # 1. Camera position + view vector 
        cam_x, cam_y = proj_utm(float(image_info["lon"]), float(image_info["lat"]))
        cam_pos = np.array([cam_x, cam_y])

        cam_heading = float(image_info.get("heading", 0.0))
        heading_rad = np.radians(90.0 - cam_heading)
        v_view = np.array([np.cos(heading_rad), np.sin(heading_rad)])
        v_view /= np.linalg.norm(v_view)

        # 2. Feature points (UTM)
        pts = []
        for f in features:
            wc = f.get("world_coords", f.get("latlonalt", {}))
            pts.append(proj_utm(wc["lon"], wc["lat"]))
        pts = np.asarray(pts)

        centroid = pts.mean(axis=0)

        # PCA to get observed wall direction
        _, _, Vt = np.linalg.svd(pts - centroid, full_matrices=False)
        v_pca = Vt[0]

        # 3. Extract candidate facade segments (parallel only)
        buildings_utm = osm_buildings.to_crs(self.zone_utm)
        facade_segments = []

        for geom in buildings_utm.geometry:
            if geom.is_empty:
                continue

            boundary = geom.boundary
            lines = boundary.geoms if isinstance(boundary, MultiLineString) else [boundary]

            for line in lines:
                coords = np.asarray(line.coords)
                for i in range(len(coords) - 1):
                    p1, p2 = coords[i], coords[i + 1]
                    seg_vec = p2 - p1
                    seg_len = np.linalg.norm(seg_vec)
                    if seg_len < 0.3:
                        continue

                    seg_unit = seg_vec / seg_len

                    # parallel to observed facade
                    dot = abs(np.dot(seg_unit, v_pca))
                    angle = np.degrees(np.arccos(np.clip(dot, 0, 1)))
                    if angle > angle_tolerance_deg:
                        continue

                    facade_segments.append((p1, p2, seg_unit))

        if not facade_segments:
            if verbose:
                print("❌ No parallel facades found.")
            return feature_data

        # 4. PER-POINT RAY → FACADE INTERSECTION (FIXED)
        snapped_pts = []
        moved = 0

        for f in features:
            wc = f.get("world_coords", f.get("latlonalt", {}))
            f_pos = np.array(proj_utm(wc["lon"], wc["lat"]))

            # 🔑 per-point ray direction
            v_ray = f_pos - cam_pos
            ray_len = np.linalg.norm(v_ray)
            if ray_len < 1e-3:
                snapped_pts.append(f_pos)
                continue
            v_ray /= ray_len

            best_t = np.inf
            best_hit = None

            for p1, p2, seg_unit in facade_segments:
                n = np.array([-seg_unit[1], seg_unit[0]])

                denom = np.dot(v_ray, n)
                if abs(denom) < 1e-6:
                    continue  # ray parallel to facade

                t = np.dot(p1 - cam_pos, n) / denom
                if t <= 0:
                    continue  # behind camera

                hit = cam_pos + t * v_ray

                # check hit lies on segment
                s = np.dot(hit - p1, seg_unit)
                if s < 0 or s > np.linalg.norm(p2 - p1):
                    continue

                # optional sanity limit
                if np.linalg.norm(hit - f_pos) > max_translation_m:
                    continue

                if t < best_t:
                    best_t = t
                    best_hit = hit

            if best_hit is not None:
                lon, lat = proj_utm(best_hit[0], best_hit[1], inverse=True)
                wc["lon"], wc["lat"] = float(lon), float(lat)
                snapped_pts.append(best_hit)
                moved += 1
            else:
                snapped_pts.append(f_pos)

        if verbose:
            print(f"✅ Snapped {moved}/{len(features)} features using ray–facade intersection.")

        # 5. DEBUG VISUALIZATION
        if debug_plot:
            _fig, ax = plt.subplots(figsize=(10, 10))

            # original points
            ax.scatter(pts[:, 0], pts[:, 1], c="blue", label="Original")

            # snapped points
            snapped = np.asarray(snapped_pts)
            ax.scatter(snapped[:, 0], snapped[:, 1], c="red", label="Snapped")

            # camera
            ax.scatter(cam_pos[0], cam_pos[1], c="purple", s=80, label="Camera")
            ax.arrow(
                cam_pos[0],
                cam_pos[1],
                v_view[0] * 15,
                v_view[1] * 15,
                color="purple",
                width=0.4,
            )

            # facades
            for p1, p2, _ in facade_segments:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "k", lw=2)

            # rays
            for pt in snapped:
                ax.plot(
                    [cam_pos[0], pt[0]],
                    [cam_pos[1], pt[1]],
                    "--",
                    color="gray",
                    alpha=0.5,
                )

            ax.set_aspect("equal")
            ax.legend()
            ax.set_title("Ray–facade snapping (correct disambiguation)")
            plt.show()

        return feature_data

    def feature_extraction_and_location(self,
        prior_location: tuple = None,
        radius_m: float = 50.0,
        plot_features: bool = False,
        skip_existing: bool = True,
        align_facades: bool = False,
        optimize_altitude: bool = False,
        only_index: Union[int, str] = None,
        use_netvlad: bool = True,
        ) -> List[Dict]:
        """
        MAIN FUNCTION

        Feature extraction using SuperPoint on the precomputed GSV images. These features
        are then located (lat, lon, alt) and saved with their metadata.

        Cluster images into scenes (~30m radius)

        For each scene:
        → MapAnything(multi-view)  ← ONCE
        → build shared point cloud + camera poses

        For each image in scene:
            → SuperPoint features
            → project into shared 3D scene
            → (optional) snap feature lat/lon to nearest OSM building facade
            → (optional) optimize altitude via PnP telescopic search

        """
        
        from lightglue import SuperPoint
        from lightglue.utils import load_image
        from mapanything.models import MapAnything

        # Load the models
        self.mapanything = MapAnything.from_pretrained("facebook/map-anything").to(self.device)
        self.extractor = SuperPoint(max_num_keypoints=10000, detection_threshold=0.05).eval().to(self.device)
        if self.device == "cuda":
            self.mapanything = torch.compile(self.mapanything, mode="reduce-overhead")

        # Optional NetVLAD global descriptor
        if use_netvlad and self._netvlad is None:
            from spotter.netvlad import NetVLADExtractor
            self._netvlad = NetVLADExtractor(device=self.device)

        # Paths — post-processing options write to features_opt/ to preserve originals
        _post_process = align_facades or optimize_altitude
        images_dir    = os.path.join(self.cache_dir, "images")
        metadata_path = os.path.join(self.cache_dir, "metadata/metadata.json")
        features_dir  = os.path.join(self.cache_dir, "features_opt" if _post_process else "features")
        masks_dir     = os.path.join(self.cache_dir, "building_masks")
        viz_dir       = os.path.join(self.cache_dir, "visualizations")
        os.makedirs(features_dir, exist_ok=True)
        os.makedirs(viz_dir, exist_ok=True)

        # Load metadata
        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        except FileNotFoundError:
            print(f"Metadata file not found at {metadata_path}")
            return

        # Fix stale filepaths: if the stored path no longer exists, rebuild it
        # from images_dir + basename (handles data moves / rename from old dirs).
        for item in metadata:
            if not os.path.exists(item.get("filepath", "")):
                item["filepath"] = os.path.join(
                    images_dir, os.path.basename(item["filepath"])
                )
        
        # ---------- Spatial Filtering ----------
        if prior_location:
            from spotter.online.engine import haversine_distance
            filtered_metadata = []
            p_lat, p_lon = prior_location
            print(f"📍 Filtering GSV images within {radius_m}m of {prior_location}...")
            
            for item in metadata:
                dist = haversine_distance(p_lat, p_lon, item['lat'], item['lon'])
                if dist <= radius_m:
                    filtered_metadata.append(item)
            
            print(f"✅ Filtered: {len(filtered_metadata)} images found in radius (out of {len(metadata)})")
            metadata = filtered_metadata
        
            # Get the zone number
            if self.zone_number is None:
                _, _, self.zone_number, _ = latlon_to_utm(p_lat, p_lon)
                
        if not metadata:
            print("No images to process after filtering.")
            return []

        # Ensure zone_number and zone_utm are set — needed by plot helpers and locate functions
        if self.zone_number is None:
            first = metadata[0]
            _, _, self.zone_number, _ = latlon_to_utm(float(first['lat']), float(first['lon']))
        if not hasattr(self, 'zone_utm') or self.zone_utm is None:
            self.zone_utm = (
                f"+proj=utm +zone={self.zone_number} +ellps=WGS84 +datum=WGS84 +units=m +no_defs"
            )

        # Load OSM context once for facade alignment (cached after first call)
        if align_facades and self.osm_data is None:
            first = metadata[0]
            self.extract_osm_context(float(first['lat']), float(first['lon']))

        # Check for existing feature files if skip_existing is enabled
        existing_features = set()
        if skip_existing:
            if os.path.exists(features_dir):
                existing_features = {f for f in os.listdir(features_dir) if f.endswith('.pkl')}
                print(f"📂 Found {len(existing_features)} existing feature files")
        
        # Slicing selection
        full_metadata = metadata.copy()
        if only_index != None:
            if isinstance(only_index, str):
                # Search for the filename in the metadata filepath
                found_item = next((item for item in metadata if only_index in os.path.basename(item['filepath'])), None)
                if found_item:
                    metadata = [found_item]
                    print(f"Target image found: {only_index}")
                else:
                    print(f"❌ Image name '{only_index}' not found in metadata.")
                    return []
            elif isinstance(only_index, int):
                try:
                    metadata = [metadata[only_index]]
                except IndexError:
                    print(f"❌ Index {only_index} out of range (max {len(metadata)-1})")
                    return []

        all_features = []
        successful_extractions = 0
        skipped_extractions = 0
        failed_extractions = 0

        # Sort metadata geographically so that images from nearby panos are adjacent
        # in the processing queue — maximises LRU scene-cache hit rate.
        metadata.sort(key=lambda m: (round(float(m['lat']), 5), round(float(m['lon']), 5)))

        # LRU scene cache: each entry holds the MapAnything predictions for one pano
        # location. A larger cache avoids re-running inference for nearby panos whose
        # 30-m view windows overlap. 50 covers ~a city block at typical GSV density.
        _scene_cache = {}
        _scene_cache_maxsize = 50
        _scene_cache_order = []  # insertion-order key list for eviction

        for _, image_info in tqdm.tqdm(enumerate(metadata), desc="Extracting and locating features", 
                                        total=len(metadata)):
            try:
                filepath = os.path.basename(image_info['filepath'])
                image_path = os.path.join(images_dir, filepath)

                # Generate feature filename
                basename = os.path.splitext(filepath)[0]  # removes .jpg
                feature_filename = f"features_{basename}.pkl"
                feature_filepath = os.path.join(features_dir, feature_filename)
                
                # Check if features already exist
                if skip_existing and feature_filename in existing_features:
                    # Verify the file is readable
                    if os.path.exists(feature_filepath):
                        try:
                            # Quick check that the file is valid
                            with open(feature_filepath, 'rb') as f:
                                test_load = pickle.load(f)
                            
                            # Add to all_features for statistics
                            all_features.append(test_load)
                            skipped_extractions += 1
                            continue
                        except:
                            # File exists but is corrupted, re-process
                            print(f"⚠️  Corrupted feature file for {filepath}, re-processing...")

                # Masks path
                mask_filename = f'mask_{basename}.npy'
                mask_path = os.path.join(masks_dir, mask_filename)

                if not os.path.exists(image_path):
                    print(f"Image not found: {image_path}")
                    failed_extractions += 1
                    continue

                if not os.path.exists(mask_path):
                    print(f"Mask not found: {mask_path}")
                    failed_extractions += 1
                    continue
                            
                # Load and preprocess image using LightGlue built-in function
                image = load_image(image_path)

                if image is None:
                    print(f"Failed to load image: {image_path}")
                    failed_extractions += 1
                    continue
                
                # Load mask
                try:
                    mask = np.load(mask_path)
                    # Ensure mask is boolean
                    if mask.dtype != bool:
                        mask = mask.astype(bool)

                except Exception as e:
                    print(f"Failed to load mask {mask_path}: {e}")
                    failed_extractions += 1
                    continue
                
                # Check if mask dimensions match image
                image_np = image.squeeze().cpu().numpy() if image.dim() == 3 else image.cpu().numpy()
                if len(image_np.shape) == 3:  # Color image (C, H, W)
                    img_h, img_w = image_np.shape[1], image_np.shape[2]
                else:  # Grayscale image (H, W)
                    img_h, img_w = image_np.shape[0], image_np.shape[1]
                    
                if mask.shape != (img_h, img_w):
                    print(f"Mask shape {mask.shape} doesn't match image shape ({img_h}, {img_w})")
                    failed_extractions += 1
                    continue
                
                # Apply mask to image
                masked_image = self.apply_mask_to_image(image, mask)
            
                # Extract features from masked image
                features = self.extractor.extract(masked_image.to(self.device))

                _filter_data = {}

                # -------------- MAPANYTHING SCENE CONSTRUCTION ------------------
                print(f"[MapAnything] Processing {filepath}")
                
                try:
                    # Lat, lon
                    lat = image_info['lat']
                    lon = image_info['lon']

                    # Cache key: pano_id when available, otherwise exact (lat, lon)
                    pano_id = image_info.get('pano_id') or None
                    cache_key = pano_id if pano_id else (lat, lon)

                    if cache_key in _scene_cache:
                        predictions, selected, Ks = _scene_cache[cache_key]
                        print(f"   Reusing cached scene for pano {cache_key} ({len(selected)} views)")
                    else:
                        # Select nearby views and build the MapAnything scene
                        selected = select_nearby_views(full_metadata, lat, lon, radius_m=30)
                        views, Ks = build_views(selected, masks_dir)

                        print(f"   Selected {len(views)} views for multi-view inference")

                        # Run the model
                        with torch.autocast(device_type='cuda', dtype=torch.float32):
                            predictions = self.mapanything.infer(
                                views,
                                memory_efficient_inference=True,
                                use_amp=True,
                                amp_dtype="bf16",
                                apply_mask=True,
                                mask_edges=True,
                                apply_confidence_mask=False,
                                confidence_percentile=10,
                            )

                        # Move all prediction tensors to CPU before caching so GPU memory
                        # is not held for the lifetime of the cache.
                        predictions = [
                            {k: v.cpu() if isinstance(v, torch.Tensor) else v
                             for k, v in pred.items()}
                            for pred in predictions
                        ]
                        del views
                        torch.cuda.empty_cache()

                        _scene_cache[cache_key] = (predictions, selected, Ks)
                        _scene_cache_order.append(cache_key)
                        while len(_scene_cache_order) > _scene_cache_maxsize:
                            evict_key = _scene_cache_order.pop(0)
                            _scene_cache.pop(evict_key, None)
                    
                    if only_index != None:
                        all_pts, all_cols = [], []

                        # Access results for each view
                        for i, pred in enumerate(predictions):
                            pts = pred["pts3d"].cpu().numpy()
                            conf = pred["conf"].cpu().numpy()
                            geo_mask = pred["mask"].cpu().numpy().squeeze(-1) # MapAnything geometric mask
                            img = pred["img_no_norm"].cpu().numpy()

                            valid = (conf > 0.1) & (geo_mask > 0.5) 
                            all_pts.append(pts[valid])
                            all_cols.append(img[valid])
                        
                        points = np.concatenate(all_pts, axis=0)
                        colors = np.concatenate(all_cols, axis=0).astype(np.uint8)

                        # Save the point cloud for debugging
                        ply_path = Path(self.cache_dir) / "MapAnything/street_patch/street_patch.ply"
                        os.makedirs(ply_path.parent, exist_ok=True)
                        save_pointcloud_ply(points, colors, ply_path)

                    world_features = []

                    # Locate features in 3D using MapAnything
                    for i, K in enumerate(Ks):

                        # Selected image info
                        selected_image_info = selected[i]

                        selected_basename = os.path.splitext(os.path.basename(selected_image_info["filepath"]))[0]

                        if selected_basename == basename:
                            world_features = locate_features_with_mapanything(
                                features_2d=features,
                                pred=predictions[i],
                                image_info=selected_image_info,
                                remove_outliers=False,
                                visualize_debug=False,
                                save_dir=viz_dir,
                                filter_data=_filter_data,
                            )

                            if align_facades and world_features:
                                _fd = {'features_3d': world_features, 'image_info': selected_image_info}
                                _fd = self.align_features_to_osm_facades(_fd, verbose=False, debug_plot=False)
                                world_features = _fd.get('features_3d', world_features)

                            if optimize_altitude:
                                world_features = optimize_altitude_via_pnp(world_features, K, selected_image_info['filepath'], plot=False)

                            # Compact numpy format — ~70% smaller than list-of-dicts.
                            # Descriptors stored as float16 (cast back to float32 on load).
                            # local_xyz stored as float16 to enable post-hoc altitude optimization.
                            N = len(world_features)
                            netvlad_desc = (
                                self._netvlad.describe(image_path)
                                if self._netvlad is not None else None
                            )                            # [4096] float32 or None
                            feature_data = {
                                'image_info': selected_image_info,
                                'kpts':      np.array([f['keypoint_2d'] for f in world_features],
                                                       dtype=np.float32),       # [N, 2]
                                'descs':     np.array([f['descriptor']  for f in world_features],
                                                       dtype=np.float16),       # [N, 256] – fp16
                                'scores':    np.array([f['score']       for f in world_features],
                                                       dtype=np.float32),       # [N]
                                'world':     np.array([[f['world_coords']['lat'],
                                                        f['world_coords']['lon'],
                                                        f['world_coords']['alt']]
                                                       for f in world_features],
                                                       dtype=np.float32),       # [N, 3]
                                'local_xyz': np.array([f['local_xyz'] for f in world_features],
                                                       dtype=np.float16),       # [N, 3] ENU fp16
                                'num_features': N,
                                'netvlad':   netvlad_desc,
                            }

                            print(f"Extracted {len(world_features)} features from {filepath}")
                            break

                    if len(world_features) == 0:
                        print(f"No features located for file {filepath}")
                        continue

                    if plot_features:
                        plot_feature_extraction_summary(
                            image, masked_image, mask, features,
                            world_features, _filter_data,
                            selected_image_info, self.zone_number,
                            basename, save_dir=viz_dir,
                        )

                    # if only_index != None: # If we are debugging a specific image
                    #     print(f"📊 Generating altitude diagnostic for {basename}...")
                    #     _plot_data = {'image_info': selected_image_info, 'features_3d': world_features}
                    #     plot_altitude_histogram(_plot_data, save_dir=viz_dir)

                    # Save features to pickle
                    with open(feature_filepath, 'wb') as f:
                        pickle.dump(feature_data, f, protocol=pickle.HIGHEST_PROTOCOL)

                    # Track for this session
                    existing_features.add(feature_filename)
                    all_features.append(feature_data)
                    successful_extractions += 1

                finally:
                    if 'predictions' in locals(): del predictions
                    if 'views' in locals(): del views
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            
            except Exception as e:
                print(f"Error processing {image_info.get('filepath', 'unknown')}: {str(e)}")
                import traceback
                traceback.print_exc()
                failed_extractions += 1

        # Print summary
        print(f"   Total images: {len(metadata)}")
        print(f"   Successful extractions: {successful_extractions}")
        if skip_existing:
            print(f"   Skipped (already exist): {skipped_extractions}")
        print(f"   Failed extractions: {failed_extractions}")
        
        if len(all_features) > 0:
            avg_features = np.mean([f['num_features'] for f in all_features])
            print(f"   Average features per image: {avg_features:.1f}")
        
        print(f"\n📁 Output:")
        print(f"   Features saved to: {features_dir}")
        
        return all_features

def main():
    parser = argparse.ArgumentParser(
        description="Build the geo-referenced facade database for a circular area "
                    "(Google Street View -> LangSAM facades -> SuperPoint/NetVLAD -> 3D landmarks)")
    parser.add_argument("--lat", type=float, help="Centre latitude (WGS84); required for --download")
    parser.add_argument("--lon", type=float, help="Centre longitude (WGS84); required for --download")
    parser.add_argument("--radius", type=float, default=0.15, help="Radius in km (default 0.15)")
    parser.add_argument("--area", type=str, required=True, help="Area name; output goes to <out-dir>")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Output folder (default: data/gsv_images/<area>)")
    parser.add_argument("--download", action="store_true", help="Stage 1: GSV viewpoint sampling + retrieval")
    parser.add_argument("--segment", action="store_true", help="Stage 2: building segmentation")
    parser.add_argument("--extract", action="store_true", help="Stage 3: features + geo-referencing")
    args = parser.parse_args()
    if not (args.download or args.segment or args.extract):
        args.download = args.segment = args.extract = True   # no stage given -> run the full pipeline
    if args.download and (args.lat is None or args.lon is None):
        parser.error("--lat and --lon are required for the download stage")

    cache_dir = args.out_dir or str(DATA / "gsv_images" / args.area)
    centre = f"centre ({args.lat}, {args.lon}), radius {args.radius} km" if args.download else "stages: " + \
        ", ".join(n for n, on in (("segment", args.segment), ("extract", args.extract)) if on)
    print(f"\n=== Area '{args.area}': {centre} -> {cache_dir} ===\n")
    extractor = GSV_exploitation(cache_dir=cache_dir)

    if args.download:
        extractor.get_street_view_images(prior_address=(args.lat, args.lon), radius_km=args.radius)

    if args.segment:
        extractor.get_building_segmentation(model_seg="LangSAM", plot_results=False, skip_existing=True)

    if args.extract:
        extractor.feature_extraction_and_location(
            prior_location=None, radius_m=None, plot_features=False, skip_existing=True,
            align_facades=False, optimize_altitude=False)


if __name__ == "__main__":
    main()

