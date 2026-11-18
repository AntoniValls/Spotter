"""
Coordinate utils and OSM-based environment segmentation.

This module provides:
    - Coordinate conversion helpers between WGS84 (lat/lon) and UTM.
    - A small CRS helper to derive EPSG codes from PROJ strings.
    - A robust OSM-based street segmentation pipeline around a given point,
    splitting the environment into walkable vs. non-walkable areas, buildings,
    crossings, railways, green areas, and dedicated footpaths.
    - A utility to merge multiple GeoSeries layers into a single obstacle geometry.
"""

import os
import osmnx as ox
import pandas as pd
import geopandas as gpd
import hashlib
from typing import Tuple, Optional
from functools import lru_cache
from pyproj import Transformer, CRS
from shapely.geometry import Polygon
import numpy as np
from spotter.paths import DATA

@lru_cache(maxsize=64)
def _get_transformer(from_crs: str, to_crs: str) -> Transformer:
    return Transformer.from_crs(from_crs, to_crs, always_xy=True)
import logging
try:
    from shapely import union_all  # shapely >=2
except Exception:
    from shapely.ops import unary_union as union_all  # fallback

def latlon_to_utm(lat: float, lon: float) -> Tuple[float, float, float, str]: 
    """
    Convert WGS84 latitude/longitude to UTM coordinates.

    Parameters:
        lat: latitude in degrees 
        lon: longitude in degrees
    
    Returns: 
        easting: UTM easting in meters
        northing: UTM northing in meters
        zone_number: UTM zone number
        zone_letter: hemisphere
    """

    zone_number = int((lon + 180) / 6) + 1
    hemisphere = 'north' if lat >= 0 else 'south'
    proj_str = f"+proj=utm +zone={zone_number} +{hemisphere} +ellps=WGS84 +datum=WGS84 +units=m +no_defs"
    easting, northing = _get_transformer("epsg:4326", proj_str).transform(lon, lat)
    return easting, northing, zone_number, hemisphere

def utm_to_latlon(easting: float, northing: float, zone_number: int, northern: bool = True) -> Tuple[float, float]:
    """
    Convert UTM -> WGS84 (lat, lon) using pyproj.Transformer.
    
    Args:
        easting: UTM easting in meters
        northing: UTM northing in meters  
        zone_number: UTM zone number (1-60)
        northern: True for northern hemisphere, False for southern
    """
    hemisphere = "+north" if northern else "+south"
    proj_str = (
        f"+proj=utm +zone={zone_number} {hemisphere} "
        f"+ellps=WGS84 +datum=WGS84 +units=m +no_defs"
    )
    lon, lat = _get_transformer(proj_str, "epsg:4326").transform(easting, northing)
    return lat, lon

def proj_string_to_epsg(proj_str: str) -> Optional[int]:
    """
    Try to resolve a PROJ string to an EPSG code.
    
    Parameters
        proj_str: a valid PROJ4 string (e.g., "+proj=utm +zone=31 +north +datum=WGS84 +units=m +no_defs").

    Returns
        EPSG integer if resolvable, otherwise None
    """
    try:
        crs = CRS.from_proj4(proj_str)
        epsg = crs.to_epsg()
        if epsg is None:
            raise ValueError("Could not match PROJ string to an EPSG code.")
        return epsg
    except Exception as e:
        print(f"[ERROR] {e}")
        return None

def _empty_gdf(crs):
    return gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=crs), crs=crs)

def _col_in(df: gpd.GeoDataFrame, col: str, values) -> pd.Series:
    # Safe boolean mask over df.index even if column missing
    if col in df.columns:
        return df[col].isin(values)
    return pd.Series(False, index=df.index, dtype=bool)

# -------------------- OSM utilities --------------------
def _empty_gdf(crs):
    return gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=crs), crs=crs)

def _col_in(df: gpd.GeoDataFrame, col: str, values) -> pd.Series:
    # Safe boolean mask even if column missing
    if col in df.columns:
        return df[col].isin(values)
    return pd.Series(False, index=df.index, dtype=bool)

def _proj_epsg_from_zone_or_auto(lat: float, lon: float, zone: Optional[str]) -> int:
    if zone:
        # your existing helper that turns a PROJ string into EPSG
        epsg = proj_string_to_epsg(zone)
        if epsg:
            return epsg
    # auto UTM if zone is None or not resolvable
    crs = CRS.utm(zone=int((lon + 180) // 6) + 1, hemisphere="north" if lat >= 0 else "south")
    return crs.to_epsg() or 3857  # last-resort fallback

def street_segmentation(initial_point: Tuple[float, float], zone: Optional[str],
                        area: int = 750, cache_dir: str = str(DATA / "cached_osm")):
    """
    Returns:
        edges,
        walkable_roads_area,
        non_walkable_roads_area,
        building_area,
        crossings_area,
        railway_area,
        green_area
    """

    # -------- cache key (lat, lon, area, epsg, ox version) --------
    os.makedirs(cache_dir, exist_ok=True) 
    lat, lon = initial_point 
    hash_str = hashlib.md5(f"{round(lat, 3)}_{round(lon, 3)}_{area}".encode()).hexdigest()
    cache_path = os.path.join(cache_dir, f"osm_data_{hash_str}.gpkg")

    # -------- cache hit --------
    if os.path.exists(cache_path):
        logging.info(f"Loading cached OSM data from {cache_path}")
        edges = gpd.read_file(cache_path, layer="edges")
        crs = edges.crs
        def rd(layer): return gpd.read_file(cache_path, layer=layer).geometry.iloc[0]
        return (
            edges,
            gpd.GeoSeries([rd("walkable_roads_area")], crs=crs),
            gpd.GeoSeries([rd("non_walkable_roads_area")], crs=crs),
            gpd.GeoSeries([rd("building_area")], crs=crs),
            gpd.GeoSeries([rd("crossings_area")], crs=crs),
            gpd.GeoSeries([rd("railway_area")], crs=crs),
            gpd.GeoSeries([rd("green_area")], crs=crs),
        )
    start = perf_counter()
    logging.info("Cached data not found. Downloading from OSM...")

    # -------- non-cached: edges/roads --------
    G = ox.graph_from_point(initial_point, dist=area, network_type="all")
    target_epsg = proj_string_to_epsg(zone)
    edges = ox.graph_to_gdfs(G, nodes=False, edges=True).to_crs(target_epsg)

    # normalize highway (explode list-like)
    edges = edges.explode("highway", ignore_index=True)
    hw = edges["highway"].astype(str)

    WALK = {"unclassified", "living_street", "service", "track", "road", "bridleway", "residential"}
    NONWALK = {"motorway", "trunk", "primary", "secondary", "tertiary",
               "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
               "escape", "raceway", "busway"}

    lanes = pd.to_numeric(edges.get("lanes", 1), errors="coerce").fillna(1).clip(1, 6)
    base = lanes * 2.5
    base = base.where(hw != "service", lanes * 2.0)

    walk_edges = edges[hw.isin(WALK)]
    nonwalk_edges = edges[hw.isin(NONWALK)]

    # buffers (projected CRS)
    walk_buff = gpd.GeoSeries(walk_edges.geometry.buffer(base.loc[walk_edges.index], cap_style=2, join_style=2),
                              crs=edges.crs)
    nonwalk_buff = gpd.GeoSeries(nonwalk_edges.geometry.buffer(base.loc[nonwalk_edges.index], cap_style=2, join_style=2),
                                 crs=edges.crs)

    walkable_roads_area_geom = union_all(list(walk_buff.dropna()))
    non_walkable_roads_area_geom = union_all(list(nonwalk_buff.dropna()))

    # -------- features (point+dist) --------
    tags = {
        "building": True,
        "highway": ["crossing"],
        "footway": ["crossing"],   
        "crossing": True,          
        "railway": ["tram"],
        "leisure": ["park", "garden"],
        "landuse": ["grass"],
        "natural": ["grassland"],
    }

    feats = ox.features_from_point(initial_point, tags=tags, dist=area)
    if feats is None or len(feats) == 0:
        feats = _empty_gdf(edges.crs)
    else:
        if feats.crs is None:
            feats = feats.set_crs("EPSG:4326", inplace=False)
        feats = feats.to_crs(edges.crs)

    # -------- buildings (with fallback) --------
    buildings = feats[_col_in(feats, "building", [True])]
    if buildings.empty:
        b_fb = ox.features_from_point(initial_point, tags={"building": True}, dist=area)
        if b_fb is not None and len(b_fb):
            if b_fb.crs is None:
                b_fb = b_fb.set_crs("EPSG:4326", inplace=False)
            buildings = b_fb.to_crs(edges.crs)
        else:
            buildings = _empty_gdf(edges.crs)
    building_geom = union_all(list(buildings.geometry.dropna())) if not buildings.empty else Polygon()
    building_area = gpd.GeoSeries([building_geom], crs=edges.crs)

    # -------- crossings (bigger than before) --------
    cross_mask = pd.Series(False, index=feats.index)

    if "highway" in feats.columns:
        cross_mask |= feats["highway"].isin(["crossing"])

    if "footway" in feats.columns:
        cross_mask |= feats["footway"].isin(["crossing"])

    if "crossing" in feats.columns:
        # any value present in 'crossing' counts (e.g., 'zebra', 'uncontrolled', etc.)
        cross_mask |= feats["crossing"].notna()

    crossings = feats[cross_mask]

    if not crossings.empty:
        # edges widths we already computed as `base`
        tmp_edges = edges[["geometry"]].copy()
        tmp_edges["buffer_size"] = base.values

        # nearest-join within 15 m (tweak if needed). Requires geopandas >=0.12
        x = gpd.sjoin_nearest(
            crossings,
            tmp_edges,
            how="left",
            max_distance=15,   # meters, since edges.crs is projected UTM
            distance_col="dist_to_edge"
        )

        # generous default if no nearby edge
        x["buffer_size"] = x["buffer_size"].fillna(5.0)

        # make them bigger
        crossings_area = gpd.GeoSeries(
            [union_all(list(x.geometry.buffer(x["buffer_size"])))],
            crs=edges.crs
        )
    else:
        crossings_area = gpd.GeoSeries([Polygon()], crs=edges.crs)

    # -------- railway --------
    railway = feats[_col_in(feats, "railway", ["tram"])]
    railway_area = (gpd.GeoSeries([union_all(list(railway.geometry.buffer(3.5)))], crs=edges.crs)
                    if not railway.empty else gpd.GeoSeries([Polygon()], crs=edges.crs))

    # -------- green areas --------
    green_mask = (
        _col_in(feats, "leisure", ["park", "garden"]) |
        _col_in(feats, "landuse", ["grass"]) |
        _col_in(feats, "natural", ["grassland"])
    )
    greens = feats[green_mask] if (len(feats) and green_mask.any()) else _empty_gdf(edges.crs)
    green_area = (gpd.GeoSeries([union_all(list(greens.geometry.dropna()))], crs=edges.crs)
                  if not greens.empty else gpd.GeoSeries([Polygon()], crs=edges.crs))

    # -------- persist (only what you need) --------
    # sanitize list-like columns for gpkg
    for col in edges.select_dtypes("object"):
        if edges[col].map(lambda x: isinstance(x, (list, tuple, set))).any():
            edges[col] = edges[col].map(lambda x: ",".join(map(str, x)) if isinstance(x, (list, tuple, set)) else x)

    edges.to_file(cache_path, layer="edges", driver="GPKG")
    def dump_one(geom, name):
        gpd.GeoDataFrame(geometry=[geom if geom else Polygon()], crs=edges.crs)\
          .to_file(cache_path, layer=name, driver="GPKG")

    dump_one(walkable_roads_area_geom, "walkable_roads_area")
    dump_one(non_walkable_roads_area_geom, "non_walkable_roads_area")
    dump_one(building_area.geometry.iloc[0], "building_area")
    dump_one(crossings_area.geometry.iloc[0], "crossings_area")
    dump_one(railway_area.geometry.iloc[0], "railway_area")
    dump_one(green_area.geometry.iloc[0], "green_area")
        
    elapsed_time = perf_counter() - start
    logging.info(f"Data downloaded in {elapsed_time:.2f} s.")

    # -------- return (trimmed) --------
    return (
        edges,
        gpd.GeoSeries([walkable_roads_area_geom], crs=edges.crs),
        gpd.GeoSeries([non_walkable_roads_area_geom], crs=edges.crs),
        building_area,
        crossings_area,
        railway_area,
        green_area,
    )

def merge_geoseries_obstacles(*geoseries_list):
    """
    Merge multiple GeoSeries/GeoDataFrame geometry columns into one obstacle geometry.
    
    Parameters:
        *geoseries_list: Any number of GeoSeries or GeoDataFrames containing a `.geometry` column.
    
    Returns:
        (shapely.geometry.base.BaseGeometry) Unified geometry via `unary_union`.
        Returns an empty Polygon if no valid geometries are provided.
    """
    all_geometries = []

    for geoseries in geoseries_list:
        if geoseries is None:
            continue  # Skip if None
        if not hasattr(geoseries, 'geometry'):
            continue  # Skip if not a GeoSeries or GeoDataFrame
        try:
            valid_geoms = [geom for geom in geoseries.geometry if geom and not geom.is_empty]
            all_geometries.extend(valid_geoms)
        except Exception as e:
            print(f"Warning: Failed to extract geometry from geoseries due to: {e}")
            continue

    return union_all(all_geometries) if all_geometries else Polygon()

""" Download OSM data from a given latlon """
from time import perf_counter

if __name__ == "__main__":
    latlon = (41.40499, 2.15688)
    zone = f"+proj=utm +zone={31} +ellps=WGS84 +datum=WGS84 +units=m +no_defs"
    area = 750
    street_segmentation(latlon, zone, area)


# --------------------------------------------------------------------------------------
# GEO UTILS
# --------------------------------------------------------------------------------------
def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance in meters between two lat/lon points using Haversine formula."""
    R = 6371000  # Earth radius in meters
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    
    a = np.sin(dphi/2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c
