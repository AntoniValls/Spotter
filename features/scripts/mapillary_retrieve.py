import requests
import json
from pathlib import Path
from tqdm import tqdm
import time
from PIL import Image
from io import BytesIO
import math

"""
This script retrieves images and metadata from a specified Mapillary sequence, processes 360° images to
extract front views, and saves everything in a structured format for later use in localization tasks.
- It handles both regular and 360° images, applying corrections to GPS coordinates when available.
- It also tracks and reports the differences between original and computed positions, which can be critical for localization accuracy.
- The output includes downloaded images, a JSON file with detailed metadata, and a CSV file summarizing GPS positions and image types.
"""

def extract_front_view(image_bytes, compass_angle=0, fov=90):
    """
    Extract front view from a 360° equirectangular image.
    
    Args:
        image_bytes: Raw image bytes
        compass_angle: Compass angle in degrees (0-360)
        fov: Field of view in degrees (default 90)
    
    Returns:
        PIL Image object of the front view
    """
    img = Image.open(BytesIO(image_bytes))
    width, height = img.size
    
    # Check if it's a 360 image (width should be ~2x height for equirectangular)
    aspect_ratio = width / height
    if aspect_ratio < 1.8:  # Not a 360 image
        return img
    
    # Calculate the center longitude based on compass angle
    # Compass angle of 0 = North, 90 = East, etc.
    center_lon = compass_angle
    
    # Calculate the horizontal slice to extract
    # For equirectangular projection, longitude maps linearly to x-axis
    fov_rad = math.radians(fov)
    
    # Calculate pixel range for the FOV
    pixels_per_degree = width / 360
    half_fov_pixels = int((fov / 2) * pixels_per_degree)
    
    # Center pixel based on compass angle
    center_pixel = int((center_lon / 360) * width)
    
    # Calculate left and right bounds
    left = (center_pixel - half_fov_pixels) % width
    right = (center_pixel + half_fov_pixels) % width
    
    # Handle wrapping around the image
    if left < right:
        # Simple case: no wrapping
        front_view = img.crop((left, 0, right, height))
    else:
        # Wrapping case: need to stitch two parts
        right_part = img.crop((left, 0, width, height))
        left_part = img.crop((0, 0, right, height))
        
        # Create new image and paste parts
        front_view = Image.new('RGB', (right_part.width + left_part.width, height))
        front_view.paste(right_part, (0, 0))
        front_view.paste(left_part, (right_part.width, 0))
    
    return front_view

def mapillary_retrieve(mly_key, seq, output_folder):
     
    images_folder = output_folder / 'mapillary_images'
    images_folder.mkdir(exist_ok=True)

    # Step 1: Get all image IDs from the sequence
    print("Fetching image IDs from sequence...")
    url = f'https://graph.mapillary.com/image_ids?access_token={mly_key}&sequence_id={seq}'
    response = requests.get(url)

    if response.status_code != 200:
        print(f"Error fetching sequence: {response.status_code}")
        exit(1)

    data = response.json()
    image_ids = [obj['id'] for obj in data['data']]
    print(f"Found {len(image_ids)} images in sequence")

    # Step 2: Download images and collect metadata
    metadata = []
    position_corrections = []  # Track differences between original and computed

    for idx, image_id in enumerate(tqdm(image_ids[::2], desc="Downloading images")):
        if idx <= 600: # Limit
            # Get image metadata - REQUEST BOTH GEOMETRY TYPES
            meta_url = f'https://graph.mapillary.com/{image_id}?access_token={mly_key}&fields=id,thumb_2048_url,geometry,computed_geometry,captured_at,compass_angle,computed_compass_angle,altitude,computed_altitude,camera_type,is_pano,camera_parameters,width,height'            
            meta_response = requests.get(meta_url)
            
            if meta_response.status_code == 200:
                image_data = meta_response.json()
                
                # Extract ORIGINAL GPS coordinates (blue in UI)
                geometry = image_data.get('geometry', {})
                coordinates = geometry.get('coordinates', [None, None])
                lon_original, lat_original = coordinates[0], coordinates[1]
                
                # Extract COMPUTED/CORRECTED GPS coordinates (orange in UI)
                computed_geometry = image_data.get('computed_geometry', {})
                computed_coordinates = computed_geometry.get('coordinates', [None, None])
                lon_computed, lat_computed = computed_coordinates[0], computed_coordinates[1]
                
                # Use computed if available, fallback to original
                lon = lon_computed if lon_computed is not None else lon_original
                lat = lat_computed if lat_computed is not None else lat_original
                
                # Same for compass angle and altitude
                compass_angle_original = image_data.get('compass_angle', 0)
                compass_angle_computed = image_data.get('computed_compass_angle')
                compass_angle = compass_angle_computed if compass_angle_computed is not None else compass_angle_original
                
                altitude_original = image_data.get('altitude')
                altitude_computed = image_data.get('computed_altitude')
                altitude = altitude_computed if altitude_computed is not None else altitude_original
                
                is_pano = image_data.get('is_pano', False)
                camera_type = image_data.get('camera_type', 'unknown')
                camera_parameters = image_data.get('camera_parameters', 'unknown')
                heigh = image_data.get('height', 'unknown')
                width = image_data.get('width', 'unknown')
                
                # Track position correction if both are available
                if lon_computed is not None and lon_original is not None:
                    from geopy.distance import distance #type:ignore
                    correction_distance = distance(
                        (lat_original, lon_original),
                        (lat_computed, lon_computed)
                    ).meters
                    position_corrections.append(correction_distance)
                    
                    # Log significant corrections
                    if correction_distance > 5.0:
                        print(f"\n  Image {idx}: Position corrected by {correction_distance:.2f}m")

                # Download the image
                image_url = image_data.get('thumb_2048_url')
                if image_url:
                    img_response = requests.get(image_url)
                    if img_response.status_code == 200:
                        # Process image based on whether it's 360 or not
                        if is_pano or camera_type == 'spherical':
                            print("ATENTION: images are 360s")
                            # Extract front view from 360 image
                            front_view_img = extract_front_view(
                                img_response.content, 
                                compass_angle=compass_angle,
                                fov=90  # 90 degree field of view
                            )
                            image_type = '360_front'
                        else:
                            # Regular image, just open it
                            front_view_img = Image.open(BytesIO(img_response.content))
                            image_type = 'regular'
                        
                        # Save image with sequence number
                        image_filename = f"{idx:04d}_{image_id}.jpg"
                        image_path = images_folder / image_filename
                        front_view_img.save(image_path, 'JPEG', quality=95)
                        
                        # Store metadata with BOTH positions
                        metadata.append({
                            'image_id': image_id,
                            'seq_id': seq,
                            'filename': image_filename,
                            'latitude': lat,  # CORRECTED position (preferred)
                            'longitude': lon,  # CORRECTED position (preferred)
                            'latitude_original': lat_original,  # Original GPS (blue)
                            'longitude_original': lon_original,  # Original GPS (blue)
                            'latitude_computed': lat_computed,  # Computed position (orange)
                            'longitude_computed': lon_computed,  # Computed position (orange)
                            'altitude': altitude,
                            'altitude_original': altitude_original,
                            'altitude_computed': altitude_computed,
                            'captured_at': image_data.get('captured_at'),
                            'compass_angle': compass_angle,  # CORRECTED heading (preferred)
                            'compass_angle_original': compass_angle_original,  # Original compass
                            'compass_angle_computed': compass_angle_computed,  # Computed compass
                            'is_pano': is_pano,
                            'camera_type': camera_type,
                            'image_type': image_type,
                            'camera_parameters': camera_parameters,
                            'width': width,
                            'heigh': heigh
                        })
            
            # Rate limiting - be nice to the API
            time.sleep(0.1)

    # Step 3: Save metadata to JSON files
    print("\nSaving metadata...")

    # Print position correction statistics
    if position_corrections:
        avg_correction = sum(position_corrections) / len(position_corrections)
        max_correction = max(position_corrections)
        print(f"\n📍 Position Correction Statistics:")
        print(f"   Average correction: {avg_correction:.2f}m")
        print(f"   Maximum correction: {max_correction:.2f}m")
        print(f"   Images with computed position: {len(position_corrections)}/{len(metadata)}")
        if avg_correction > 10:
            print(f"   ⚠️  Large average correction detected - using corrected positions is CRITICAL!")

    # Save GPS positions
    gps_data = [{
        'image_id': item['image_id'],
        'filename': item['filename'],
        'latitude': item['latitude'],  # Corrected (orange)
        'longitude': item['longitude'],  # Corrected (orange)
        'latitude_original': item.get('latitude_original'),  # Original (blue)
        'longitude_original': item.get('longitude_original'),  # Original (blue)
        'captured_at': item['captured_at'],
        'compass_angle': item['compass_angle'],  # Corrected
        'compass_angle_original': item.get('compass_angle_original'),  # Original
        'altitude': item.get('altitude'),
        'is_pano': item['is_pano'],
        'image_type': item['image_type'],
        'camera_parameters': item['camera_parameters'],
        'width': item['width'],
        'heigh': item['heigh']
    } for item in metadata]

    # Save complete metadata
    with open(output_folder / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    # Create a detailed CSV with both position types
    with open(output_folder / 'gps_positions.csv', 'w') as f:
        f.write('filename,latitude,longitude,lat_original,lon_original,captured_at,compass_angle,compass_original,is_pano,image_type\n')
        for item in gps_data:
            f.write(f"{item['filename']},{item['latitude']},{item['longitude']},{item.get('latitude_original','')},{item.get('longitude_original','')},{item['captured_at']},{item['compass_angle']},{item.get('compass_angle_original','')},{item['is_pano']},{item['image_type']}\n")

    print(f"\nDownload complete!")
    print(f"Images saved to: {images_folder}")
    print(f"Metadata saved to: {output_folder / 'metadata.json'}")
    print(f"CSV saved to: {output_folder / 'gps_positions.csv'}")

    # Print summary
    pano_count = sum(1 for item in metadata if item['image_type'] == '360_front')
    regular_count = sum(1 for item in metadata if item['image_type'] == 'regular')
    print(f"\nProcessed {pano_count} 360° images (extracted front view)")
    print(f"Processed {regular_count} regular images")
    
    # Print which position type is being used
    computed_count = sum(1 for item in metadata if item.get('latitude_computed') is not None)
    if computed_count > 0:
        print(f"\n✅ Using CORRECTED positions (orange) for {computed_count}/{len(metadata)} images")
    else:
        print(f"\n⚠️  No corrected positions available - using original GPS (blue)")

    return

if __name__ == "__main__":

    todos = [
        ("Barcelona2", "RBM1Z5VeQWSrOowNE34pgh")
        ]

    # Configuration
    mly_key = 'MLY|25209140612031334|5db01650d125295c6bf8c95d9dae4418'

    for name, seq in todos:
        output_folder = Path(f'../data/{name}')

        # Create output directories
        output_folder.mkdir(parents=True, exist_ok=True)

        mapillary_retrieve(mly_key, seq, output_folder)
