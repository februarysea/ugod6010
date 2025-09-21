#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick Data Check for Guangzhou Housing and POI Data
"""

import pandas as pd
import geopandas as gpd
import os

def check_housing_data():
    """Check housing data structure (Tianhe District)"""
    print("Checking housing data structure...")
    
    # Check Tianhe District data
    tianhe_path = "/Users/februarysea/Documents/UGOD5010/lianjia_GZ/天河"
    
    if os.path.exists(tianhe_path):
        files = os.listdir(tianhe_path)
        print(f"Files in Tianhe directory: {files}")
        
        # Try to load CSV file
        csv_files = [f for f in files if f.endswith('.csv')]
        if csv_files:
            csv_path = os.path.join(tianhe_path, csv_files[0])
            try:
                df = pd.read_csv(csv_path, encoding='utf-8')
                print(f"Successfully loaded CSV file: {csv_files[0]}")
                print(f"Data shape: {df.shape}")
                print(f"Column names: {list(df.columns)}")
                print(f"First 3 rows:")
                print(df.head(3))
            except Exception as e:
                print(f"Failed to load CSV file: {e}")
                # Try different encoding
                try:
                    df = pd.read_csv(csv_path, encoding='gbk')
                    print(f"Successfully loaded with GBK encoding")
                    print(f"Data shape: {df.shape}")
                    print(f"Column names: {list(df.columns)}")
                except Exception as e2:
                    print(f"Failed to load with GBK encoding: {e2}")
    else:
        print("Tianhe directory not found")

def check_poi_data():
    """Check POI data structure"""
    print("\nChecking POI data structure...")
    
    poi_path = "/Users/februarysea/Documents/UGOD5010/guangzhou_poi.geojson"
    
    if os.path.exists(poi_path):
        try:
            gdf = gpd.read_file(poi_path)
            print(f"Successfully loaded POI data")
            print(f"Data shape: {gdf.shape}")
            print(f"Column names: {list(gdf.columns)}")
            print(f"First 3 rows:")
            print(gdf.head(3))
        except Exception as e:
            print(f"Failed to load POI data: {e}")
    else:
        print("POI file not found")

if __name__ == "__main__":
    check_housing_data()
    check_poi_data()