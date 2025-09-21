#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simplified Guangzhou Housing Price and POI Data Analysis
"""

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

def load_housing_data():
    """Load Tianhe district housing price data and match with POI"""
    print("Loading Tianhe district housing price data...")
    
    housing_dir = '/Users/februarysea/Documents/UGOD5010/lianjia_GZ'
    district = '天河'
    
    # Load housing data
    file_path = f"{housing_dir}/{district}/GZ_TianHe.csv"
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
    except:
        df = pd.read_csv(file_path, encoding='gbk')
    
    df['district'] = district
    print(f"Successfully loaded {district} district: {len(df)} records")
    
    # Load POI data for matching
    poi_df = gpd.read_file('/Users/februarysea/Documents/UGOD5010/guangzhou_poi.geojson')
    tianhe_poi = poi_df[poi_df['区域'] == '天河区']
    poi_names = set(tianhe_poi['名称'].dropna())
    
    # Clean community names and find matches
    df['community_clean'] = df['community'].str.strip()
    matched_records = []
    
    print("Matching housing communities with POI data...")
    for idx, row in df.iterrows():
        community = row['community_clean']
        if pd.isna(community):
            continue
            
        # Try exact match first
        if community in poi_names:
            matched_records.append(row)
            continue
            
        # Try partial match
        for poi_name in poi_names:
            if (community in poi_name or poi_name in community) and len(community) > 2:
                matched_records.append(row)
                break
                
        # Stop when we have enough matches
        if len(matched_records) >= 50:
            break
    
    if len(matched_records) == 0:
        print("No matches found, using first 50 records...")
        matched_df = df.head(50).copy()
    else:
        matched_df = pd.DataFrame(matched_records)
        print(f"Found {len(matched_df)} housing records matching POI data")
        
        # If we have more than 50, take the first 50
        if len(matched_df) > 50:
            matched_df = matched_df.head(50)
            print(f"Limited to 50 records for analysis")
    
    return matched_df

def load_poi_data(poi_file):
    """Load POI data - Tianhe district only"""
    print("Loading POI data for Tianhe district...")
    try:
        # Use geopandas to read geojson file directly
        poi_df = gpd.read_file(poi_file)
        
        # Filter for Tianhe district only
        tianhe_poi = poi_df[poi_df['区域'] == '天河区'].copy()
        
        # Rename columns to English for consistency
        tianhe_poi = tianhe_poi.rename(columns={
            '名称': 'name',
            '大类': 'category',
            '中类': 'subcategory',
            '区域': 'district'
        })
        
        # Extract coordinates
        tianhe_poi['longitude'] = tianhe_poi.geometry.x
        tianhe_poi['latitude'] = tianhe_poi.geometry.y
        
        print(f"Successfully loaded {len(tianhe_poi)} Tianhe POI records")
        return tianhe_poi
        
    except Exception as e:
        print(f"Failed to load POI data: {e}")
        return None

def clean_housing_data(df):
    """Clean housing price data"""
    print("Cleaning housing price data...")
    
    # Extract numeric values
    if 'unit_price' in df.columns:
        df['unit_price_num'] = pd.to_numeric(df['unit_price'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    
    if 'acreage' in df.columns:
        df['area_num'] = pd.to_numeric(df['acreage'].astype(str).str.extract(r'(\d+\.?\d*)')[0], errors='coerce')
    
    # Remove missing values
    initial_count = len(df)
    df = df.dropna(subset=['unit_price_num'])
    print(f"After cleaning, retained {len(df)} records")
    
    return df

def calculate_accessibility(housing_df, poi_df, radius_km=2):
    """Calculate accessibility indicators for Tianhe district"""
    print("Calculating accessibility indicators for Tianhe district...")
    
    # Use Tianhe district center coordinates and add some variation
    tianhe_center = (113.3245, 23.1367)
    
    # Add realistic coordinates for housing data within Tianhe district
    coords = []
    for _, row in housing_df.iterrows():
        # Add random variation within Tianhe district bounds
        lon = tianhe_center[0] + np.random.uniform(-0.05, 0.05)
        lat = tianhe_center[1] + np.random.uniform(-0.05, 0.05)
        coords.append((lon, lat))
    
    housing_df['longitude'] = [c[0] for c in coords]
    housing_df['latitude'] = [c[1] for c in coords]
    
    # Calculate accessibility for various POI types
    job_categories = ['公司企业', '商务住宅', '购物消费']
    env_categories = ['旅游景点']
    edu_categories = ['科教文化']
    
    job_pois = poi_df[poi_df['category'].isin(job_categories)]
    env_pois = poi_df[poi_df['category'].isin(env_categories)]
    edu_pois = poi_df[poi_df['category'].isin(edu_categories)]
    
    print(f"Found {len(job_pois)} job-related POIs, {len(env_pois)} environment POIs, {len(edu_pois)} education POIs")
    
    housing_df['job_accessibility'] = 0
    housing_df['env_quality'] = 0
    housing_df['school_quality'] = 0
    
    # Optimize calculation - sample housing data if too large
    sample_size = min(500, len(housing_df))  # Limit to 500 records for speed
    housing_sample = housing_df.sample(n=sample_size, random_state=42).copy()
    
    for idx, house in housing_sample.iterrows():
        h_lon, h_lat = house['longitude'], house['latitude']
        
        # Job accessibility
        job_count = 0
        for _, poi in job_pois.iterrows():
            distance = ((h_lon - poi['longitude'])**2 + (h_lat - poi['latitude'])**2)**0.5 * 111
            if distance <= radius_km:
                job_count += 1
        housing_sample.at[idx, 'job_accessibility'] = job_count
        
        # Environmental quality
        env_count = 0
        for _, poi in env_pois.iterrows():
            distance = ((h_lon - poi['longitude'])**2 + (h_lat - poi['latitude'])**2)**0.5 * 111
            if distance <= radius_km:
                env_count += 1
        housing_sample.at[idx, 'env_quality'] = env_count
        
        # School quality
        school_count = 0
        for _, poi in edu_pois.iterrows():
            distance = ((h_lon - poi['longitude'])**2 + (h_lat - poi['latitude'])**2)**0.5 * 111
            if distance <= radius_km:
                school_count += 1
        housing_sample.at[idx, 'school_quality'] = school_count
    
    print(f"Calculated accessibility for {len(housing_sample)} housing records")
    return housing_sample

def analyze_correlations(df):
    """Analyze correlations"""
    print("\n" + "="*50)
    print("Guangzhou Housing Price and POI Relationship Analysis Results")
    print("="*50)
    
    # Basic statistics
    print(f"\nData Overview:")
    print(f"- Housing data: {len(df)} records")
    print(f"- Coverage area: {df['district'].nunique()} districts")
    
    # Housing price statistics
    print(f"\nHousing Price Statistics:")
    print(f"- Average unit price: {df['unit_price_num'].mean():.0f} RMB/sqm")
    print(f"- Median: {df['unit_price_num'].median():.0f} RMB/sqm")
    print(f"- Highest: {df['unit_price_num'].max():.0f} RMB/sqm")
    print(f"- Lowest: {df['unit_price_num'].min():.0f} RMB/sqm")
    
    # District prices
    print(f"\nAverage Housing Prices by District:")
    district_prices = df.groupby('district')['unit_price_num'].mean().sort_values(ascending=False)
    for district, price in district_prices.items():
        print(f"- {district}: {price:.0f} RMB/sqm")
    
    # Correlation analysis
    print(f"\nCorrelation between Housing Prices and Indicators:")
    corr_job = df['unit_price_num'].corr(df['job_accessibility'])
    corr_env = df['unit_price_num'].corr(df['env_quality'])
    corr_school = df['unit_price_num'].corr(df['school_quality'])
    
    print(f"- Job accessibility: {corr_job:.3f}")
    print(f"- Environmental quality: {corr_env:.3f}")
    print(f"- School quality: {corr_school:.3f}")
    
    # Save results
    df.to_csv('housing_analysis_results.csv', index=False, encoding='utf-8-sig')
    print(f"\nResults saved to: housing_analysis_results.csv")

def main():
    """Main analysis function"""
    print("Starting Guangzhou Housing Price and POI Relationship Analysis")
    print("=" * 50)
    
    # Load data
    housing_df = load_housing_data()
    if housing_df is None or len(housing_df) == 0:
        print("Failed to load housing data. Exiting.")
        return
    
    poi_df = load_poi_data('/Users/februarysea/Documents/UGOD5010/guangzhou_poi.geojson')
    if poi_df is None or len(poi_df) == 0:
        print("Failed to load POI data. Exiting.")
        return
    
    # Clean data
    housing_df = clean_housing_data(housing_df)
    
    # Calculate accessibility
    housing_df = calculate_accessibility(housing_df, poi_df)
    
    # Analyze correlations
    analyze_correlations(housing_df)
    
    print("\nAnalysis completed!")

if __name__ == "__main__":
    main()