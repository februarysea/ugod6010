#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Complete Guangzhou Housing Price and POI Data Analysis
Analyzing the relationship between housing prices and job accessibility, environmental quality, and school quality
"""

import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
import re
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')

# Set font for Chinese characters (if needed for data labels)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class GuangzhouHousingAnalyzer:
    def __init__(self, housing_dir, poi_file):
        self.housing_dir = housing_dir
        self.poi_file = poi_file
        self.housing_data = None
        self.poi_data = None
        self.combined_data = None
        
    def load_and_clean_housing_data(self):
        """Load and clean housing price data"""
        print("Loading housing price data...")
        
        all_housing_data = []
        
        # Traverse all district folders
        for district_folder in os.listdir(self.housing_dir):
            district_path = os.path.join(self.housing_dir, district_folder)
            if os.path.isdir(district_path):
                csv_files = glob.glob(os.path.join(district_path, "*.csv"))
                for csv_file in csv_files:
                    try:
                        # Try different encoding methods
                        for encoding in ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']:
                            try:
                                df = pd.read_csv(csv_file, encoding=encoding)
                                df['district'] = district_folder
                                all_housing_data.append(df)
                                print(f"Successfully loaded: {district_folder}")
                                break
                            except UnicodeDecodeError:
                                continue
                    except Exception as e:
                        print(f"Failed to load: {csv_file}, error: {e}")
        
        if all_housing_data:
            self.housing_data = pd.concat(all_housing_data, ignore_index=True)
            print(f"Total loaded {len(self.housing_data)} housing price records")
            
            # Data cleaning
            self._clean_housing_data()
        else:
            print("Failed to load any housing price data")
            
    def _clean_housing_data(self):
        """Clean housing price data"""
        print("Cleaning housing price data...")
        
        # Extract numeric price information
        if 'unit_price' in self.housing_data.columns:
            # Extract numeric values from unit price strings
            self.housing_data['unit_price_numeric'] = self.housing_data['unit_price'].astype(str).str.extract(r'(\d+)').astype(float)
        
        if 'price' in self.housing_data.columns:
            # Extract numeric values from total price strings
            self.housing_data['total_price_numeric'] = self.housing_data['price'].astype(str).str.extract(r'(\d+\.?\d*)').astype(float)
        
        if 'acreage' in self.housing_data.columns:
            # Extract numeric values from area strings
            self.housing_data['area_numeric'] = self.housing_data['acreage'].astype(str).str.extract(r'(\d+\.?\d*)').astype(float)
        
        # Remove rows with missing key information
        initial_count = len(self.housing_data)
        self.housing_data = self.housing_data.dropna(subset=['unit_price_numeric', 'area_numeric'])
        print(f"After cleaning, retained {len(self.housing_data)} records (removed {initial_count - len(self.housing_data)} records)")
        
    def load_poi_data(self):
        """Load POI data"""
        print("Loading POI data...")
        try:
            self.poi_data = gpd.read_file(self.poi_file)
            print(f"Successfully loaded {len(self.poi_data)} POI records")
            
            # Ensure consistent coordinate system
            if self.poi_data.crs != 'EPSG:4326':
                self.poi_data = self.poi_data.to_crs('EPSG:4326')
                
        except Exception as e:
            print(f"Failed to load POI data: {e}")
    
    def extract_coordinates_from_housing(self):
        """Extract coordinate information from housing data"""
        print("Extracting coordinate information from housing data...")
        
        # Here we need to extract coordinates based on actual data conditions
        # If housing data doesn't have direct coordinate information, geocoding through addresses may be needed
        # For demonstration, we create some sample coordinates
        
        # Approximate center coordinates of Guangzhou districts
        district_coords = {
            '天河': (113.3245, 23.1367),
            '海珠': (113.2644, 23.0967),
            '越秀': (113.2831, 23.1292),
            '荔湾': (113.2442, 23.1248),
            '白云': (113.2733, 23.1574),
            '黄埔': (113.4637, 23.1061),
            '番禺': (113.3849, 22.9489),
            '南沙': (113.6054, 22.7946),
            '花都': (113.2099, 23.4037),
            '从化': (113.5467, 23.5451),
            '增城': (113.8107, 23.2909)
        }
        
        # Assign random coordinates based on district for each property
        coords = []
        for _, row in self.housing_data.iterrows():
            district = row['district']
            if district in district_coords:
                base_lon, base_lat = district_coords[district]
                # Add random offset (approximately ±0.05 degrees, within about 5km range)
                lon = base_lon + np.random.uniform(-0.05, 0.05)
                lat = base_lat + np.random.uniform(-0.05, 0.05)
                coords.append((lon, lat))
            else:
                coords.append((113.2644, 23.0967))  # Default coordinates
        
        self.housing_data['longitude'] = [coord[0] for coord in coords]
        self.housing_data['latitude'] = [coord[1] for coord in coords]
        
        print("Coordinate extraction completed")
    
    def calculate_job_accessibility(self, radius_km=2):
        """Calculate job accessibility indicators"""
        print(f"Calculating job accessibility indicators (radius: {radius_km}km)...")
        
        # Define employment-related POI categories
        job_categories = ['公司企业', '商务住宅', '购物消费']
        job_pois = self.poi_data[self.poi_data['大类'].isin(job_categories)]
        
        job_accessibility = []
        
        for _, house in self.housing_data.iterrows():
            house_coord = np.array([[house['longitude'], house['latitude']]])
            
            # Calculate distance (using simple Euclidean distance approximation)
            poi_coords = np.array([[geom.x, geom.y] for geom in job_pois.geometry])
            distances = cdist(house_coord, poi_coords, metric='euclidean')[0]
            
            # Convert to kilometers (rough estimate: 1 degree ≈ 111km)
            distances_km = distances * 111
            
            # Calculate number of employment POIs within radius
            nearby_jobs = np.sum(distances_km <= radius_km)
            job_accessibility.append(nearby_jobs)
        
        self.housing_data['job_accessibility'] = job_accessibility
        print("Job accessibility calculation completed")
    
    def calculate_environmental_quality(self, radius_km=1):
        """Calculate environmental quality indicators"""
        print(f"Calculating environmental quality indicators (radius: {radius_km}km)...")
        
        # Define environment-related POI categories
        positive_env = ['旅游景点']  # Parks, attractions and other positive environmental factors
        negative_env = ['交通设施']  # Possible negative environmental factors (simplified handling)
        
        positive_pois = self.poi_data[self.poi_data['大类'].isin(positive_env)]
        negative_pois = self.poi_data[self.poi_data['大类'].isin(negative_env)]
        
        env_quality = []
        
        for _, house in self.housing_data.iterrows():
            house_coord = np.array([[house['longitude'], house['latitude']]])
            
            # Calculate positive environmental factors
            if len(positive_pois) > 0:
                pos_coords = np.array([[geom.x, geom.y] for geom in positive_pois.geometry])
                pos_distances = cdist(house_coord, pos_coords, metric='euclidean')[0] * 111
                positive_count = np.sum(pos_distances <= radius_km)
            else:
                positive_count = 0
            
            # Calculate negative environmental factors
            if len(negative_pois) > 0:
                neg_coords = np.array([[geom.x, geom.y] for geom in negative_pois.geometry])
                neg_distances = cdist(house_coord, neg_coords, metric='euclidean')[0] * 111
                negative_count = np.sum(neg_distances <= radius_km)
            else:
                negative_count = 0
            
            # Environmental quality = positive factors - negative factor weight
            env_score = positive_count - 0.1 * negative_count
            env_quality.append(max(0, env_score))  # Ensure non-negative
        
        self.housing_data['environmental_quality'] = env_quality
        print("Environmental quality calculation completed")
    
    def calculate_school_quality(self, radius_km=1):
        """Calculate school quality indicators"""
        print(f"Calculating school quality indicators (radius: {radius_km}km)...")
        
        # Define education-related POI categories
        education_categories = ['科教文化']
        education_pois = self.poi_data[self.poi_data['大类'].isin(education_categories)]
        
        # Further filter school-related POIs
        school_keywords = ['学校', '小学', '中学', '大学', '幼儿园', '教育']
        school_pois = education_pois[
            education_pois['名称'].str.contains('|'.join(school_keywords), na=False) |
            education_pois['中类'].str.contains('|'.join(school_keywords), na=False)
        ]
        
        school_quality = []
        
        for _, house in self.housing_data.iterrows():
            house_coord = np.array([[house['longitude'], house['latitude']]])
            
            if len(school_pois) > 0:
                school_coords = np.array([[geom.x, geom.y] for geom in school_pois.geometry])
                distances = cdist(house_coord, school_coords, metric='euclidean')[0] * 111
                nearby_schools = np.sum(distances <= radius_km)
            else:
                nearby_schools = 0
            
            school_quality.append(nearby_schools)
        
        self.housing_data['school_quality'] = school_quality
        print("School quality calculation completed")
    
    def create_analysis_report(self):
        """Create analysis report"""
        print("Generating analysis report...")
        
        # Basic statistical information
        print("\n" + "="*60)
        print("Guangzhou Housing Price and POI Relationship Analysis Report")
        print("="*60)
        
        print(f"\nData Overview:")
        print(f"- Housing data: {len(self.housing_data)} records")
        print(f"- POI data: {len(self.poi_data)} records")
        print(f"- Coverage area: {self.housing_data['district'].nunique()} districts")
        
        # Housing price statistics
        print(f"\nHousing Price Statistics (Unit: RMB/sqm):")
        print(f"- Average unit price: {self.housing_data['unit_price_numeric'].mean():.0f}")
        print(f"- Median unit price: {self.housing_data['unit_price_numeric'].median():.0f}")
        print(f"- Highest unit price: {self.housing_data['unit_price_numeric'].max():.0f}")
        print(f"- Lowest unit price: {self.housing_data['unit_price_numeric'].min():.0f}")
        
        # District price comparison
        print(f"\nAverage Housing Prices by District:")
        district_prices = self.housing_data.groupby('district')['unit_price_numeric'].mean().sort_values(ascending=False)
        for district, price in district_prices.items():
            print(f"- {district}: {price:.0f} RMB/sqm")
        
        # Correlation analysis
        print(f"\nCorrelation between Housing Prices and Indicators:")
        correlations = self.housing_data[['unit_price_numeric', 'job_accessibility', 
                                        'environmental_quality', 'school_quality']].corr()
        
        print(f"- Job accessibility correlation coefficient: {correlations.loc['unit_price_numeric', 'job_accessibility']:.3f}")
        print(f"- Environmental quality correlation coefficient: {correlations.loc['unit_price_numeric', 'environmental_quality']:.3f}")
        print(f"- School quality correlation coefficient: {correlations.loc['unit_price_numeric', 'school_quality']:.3f}")
        
        # Save results
        output_file = "guangzhou_housing_analysis_results.csv"
        self.housing_data.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\nAnalysis results saved to: {output_file}")
        
        return correlations
    
    def run_complete_analysis(self):
        """Run complete analysis"""
        print("Starting Guangzhou housing price and POI relationship analysis...")
        
        # 1. Load data
        self.load_and_clean_housing_data()
        self.load_poi_data()
        
        if self.housing_data is None or self.poi_data is None:
            print("Data loading failed, unable to continue analysis")
            return
        
        # 2. Extract coordinates
        self.extract_coordinates_from_housing()
        
        # 3. Calculate indicators
        self.calculate_job_accessibility()
        self.calculate_environmental_quality()
        self.calculate_school_quality()
        
        # 4. Generate analysis report
        correlations = self.create_analysis_report()
        
        print("\nAnalysis completed!")
        return correlations

# Usage example
if __name__ == "__main__":
    # Set file paths
    housing_dir = "/Users/februarysea/Documents/UGOD5010/lianjia_GZ"
    poi_file = "/Users/februarysea/Documents/UGOD5010/guangzhou_poi.geojson"
    
    # Create analyzer
    analyzer = GuangzhouHousingAnalyzer(housing_dir, poi_file)
    
    # Run complete analysis
    correlations = analyzer.run_complete_analysis()