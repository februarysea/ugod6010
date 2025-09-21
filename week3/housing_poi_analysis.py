#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Guangzhou Housing Price and POI Data Analysis
Analyzing the relationship between housing prices and job accessibility, environmental quality, and school quality
"""

import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import BallTree
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Set font for Chinese characters (if needed for data labels)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class HousingPOIAnalyzer:
    def __init__(self, housing_dir, poi_file):
        self.housing_dir = housing_dir
        self.poi_file = poi_file
        self.housing_data = None
        self.poi_data = None
        self.combined_data = None
        
    def load_housing_data(self):
        """Load housing price data from all districts"""
        print("Loading housing price data...")
        
        # Get all district CSV files
        import os
        import glob
        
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
                                print(f"Successfully loaded: {csv_file} (encoding: {encoding})")
                                break
                            except UnicodeDecodeError:
                                continue
                    except Exception as e:
                        print(f"Failed to load: {csv_file}, error: {e}")
        
        if all_housing_data:
            self.housing_data = pd.concat(all_housing_data, ignore_index=True)
            print(f"Total loaded {len(self.housing_data)} housing price records")
            print("Housing data columns:", self.housing_data.columns.tolist())
            print("Housing data sample:")
            print(self.housing_data.head())
        else:
            print("Failed to load any housing price data")
            
    def load_poi_data(self):
        """Load POI data"""
        print("Loading POI data...")
        try:
            self.poi_data = gpd.read_file(self.poi_file)
            print(f"Successfully loaded {len(self.poi_data)} POI records")
            print("POI data columns:", self.poi_data.columns.tolist())
            print("POI data sample:")
            print(self.poi_data.head())
            
            # View POI category distribution
            print("\nPOI major category distribution:")
            print(self.poi_data['大类'].value_counts())
            
        except Exception as e:
            print(f"Failed to load POI data: {e}")
    
    def clean_housing_data(self):
        """Clean housing price data"""
        if self.housing_data is None:
            print("Please load housing price data first")
            return
            
        print("Cleaning housing price data...")
        
        # Display original data information
        print("Original data shape:", self.housing_data.shape)
        print("Original data columns:", self.housing_data.columns.tolist())
        
        # Check price columns
        price_columns = [col for col in self.housing_data.columns if 'price' in col.lower() or '价格' in col or '单价' in col]
        print("Possible price columns:", price_columns)
        
        # Check area columns
        area_columns = [col for col in self.housing_data.columns if 'area' in col.lower() or '面积' in col or 'acreage' in col]
        print("Possible area columns:", area_columns)
        
        return self.housing_data
    
    def analyze_data_structure(self):
        """Analyze data structure"""
        print("="*50)
        print("Data Structure Analysis")
        print("="*50)
        
        # Load data
        self.load_housing_data()
        self.load_poi_data()
        
        # Clean housing price data
        if self.housing_data is not None:
            self.clean_housing_data()
        
        print("\nAnalysis completed!")

# Usage example
if __name__ == "__main__":
    # Set file paths
    housing_dir = "/Users/februarysea/Documents/UGOD5010/lianjia_GZ"
    poi_file = "/Users/februarysea/Documents/UGOD5010/guangzhou_poi.geojson"
    
    # Create analyzer
    analyzer = HousingPOIAnalyzer(housing_dir, poi_file)
    
    # Analyze data structure
    analyzer.analyze_data_structure()