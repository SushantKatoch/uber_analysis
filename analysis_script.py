import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Create analysis results directory
os.makedirs('analysis_results', exist_ok=True)
os.makedirs('analysis_results/visualizations', exist_ok=True)

# Read the dataset
print("Loading the NCR ride bookings dataset...")
df = pd.read_csv('ncr_ride_bookings.csv')

print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Data cleaning and preprocessing
print("\nPerforming initial data exploration...")

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Clean numeric columns that may have 'null' strings
numeric_columns = ['Avg VTAT', 'Avg CTAT', 'Booking Value', 'Ride Distance', 
                  'Driver Ratings', 'Customer Rating']

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Extract additional features
df['Hour'] = pd.to_datetime(df['Time']).dt.hour
df['Day_of_Week'] = df['Date'].dt.day_name()
df['Month'] = df['Date'].dt.month_name()

# Analysis and Visualization
print("\nGenerating visualizations...")

# Set style for matplotlib
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# 1. Booking Status Distribution
fig, ax = plt.subplots(figsize=(10, 6))
booking_status_counts = df['Booking Status'].value_counts()
ax.bar(booking_status_counts.index, booking_status_counts.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
ax.set_title('Distribution of Booking Status', fontsize=16, fontweight='bold')
ax.set_xlabel('Booking Status')
ax.set_ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('analysis_results/visualizations/booking_status_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Vehicle Type Distribution
fig, ax = plt.subplots(figsize=(10, 6))
vehicle_type_counts = df['Vehicle Type'].value_counts()
ax.pie(vehicle_type_counts.values, labels=vehicle_type_counts.index, autopct='%1.1f%%', startangle=90)
ax.set_title('Distribution of Vehicle Types', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('analysis_results/visualizations/vehicle_type_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Bookings by Hour of Day
fig, ax = plt.subplots(figsize=(12, 6))
hourly_bookings = df['Hour'].value_counts().sort_index()
ax.plot(hourly_bookings.index, hourly_bookings.values, marker='o', linewidth=2, markersize=8)
ax.set_title('Number of Bookings by Hour of Day', fontsize=16, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Number of Bookings')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('analysis_results/visualizations/bookings_by_hour.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Bookings by Day of Week
fig, ax = plt.subplots(figsize=(12, 6))
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
df_day_counts = df['Day_of_Week'].value_counts().reindex(day_order)
ax.bar(df_day_counts.index, df_day_counts.values, color=sns.color_palette("viridis", len(df_day_counts)))
ax.set_title('Number of Bookings by Day of Week', fontsize=16, fontweight='bold')
ax.set_xlabel('Day of Week')
ax.set_ylabel('Number of Bookings')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('analysis_results/visualizations/bookings_by_day.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. Average Booking Value by Vehicle Type
fig, ax = plt.subplots(figsize=(12, 6))
avg_booking_value_by_vehicle = df.groupby('Vehicle Type')['Booking Value'].mean().sort_values(ascending=False)
ax.bar(avg_booking_value_by_vehicle.index, avg_booking_value_by_vehicle.values, color=sns.color_palette("Set2"))
ax.set_title('Average Booking Value by Vehicle Type', fontsize=16, fontweight='bold')
ax.set_xlabel('Vehicle Type')
ax.set_ylabel('Average Booking Value')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('analysis_results/visualizations/avg_booking_value_by_vehicle.png', dpi=300, bbox_inches='tight')
plt.close()

# 6. Ride Distance Distribution
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(df['Ride Distance'].dropna(), bins=50, edgecolor='black', alpha=0.7, color='#FF9AA2')
ax.set_title('Distribution of Ride Distance', fontsize=16, fontweight='bold')
ax.set_xlabel('Ride Distance (km)')
ax.set_ylabel('Frequency')
plt.tight_layout()
plt.savefig('analysis_results/visualizations/ride_distance_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 7. Driver vs Customer Ratings Comparison
fig, ax = plt.subplots(figsize=(10, 6))
df_ratings = df[['Driver Ratings', 'Customer Rating']].dropna()
if not df_ratings.empty:
    ax.scatter(df_ratings['Driver Ratings'], df_ratings['Customer Rating'], alpha=0.6, color='#80CBC4')
    ax.set_title('Driver Ratings vs Customer Ratings', fontsize=16, fontweight='bold')
    ax.set_xlabel('Driver Ratings')
    ax.set_ylabel('Customer Rating')
    # Add diagonal line for reference
    min_val = min(df_ratings.min())
    max_val = max(df_ratings.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5, label='Perfect Correlation')
    ax.legend()
    plt.tight_layout()
    plt.savefig('analysis_results/visualizations/ratings_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

# 8. Payment Method Distribution
fig, ax = plt.subplots(figsize=(10, 6))
payment_counts = df['Payment Method'].value_counts()
ax.bar(payment_counts.index, payment_counts.values, color=sns.color_palette("pastel"))
ax.set_title('Distribution of Payment Methods', fontsize=16, fontweight='bold')
ax.set_xlabel('Payment Method')
ax.set_ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('analysis_results/visualizations/payment_method_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 9. Booking Status vs Vehicle Type Heatmap
fig, ax = plt.subplots(figsize=(12, 8))
pivot_table = pd.crosstab(df['Vehicle Type'], df['Booking Status'])
sns.heatmap(pivot_table, annot=True, fmt='d', cmap='YlGnBu', ax=ax)
ax.set_title('Booking Status vs Vehicle Type', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('analysis_results/visualizations/booking_status_vs_vehicle_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

# 10. Monthly Trends (if we have sufficient data spanning months)
if 'Month' in df.columns:
    fig, ax = plt.subplots(figsize=(14, 6))
    monthly_counts = df.groupby(['Month', 'Booking Status']).size().unstack(fill_value=0)
    monthly_counts.plot(kind='bar', stacked=True, ax=ax, colormap='Set3')
    ax.set_title('Monthly Booking Trends by Status', fontsize=16, fontweight='bold')
    ax.set_xlabel('Month')
    ax.set_ylabel('Number of Bookings')
    plt.xticks(rotation=45)
    plt.legend(title='Booking Status')
    plt.tight_layout()
    plt.savefig('analysis_results/visualizations/monthly_trends.png', dpi=300, bbox_inches='tight')
    plt.close()

print("Visualizations saved successfully!")

# Generate interactive Plotly visualizations
print("Generating interactive visualizations...")

# Interactive booking status distribution
fig = px.pie(df, names='Booking Status', title='Interactive: Distribution of Booking Status',
             color_discrete_sequence=px.colors.qualitative.Set3)
fig.write_html('analysis_results/visualizations/interactive_booking_status.html')

# Interactive vehicle type distribution
fig = px.histogram(df, x='Vehicle Type', title='Interactive: Distribution of Vehicle Types',
                   color='Vehicle Type', color_discrete_sequence=px.colors.qualitative.Vivid)
fig.update_layout(xaxis={'categoryorder':'total descending'})
fig.write_html('analysis_results/visualizations/interactive_vehicle_types.html')

# Interactive hourly trend
hourly_data = df.groupby(['Hour', 'Booking Status']).size().reset_index(name='count')
fig = px.line(hourly_data, x='Hour', y='count', color='Booking Status',
              title='Interactive: Hourly Booking Trends by Status',
              markers=True)
fig.write_html('analysis_results/visualizations/interactive_hourly_trends.html')

# Interactive average booking value by vehicle type
avg_booking_value = df.groupby('Vehicle Type')['Booking Value'].mean().reset_index()
fig = px.bar(avg_booking_value, x='Vehicle Type', y='Booking Value',
             title='Interactive: Average Booking Value by Vehicle Type',
             color='Booking Value', color_continuous_scale='Viridis')
fig.write_html('analysis_results/visualizations/interactive_avg_booking_value.html')

print("Interactive visualizations saved successfully!")

# Create comprehensive analysis report
print("Generating analysis report...")

report_content = f"""
NCR Ride Bookings Comprehensive Analysis Report
===============================================

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Dataset Overview:
-----------------
- Total Records: {len(df):,}
- Date Range: {df['Date'].min()} to {df['Date'].max()}
- Unique Customers: {df['Customer ID'].nunique():,}
- Unique Vehicles: {df['Vehicle Type'].nunique():,}
- Total Booking Value: ₹{df['Booking Value'].sum():,.2f} (excluding nulls)

Key Findings:
-------------

1. Booking Status Distribution:
   - Completed bookings: {len(df[df['Booking Status'] == 'Completed']):,} ({len(df[df['Booking Status'] == 'Completed'])/len(df)*100:.1f}%)
   - No Driver Found: {len(df[df['Booking Status'] == 'No Driver Found']):,} ({len(df[df['Booking Status'] == 'No Driver Found'])/len(df)*100:.1f}%)
   - Incomplete rides: {len(df[df['Booking Status'] == 'Incomplete']):,} ({len(df[df['Booking Status'] == 'Incomplete'])/len(df)*100:.1f}%)

2. Vehicle Type Popularity:
   - Most popular: {df['Vehicle Type'].mode()[0]} ({df['Vehicle Type'].value_counts().iloc[0]:,} bookings)
   - Top 3 vehicles: {', '.join(df['Vehicle Type'].value_counts().head(3).index.tolist())}

3. Temporal Patterns:
   - Peak hour: {df['Hour'].mode()[0]}:00 (with {df['Hour'].value_counts().iloc[0]} bookings)
   - Busiest day: {df['Day_of_Week'].mode()[0]} (with {df['Day_of_Week'].value_counts().iloc[0]} bookings)

4. Financial Metrics:
   - Average booking value: ₹{df['Booking Value'].mean():.2f}
   - Highest average by vehicle: ₹{df.groupby('Vehicle Type')['Booking Value'].mean().max():.2f} ({df.groupby('Vehicle Type')['Booking Value'].mean().idxmax()})
   - Total revenue potential: ₹{df['Booking Value'].sum():,.2f}

5. Service Quality:
   - Average driver rating: {df['Driver Ratings'].mean():.2f}
   - Average customer rating: {df['Customer Rating'].mean():.2f}
   - Most common payment method: {df['Payment Method'].mode()[0] if df['Payment Method'].mode().any() else 'N/A'}

Business Insights:
------------------

1. Peak Hours: The service experiences highest demand during {df['Hour'].value_counts().head(3).index.tolist()} hours, suggesting optimal driver allocation during these periods.

2. Vehicle Preference: {df['Vehicle Type'].mode()[0]} is the most preferred vehicle type, indicating strong demand for this category.

3. Completion Rate: {(len(df[df['Booking Status'] == 'Completed'])/len(df)*100):.1f}% of bookings are completed, with {(len(df[df['Booking Status'] == 'No Driver Found'])/len(df)*100):.1f}% failing due to lack of drivers.

4. Revenue Opportunities: {df.groupby('Vehicle Type')['Booking Value'].mean().idxmax()} generates the highest average revenue per trip, suggesting premium pricing strategy for this vehicle type.

5. Service Improvements: Addressing the 'No Driver Found' issue should be a priority as it represents {(len(df[df['Booking Status'] == 'No Driver Found'])/len(df)*100):.1f}% of failed bookings.

Recommendations:
---------------

1. Increase driver availability during peak hours ({df['Hour'].value_counts().head(3).index.tolist()}) to reduce 'No Driver Found' instances.

2. Optimize pricing for {df.groupby('Vehicle Type')['Booking Value'].mean().idxmax()} vehicles given their higher revenue potential.

3. Focus on improving completion rates by addressing the root causes of incomplete rides and no-driver-found scenarios.

4. Leverage the popularity of {df['Vehicle Type'].mode()[0]} to enhance marketing and customer acquisition strategies.

5. Implement incentive programs during low-demand hours/days to balance the load distribution.

Technical Details:
------------------
- Dataset Size: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB
- Missing Values: 
  - Avg VTAT: {df['Avg VTAT'].isna().sum()} ({df['Avg VTAT'].isna().sum()/len(df)*100:.1f}%)
  - Avg CTAT: {df['Avg CTAT'].isna().sum()} ({df['Avg CTAT'].isna().sum()/len(df)*100:.1f}%)
  - Booking Value: {df['Booking Value'].isna().sum()} ({df['Booking Value'].isna().sum()/len(df)*100:.1f}%)
"""

# Save the report
with open('analysis_results/analysis_report.txt', 'w', encoding='utf-8') as f:
    f.write(report_content)

print("Analysis report saved successfully!")
print("\nAnalysis complete! Files created:")
print("- Visualizations saved in 'analysis_results/visualizations/' folder")
print("- Analysis report saved as 'analysis_results/analysis_report.txt'")
print("- Interactive HTML visualizations also available in the visualizations folder")