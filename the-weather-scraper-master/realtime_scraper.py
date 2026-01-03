import time
import requests
import csv
import lxml.html as lh
from datetime import date, datetime
import os
import config
from util.UnitConverter import ConvertToSystem
from util.Parser import Parser
from util.Utils import Utils

def get_existing_data(file_path):
    existing_entries = set()
    if os.path.exists(file_path):
        with open(file_path, 'r', newline='') as csvfile:
            # We assume the first row is header, but DictReader handles that.
            # However, if the file was created with custom headers, we need to be careful.
            # The fieldnames in the CSV are 'Date', 'Time', 'Temperature_C' etc (values from the header row code).
            # But the DictReader will use the first line as keys.
            reader = csv.DictReader(csvfile)
            for row in reader:
                if 'Date' in row and 'Time' in row:
                    existing_entries.add((row['Date'], row['Time']))
    return existing_entries

def scrap_station_realtime(weather_station_url):
    station_name = weather_station_url.split('/')[-1]
    file_name = f'{station_name}.csv'
    unit_system = config.UNIT_SYSTEM
    
    # Internal keys used by the scraper logic
    fieldnames = ['Date', 'Time', 'Temperature', 'Dew_Point', 'Humidity', 'Wind', 'Speed', 'Gust', 'Pressure', 'Precip_Rate', 'Precip_Accum', 'UV', 'Solar']

    # Initialize file with headers if it doesn't exist
    if not os.path.exists(file_name):
        with open(file_name, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            if unit_system == "metric":
                writer.writerow({
                    'Date': 'Date', 'Time': 'Time',
                    'Temperature': 'Temperature_C',
                    'Dew_Point': 'Dew_Point_C',
                    'Humidity': 'Humidity_%',
                    'Wind': 'Wind',
                    'Speed': 'Speed_kmh',
                    'Gust': 'Gust_kmh',
                    'Pressure': 'Pressure_hPa',
                    'Precip_Rate': 'Precip_Rate_mm',
                    'Precip_Accum': 'Precip_Accum_mm',
                    'UV': 'UV',
                    'Solar': 'Solar_w/m2'
                })
            elif unit_system == "imperial":
                writer.writerow({
                    'Date': 'Date', 'Time': 'Time',
                    'Temperature': 'Temperature_F',
                    'Dew_Point': 'Dew_Point_F',
                    'Humidity': 'Humidity_%',
                    'Wind': 'Wind',
                    'Speed': 'Speed_mph',
                    'Gust': 'Gust_mph',
                    'Pressure': 'Pressure_in',
                    'Precip_Rate': 'Precip_Rate_in',
                    'Precip_Accum': 'Precip_Accum_in',
                    'UV': 'UV',
                    'Solar': 'Solar_w/m2'
                })
    
    existing_entries = get_existing_data(file_name)
    
    today = date.today()
    date_string = today.strftime("%Y-%m-%d")
    url = f'{weather_station_url}/table/{date_string}/{date_string}/daily'
    
    print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] Checking {url}...')
    
    try:
        session = requests.Session()
        response = session.get(url, timeout=10)
        
        if response.status_code != 200:
            print(f"  Failed to fetch: status {response.status_code}")
            return

        doc = lh.fromstring(response.content)
        # XPath matching the existing scraper
        history_table = doc.xpath('//*[@id="main-page-content"]/div/div/div/lib-history/div[2]/lib-history-table/div/div/div/table/tbody')
        
        if not history_table:
            print("  No history table found (page might be loading or empty).")
            return

        data_rows = Parser.parse_html_table(date_string, history_table)
        converter = ConvertToSystem(unit_system)
        data_to_write = converter.clean_and_convert(data_rows)
        
        new_count = 0
        with open(file_name, 'a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            for row in data_to_write:
                # Check uniqueness
                if (row['Date'], row['Time']) not in existing_entries:
                    writer.writerow(row)
                    existing_entries.add((row['Date'], row['Time']))
                    new_count += 1
        
        if new_count > 0:
            print(f"  Added {new_count} new rows.")
        else:
            print("  No new rows.")

    except Exception as e:
        print(f"  Error scraping {weather_station_url}: {e}")

def main():
    # Read stations
    if not os.path.exists('stations.txt'):
        print("stations.txt not found.")
        return

    with open('stations.txt', 'r') as f:
        urls = [line.strip() for line in f if line.strip()]

    print(f"Starting real-time scraper for {len(urls)} stations.")
    print("Press Ctrl+C to stop.")

    while True:
        for url in urls:
            scrap_station_realtime(url)
        
        # Check every 5 minutes (300 seconds)
        # Adjust as needed
        wait_seconds = 300 
        # print(f"Sleeping for {wait_seconds} seconds...")
        time.sleep(wait_seconds)

if __name__ == "__main__":
    main()
