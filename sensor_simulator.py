import time
import pandas as pd
import numpy as np
import os
from datetime import datetime

# Configuration
csv_file = "d:/hack/sensor_data.csv"
update_interval = 5  # Seconds between updates (simulating real-time)

def generate_reading(timestamp):
    # Simulate time-based pattern (0-23 hour)
    hour = timestamp.hour
    day_cycle = np.sin(hour * 2 * np.pi / 24)
    
    # 1. Energy Consumption (Higher in evenings, noisy)
    # Base load + daily cycle + random noise
    consumption = 50 + 20 * day_cycle + np.random.normal(0, 5)
    consumption = np.clip(consumption, 0, 100) # Clip to 0-100 scale
    
    return {
        'timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
        'consumption': round(consumption, 2)
    }

def main():
    print(f"Starting Sensor Simulator... Writing to {csv_file}")
    
    # Create file with header if it doesn't exist
    if not os.path.exists(csv_file):
        df = pd.DataFrame(columns=['timestamp', 'consumption'])
        df.to_csv(csv_file, index=False)
        print("Created new CSV file.")

    while True:
        try:
            now = datetime.now()
            reading = generate_reading(now)
            
            # Append to CSV
            df = pd.DataFrame([reading])
            df.to_csv(csv_file, mode='a', header=False, index=False)
            
            print(f"Logged: {reading}")
            
            time.sleep(update_interval)
            
        except KeyboardInterrupt:
            print("\nSimulator stopped.")
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(5)

if __name__ == "__main__":
    main()
