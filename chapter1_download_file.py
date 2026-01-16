import requests
import os
from tqdm import tqdm


class EfficientCSVLoader:
    """Efficiently download large CSV files from URLs with progress tracking."""
    
    def download_complete_file(self, url: str, output_file: str) -> str:
        """
        Download complete file directly to disk with progress bar.
        Most memory-efficient method for large files.
        
        Args:
            url: URL to download from
            output_file: Local filename to save to
            
        Returns:
            Path to downloaded file
        """
        print(f"Downloading complete file from: {url}")
        print(f"Saving to: {output_file}")
        
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        # Get total file size if available
        total_size = int(response.headers.get('content-length', 0))
        
        # Download to file with progress bar
        with open(output_file, 'wb') as file, tqdm(
            desc=os.path.basename(output_file),
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as progress_bar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    file.write(chunk)
                    progress_bar.update(len(chunk))
        
        file_size_mb = os.path.getsize(output_file) / 1024 / 1024
        print(f"Download complete! File size: {file_size_mb:.1f} MB")
        return output_file


def main():
    """Download Chicago taxi dataset."""
    loader = EfficientCSVLoader()
    
    # URL for Chicago taxi data
    url_2021 = "https://data.cityofchicago.org/api/views/9kgb-ykyt/rows.csv?accessType=DOWNLOAD"
    
    print("=== Downloading Chicago Taxi 2021 Dataset ===")
    complete_file = loader.download_complete_file(url_2021, "chicago_taxi_2021_complete.csv")
    print(f"\n Dataset ready: {complete_file}")

    url_2024 = "https://data.cityofchicago.org/api/views/ajtu-isnz/rows.csv?accessType=DOWNLOAD"

    print("=== Downloading Chicago Taxi 2024 Dataset ===")
    complete_file = loader.download_complete_file(url_2024, "chicago_taxi_2024_complete.csv")
    print(f"\n Dataset ready: {complete_file}")

if __name__ == "__main__":
    main()
