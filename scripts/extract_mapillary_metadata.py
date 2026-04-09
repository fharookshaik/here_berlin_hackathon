import os
import csv
import re

INPUT_DIR = "berlin_hackathon_data/mapillary_images"
OUTPUT_FILE = "mapillary_metadata.csv"


def parse_filename(filename):
    pattern = (
        r"pt(\d+)_(\d+)_id(\d+)_(\d{8})_(\d{6})_lat(-?\d+\.\d+)_lon(-?\d+\.\d+)\.jpg"
    )
    match = re.match(pattern, filename)
    if match:
        reference_id = match.group(1)
        seq_num = match.group(2)
        image_id = match.group(3)
        date = match.group(4)
        time = match.group(5)
        latitude = match.group(6)
        longitude = match.group(7)

        formatted_date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
        formatted_time = f"{time[:2]}:{time[2:4]}:{time[4:]}"

        return {
            "reference_id": f"pt{reference_id}",
            "sequence_number": seq_num,
            "image_id": image_id,
            "date": formatted_date,
            "time": formatted_time,
            "latitude": latitude,
            "longitude": longitude,
        }
    return None


def main():
    files = sorted(os.listdir(INPUT_DIR))

    with open(OUTPUT_FILE, "w", newline="") as csvfile:
        fieldnames = [
            "reference_id",
            "sequence_number",
            "image_id",
            "date",
            "time",
            "latitude",
            "longitude",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        count = 0
        for filename in files:
            if filename.endswith(".jpg"):
                data = parse_filename(filename)
                if data:
                    writer.writerow(data)
                    count += 1
                else:
                    print(f"Failed to parse: {filename}")

    print(f"Extracted metadata for {count} images to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
