import os

for root, dirs, files in os.walk("data1a"):
    print("\nFolder:", root)
    print("Subfolders:", dirs)
    print("Files:", len(files))