import os

def rename_sam_masks():
    # Configuration
    base_path = "/home/pkc/MM/SAMEG-Polyp-Segmentation/dataset/TestDataset/"
    
    # List of the 5 dataset folders
    datasets = [
        "Kvasir",
        "CVC-ClinicDB",
        "CVC-300",
        "CVC-ColonDB",
        "ETIS-LaribPolypDB"
    ]

    print(f"Starting file renaming in {base_path}...\n")

    for dataset in datasets:
        mask_dir = os.path.join(base_path, dataset, "sam_masks")
        
        # Check if directory exists
        if not os.path.exists(mask_dir):
            print(f"⚠️  Skipping {dataset}: Folder not found ({mask_dir})")
            continue
            
        print(f"📂 Processing {dataset}...")
        
        # Get list of files
        files = os.listdir(mask_dir)
        count = 0
        
        for filename in files:
            # Check if file has the prefix structure (contains an underscore)
            if "_" in filename and filename.endswith(".npy"):
                # Logic: Split at the first underscore and keep the second part
                # Example: "000019_168.npy" -> ["000019", "168.npy"]
                new_name = filename.split("_", 1)[1]
                
                old_path = os.path.join(mask_dir, filename)
                new_path = os.path.join(mask_dir, new_name)
                
                # Rename the file
                os.rename(old_path, new_path)
                count += 1
        
        print(f"   ✅ Renamed {count} files in {dataset}")

    print("\n🎉 All done!")

if __name__ == "__main__":
    rename_sam_masks()
