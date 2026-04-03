import os
import shutil

# 1. Map source directories to their required filename prefixes
directory_mapping = {
    "course_finetune_Anas": "Anas_course",
    "course_finetune_Vlad": "Vlad_course",
    "voice_wBuilding_Anas": "Anas_building",
    "voice_wBuilding_Vlad": "Vlad_building"
}

target_dir = "carleton_audio"

def compile_audio_dataset():
    # 2. Create the target directory
    os.makedirs(target_dir, exist_ok=True)
    print(f"Target directory '{target_dir}' is ready.\n")

    total_copied = 0

    # 3. Iterate through each mapped directory
    for source_dir, prefix in directory_mapping.items():
        if not os.path.exists(source_dir):
            print(f"⚠️ Warning: Source directory '{source_dir}' not found. Skipping.")
            continue

        # Filter for .m4a files and sort them alphabetically for consistent ordering
        files = [f for f in os.listdir(source_dir) if f.endswith(".m4a")]
        files.sort()

        if not files:
            print(f"⚠️ Warning: No .m4a files found in '{source_dir}'.")
            continue

        # 4. Copy and rename sequentially
        for index, filename in enumerate(files, start=1):
            source_path = os.path.join(source_dir, filename)
            
            # Format with a two-digit zero-pad (e.g., Anas_course_01.m4a)
            new_filename = f"{prefix}_{index:02d}.m4a"
            target_path = os.path.join(target_dir, new_filename)
            
            shutil.copy2(source_path, target_path)
            print(f"Copied: {filename}  ->  {new_filename}")
            total_copied += 1

    print(f"\n✅ Success! {total_copied} files compiled into '{target_dir}'.")

if __name__ == "__main__":
    compile_audio_dataset()