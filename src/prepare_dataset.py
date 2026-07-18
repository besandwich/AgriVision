import os
import shutil


SOURCE_DIR = "dataset"

OUTPUT_DIR = "dataset/tomato_dataset"


TRAIN_SOURCE = os.path.join(SOURCE_DIR, "train")
VAL_SOURCE = os.path.join(SOURCE_DIR, "val")


TRAIN_DEST = os.path.join(OUTPUT_DIR, "train")
VAL_DEST = os.path.join(OUTPUT_DIR, "val")


os.makedirs(TRAIN_DEST, exist_ok=True)
os.makedirs(VAL_DEST, exist_ok=True)


print("Dataset folders created successfully")
# Find tomato classes

classes = os.listdir(TRAIN_SOURCE)

tomato_classes = []

for class_name in classes:
    if class_name.startswith("Tomato"):
        tomato_classes.append(class_name)


print("Tomato classes found:")
for c in tomato_classes:
    print(c)

print("Total:", len(tomato_classes))

# Copy tomato training and validation folders

for class_name in tomato_classes:

    # Source paths
    train_source_path = os.path.join(TRAIN_SOURCE, class_name)
    val_source_path = os.path.join(VAL_SOURCE, class_name)

    # Destination paths
    train_dest_path = os.path.join(TRAIN_DEST, class_name)
    val_dest_path = os.path.join(VAL_DEST, class_name)

    # Copy folders
    shutil.copytree(
        train_source_path,
        train_dest_path,
        dirs_exist_ok=True
    )

    shutil.copytree(
        val_source_path,
        val_dest_path,
        dirs_exist_ok=True
    )

    print(f"Copied: {class_name}")


print("\nTomato dataset preparation completed!")