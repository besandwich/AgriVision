import os

DATASET_PATH = "dataset"

TRAIN_PATH = os.path.join(DATASET_PATH, "train")

all_classes = os.listdir(TRAIN_PATH)

tomato_classes = []

for class_name in all_classes:
    if class_name.startswith("Tomato"):
        tomato_classes.append(class_name)


print("\nTomato Dataset Summary\n")

total_images = 0

for class_name in tomato_classes:
    class_path = os.path.join(TRAIN_PATH, class_name)

    images = os.listdir(class_path)

    count = len(images)

    total_images += count

    print(f"{class_name}: {count} images")


print("\nTotal Tomato Images:", total_images)
print("Total Tomato Classes:", len(tomato_classes))