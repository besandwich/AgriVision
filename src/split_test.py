import os
import shutil
import random


DATASET_DIR = "dataset/tomato_dataset"

VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")


os.makedirs(TEST_DIR, exist_ok=True)


TEST_RATIO = 0.2


classes = os.listdir(VAL_DIR)


for class_name in classes:

    class_val_path = os.path.join(VAL_DIR, class_name)

    class_test_path = os.path.join(TEST_DIR, class_name)

    os.makedirs(class_test_path, exist_ok=True)


    images = os.listdir(class_val_path)

    random.shuffle(images)


    test_count = int(len(images) * TEST_RATIO)


    test_images = images[:test_count]


    for image in test_images:

        source = os.path.join(class_val_path, image)

        destination = os.path.join(class_test_path, image)

        shutil.move(source, destination)


    print(f"{class_name}: {test_count} images moved")


print("\nTest dataset created!")