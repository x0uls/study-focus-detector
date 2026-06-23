import fiftyone as fo
import fiftyone.zoo as foz

# Pull labeled images for Book and Mobile phone from Open Images V7
dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="train",
    label_types=["detections"],
    classes=["Book", "Mobile phone"],
    max_samples=600,   # adjust based on how much you want; start smaller to test
    dataset_name="study_focus_data",
    shuffle=True,
    seed=42
)

print(dataset)

# Export to YOLO format directly into your project's data folder
dataset.export(
    export_dir="data/raw/openimages_export",
    dataset_type=fo.types.YOLOv5Dataset,
    label_field="ground_truth"
)

print("Export complete. Check data/raw/openimages_export")