"""Fixed-mask Fa used by SP-KAN test.py, evaluated on the input mask grid."""
import numpy as np
from skimage import measure

def gt_centroids(mask):
    return [region.centroid for region in measure.regionprops(measure.label(mask, connectivity=2))]

class SPKANFalseAlarm:
    def __init__(self):
        self.pixels = 0
        self.false_pixels = 0
        self.false_pixels_by_label = 0
        self.matched = 0
        self.targets = 0

    def update(self, prediction, centers):
        regions = measure.regionprops(measure.label(prediction, connectivity=2))
        areas = [int(region.area) for region in regions]
        matched_areas = []
        for center in centers:
            for index, region in enumerate(regions):
                if np.linalg.norm(np.subtract(region.centroid, center)) < 3:
                    matched_areas.append(int(regions.pop(index).area))
                    break
        # Official test.py excludes regions by area value, including ties.
        self.false_pixels += sum(area for area in areas if area not in matched_areas)
        self.false_pixels_by_label += sum(int(region.area) for region in regions)
        self.matched += len(matched_areas)
        self.targets += len(centers)
        self.pixels += prediction.size

    def result(self):
        return dict(fa=self.false_pixels * 1e6 / self.pixels,
                    false_pixels=self.false_pixels, false_pixels_by_label=self.false_pixels_by_label,
                    pixels=self.pixels, centroid_matches=self.matched, targets=self.targets)


def main():
    import argparse
    import json
    from pathlib import Path
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Directory of fixed, binary PNG predictions")
    parser.add_argument("ground_truth", type=Path, help="Directory of binary PNG labels")
    parser.add_argument("split", type=Path, help="Manifest containing all test image IDs")
    args = parser.parse_args()

    def read_mask(directory, identifier):
        with Image.open(directory / f"{identifier}.png") as image:
            pixels = np.asarray(image.convert("L"))
        if not np.isin(pixels, [0, 1, 255]).all():
            raise ValueError(f"Expected binary mask: {directory / identifier}.png")
        return pixels != 0

    names = args.split.read_text().split()
    if not names or len(names) != len(set(names)):
        parser.error("The test split must contain at least one ID and have no duplicates.")
    metric = SPKANFalseAlarm()
    for name in names:
        pred = read_mask(args.predictions, name)
        truth = read_mask(args.ground_truth, name)
        if pred.shape != truth.shape:
            raise ValueError(f"Mismatched mask size for {name}")
        metric.update(pred, gt_centroids(truth))
    print(json.dumps(dict(images=len(names), fa_unit="per_million_pixels",
                          **metric.result()), indent=2))


if __name__ == "__main__":
    main()
