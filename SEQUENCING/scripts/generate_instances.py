"""Generate the shared 30-instance manifest used by the experiment scripts."""

import csv
from pathlib import Path

from mypackage.utils.instance_suite import generate_instance_specs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = (
    PROJECT_ROOT / "results" / "instance_suite" / "instance_manifest.csv"
)


def main(output_path: Path = MANIFEST_PATH) -> Path:
    specs = generate_instance_specs()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "Instance type",
        "Size class",
        "b (tiers / columns)",
        "Rack shape",
        "Number of positions",
        "Storages",
        "Retrievals",
        "Seed",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=fieldnames)
        writer.writeheader()
        for spec in specs:
            height, length = spec.rack_shape
            writer.writerow(
                {
                    "Instance type": spec.instance_id,
                    "Size class": spec.size_class,
                    "b (tiers / columns)": float(spec.b),
                    "Rack shape": f"{height}x{length}",
                    "Number of positions": spec.nb_positions,
                    "Storages": spec.nb_storages,
                    "Retrievals": spec.nb_retrievals,
                    "Seed": spec.seed,
                }
            )

    print(f"Generated {len(specs)} instance definitions: {output_path}")
    return output_path


if __name__ == "__main__":
    main()
