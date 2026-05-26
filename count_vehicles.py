import argparse
import csv
from pathlib import Path
from typing import Iterable, List

import cv2
from ultralytics import YOLO

COCO_NAMES = [
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
]

DEFAULT_VEHICLE_NAMES = ["car", "motorcycle", "bus", "truck"]


def parse_class_list(raw: str | None) -> List[int]:
    if not raw:
        return [COCO_NAMES.index(name) for name in DEFAULT_VEHICLE_NAMES]

    parts = [part.strip() for part in raw.split(",") if part.strip()]
    ids: List[int] = []
    for part in parts:
        if part.isdigit():
            ids.append(int(part))
            continue
        if part not in COCO_NAMES:
            raise ValueError(f"Unknown class name: {part}")
        ids.append(COCO_NAMES.index(part))
    return sorted(set(ids))


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def get_video_meta(source: str) -> tuple[int, int, float] | None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        return None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return width, height, fps


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    ensure_parent_dir(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["track_id", "class_id", "class_name", "first_frame"])
        writer.writeheader()
        writer.writerows(rows)


def render_overlay(frame, total_count: int, class_counts: dict[int, int]) -> None:
    lines = [f"Total: {total_count}"]
    for class_id, count in sorted(class_counts.items()):
        lines.append(f"{COCO_NAMES[class_id]}: {count}")

    y = 30
    for line in lines:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        y += 30


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Count vehicles in a video using YOLO tracking.")
    parser.add_argument("--source", required=True, help="Path to video file or camera index.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model or local weights path.")
    parser.add_argument("--classes", help="Comma-separated list of class ids or names.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold.")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Tracker config for YOLO track mode.")
    parser.add_argument("--save", default="runs/counts/output.mp4", help="Output video path.")
    parser.add_argument("--no-save", action="store_true", help="Disable output video saving.")
    parser.add_argument("--save-csv", default="runs/counts/tracks.csv", help="CSV file to save unique tracks.")
    parser.add_argument("--show", action="store_true", help="Show the video window while processing.")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = no limit).")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    class_ids = parse_class_list(args.classes)
    class_id_set = set(class_ids)

    source = args.source
    if source.isdigit():
        source_value: str | int = int(source)
    else:
        source_value = source

    output_path = Path(args.save)
    if args.no_save:
        output_path = None

    video_meta = None
    if isinstance(source_value, str):
        video_meta = get_video_meta(source_value)

    if output_path:
        ensure_parent_dir(output_path)

    model = YOLO(args.model)

    results = model.track(
        source=source_value,
        stream=True,
        persist=True,
        conf=args.conf,
        iou=args.iou,
        classes=class_ids,
        tracker=args.tracker,
        verbose=False,
    )

    writer = None
    if output_path and video_meta:
        width, height, fps = video_meta
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    seen_ids: set[int] = set()
    class_counts: dict[int, int] = {class_id: 0 for class_id in class_ids}
    track_rows: list[dict] = []
    frame_idx = 0

    try:
        for result in results:
            frame_idx += 1
            annotated = result.plot()
            if result.boxes is not None and result.boxes.id is not None:
                ids = result.boxes.id.cpu().tolist()
                classes = result.boxes.cls.cpu().tolist()
                for track_id, class_id in zip(ids, classes):
                    class_id = int(class_id)
                    track_id = int(track_id)
                    if class_id not in class_id_set:
                        continue
                    if track_id not in seen_ids:
                        seen_ids.add(track_id)
                        class_counts[class_id] += 1
                        track_rows.append(
                            {
                                "track_id": track_id,
                                "class_id": class_id,
                                "class_name": COCO_NAMES[class_id],
                                "first_frame": frame_idx,
                            }
                        )

            render_overlay(annotated, len(seen_ids), class_counts)

            if writer is not None:
                writer.write(annotated)

            if args.show:
                cv2.imshow("Vehicle Counter", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.max_frames and frame_idx >= args.max_frames:
                break
    finally:
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if args.save_csv:
        write_csv(Path(args.save_csv), track_rows)

    print("Done.")
    print(f"Total unique objects: {len(seen_ids)}")
    for class_id in class_ids:
        print(f"{COCO_NAMES[class_id]}: {class_counts[class_id]}")

    if output_path:
        print(f"Saved video: {output_path}")
    if args.save_csv:
        print(f"Saved CSV: {args.save_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

