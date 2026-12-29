import argparse
import ast
import csv
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch

from channel_search import ChannelSearcher
from code_sign_ev import sign_dist
from detector import FaceDetector
from enums.config import GlobalValues
from model import HybridLiExMiniXceptionNet
from test import (
    Test,
    compare_7cls_vs_4cls,
    compare_module_ablations,
    evaluate_ck_cv_manifest,
)
from train import LABEL_SETS, MODULE_ABLATIONS, Train, run_ck_cv, run_module_ablation

DEFAULT_CHANNEL_CANDIDATES: list[list[int]] = [
    [16, 32, 64, 128],
    [24, 48, 72, 96],
    [24, 48, 96, 128],
    [32, 64, 128, 256],
]
DEFAULT_CHANNELS: list[int] = [32, 64, 128, 256]
CORE_ABLATION_VARIANTS: tuple[str, ...] = ("full", "no_eca", "no_spatial", "no_dual_pool", "no_ema")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid LiExMiniXceptionNet Pipeline")
    parser.add_argument(
        "--mode",
        type=str,
        default=GlobalValues.LIVE.value,
        choices=[
            GlobalValues.TRAIN.value,
            GlobalValues.VALID.value,
            GlobalValues.TEST.value,
            GlobalValues.CLEAN.value,
            GlobalValues.LIVE.value,
            GlobalValues.SEARCH.value,
            GlobalValues.CODE_SIGN_EV.value,
        ],
        help="Operation mode: train, valid, test, clean, live, search or code_sign_ev",
    )
    parser.add_argument(
        "--label-set",
        type=str,
        default="7cls",
        choices=["7cls", "4cls", "both"],
        help="Sınıf ablasyonu: 7cls (tümü), 4cls (angry/disgust/fear hariç) veya both (sırayla ikisi)",
    )
    parser.add_argument(
        "--ablation-modules",
        type=str,
        default="none",
        choices=["none", "core", "all"],
        help="Mimari ablasyon: none (sadece tek koşu), core (full/no_eca/no_spatial/no_dual_pool/no_ema), all",
    )
    parser.add_argument(
        "--ablation-datasets",
        type=str,
        nargs="+",
        default=None,
        help="Modül ablasyonunun uygulanacağı veri setleri (varsayılan: train/test veri setleri)",
    )
    parser.add_argument(
        "--ck-cv",
        action="store_true",
        help="Sadece CK+ veri seti için K-fold çapraz doğrulama uygula (diğer veri setleri sabit split kalır)",
    )
    parser.add_argument(
        "--ck-cv-folds",
        type=int,
        default=5,
        help="CK+ çapraz doğrulama katlama (fold) sayısı (varsayılan: 5)",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Checkpoint ve metrik dosyaları için isteğe bağlı etiket",
    )
    parser.add_argument(
        "--search-before-train",
        action="store_true",
        help="Train/valid öncesinde ChannelSearcher çalıştırıp seçilen kanalı otomatik aktar",
    )
    parser.add_argument(
        "--search-dataset",
        type=str,
        default=GlobalValues.FER_2013.value,
        help="Kanal aramasının yapılacağı veri seti (varsayılan: fer2013)",
    )
    parser.add_argument(
        "--search-epochs",
        type=int,
        default=5,
        help="Kanal araması epoch sayısı",
    )
    parser.add_argument(
        "--search-csv",
        type=Path,
        default=Path("channel_experiments.csv"),
        help="Kanal arama sonuç CSV dosyası",
    )
    parser.add_argument(
        "--channels",
        type=int,
        nargs="+",
        default=None,
        help="İsteğe bağlı manuel kanal listesi (verilirse aramayı atlar)",
    )
    parser.add_argument("--dist-dir", type=Path, default=None, help="İmzalanacak dist dizini")
    parser.add_argument("--dry-run", action="store_true", help="İmzalamadan komutları yazdır")
    parser.add_argument("--verify", action="store_true", help="İmzalama sonrası signtool verify /pa çalıştır")
    parser.add_argument("--continue-on-error", action="store_true", help="Hata alan dosyada durma")
    return parser.parse_args()


def _resolve_label_sets(label_set: str) -> tuple[str, ...]:
    key = (label_set or "7cls").lower().strip()
    if key == "both":
        return ("7cls", "4cls")
    if key in LABEL_SETS:
        return (key,)
    raise ValueError(f"Unsupported label_set: '{label_set}'")


def _resolve_ablation_variants(mode: str) -> tuple[str, ...]:
    key = (mode or "none").lower().strip()
    if key == "none":
        return ()
    if key == "core":
        return CORE_ABLATION_VARIANTS
    if key == "all":
        return tuple(MODULE_ABLATIONS.keys())
    raise ValueError(f"Unsupported ablation mode: '{mode}'")


def _checkpoint_path_for(base_ckpt: str, dataset_name: str, label_set: str, run_tag: str | None = None) -> str:
    p = Path(base_ckpt)
    tag_part = f"_{run_tag}" if run_tag else ""
    return str(p.with_name(f"{p.stem}_{dataset_name}_{label_set}{tag_part}{p.suffix or '.pth'}"))


def _load_checkpoint(model: HybridLiExMiniXceptionNet, ckpt_path: str, device: torch.device) -> None:
    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)


def _parse_channels_cell(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    try:
        parsed = ast.literal_eval(raw.strip())
        if isinstance(parsed, (list, tuple)) and len(parsed) >= 2:
            return [int(x) for x in parsed]
    except (ValueError, SyntaxError, TypeError):
        return None
    return None


def _resolve_best_channels_from_csv(csv_path: Path, dataset_name: str | None = None) -> list[int] | None:
    if not csv_path.exists():
        return None

    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        return None

    if dataset_name:
        target = dataset_name.lower().strip()
        filtered = [r for r in rows if (r.get("dataset_name") or "").lower().strip() == target]
        pool = filtered if filtered else rows
    else:
        pool = rows

    def sort_key(r: dict[str, str]) -> tuple[float, float, float]:
        try:
            acc = float(r.get("best_val_acc", -1.0))
        except ValueError:
            acc = -1.0
        try:
            loss = float(r.get("best_val_loss", float("inf")))
        except ValueError:
            loss = float("inf")
        try:
            fps = float(r.get("fps", 0.0))
        except ValueError:
            fps = 0.0
        return (acc, -loss, fps)

    best_row = max(pool, key=sort_key)
    return _parse_channels_cell(best_row.get("channels"))


def _run_channel_search(
    dataset_name: str,
    epochs: int,
    csv_path: Path,
    candidates: list[list[int]] | None = None,
) -> list[int]:
    print("=== Channel Search Process Initiated ===", flush=True)
    searcher = ChannelSearcher(
        candidates=candidates or DEFAULT_CHANNEL_CANDIDATES,
        dataset_name=dataset_name,
        epochs=epochs,
        out_csv=str(csv_path),
        save_best_overall=False,
    )
    searcher.run()
    selected = _resolve_best_channels_from_csv(csv_path, dataset_name=dataset_name)
    return selected or list(DEFAULT_CHANNELS)


def _summarize_live_timings(records: list[dict[str, float]], device: torch.device) -> dict:
    if not records:
        return {"frames": 0}

    def stats(key: str) -> dict[str, float]:
        arr = np.array([r[key] for r in records], dtype=np.float64)
        return {
            "mean_ms": round(float(arr.mean()), 3),
            "median_ms": round(float(np.median(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
        }

    yolo_s = stats("yolo_ms")
    cls_s = stats("cls_ms")
    loop_s = stats("loop_ms")
    det_plus_cls_mean = yolo_s["mean_ms"] + cls_s["mean_ms"]

    return {
        "device": str(device),
        "frames": len(records),
        "yolo": yolo_s,
        "classifier": cls_s,
        "end_to_end_loop": loop_s,
        "yolo_plus_cls_fps_mean": round(1000.0 / max(det_plus_cls_mean, 1e-6), 2),
        "e2e_fps_mean": round(1000.0 / max(loop_s["mean_ms"], 1e-6), 2),
        "e2e_fps_p95": round(1000.0 / max(loop_s["p95_ms"], 1e-6), 2),
    }


def run_live(label_set: str = "7cls", run_tag: str | None = None) -> None:
    print(f"=== Application Initiated (label_set={label_set}) ===", flush=True)
    device = torch.device(GlobalValues.DEVICE.value)
    classes = LABEL_SETS.get(label_set, tuple(GlobalValues.emotion_classes()))
    model = HybridLiExMiniXceptionNet(num_classes=len(classes), channels=DEFAULT_CHANNELS).to(device)

    effective_tag = run_tag or "full"
    base_ckpt = GlobalValues.ALL_MODEL_PATH.value
    tagged_ckpt = _checkpoint_path_for(base_ckpt, GlobalValues.ALL.value, label_set, effective_tag)
    ckpt_path = tagged_ckpt if Path(tagged_ckpt).exists() else base_ckpt
    try:
        _load_checkpoint(model, ckpt_path, device)
        model.eval()
        print(f"-> Model weights successfully loaded from {ckpt_path} and eval applied.", flush=True)
    except Exception as e:
        raise RuntimeError(f"Model weights could not be loaded from {ckpt_path}: {e}") from e

    detector = FaceDetector()
    window_name = GlobalValues.WINDOW_NAME.value
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Camera cannot opened")

    print("Real-time emotion recognition system started. Press 'q' to exit.", flush=True)
    timing_records: list[dict[str, float]] = []

    try:
        while cap.isOpened():
            t_loop = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            faces = detector.detect_faces(frame)
            detector.arrange_face_frames(faces, frame, model)
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            loop_ms = (time.perf_counter() - t_loop) * 1000.0
            rec = {
                "yolo_ms": detector.last_timings_ms["yolo_ms"],
                "cls_ms": detector.last_timings_ms["cls_ms"],
                "loop_ms": loop_ms,
            }
            timing_records.append(rec)

            if len(timing_records) % 60 == 0:
                recent = _summarize_live_timings(timing_records[-60:], device)
                print(
                    f"[LIVE BENCH] YOLO: {recent['yolo']['mean_ms']:.2f}ms | "
                    f"CLS: {recent['classifier']['mean_ms']:.2f}ms | "
                    f"YOLO+CLS FPS: {recent['yolo_plus_cls_fps_mean']:.1f} | "
                    f"E2E FPS: {recent['e2e_fps_mean']:.1f}",
                    flush=True,
                )

            if key == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

        summary = _summarize_live_timings(timing_records, device)
        if summary.get("frames", 0) > 0:
            out_dir = Path("eval_outputs")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"live_benchmark_{label_set}.json"
            out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"-> Live benchmark saved to {out_file}: {json.dumps(summary, ensure_ascii=False)}", flush=True)


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = parse_args()

    label_sets = _resolve_label_sets(args.label_set)
    ablation_variants = _resolve_ablation_variants(args.ablation_modules)

    dataset_specs = (
        (GlobalValues.FER_2013.value, GlobalValues.TEST_FER_2013_OUT_DIR.value),
        (GlobalValues.AFFECTNET.value, GlobalValues.TEST_AFFECTNET_OUT_DIR.value),
        (GlobalValues.CK.value, GlobalValues.TEST_CK_OUT_DIR.value),
        (GlobalValues.ALL.value, GlobalValues.TEST_ALL_OUT_DIR.value),
    )
    out_dir_by_dataset = {ds: od for ds, od in dataset_specs}
    target_datasets = (
        [d.lower().strip() for d in args.ablation_datasets]
        if args.ablation_datasets
        else [ds for ds, _ in dataset_specs]
    )

    base_save = getattr(GlobalValues, "SAVE_PATH", None)
    base_ckpt = base_save.value if base_save is not None else "checkpoints/best_model.pth"

    if args.mode in (GlobalValues.TRAIN.value, GlobalValues.VALID.value):
        if args.channels:
            selected_channels = [int(c) for c in args.channels]
            print(f"-> Using manual channels: {selected_channels}", flush=True)
        else:
            if args.search_before_train or not args.search_csv.exists():
                selected_channels = _run_channel_search(
                    dataset_name=args.search_dataset,
                    epochs=args.search_epochs,
                    csv_path=args.search_csv,
                )
            else:
                selected_channels = (
                    _resolve_best_channels_from_csv(args.search_csv, dataset_name=args.search_dataset)
                    or list(DEFAULT_CHANNELS)
                )
            print(f"-> Selected channels for Train: {selected_channels}", flush=True)

        print(
            f"=== Training Process Initiated (label_sets={label_sets}, ablation_modules={ablation_variants}, ck_cv={args.ck_cv}) ===",
            flush=True,
        )
        for label_set in label_sets:
            for dataset in target_datasets:
                if dataset == GlobalValues.CK.value and args.ck_cv:
                    cv_variants = ablation_variants or ((args.run_tag,) if args.run_tag else ("full", "no_ema"))
                    cv_res = run_ck_cv(
                        n_splits=args.ck_cv_folds,
                        label_set=label_set,
                        channels=selected_channels,
                        variants=cv_variants,
                    )
                    print(f"-> CK+ CV summary saved: {cv_res['summary_path']}", flush=True)
                elif ablation_variants:
                    run_module_ablation(
                        dataset_name=dataset,
                        label_set=label_set,
                        channels=selected_channels,
                        variants=ablation_variants,
                        out_dir=out_dir_by_dataset.get(dataset, "eval_outputs"),
                    )
                else:
                    Train(
                        dataset_name=dataset,
                        channels=selected_channels,
                        label_set=label_set,
                        run_tag=args.run_tag,
                    )
    elif args.mode == GlobalValues.TEST.value:
        selected_channels = (
            [int(c) for c in args.channels]
            if args.channels
            else (_resolve_best_channels_from_csv(args.search_csv, dataset_name=args.search_dataset) or list(DEFAULT_CHANNELS))
        )
        print(
            f"=== Test Process Initiated (channels={selected_channels}, label_sets={label_sets}, ablation_modules={ablation_variants}, ck_cv={args.ck_cv}) ===",
            flush=True,
        )

        eval_root = "eval_outputs"
        for label_set in label_sets:
            for dataset in target_datasets:
                if dataset == GlobalValues.CK.value and args.ck_cv:
                    manifest_path = Path(eval_root) / "ck_cv" / f"ck_cv_manifest_{label_set}.json"
                    if not manifest_path.exists():
                        raise FileNotFoundError(f"CK+ CV manifest bulunamadı: {manifest_path}")
                    cv_eval = evaluate_ck_cv_manifest(
                        manifest_path=manifest_path,
                        channels=selected_channels,
                        out_dir=Path(eval_root) / "ck_cv",
                    )
                    print(f"-> CK+ CV test summary saved: {cv_eval['csv']}", flush=True)
                elif ablation_variants:
                    metrics_paths: dict[str, str] = {}
                    for variant in ablation_variants:
                        ckpt_path = _checkpoint_path_for(base_ckpt, dataset, label_set, variant)
                        Test(
                            model_path=ckpt_path,
                            dataset_name=dataset,
                            channels=selected_channels,
                            save_gradcam=True,
                            gradcam_samples=8,
                            out_dir=eval_root,
                            label_set=label_set,
                            run_tag=variant,
                        )
                        metrics_paths[variant] = str(
                            Path(eval_root) / dataset / label_set / variant / f"metrics_{dataset}_{label_set}_{variant}_tta.json"
                        )
                    cmp_mod = compare_module_ablations(dataset, label_set, metrics_paths, out_dir=eval_root)
                    print(f"-> Module ablation test summary saved: {cmp_mod['csv']}", flush=True)
                else:
                    effective_tag = args.run_tag or "full"
                    ckpt_path = _checkpoint_path_for(base_ckpt, dataset, label_set, effective_tag)
                    if not Path(ckpt_path).exists():
                        ckpt_path = _checkpoint_path_for(base_ckpt, dataset, label_set, args.run_tag)
                    Test(
                        model_path=ckpt_path,
                        dataset_name=dataset,
                        channels=selected_channels,
                        save_gradcam=True,
                        gradcam_samples=8,
                        out_dir=eval_root,
                        label_set=label_set,
                        run_tag=effective_tag,
                    )

        if args.label_set.lower().strip() == "both" and not ablation_variants:
            effective_tag = args.run_tag or "full"
            tag_part = f"_{effective_tag}" if effective_tag else ""
            for dataset in target_datasets:
                if dataset == GlobalValues.CK.value and args.ck_cv:
                    continue
                m7 = Path(eval_root) / dataset / "7cls" / effective_tag / f"metrics_{dataset}_7cls{tag_part}_tta.json"
                m4 = Path(eval_root) / dataset / "4cls" / effective_tag / f"metrics_{dataset}_4cls{tag_part}_tta.json"
                if m7.exists() and m4.exists():
                    cmp_res = compare_7cls_vs_4cls(dataset, str(m7), str(m4), out_dir=eval_root)
                    print(f"-> Comparison saved for [{dataset}]: {cmp_res['csv']}", flush=True)
    elif args.mode == GlobalValues.SEARCH.value:
        selected = _run_channel_search(
            dataset_name=args.search_dataset,
            epochs=args.search_epochs,
            csv_path=args.search_csv,
        )
        print(f"-> Best channels written to {args.search_csv}: {selected}", flush=True)
    elif args.mode == GlobalValues.LIVE.value:
        run_live(label_set=args.label_set, run_tag=args.run_tag)
    elif args.mode == GlobalValues.CODE_SIGN_EV.value:
        sign_dist(
            dist_dir=args.dist_dir,
            dry_run=args.dry_run,
            verify=args.verify,
            continue_on_error=args.continue_on_error,
        )


if __name__ == "__main__":
    main()