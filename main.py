import argparse
from pathlib import Path
import cv2
import torch

from channel_search import ChannelSearcher
from code_sign_ev import sign_dist
from detector import FaceDetector
from enums.config import GlobalValues
from model import HybridLiExMiniXceptionNet
from test import Test
from train import Train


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
    parser.add_argument("--dist-dir", type=Path, default=None, help="İmzalanacak dist dizini")
    parser.add_argument("--dry-run", action="store_true", help="İmzalamadan komutları yazdır")
    parser.add_argument("--verify", action="store_true", help="İmzalama sonrası signtool verify /pa çalıştır")
    parser.add_argument("--continue-on-error", action="store_true", help="Hata alan dosyada durma")
    return parser.parse_args()


def run_live() -> None:
    print("=== Application Initiated ===", flush=True)
    device = GlobalValues.DEVICE.value
    model = HybridLiExMiniXceptionNet(num_classes=len(GlobalValues.emotion_to_idx())).to(device)
    try:
        model.load_state_dict(torch.load(GlobalValues.ALL_MODEL_PATH.value, map_location=device))
        model.eval()
        print(f"-> Model weights successfully loaded from {GlobalValues.SAVE_PATH.value} and eval applied.")
    except Exception as e:
        print(f"Model weights could not be loaded: {e}")
        raise RuntimeError("Model weights cannot found!")

    detector = FaceDetector()
    cv2.namedWindow(GlobalValues.WINDOW_NAME.value, cv2.WINDOW_NORMAL)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera cannot opened", flush=True)
        raise RuntimeError("Camera cannot opened")

    print("Real-time emotion recognition system started. Press 'q' to exit.")

    with torch.no_grad():
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            faces = detector.detect_faces(frame)
            detector.arrange_face_frames(faces, frame, model)
            cv2.imshow("Live Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(GlobalValues.WINDOW_NAME.value, cv2.WND_PROP_VISIBLE) < 1:
                break

    cap.release()
    cv2.destroyAllWindows()


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = parse_args()

    if args.mode in (GlobalValues.TRAIN.value, GlobalValues.VALID.value):
        print("=== Training Process Initiated ===", flush=True)
        for dataset in (
            GlobalValues.FER_2013.value,
            GlobalValues.AFFECTNET.value,
            GlobalValues.CK.value,
            GlobalValues.ALL.value,
        ):
            Train(dataset_name=dataset)
    elif args.mode == GlobalValues.TEST.value:
        print("=== Test Process Initiated ===", flush=True)
        for model_path, dataset, out_dir in (
            (GlobalValues.FER_2013_MODEL_PATH.value, GlobalValues.FER_2013.value, GlobalValues.TEST_FER_2013_MODEL_PATH.value),
            (GlobalValues.AFFECTNET_MODEL_PATH.value, GlobalValues.AFFECTNET.value, GlobalValues.TEST_AFFECTNET_MODEL_PATH.value),
            (GlobalValues.CK_MODEL_PATH.value, GlobalValues.CK.value, GlobalValues.TEST_CK_MODEL_PATH.value),
            (GlobalValues.ALL_MODEL_PATH.value, GlobalValues.ALL.value, GlobalValues.TEST_ALL_MODEL_PATH.value),
        ):
            Test(model_path=model_path, dataset_name=dataset, save_gradcam=True, gradcam_samples=8, out_dir=out_dir)
    elif args.mode == GlobalValues.SEARCH.value:
        print("=== Channel Search Process Initiated ===", flush=True)
        searcher = ChannelSearcher(
            candidates=[
                [16, 32, 64, 128],
                [24, 48, 72, 96],
                [24, 48, 96, 128],
                [32, 64, 128, 256],
            ],
            epochs=5,
            save_best_overall=False,
        )
        searcher.run()
    elif args.mode == GlobalValues.LIVE.value:
        run_live()
    elif args.mode == GlobalValues.CODE_SIGN_EV.value:
        sign_dist(
            dist_dir=args.dist_dir,
            dry_run=args.dry_run,
            verify=args.verify,
            continue_on_error=args.continue_on_error,
        )


if __name__ == "__main__":
    main()