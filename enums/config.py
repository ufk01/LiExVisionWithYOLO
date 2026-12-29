from enum import Enum, unique
import torch


@unique
class GlobalValues(Enum):
    BATCH_SIZE = 64
    LEARNING_RATE = 1.5e-3
    WEIGHT_DECAY = 1e-2
    EPOCHS = 35
    IMAGE_SIZE = (48, 48)

    ANGRY = "angry"
    DISGUST = "disgust"
    FEAR = "fear"
    HAPPY = "happy"
    NEUTRAL = "neutral"
    SAD = "sad"
    SURPRISE = "surprise"

    # Birleştirilmiş nihai veri seti (7 duygu x train/validation/test)
    FINAL_DATASET_DIR = r"dataset/final_dataset"
    FINAL_TRAIN_DIR = r"dataset/final_dataset/train"
    FINAL_VALID_DIR = r"dataset/final_dataset/validation"
    FINAL_TEST_DIR = r"dataset/final_dataset/test"

    FER2013_DIR = r"dataset/Fer2013_Dataset"
    FER2013_TRAIN_DIR = r"dataset/Fer2013_Dataset/train"
    FER2013_VALID_DIR = r"dataset/Fer2013_Dataset/valid"
    FER2013_TEST_DIR = r"dataset/Fer2013_Dataset/test"

    CK_DIR = r"dataset/CK+_Dataset"
    CK_TRAIN_DIR = r"dataset/CK+_Dataset/train"
    CK_VALID_DIR = r"dataset/CK+_Dataset/valid"
    CK_TEST_DIR = r"dataset/CK+_Dataset/test"
    CK_CSV = r"dataset/CK+_Dataset/ckextended.csv"

    AFFECTNET_DIR = r"dataset/AffectNet_Dataset"
    AFFECTNET_TRAIN_DIR = r"dataset/AffectNet_Dataset/train"
    AFFECTNET_VALIDATION_DIR = r"dataset/AffectNet_Dataset/valid"
    AFFECTNET_TEST_DIR = r"dataset/AffectNet_Dataset/test"

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    TRAIN = "train"
    TEST = "test"
    VALID = "valid"
    VALIDATION = "validation"
    LIVE = "live"
    SEARCH = "search"
    CODE_SIGN_EV = "code_sign_ev"

    PNG = ".png"
    JPG = ".jpg"
    JPEG = ".jpeg"
    RGB = "RGB"
    PATH = "path"
    EMOTION = "emotion"
    TENSOR = "tensor"
    PIXELS = "pixels"

    DATASET_TRAIN_CACHE_FILE = "dataset_train_cache.pkl"
    DATASET_VALID_CACHE_FILE = "dataset_valid_cache.pkl"
    DATASET_TEST_CACHE_FILE = "dataset_test_cache.pkl"

    RB = "rb"
    WB = "wb"
    MIN = "min"

    SAVE_PATH = "checkpoints/best_model.pth"
    AFFECTNET_MODEL_PATH = "checkpoints/best_model_affectnet.pth"
    FER_2013_MODEL_PATH = "checkpoints/best_model_fer2013.pth"
    CK_MODEL_PATH = "checkpoints/best_model_ck.pth"
    ALL_MODEL_PATH = "checkpoints/best_model_all.pth"

    TEST_AFFECTNET_OUT_DIR = "eval_outputs/affectnet"
    TEST_FER_2013_OUT_DIR = "eval_outputs/fer2013"
    TEST_CK_OUT_DIR = "eval_outputs/ck"
    TEST_ALL_OUT_DIR = "eval_outputs/all"

    L = "L"
    R = "r"
    MODE = "--mode"
    CLEAN = "clean"
    MAIN_FILE = "main.py"
    YOLO_MODEL_PATH = "yolov8n.pt"
    ANALYZING = "Analyzing..."
    WINDOW_NAME = "Live Detection"

    FER_2013 = "fer2013"
    AFFECTNET = "affectnet"
    CK = "ck"
    ALL = "all"

    DIST_DIR = r"C:\KLEMSAN\Gazi\Deep Neural Learning\dist"
    SUBJECT_NAME = "KLEMSAN ELEKTRIK ELEKTRONIK SANAYI VE TICARET ANONIM SIRKETI"
    TIMESTAMP_URL = "http://timestamp.sectigo.com"
    SIGN_EXTS = {".exe", ".dll", ".pyd", ".sys"}
    SIGNTOOL_PATH = "SIGNTOOL_PATH"

    @classmethod
    def emotion_classes(cls):
        return (
            cls.ANGRY.value,
            cls.DISGUST.value,
            cls.FEAR.value,
            cls.HAPPY.value,
            cls.NEUTRAL.value,
            cls.SAD.value,
            cls.SURPRISE.value,
        )

    @classmethod
    def emotion_to_idx(cls):
        return {
            "angry": 0,
            "disgust": 1,
            "fear": 2,
            "happy": 3,
            "neutral": 4,
            "sad": 5,
            "surprise": 6,
        }

    @classmethod
    def idx_to_emotion(cls):
        return {v: k for k, v in cls.emotion_to_idx().items()}

    @classmethod
    def affectnet_emotion_to_idx(cls):
        return {
            0: "angry",
            1: "None",
            2: "disgust",
            3: "fear",
            4: "happy",
            5: "neutral",
            6: "sad",
            7: "surprise",
        }

    @classmethod
    def affectnet_idx_to_emotion(cls):
        return {v: k for k, v in cls.affectnet_emotion_to_idx().items()}