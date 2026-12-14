import os
import time
import tempfile
import urllib.request
import cv2
import torch
import numpy as np
import streamlit as st
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from feature_extraction import (
    extract_features_from_landmarks,
    create_or_load_dataset,
    EXERCISE_CLASSES,
    NUM_FEATURES
)
from model import build_model, is_sequence_model

MODEL_PATH = "pose_landmarker_lite.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32)
]


def get_safe_device():
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")


def list_available_checkpoints(ckpt_dir="checkpoints"):
    if not os.path.isdir(ckpt_dir):
        return []
    files = sorted([f for f in os.listdir(ckpt_dir) if f.endswith(".pt")])
    preferred = [
        "exp4d_bigru_h64_s24_best.pt",
        "exp3b_bigru_best.pt",
        "exp3a_cnn1d_best.pt",
        "latest_demo_model.pt",
        "exp0_baseline_best.pt"
    ]
    ordered = [f for f in preferred if f in files] + [f for f in files if f not in preferred]
    return [os.path.join(ckpt_dir, f) for f in ordered]


def resize_frame(rgb_image, target_width):
    h, w, _ = rgb_image.shape
    if w == target_width:
        return rgb_image
    scale = target_width / float(w)
    target_height = int(h * scale)
    return cv2.resize(rgb_image, (target_width, target_height), interpolation=cv2.INTER_AREA)


def draw_pose_skeleton(rgb_image, landmarks, is_correct=True):
    h, w, _ = rgb_image.shape
    points = {}
    bone_color = (0, 230, 100) if is_correct else (255, 60, 60)

    for idx, lm in enumerate(landmarks):
        cx, cy = int(lm.x * w), int(lm.y * h)
        points[idx] = (cx, cy)
        if idx >= 11:
            cv2.circle(rgb_image, (cx, cy), 4, (255, 255, 0), -1)

    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx in points and end_idx in points:
            cv2.line(rgb_image, points[start_idx], points[end_idx], bone_color, 2)


@st.cache_resource
def load_trained_model(checkpoint_path="checkpoints/latest_demo_model.pt"):
    device = get_safe_device()
    feat_mean = np.zeros(NUM_FEATURES, dtype=np.float32)
    feat_std = np.ones(NUM_FEATURES, dtype=np.float32)
    test_indices = None
    hparams = {"model_type": "base_mlp", "seq_len": 1, "hidden_dim": 128}

    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        hparams = ckpt.get("hparams", hparams)
        model_type = hparams.get("model_type", "base_mlp")
        hidden_dim = hparams.get("hidden_dim", 128)
        dropout = hparams.get("dropout", 0.35)
        seq_len = hparams.get("seq_len", 1)

        model = build_model(
            model_type=model_type,
            input_dim=NUM_FEATURES,
            hidden_dim=hidden_dim,
            num_exercises=len(EXERCISE_CLASSES),
            dropout=dropout
        )
        model.load_state_dict(ckpt["model_state_dict"])
        feat_mean = ckpt.get("feat_mean", feat_mean)
        feat_std = ckpt.get("feat_std", feat_std)
        test_indices = ckpt.get("test_indices", None)
        status = (
            f"Loaded **{os.path.basename(checkpoint_path)}** | "
            f"Arch: `{model_type}` (hidden={hidden_dim}, seq_len={seq_len}) | "
            f"Best Epoch: {ckpt['epoch']} | Val Loss: {ckpt['loss']:.4f}"
        )
    else:
        model = build_model("base_mlp", input_dim=NUM_FEATURES, hidden_dim=128, num_exercises=len(EXERCISE_CLASSES))
        status = "Warning: No checkpoint found. Run train.py first."

    model.to(device)
    model.eval()
    return model, device, feat_mean, feat_std, test_indices, hparams, status


def load_dataset_with_video_ids(npz_path="data/pose_dataset.npz"):
    X, y_ex, y_form = create_or_load_dataset(npz_path)
    if os.path.exists(npz_path):
        data = np.load(npz_path)
        if "video_ids" in data and len(data["video_ids"]) == len(X):
            return X, y_ex, y_form, data["video_ids"]
    return X, y_ex, y_form, np.arange(len(X), dtype=np.int64)


def evaluate_biomechanical_penalties(pred_ex, raw_feature_vec):
    bio = raw_feature_vec[-12:]
    torso_lean_deg = bio[8] * 180.0
    knee_valgus_ratio = bio[9] * 2.5
    asymmetry = bio[11] * 180.0

    shoulder_span_x = abs(float(raw_feature_vec[11 * 4] - raw_feature_vec[12 * 4]))
    is_frontal_view = shoulder_span_x >= 0.35

    penalty = 0.0
    reasons = []

    if pred_ex in ["Squat", "Lunge"]:
        if torso_lean_deg > 42.0:
            penalty += 0.35
            reasons.append(f"Excessive forward torso lean ({torso_lean_deg:.0f} deg)")
        if is_frontal_view and knee_valgus_ratio < 0.72:
            penalty += 0.35
            reasons.append("Knee valgus (knees caving inward)")
        if asymmetry > 22.0:
            penalty += 0.25
            reasons.append(f"Left/Right knee-hip asymmetry ({asymmetry:.0f} deg)")
    elif pred_ex == "Push-up":
        l_hip_deg, r_hip_deg = bio[4] * 180.0, bio[5] * 180.0
        if min(l_hip_deg, r_hip_deg) < 135.0:
            penalty += 0.40
            reasons.append("Hip sag / pike posture error")
    elif asymmetry > 28.0:
        penalty += 0.30
        reasons.append(f"High joint asymmetry ({asymmetry:.0f} deg)")

    return penalty, reasons


def run_model_inference(
    model, device, feat_mean, feat_std, raw_input, model_type, use_biomech_rules=True
):
    # Supports both single-frame (144,) and sequence (T, 144) raw inputs
    if is_sequence_model(model_type):
        norm_seq = (raw_input - feat_mean) / feat_std
        tensor_in = torch.tensor(norm_seq, dtype=torch.float32).unsqueeze(0).to(device)
        current_raw_frame = raw_input[-1]
    else:
        current_raw_frame = raw_input[-1] if raw_input.ndim == 2 else raw_input
        norm_vec = (current_raw_frame - feat_mean) / feat_std
        tensor_in = torch.tensor(norm_vec, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        ex_logits, form_logit = model(tensor_in)
        ex_probs = torch.softmax(ex_logits, dim=1).cpu().numpy()[0]
        nn_form_prob = float(torch.sigmoid(form_logit).cpu().item())

    pred_idx = int(np.argmax(ex_probs))
    pred_ex = EXERCISE_CLASSES[pred_idx]

    penalty, reasons = evaluate_biomechanical_penalties(pred_ex, current_raw_frame)
    if use_biomech_rules:
        final_form_prob = float(np.clip(nn_form_prob - penalty, 0.01, 0.99))
    else:
        final_form_prob = nn_form_prob

    return pred_ex, float(ex_probs[pred_idx]), nn_form_prob, final_form_prob, reasons


def build_causal_window_from_history(feature_history, seq_len, stride=2):
    # Samples every `stride`-th frame backwards to match frame_skip=2 training tempo
    sampled = feature_history[::-stride][:seq_len][::-1]
    if len(sampled) < seq_len:
        pad = [sampled[0]] * (seq_len - len(sampled))
        sampled = pad + sampled
    return np.stack(sampled, axis=0).astype(np.float32)


def process_uploaded_video(
    video_bytes, model, device, feat_mean, feat_std, hparams, threshold, use_biomech_rules, process_width=640
):
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(video_bytes)
    tfile.close()

    cap = cv2.VideoCapture(tfile.name)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    processed_frames = []
    error_frame_count = 0
    detected_frame_count = 0
    ex_votes = []
    form_scores = []

    model_type = hparams.get("model_type", "base_mlp")
    seq_len = int(hparams.get("seq_len", 1))
    use_seq = is_sequence_model(model_type)
    feature_history = []

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5
    )

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame = resize_frame(rgb_frame, process_width)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = landmarker.detect(mp_image)

            summary_text = "No person detected in frame."
            if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
                landmarks = detection_result.pose_landmarks[0]
                features, angles_deg = extract_features_from_landmarks(landmarks)
                feature_history.append(features)
                detected_frame_count += 1

                if use_seq:
                    model_input = build_causal_window_from_history(feature_history, seq_len=seq_len, stride=2)
                else:
                    model_input = features

                pred_ex, ex_conf, nn_form_prob, form_prob, reasons = run_model_inference(
                    model, device, feat_mean, feat_std, model_input, model_type, use_biomech_rules
                )
                ex_votes.append(pred_ex)
                form_scores.append(form_prob)

                is_correct = form_prob >= threshold
                if not is_correct:
                    error_frame_count += 1

                form_label = "CORRECT FORM" if is_correct else "FORM ERROR"
                draw_pose_skeleton(rgb_frame, landmarks, is_correct=is_correct)

                cv2.putText(
                    rgb_frame,
                    f"{pred_ex} ({ex_conf * 100:.0f}%) | {form_label} ({form_prob * 100:.0f}%)",
                    (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (0, 230, 80) if is_correct else (255, 50, 50),
                    2
                )

                reason_str = f" | **Issue:** {', '.join(reasons)}" if reasons else ""
                summary_text = (
                    f"**Predicted Exercise:** {pred_ex} ({ex_conf * 100:.1f}%) | "
                    f"**Form:** {form_label} (NN: {nn_form_prob * 100:.1f}%, Final: {form_prob * 100:.1f}%) | "
                    f"**Knee L/R:** {angles_deg[4]:.0f}° / {angles_deg[5]:.0f}° | "
                    f"**Torso Lean:** {angles_deg[6]:.0f}°{reason_str}"
                )

            bgr_annotated = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            _, encoded_jpg = cv2.imencode(".jpg", bgr_annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            processed_frames.append((encoded_jpg.tobytes(), summary_text))

    cap.release()
    os.remove(tfile.name)

    dominant_ex = max(set(ex_votes), key=ex_votes.count) if ex_votes else "Unknown"
    mean_form_score = float(np.mean(form_scores)) if form_scores else 0.0
    return processed_frames, fps, error_frame_count, detected_frame_count, dominant_ex, mean_form_score


st.set_page_config(page_title="DNNDA Phase 3 - Exercise Assessment Demo", layout="wide")
st.title("Intelligent System for Exercise Assessment & Correction (Phase 3 Final Demo)")

available_ckpts = list_available_checkpoints("checkpoints")
if available_ckpts:
    selected_ckpt = st.sidebar.selectbox(
        "Select Model Checkpoint (Baseline vs Final):",
        available_ckpts,
        format_func=os.path.basename
    )
else:
    selected_ckpt = "checkpoints/latest_demo_model.pt"

model, device, feat_mean, feat_std, test_indices, hparams, model_status = load_trained_model(selected_ckpt)
st.info(model_status)

mode = st.sidebar.radio(
    "Select Test Data Input Mode:",
    ["Upload Workout Video (.mp4)", "Pre-existing Test Dataset Sample"]
)
form_threshold = st.sidebar.slider(
    "Form Strictness Threshold", min_value=0.20, max_value=0.85, value=0.50, step=0.05
)
use_biomech_rules = st.sidebar.checkbox(
    "Apply Biomechanical Safety Rules (Hybrid Mode)", value=True
)

model_type = hparams.get("model_type", "base_mlp")
seq_len = int(hparams.get("seq_len", 1))

if mode == "Pre-existing Test Dataset Sample":
    st.subheader("Evaluate on Held-Out Test Data (Unseen Videos)")
    X, y_ex, y_form, video_ids = load_dataset_with_video_ids()

    if test_indices is not None and len(test_indices) > 0 and int(np.max(test_indices)) < len(X):
        valid_indices = np.array(sorted(test_indices), dtype=np.int64)
        n_test_vids = len(np.unique(video_ids[valid_indices]))
        st.caption(f"Showing {len(valid_indices)} frames across {n_test_vids} unseen held-out test videos.")
    else:
        valid_indices = np.arange(len(X), dtype=np.int64)
        st.caption("Showing full dataset samples (re-run train.py to restrict to held-out test split).")

    pos_idx = st.slider("Select Held-Out Test Sample", min_value=0, max_value=len(valid_indices) - 1, value=0)
    sample_idx = int(valid_indices[pos_idx])
    sample_features = X[sample_idx]
    sample_vid = int(video_ids[sample_idx])
    true_exercise = EXERCISE_CLASSES[int(y_ex[sample_idx])]
    true_form = "Correct Form" if y_form[sample_idx] == 1.0 else "Form Error Detected"

    if is_sequence_model(model_type):
        vid_frames_up_to = np.where((video_ids == sample_vid) & (np.arange(len(X)) <= sample_idx))[0]
        if len(vid_frames_up_to) >= seq_len:
            win_idx = vid_frames_up_to[-seq_len:]
        else:
            pad = np.full(seq_len - len(vid_frames_up_to), vid_frames_up_to[0], dtype=np.int64)
            win_idx = np.concatenate([pad, vid_frames_up_to])
        model_input = X[win_idx]
    else:
        model_input = sample_features

    pred_exercise, ex_conf, nn_form_prob, form_prob, reasons = run_model_inference(
        model, device, feat_mean, feat_std, model_input, model_type, use_biomech_rules
    )
    pred_form = "Correct Form" if form_prob >= form_threshold else "Form Error Detected"

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Ground Truth Label**")
        st.write(f"Video ID: **{sample_vid}** | Dataset Frame Index: **{sample_idx}**")
        st.write(f"Exercise: **{true_exercise}**")
        st.write(f"Form Status: **{true_form}**")

    with col2:
        st.markdown(f"**Model Prediction (`{model_type}`)**")
        st.write(f"Predicted Exercise: **{pred_exercise}** (Confidence: {ex_conf * 100:.1f}%)")
        st.write(f"Predicted Form: **{pred_form}** (NN Score: {nn_form_prob * 100:.1f}%, Final: {form_prob * 100:.1f}%)")
        if reasons:
            st.warning("Biomechanical flags: " + ", ".join(reasons))

    st.markdown("**Extracted Biomechanical Metrics**")
    bio = sample_features[-12:]
    metric_names = [
        "Left Elbow", "Right Elbow", "Left Hip", "Right Hip",
        "Left Knee", "Right Knee", "Torso Lean", "Asymmetry"
    ]
    metric_vals = [
        bio[0]*180, bio[1]*180, bio[4]*180, bio[5]*180,
        bio[6]*180, bio[7]*180, bio[8]*180, bio[11]*180
    ]
    st.table({name: [f"{val:.1f} deg"] for name, val in zip(metric_names, metric_vals)})

else:
    st.subheader(f"Upload Video for Real-Time MediaPipe + `{model_type}` Inference")
    display_width = st.sidebar.slider("Video Display Width (px)", min_value=280, max_value=900, value=480, step=20)
    uploaded_file = st.file_uploader("Upload MP4 / AVI Exercise Video", type=["mp4", "avi", "mov"])

    if uploaded_file is not None:
        file_key = f"{uploaded_file.name}_{uploaded_file.size}_{selected_ckpt}_{form_threshold}_{use_biomech_rules}"

        if st.session_state.get("video_key") != file_key:
            with st.spinner("Processing video frames with MediaPipe Pose..."):
                frames, fps, err_cnt, det_cnt, dom_ex, mean_score = process_uploaded_video(
                    uploaded_file.getvalue(),
                    model, device, feat_mean, feat_std, hparams,
                    form_threshold, use_biomech_rules, process_width=640
                )
                st.session_state["video_key"] = file_key
                st.session_state["processed_frames"] = frames
                st.session_state["video_fps"] = fps
                st.session_state["error_count"] = err_cnt
                st.session_state["detected_count"] = det_cnt
                st.session_state["dominant_ex"] = dom_ex
                st.session_state["mean_form_score"] = mean_score
                st.session_state["should_play"] = True

        frames = st.session_state.get("processed_frames", [])
        fps = st.session_state.get("video_fps", 25.0)
        err_cnt = st.session_state.get("error_count", 0)
        det_cnt = max(st.session_state.get("detected_count", 1), 1)
        dom_ex = st.session_state.get("dominant_ex", "Unknown")
        mean_score = st.session_state.get("mean_form_score", 0.0)

        if len(frames) > 0:
            err_ratio = (err_cnt / det_cnt) * 100.0
            if mean_score < form_threshold or err_ratio >= 30.0:
                st.error(
                    f"Overall Video Verdict: **{dom_ex} – FORM ERROR DETECTED** "
                    f"(Mean Form Score: {mean_score * 100:.1f}%, Flagged Frames: {err_cnt}/{det_cnt} [{err_ratio:.1f}%])"
                )
            else:
                st.success(
                    f"Overall Video Verdict: **{dom_ex} – CORRECT FORM** "
                    f"(Mean Form Score: {mean_score * 100:.1f}%, Valid Frames: {det_cnt - err_cnt}/{det_cnt})"
                )

            ctrl_col1, ctrl_col2 = st.columns([1, 4])
            with ctrl_col1:
                if st.button("Replay Video"):
                    st.session_state["should_play"] = True

            frame_placeholder = st.empty()
            metrics_placeholder = st.empty()

            if st.session_state.get("should_play", False):
                delay = 1.0 / min(fps, 30.0)
                for jpg_bytes, summary in frames:
                    frame_placeholder.image(jpg_bytes, width=display_width)
                    metrics_placeholder.markdown(summary)
                    time.sleep(delay)
                st.session_state["should_play"] = False

            with ctrl_col2:
                selected_idx = st.slider(
                    "Inspect Frame",
                    min_value=0,
                    max_value=len(frames) - 1,
                    value=len(frames) - 1
                )

            jpg_bytes, summary = frames[selected_idx]
            frame_placeholder.image(jpg_bytes, width=display_width)
            metrics_placeholder.markdown(summary)