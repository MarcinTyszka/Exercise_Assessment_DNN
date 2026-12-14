import os
import argparse
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from feature_extraction import create_or_load_dataset, NUM_FEATURES, EXERCISE_CLASSES
from build_dataset import balance_dataset_per_exercise
from model import build_model, is_sequence_model, PoseAssessmentLoss

# Symmetric Left/Right landmark index pairs in MediaPipe Pose (33 landmarks)
MEDIAPIPE_LR_PAIRS = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)
]
# Symmetric Left/Right angle pairs in the last 12 biomechanical features
BIOMECH_LR_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]


class PoseDataset(Dataset):
    def __init__(
        self,
        X_raw,
        y_ex,
        y_form,
        feat_mean,
        feat_std,
        augment=False,
        mirror_prob=0.5,
        noise_std=0.025
    ):
        self.X_raw = X_raw.astype(np.float32)
        self.y_ex = y_ex.astype(np.int64)
        self.y_form = y_form.astype(np.float32)
        self.feat_mean = feat_mean.astype(np.float32)
        self.feat_std = feat_std.astype(np.float32)
        self.augment = augment
        self.mirror_prob = mirror_prob
        self.noise_std = noise_std

    def __len__(self):
        return len(self.X_raw)

    def _augment_sample(self, x):
        x = x.copy()
        lm = x[:132].reshape(33, 4)
        bio = x[132:]

        if np.random.rand() < self.mirror_prob:
            lm[:, 0] = -lm[:, 0]
            for l_idx, r_idx in MEDIAPIPE_LR_PAIRS:
                lm[[l_idx, r_idx]] = lm[[r_idx, l_idx]]
            for l_b, r_b in BIOMECH_LR_PAIRS:
                bio[l_b], bio[r_b] = bio[r_b], bio[l_b]

        scale = np.random.uniform(0.95, 1.05)
        lm[:, :3] = np.clip(lm[:, :3] * scale, -3.0, 3.0)

        if self.noise_std > 0.0:
            lm[:, :3] = np.clip(
                lm[:, :3] + np.random.normal(0.0, self.noise_std, size=(33, 3)).astype(np.float32),
                -3.0, 3.0
            )
            bio += np.random.normal(0.0, self.noise_std * 0.5, size=bio.shape).astype(np.float32)
            bio[:10] = np.clip(bio[:10], 0.0, 1.0)
            bio[10] = np.clip(bio[10], 0.0, 1.5)
            bio[11] = np.clip(bio[11], 0.0, 1.0)

        x[:132] = lm.reshape(-1)
        x[132:] = bio
        return x

    def __getitem__(self, idx):
        x = self._augment_sample(self.X_raw[idx]) if self.augment else self.X_raw[idx]
        x_norm = (x - self.feat_mean) / self.feat_std
        return (
            torch.from_numpy(x_norm),
            torch.tensor(self.y_ex[idx], dtype=torch.long),
            torch.tensor(self.y_form[idx], dtype=torch.float32)
        )


class PoseSequenceDataset(Dataset):
    # Serves causal pose sequences (T, 144) with sequence-consistent pose augmentation
    def __init__(
        self,
        X_all,
        window_indices,
        y_ex,
        y_form,
        feat_mean,
        feat_std,
        augment=False,
        mirror_prob=0.5,
        noise_std=0.015
    ):
        self.X_all = X_all.astype(np.float32)
        self.window_indices = window_indices.astype(np.int64)
        self.y_ex = y_ex.astype(np.int64)
        self.y_form = y_form.astype(np.float32)
        self.feat_mean = feat_mean.astype(np.float32)
        self.feat_std = feat_std.astype(np.float32)
        self.augment = augment
        self.mirror_prob = mirror_prob
        self.noise_std = noise_std

    def __len__(self):
        return len(self.window_indices)

    def _augment_sequence(self, seq):
        seq = seq.copy()  # (T, 144)
        T = seq.shape[0]
        lm = seq[:, :132].reshape(T, 33, 4)
        bio = seq[:, 132:]

        # 1. Sequence-consistent horizontal mirroring
        if np.random.rand() < self.mirror_prob:
            lm[:, :, 0] = -lm[:, :, 0]
            for l_idx, r_idx in MEDIAPIPE_LR_PAIRS:
                lm[:, [l_idx, r_idx], :] = lm[:, [r_idx, l_idx], :]
            for l_b, r_b in BIOMECH_LR_PAIRS:
                bio[:, [l_b, r_b]] = bio[:, [r_b, l_b]]

        # 2. Sequence-consistent scale jitter
        scale = np.random.uniform(0.95, 1.05)
        lm[:, :, :3] = np.clip(lm[:, :, :3] * scale, -3.0, 3.0)

        # 3. Mild per-frame Gaussian jitter
        if self.noise_std > 0.0:
            lm[:, :, :3] = np.clip(
                lm[:, :, :3] + np.random.normal(0.0, self.noise_std, size=(T, 33, 3)).astype(np.float32),
                -3.0, 3.0
            )
            bio += np.random.normal(0.0, self.noise_std * 0.5, size=bio.shape).astype(np.float32)
            bio[:, :10] = np.clip(bio[:, :10], 0.0, 1.0)
            bio[:, 10] = np.clip(bio[:, 10], 0.0, 1.5)
            bio[:, 11] = np.clip(bio[:, 11], 0.0, 1.0)

        seq[:, :132] = lm.reshape(T, -1)
        seq[:, 132:] = bio
        return seq

    def __getitem__(self, idx):
        seq = self.X_all[self.window_indices[idx]]
        if self.augment:
            seq = self._augment_sequence(seq)
        seq_norm = (seq - self.feat_mean) / self.feat_std
        return (
            torch.from_numpy(seq_norm),
            torch.tensor(self.y_ex[idx], dtype=torch.long),
            torch.tensor(self.y_form[idx], dtype=torch.float32)
        )


def build_sequence_windows(indices, video_ids, y_ex, y_form, seq_len=16):
    # Builds causal sliding windows of length seq_len strictly inside each video_id
    window_indices = []
    win_y_ex = []
    win_y_form = []
    win_vid_ids = []

    indices = np.sort(np.asarray(indices, dtype=np.int64))
    unique_vids = np.unique(video_ids[indices])

    for vid in unique_vids:
        vid_frames = indices[video_ids[indices] == vid]
        for pos in range(len(vid_frames)):
            start = pos - seq_len + 1
            if start >= 0:
                win = vid_frames[start:pos + 1]
            else:
                pad_count = -start
                pad = np.full(pad_count, vid_frames[0], dtype=np.int64)
                win = np.concatenate([pad, vid_frames[:pos + 1]])
            target_idx = vid_frames[pos]
            window_indices.append(win)
            win_y_ex.append(y_ex[target_idx])
            win_y_form.append(y_form[target_idx])
            win_vid_ids.append(vid)

    return (
        np.array(window_indices, dtype=np.int64),
        np.array(win_y_ex, dtype=np.int64),
        np.array(win_y_form, dtype=np.float32),
        np.array(win_vid_ids, dtype=np.int64)
    )


def balance_sequence_windows(win_indices, y_ex, y_form, seed=42):
    # Balances real correct/error windows per exercise via oversampling (no synthetic artifacts)
    rng = np.random.default_rng(seed)
    w_all, ex_all, form_all = [win_indices], [y_ex], [y_form]

    for ex_idx in range(len(EXERCISE_CLASSES)):
        ex_mask = (y_ex == ex_idx)
        corr_idx = np.where(ex_mask & (y_form == 1.0))[0]
        err_idx = np.where(ex_mask & (y_form == 0.0))[0]
        n_corr, n_err = len(corr_idx), len(err_idx)

        if n_corr > n_err and n_err > 0:
            chosen = rng.choice(err_idx, size=n_corr - n_err, replace=True)
            w_all.append(win_indices[chosen])
            ex_all.append(y_ex[chosen])
            form_all.append(y_form[chosen])
        elif n_err > n_corr and n_corr > 0:
            chosen = rng.choice(corr_idx, size=n_err - n_corr, replace=True)
            w_all.append(win_indices[chosen])
            ex_all.append(y_ex[chosen])
            form_all.append(y_form[chosen])

    return (
        np.concatenate(w_all, axis=0),
        np.concatenate(ex_all, axis=0),
        np.concatenate(form_all, axis=0)
    )


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_safe_device():
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except Exception:
            print("CUDA compute capability mismatch detected, falling back to CPU.")
    return torch.device("cpu")


def setup_text_logger(log_filepath):
    os.makedirs(os.path.dirname(log_filepath), exist_ok=True)
    with open(log_filepath, "w", encoding="utf-8") as f:
        f.write(f"DNNDA Phase 3 Training Log - Started at {datetime.now().isoformat()}\n")
        f.write("-" * 80 + "\n")


def log_message(log_filepath, message):
    print(message)
    with open(log_filepath, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def save_checkpoint(
    filepath, model, optimizer, epoch, loss, hparams, feat_mean, feat_std, test_indices=None
):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        "hparams": hparams,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "test_indices": test_indices
    }, filepath)


def load_dataset_with_groups(npz_path="data/pose_dataset.npz"):
    X, y_ex, y_form = create_or_load_dataset(npz_path)
    if os.path.exists(npz_path):
        data = np.load(npz_path)
        if "video_ids" in data and len(data["video_ids"]) == len(X):
            return X, y_ex, y_form, data["video_ids"]
    return X, y_ex, y_form, np.arange(len(X), dtype=np.int64)


def stratified_group_split(y_ex, y_form, video_ids, seed=42):
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    warnings = []

    for ex_idx, ex_name in enumerate(EXERCISE_CLASSES):
        for form_val, form_name in [(1.0, "correct"), (0.0, "error")]:
            stratum_mask = (y_ex == ex_idx) & (y_form == form_val)
            stratum_indices = np.where(stratum_mask)[0]
            if len(stratum_indices) == 0:
                continue

            unique_vids = np.unique(video_ids[stratum_indices])
            unique_vids = rng.permutation(unique_vids)
            n_vids = len(unique_vids)

            if n_vids >= 3:
                n_train_v = max(1, int(round(0.70 * n_vids)))
                n_val_v = max(1, int(round(0.15 * n_vids)))
                if n_train_v + n_val_v >= n_vids:
                    n_train_v = max(1, n_vids - 2)
                    n_val_v = 1

                train_vids = set(unique_vids[:n_train_v])
                val_vids = set(unique_vids[n_train_v:n_train_v + n_val_v])

                for idx in stratum_indices:
                    vid = video_ids[idx]
                    if vid in train_vids:
                        train_idx.append(idx)
                    elif vid in val_vids:
                        val_idx.append(idx)
                    else:
                        test_idx.append(idx)
            elif n_vids == 2:
                warnings.append(
                    f"Only 2 videos for {ex_name}/{form_name}: assigned 1 to train, 1 to val (0 to test)."
                )
                for idx in stratum_indices:
                    if video_ids[idx] == unique_vids[0]:
                        train_idx.append(idx)
                    else:
                        val_idx.append(idx)
            else:
                warnings.append(
                    f"Only 1 video for {ex_name}/{form_name}: falling back to frame split for this bucket."
                )
                perm_frames = rng.permutation(stratum_indices)
                nt = max(1, int(0.70 * len(perm_frames)))
                nv = max(1, int(0.15 * len(perm_frames)))
                train_idx.extend(perm_frames[:nt])
                val_idx.extend(perm_frames[nt:nt + nv])
                test_idx.extend(perm_frames[nt + nv:])

    train_idx = rng.permutation(np.array(train_idx, dtype=np.int64))
    val_idx = np.array(sorted(val_idx), dtype=np.int64)
    test_idx = np.array(sorted(test_idx), dtype=np.int64)
    return train_idx, val_idx, test_idx, warnings


def compute_metrics(exercise_logits, form_logit, y_ex, y_form):
    pred_ex = torch.argmax(exercise_logits, dim=1)
    ex_acc = (pred_ex == y_ex).float().mean().item()

    pred_form = (torch.sigmoid(form_logit) >= 0.5).float()
    form_acc = (pred_form == y_form).float().mean().item()
    return ex_acc, form_acc


def evaluate_split(model, loader, criterion, device, return_preds=False):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    ex_correct = 0
    tp = fp = tn = fn = 0

    all_ex_probs, all_ex_preds, all_ex_true = [], [], []
    all_form_probs, all_form_preds, all_form_true = [], [], []

    with torch.no_grad():
        for bx, by_ex, by_form in loader:
            bx, by_ex, by_form = bx.to(device), by_ex.to(device), by_form.to(device)
            ex_logits, form_logit = model(bx)
            loss, _, _ = criterion(ex_logits, form_logit, by_ex, by_form)

            batch_size = bx.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            ex_probs = torch.softmax(ex_logits, dim=1)
            pred_ex = torch.argmax(ex_logits, dim=1)
            ex_correct += (pred_ex == by_ex).sum().item()

            form_probs = torch.sigmoid(form_logit)
            pred_form = (form_probs >= 0.5).float()
            tp += ((pred_form == 1.0) & (by_form == 1.0)).sum().item()
            fp += ((pred_form == 1.0) & (by_form == 0.0)).sum().item()
            tn += ((pred_form == 0.0) & (by_form == 0.0)).sum().item()
            fn += ((pred_form == 0.0) & (by_form == 1.0)).sum().item()

            if return_preds:
                all_ex_probs.append(ex_probs.cpu().numpy())
                all_ex_preds.append(pred_ex.cpu().numpy())
                all_ex_true.append(by_ex.cpu().numpy())
                all_form_probs.append(form_probs.cpu().numpy())
                all_form_preds.append(pred_form.cpu().numpy())
                all_form_true.append(by_form.cpu().numpy())

    denom = max(total_samples, 1)
    avg_loss = total_loss / denom
    ex_acc = ex_correct / denom
    form_acc = (tp + tn) / denom
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-8)

    result = {
        "loss": avg_loss,
        "ex_acc": ex_acc,
        "form_acc": form_acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }
    if return_preds:
        result["ex_probs"] = np.concatenate(all_ex_probs, axis=0)
        result["ex_preds"] = np.concatenate(all_ex_preds, axis=0)
        result["ex_true"] = np.concatenate(all_ex_true, axis=0)
        result["form_probs"] = np.concatenate(all_form_probs, axis=0)
        result["form_preds"] = np.concatenate(all_form_preds, axis=0)
        result["form_true"] = np.concatenate(all_form_true, axis=0)
    return result


def log_error_analysis(log_file, test_metrics, test_video_ids):
    ex_true = test_metrics["ex_true"]
    ex_preds = test_metrics["ex_preds"]
    ex_probs = test_metrics["ex_probs"]
    form_true = test_metrics["form_true"]
    form_preds = test_metrics["form_preds"]
    form_probs = test_metrics["form_probs"]

    num_classes = len(EXERCISE_CLASSES)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(ex_true, ex_preds):
        cm[int(t), int(p)] += 1

    log_message(log_file, "\nExercise Confusion Matrix (Rows=True, Cols=Pred):")
    header = " " * 15 + "".join(f"{name[:11]:>12s}" for name in EXERCISE_CLASSES)
    log_message(log_file, header)
    for idx, name in enumerate(EXERCISE_CLASSES):
        row_vals = "".join(f"{cm[idx, j]:12d}" for j in range(num_classes))
        log_message(log_file, f"{name:15s}{row_vals}")

    log_message(log_file, "\nPer-Exercise Breakdown (Held-Out Test):")
    for idx, name in enumerate(EXERCISE_CLASSES):
        mask = (ex_true == idx)
        if np.sum(mask) == 0:
            continue
        cls_ex_acc = float(np.mean(ex_preds[mask] == ex_true[mask]))
        cls_form_acc = float(np.mean(form_preds[mask] == form_true[mask]))
        log_message(
            log_file,
            f"  - {name:14s}: Ex Acc = {cls_ex_acc:.4f} | Form Acc = {cls_form_acc:.4f} | Frames = {int(np.sum(mask))}"
        )

    unique_test_vids = np.unique(test_video_ids)
    vid_ex_correct = 0
    vid_form_correct = 0
    log_message(log_file, f"\nVideo-Level Evaluation ({len(unique_test_vids)} unseen test videos):")
    for vid in unique_test_vids:
        vmask = (test_video_ids == vid)
        true_ex_v = int(ex_true[vmask][0])
        true_form_v = float(form_true[vmask][0])

        mean_ex_prob = ex_probs[vmask].mean(axis=0)
        pred_ex_v = int(np.argmax(mean_ex_prob))

        mean_form_prob = float(form_probs[vmask].mean())
        pred_form_v = 1.0 if mean_form_prob >= 0.5 else 0.0

        vid_ex_correct += int(pred_ex_v == true_ex_v)
        vid_form_correct += int(pred_form_v == true_form_v)

        log_message(
            log_file,
            f"  - Video {vid:02d} | True: {EXERCISE_CLASSES[true_ex_v]:12s} ({'OK ' if true_form_v == 1.0 else 'ERR'}) "
            f"| Pred: {EXERCISE_CLASSES[pred_ex_v]:12s} ({'OK ' if pred_form_v == 1.0 else 'ERR'}, p={mean_form_prob:.2f})"
        )

    n_vids = max(len(unique_test_vids), 1)
    log_message(
        log_file,
        f"Video-Level Summary -> Ex Acc: {vid_ex_correct}/{n_vids} ({vid_ex_correct / n_vids:.4f}) | "
        f"Form Acc: {vid_form_correct}/{n_vids} ({vid_form_correct / n_vids:.4f})"
    )


def run_training(args):
    set_seed(args.seed)
    device = get_safe_device()
    use_seq = is_sequence_model(args.model_type)
    default_name = "sanity_check" if args.sanity_check else f"{args.model_type}"
    run_prefix = args.run_name if args.run_name else default_name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_file = f"logs/{run_prefix}_{timestamp}.txt"
    setup_text_logger(log_file)

    hparams = {
        "model_type": args.model_type,
        "seq_len": args.seq_len if use_seq else 1,
        "lr": args.lr,
        "hidden_dim": args.hidden_dim,
        "batch_size": args.batch_size,
        "optimizer": args.optimizer,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout if args.model_type != "base_mlp" else 0.0,
        "label_smoothing": args.label_smoothing,
        "scheduler": args.scheduler,
        "augment": args.augment,
        "noise_std": args.noise_std if args.augment else 0.0,
        "sanity_check": args.sanity_check
    }
    log_message(log_file, f"Run: {run_prefix} | Device: {device} | Hyperparameters: {hparams}")

    X, y_ex, y_form, video_ids = load_dataset_with_groups()
    train_idx, val_idx, test_idx, split_warnings = stratified_group_split(
        y_ex, y_form, video_ids, seed=args.seed
    )

    for w in split_warnings:
        log_message(log_file, f"[SPLIT WARNING] {w}")

    train_vids = set(video_ids[train_idx].tolist())
    val_vids = set(video_ids[val_idx].tolist())
    test_vids = set(video_ids[test_idx].tolist())
    log_message(
        log_file,
        f"Split summary -> "
        f"Train: {len(train_idx)} frames ({len(train_vids)} vids) | "
        f"Val: {len(val_idx)} frames ({len(val_vids)} vids) | "
        f"Test: {len(test_idx)} frames ({len(test_vids)} vids)"
    )
    log_message(
        log_file,
        f"Video ID overlap -> "
        f"Train∩Val: {len(train_vids & val_vids)} | "
        f"Train∩Test: {len(train_vids & test_vids)} | "
        f"Val∩Test: {len(val_vids & test_vids)}"
    )

    if use_seq:
        feat_mean = X[train_idx].mean(axis=0)
        feat_std = X[train_idx].std(axis=0) + 1e-5

        tr_win_raw, tr_ex_raw, tr_form_raw, _ = build_sequence_windows(
            train_idx, video_ids, y_ex, y_form, seq_len=args.seq_len
        )
        tr_win, y_ex_train, y_form_train = balance_sequence_windows(
            tr_win_raw, tr_ex_raw, tr_form_raw, seed=args.seed
        )
        log_message(
            log_file,
            f"Sequence windows (seq_len={args.seq_len}) after train oversampling -> "
            f"Train: {len(tr_win)} windows "
            f"(Correct: {int((y_form_train == 1.0).sum())}, Error: {int((y_form_train == 0.0).sum())})"
        )

        val_win, val_ex, val_form, _ = build_sequence_windows(
            val_idx, video_ids, y_ex, y_form, seq_len=args.seq_len
        )

        train_set = PoseSequenceDataset(
            X, tr_win, y_ex_train, y_form_train, feat_mean, feat_std,
            augment=(args.augment and not args.sanity_check),
            mirror_prob=0.5,
            noise_std=args.noise_std
        )
        val_set = PoseSequenceDataset(X, val_win, val_ex, val_form, feat_mean, feat_std, augment=False)

        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=not args.sanity_check, drop_last=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

        test_loader = None
        test_video_ids = np.array([], dtype=np.int64)
        if len(test_idx) > 0:
            te_win, te_ex, te_form, test_video_ids = build_sequence_windows(
                test_idx, video_ids, y_ex, y_form, seq_len=args.seq_len
            )
            test_set = PoseSequenceDataset(X, te_win, te_ex, te_form, feat_mean, feat_std, augment=False)
            test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    else:
        X_train_raw, y_ex_train_raw, y_form_train_raw = X[train_idx], y_ex[train_idx], y_form[train_idx]
        X_val, y_ex_val, y_form_val = X[val_idx], y_ex[val_idx], y_form[val_idx]
        X_test, y_ex_test, y_form_test = X[test_idx], y_ex[test_idx], y_form[test_idx]
        test_video_ids = video_ids[test_idx]

        X_train, y_ex_train, y_form_train = balance_dataset_per_exercise(
            X_train_raw, y_ex_train_raw, y_form_train_raw, seed=args.seed
        )
        log_message(
            log_file,
            f"After train balancing -> Train: {len(X_train)} frames "
            f"(Correct: {int((y_form_train == 1.0).sum())}, Error: {int((y_form_train == 0.0).sum())})"
        )

        feat_mean = X_train.mean(axis=0)
        feat_std = X_train.std(axis=0) + 1e-5

        train_set = PoseDataset(
            X_train, y_ex_train, y_form_train, feat_mean, feat_std,
            augment=(args.augment and not args.sanity_check),
            mirror_prob=0.5,
            noise_std=args.noise_std
        )
        val_set = PoseDataset(X_val, y_ex_val, y_form_val, feat_mean, feat_std, augment=False)

        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=not args.sanity_check)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

        test_loader = None
        if len(X_test) > 0:
            test_set = PoseDataset(X_test, y_ex_test, y_form_test, feat_mean, feat_std, augment=False)
            test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    model = build_model(
        model_type=args.model_type,
        input_dim=NUM_FEATURES,
        hidden_dim=args.hidden_dim,
        num_exercises=len(EXERCISE_CLASSES),
        dropout=args.dropout
    ).to(device)

    num_pos = max(float((y_form_train == 1.0).sum()), 1.0)
    num_neg = max(float((y_form_train == 0.0).sum()), 1.0)
    pos_weight = torch.tensor([num_neg / num_pos], device=device)
    criterion = PoseAssessmentLoss(pos_weight=pos_weight, label_smoothing=args.label_smoothing)

    opt_name = args.optimizer.lower()
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)

    scheduler = None
    if not args.sanity_check and args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
        )

    writer = SummaryWriter(log_dir=f"runs/{run_prefix}_{timestamp}")
    single_batch = next(iter(train_loader))

    best_ckpt_path = (
        "checkpoints/sanity_best.pt"
        if args.sanity_check
        else f"checkpoints/{run_prefix}_best.pt"
    )

    best_tracked_loss = float("inf")
    best_val_ex_acc = 0.0
    best_val_f1 = 0.0
    final_ex_acc = 0.0
    final_form_acc = 0.0
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = [single_batch] if args.sanity_check else train_loader

        epoch_loss, epoch_ex_acc, epoch_form_acc = 0.0, 0.0, 0.0

        for bx, by_ex, by_form in batches:
            bx, by_ex, by_form = bx.to(device), by_ex.to(device), by_form.to(device)

            optimizer.zero_grad()
            ex_logits, form_logit = model(bx)
            loss, _, _ = criterion(ex_logits, form_logit, by_ex, by_form)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            ex_acc, form_acc = compute_metrics(ex_logits, form_logit, by_ex, by_form)
            epoch_loss += loss.item()
            epoch_ex_acc += ex_acc
            epoch_form_acc += form_acc

        num_batches = len(batches)
        epoch_loss /= num_batches
        epoch_ex_acc /= num_batches
        epoch_form_acc /= num_batches

        final_ex_acc = epoch_ex_acc
        final_form_acc = epoch_form_acc

        current_lr = optimizer.param_groups[0]["lr"]
        writer.add_scalar("LR", current_lr, epoch)
        writer.add_scalar("Loss/train", epoch_loss, epoch)
        writer.add_scalar("Accuracy/train_exercise", epoch_ex_acc, epoch)
        writer.add_scalar("Accuracy/train_form", epoch_form_acc, epoch)

        if scheduler is not None:
            scheduler.step()

        tracked_loss = epoch_loss
        val_info = ""

        if not args.sanity_check and len(val_loader) > 0:
            val_metrics = evaluate_split(model, val_loader, criterion, device)
            writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
            writer.add_scalar("Accuracy/val_exercise", val_metrics["ex_acc"], epoch)
            writer.add_scalar("Accuracy/val_form", val_metrics["form_acc"], epoch)
            writer.add_scalar("F1/val_form", val_metrics["f1"], epoch)

            tracked_loss = val_metrics["loss"]
            val_info = (
                f" | Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Ex Acc: {val_metrics['ex_acc']:.4f} | "
                f"Val Form Acc: {val_metrics['form_acc']:.4f} | "
                f"Val F1: {val_metrics['f1']:.4f}"
            )

        log_line = (
            f"Epoch [{epoch:03d}/{args.epochs:03d}] | LR: {current_lr:.6f} | "
            f"Train Loss: {epoch_loss:.4f} | "
            f"Ex Acc: {epoch_ex_acc:.4f} | "
            f"Form Acc: {epoch_form_acc:.4f}{val_info}"
        )
        log_message(log_file, log_line)

        if tracked_loss < best_tracked_loss:
            best_tracked_loss = tracked_loss
            epochs_no_improve = 0
            if not args.sanity_check and len(val_loader) > 0:
                best_val_ex_acc = val_metrics["ex_acc"]
                best_val_f1 = val_metrics["f1"]

            save_checkpoint(
                best_ckpt_path, model, optimizer, epoch,
                best_tracked_loss, hparams, feat_mean, feat_std, test_indices=test_idx
            )
            if not args.sanity_check:
                save_checkpoint(
                    "checkpoints/latest_demo_model.pt", model, optimizer, epoch,
                    best_tracked_loss, hparams, feat_mean, feat_std, test_indices=test_idx
                )
        else:
            epochs_no_improve += 1
            if not args.sanity_check and args.patience > 0 and epochs_no_improve >= args.patience:
                log_message(
                    log_file,
                    f"Early stopping triggered at epoch {epoch} (no val loss improvement for {args.patience} epochs)."
                )
                break

    hparam_metrics = {
        "hparam/best_loss": best_tracked_loss,
        "hparam/best_val_ex_acc": best_val_ex_acc,
        "hparam/best_val_f1": best_val_f1,
        "hparam/final_exercise_acc": final_ex_acc,
        "hparam/final_form_acc": final_form_acc
    }

    if not args.sanity_check and test_loader is not None and os.path.exists(best_ckpt_path):
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        test_metrics = evaluate_split(model, test_loader, criterion, device, return_preds=True)

        writer.add_scalar("Loss/test", test_metrics["loss"], best_ckpt["epoch"])
        writer.add_scalar("Accuracy/test_exercise", test_metrics["ex_acc"], best_ckpt["epoch"])
        writer.add_scalar("Accuracy/test_form", test_metrics["form_acc"], best_ckpt["epoch"])
        writer.add_scalar("F1/test_form", test_metrics["f1"], best_ckpt["epoch"])

        hparam_metrics["hparam/test_exercise_acc"] = test_metrics["ex_acc"]
        hparam_metrics["hparam/test_form_acc"] = test_metrics["form_acc"]
        hparam_metrics["hparam/test_form_f1"] = test_metrics["f1"]

        log_message(log_file, "-" * 80)
        log_message(
            log_file,
            f"Held-Out Test Evaluation (Best Epoch {best_ckpt['epoch']}): "
            f"Test Loss: {test_metrics['loss']:.4f} | "
            f"Test Ex Acc: {test_metrics['ex_acc']:.4f} | "
            f"Test Form Acc: {test_metrics['form_acc']:.4f} | "
            f"Test Form F1: {test_metrics['f1']:.4f} "
            f"(P: {test_metrics['precision']:.4f}, R: {test_metrics['recall']:.4f})"
        )
        log_error_analysis(log_file, test_metrics, test_video_ids)

    writer.add_hparams(hparam_dict=hparams, metric_dict=hparam_metrics)
    writer.close()
    log_message(log_file, f"\nTraining finished. Best Loss: {best_tracked_loss:.6f}. Saved to: {best_ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DNNDA Phase 3 Training & Experiments")
    parser.add_argument("--run_name", type=str, default="", help="Custom prefix for logs, runs, and checkpoint")
    parser.add_argument("--model_type", type=str, default="base_mlp", choices=["base_mlp", "reg_mlp", "cnn1d", "bigru"])
    parser.add_argument("--seq_len", type=int, default=16, help="Temporal window length for cnn1d / bigru")
    parser.add_argument("--sanity_check", action="store_true", help="Overfit on a single batch")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.003, help="Learning rate")
    parser.add_argument("--hidden_dim", type=int, default=128, help="Hidden layer dimension")
    parser.add_argument("--optimizer", type=str, default="Adam", choices=["Adam", "AdamW", "SGD"])
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay (L2 regularization)")
    parser.add_argument("--dropout", type=float, default=0.35, help="Dropout probability")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="CrossEntropy label smoothing")
    parser.add_argument("--scheduler", type=str, default="none", choices=["none", "cosine"])
    parser.add_argument("--augment", action="store_true", help="Enable pose mirroring, scaling, and jitter")
    parser.add_argument("--noise_std", type=float, default=0.025, help="Gaussian noise std for pose augmentation")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience (0 disables)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    run_training(args)