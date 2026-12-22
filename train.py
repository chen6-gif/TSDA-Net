import argparse
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch

from data import (
    SessionSampler,
    calibrate_dbscan,
    cluster_target_session,
    majority_vote,
    prepare_loso_split,
)
from losses import source_cross_entropy, tsda_loss
from model import TSDANet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def predict_session(
    model: TSDANet,
    windows: torch.Tensor,
    neighbors: torch.Tensor,
    chunk_size: int = 256,
) -> np.ndarray:
    model.eval()
    logits_all = []
    n = len(windows)
    for start in range(0, n, chunk_size):
        centers = torch.arange(start, min(start + chunk_size, n), device=windows.device)
        feats = model.encode_indexed(windows, neighbors, centers)
        logits_all.append(model.classifier(feats).cpu().numpy())
    return np.concatenate(logits_all, axis=0)


def run_subject(
    dataset: str,
    session: int,
    target_subject: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[float, float]:
    set_seed(args.seed)
    sources, target, target_labels, num_classes = prepare_loso_split(
        dataset=dataset,
        session=session,
        target_subject=target_subject,
        data_root=args.data_root,
        context_length=args.context_length,
    )
    dbscan_params = calibrate_dbscan(sources)
    target_clusters, target_neighbors = cluster_target_session(
        target, dbscan_params, context_length=args.context_length
    )

    model = TSDANet(
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        icb_hidden_dim=args.icb_hidden_dim,
        context_length=args.context_length,
        dropout=args.dropout,
        init_gate=args.init_gate,
        use_icb=not args.no_icb,
    ).to(device)

    lr = args.lr if args.lr is not None else (1e-3 if dataset == "seed" else 2e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)

    src_tensors = {
        subj: (
            torch.as_tensor(src.data.windows, device=device),
            torch.as_tensor(src.data.neighbors, device=device),
            torch.as_tensor(src.labels, device=device, dtype=torch.long),
        )
        for subj, src in sources.items()
    }
    tgt_windows = torch.as_tensor(target.windows, device=device)
    tgt_neighbors = torch.as_tensor(target_neighbors, device=device)

    sampler = SessionSampler(list(sources.keys()), target_clusters, seed=args.seed)

    for _ in range(args.iterations):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        src_views, src_group_ids = sampler.sample_sources(
            sources, num_subjects=args.source_subjects, centers_per_subject=args.batch_centers
        )
        tgt_views, tgt_group_ids = sampler.sample_target_views(
            len(target),
            num_views=args.target_views,
            view_size=args.batch_centers,
            shared_anchors=args.shared_anchors,
        )

        src_logits_list, src_labels_list, src_feat_list = [], [], []
        for subj, center_ids in src_views:
            w_t, n_t, y_t = src_tensors[subj]
            c_t = torch.as_tensor(center_ids, device=device, dtype=torch.long)
            feats = model.encode_indexed(w_t, n_t, c_t)
            src_feat_list.append(feats)
            src_logits_list.append(model.classifier(feats))
            src_labels_list.append(y_t[c_t])

        tgt_feat_list = [
            model.encode_indexed(
                tgt_windows,
                tgt_neighbors,
                torch.as_tensor(view_ids, device=device, dtype=torch.long),
            )
            for view_ids in tgt_views
        ]

        loss_main = source_cross_entropy(
            src_logits_list, src_labels_list, label_smoothing=args.label_smoothing
        )
        loss_align, _, _ = tsda_loss(
            source_features=torch.cat(src_feat_list, dim=0),
            target_views=tgt_feat_list,
            source_group_ids=src_group_ids,
            target_group_ids=tgt_group_ids,
            lambda_between=args.lambda_between,
            lambda_within=args.lambda_within,
            variance_floor=args.variance_floor,
        )
        loss = loss_main + loss_align
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    logits = predict_session(model, tgt_windows, tgt_neighbors)
    preds = logits.argmax(axis=-1)
    if not args.no_voting:
        preds = majority_vote(preds, target_clusters, num_classes)

    acc = 100.0 * float(accuracy_score(target_labels, preds))
    macro_f1 = 100.0 * float(
        f1_score(target_labels, preds, labels=np.arange(num_classes), average="macro", zero_division=0)
    )
    return acc, macro_f1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["seed", "seediv"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sessions", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 16)))
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--icb-hidden-dim", type=int, default=128)
    parser.add_argument("--context-length", type=int, default=17)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--init-gate", type=float, default=0.1)
    parser.add_argument("--source-subjects", type=int, default=6)
    parser.add_argument("--target-views", type=int, default=2)
    parser.add_argument("--batch-centers", type=int, default=64)
    parser.add_argument("--shared-anchors", type=int, default=32)
    parser.add_argument("--lambda-between", type=float, default=0.3)
    parser.add_argument("--lambda-within", type=float, default=0.3)
    parser.add_argument("--variance-floor", type=float, default=1e-8)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-icb", action="store_true")
    parser.add_argument("--no-voting", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    accs, f1s = [], []
    for session in args.sessions:
        for subject in args.subjects:
            acc, f1 = run_subject(args.dataset, session, subject, args, device)
            accs.append(acc)
            f1s.append(f1)
            print(f"{args.dataset} S{session} Sub{subject:02d} | Acc: {acc:.2f}% | Macro-F1: {f1:.2f}%")
    print(
        f"{args.dataset} Overall | Acc: {np.mean(accs):.2f} ± {np.std(accs, ddof=1):.2f}% | "
        f"Macro-F1: {np.mean(f1s):.2f} ± {np.std(f1s, ddof=1):.2f}%"
    )


if __name__ == "__main__":
    main()
