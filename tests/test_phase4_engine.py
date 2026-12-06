"""Phase 4 全链路训练引擎与断点续跑校验脚本（64 样本本地实测）：
1. DualUnitRankingLoss 完美零误差、逆序排序惩罚与单样本边界校验；
2. 合成小批量 50 步过拟合健全性校验（损失大幅下降 > 90%，且自动恢复 Dropout）；
3. Stage 1 训练 -> 中断保存 -> 独立新实例加载断点，验证参数/调度器/验证输出逐位严格一致后无缝续跑；
4. Stage 1 最优骨干权重 -> Stage 2 多构象玻尔兹曼系综微调（0.1x/1.0x 差分学习率、动态构象子采样、
   逆温度 beta 演化与位阻门控抑制率记录、Stage 2 断点保存/恢复严格一致）。
"""

from __future__ import annotations

import json
import logging
import math
import py_compile
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.downloaders import generate_offline_smoke_dataset
from src.data.lmdb_dataset import (
    MultiConformerSetLMDBDataset,
    RigidBodyPosePerturber,
    SingleConformerLMDBDataset,
    collate_multi_conformer_sets,
    collate_single_graphs,
    write_single_lmdb,
)
from src.data.mic_graph_builder import MICGraphBuilder
from src.engine import (
    DualUnitRankingLoss,
    Stage1Trainer,
    Stage2EnsembleTrainer,
    evaluate_multi_conformer,
    evaluate_single_conformer,
    overfit_sanity_check,
    pairwise_ranking_loss,
)
from src.models import HGEFormer


def _close_logger_handlers(logger: logging.Logger) -> None:
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)


def test_py_compile_all() -> None:
    py_files = sorted((REPO_ROOT / "src").rglob("*.py"))
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
    print(f"[PASS] 全仓 {len(py_files)} 个 Python 模块 py_compile 零语法错误")


def test_dual_unit_ranking_loss() -> None:
    loss_fn = DualUnitRankingLoss(huber_delta=5.0, lambda_si=1.0, lambda_rank=0.1, rank_margin=1.0)

    yt_osda = torch.tensor([-180.0, -140.0, -100.0, -60.0], dtype=torch.float32)
    yt_si = yt_osda / 18.0

    # 1. 完美预测损失严格为 0
    yp_perf = yt_osda.clone().requires_grad_(True)
    res_perf = loss_fn(yp_perf, yt_osda, yp_perf / 18.0, yt_si)
    assert math.isclose(float(res_perf["loss"].item()), 0.0, abs_tol=1e-7)
    assert math.isclose(float(res_perf["loss_rank"].item()), 0.0, abs_tol=1e-7)

    # 2. 排序完全颠倒时排序损失显著为正，梯度有限
    yp_rev = torch.tensor([-60.0, -100.0, -140.0, -180.0], dtype=torch.float32, requires_grad=True)
    res_rev = loss_fn(yp_rev, yt_osda, yp_rev / 18.0, yt_si)
    assert float(res_rev["loss_rank"].item()) > 10.0
    res_rev["loss"].backward()
    assert yp_rev.grad is not None and torch.all(torch.isfinite(yp_rev.grad))

    # 3. soft_rank 模式与 B=1 单样本边界
    r_soft = pairwise_ranking_loss(yp_rev.detach(), yt_osda, mode="soft_rank")
    assert torch.isfinite(r_soft) and float(r_soft.item()) > 0.0
    r_b1 = pairwise_ranking_loss(torch.tensor([-100.0], requires_grad=True), torch.tensor([-100.0]))
    assert math.isclose(float(r_b1.item()), 0.0, abs_tol=1e-7)

    print("[PASS] DualUnitRankingLoss（双单位 Huber + 成对排序损失）数值与梯度校验通过")


def _build_64_sample_graphs(tmp_dir: Path) -> List[Dict[str, Any]]:
    manifest = generate_offline_smoke_dataset(tmp_dir / "smoke64", num_samples=64, seed=42)
    builder = MICGraphBuilder()
    graphs: List[Dict[str, Any]] = []
    with manifest.open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            g = builder.build_from_arrays(
                z=np.asarray(rec["z"], dtype=np.int64),
                pos=np.asarray(rec["pos"], dtype=np.float64),
                cell=np.asarray(rec["cell"], dtype=np.float64),
                smiles=rec["smiles"],
                zeolite_code=rec["zeolite_code"],
                sample_id=rec["sample_id"],
                y_osda=rec["binding_energy_osda"],
                y_si=rec["binding_energy_si"],
                n_osda=rec["n_osda"],
                n_si=rec["n_si"],
            )
            graphs.append(g)
    return graphs


def test_overfit_and_stage1_to_stage2_resume_pipeline() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        graphs = _build_64_sample_graphs(tmp)
        assert len(graphs) == 64

        # ------------------------------------------------------------------
        # 1. 50 步微批量过拟合健全性校验（损失大幅下降 > 90%，且自动恢复 Dropout）
        # ------------------------------------------------------------------
        torch.manual_seed(42)
        overfit_model = HGEFormer(
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            dropout=0.1,
            attention_dropout=0.1,
            pool_mode="single",
        )
        overfit_report = overfit_sanity_check(
            model=overfit_model,
            data_source=graphs,
            num_samples=16,
            steps=50,
            batch_size=16,
            lr=3.0e-3,
            device="cpu",
            target_mae_osda=5.0,
            target_r2=0.95,
            seed=42,
        )
        # 确认 Dropout 已被原样恢复
        drop_ps = [m.p for m in overfit_model.modules() if isinstance(m, torch.nn.Dropout)]
        assert all(math.isclose(p, 0.1, abs_tol=1e-7) for p in drop_ps), "Dropout 未在过拟合后恢复！"
        assert overfit_report["loss_reduction_from_uninit"] > 0.90, (
            f"50 步过拟合相对未初始化总降幅不足 90%: {overfit_report['loss_reduction_from_uninit']:.4f}"
        )
        assert overfit_report["loss_reduction_ratio"] > 0.65 and overfit_report["final_r2_osda"] > 0.50, (
            f"50 步过拟合偏置后收敛不足: drop={overfit_report['loss_reduction_ratio']:.4f}, "
            f"R2={overfit_report['final_r2_osda']:.4f}"
        )
        print(
            f"[PASS] 50 步小批量过拟合收敛通过 | loss: {overfit_report['uninit_loss']:.1f} (未偏置) -> "
            f"{overfit_report['initial_loss']:.1f} (偏置后) -> {overfit_report['final_loss']:.2f} "
            f"(总降幅 {100.0 * overfit_report['loss_reduction_from_uninit']:.2f}%, "
            f"偏置后降幅 {100.0 * overfit_report['loss_reduction_ratio']:.2f}%) | "
            f"MAE={overfit_report['final_mae_osda']:.3f} kJ/mol OSDA | R²={overfit_report['final_r2_osda']:.4f}"
        )

        # ------------------------------------------------------------------
        # 2. Stage 1 训练（48 train / 16 val）+ 中断保存 + 断点恢复逐位一致性验证
        # ------------------------------------------------------------------
        lmdb_path = write_single_lmdb(graphs, tmp / "smoke64.lmdb")
        ds_train = SingleConformerLMDBDataset(lmdb_path, indices=list(range(48)), prefer_pyg=False)
        ds_val = SingleConformerLMDBDataset(lmdb_path, indices=list(range(48, 64)), prefer_pyg=False)

        train_loader = DataLoader(ds_train, batch_size=16, shuffle=True, collate_fn=collate_single_graphs)
        val_loader = DataLoader(ds_val, batch_size=16, shuffle=False, collate_fn=collate_single_graphs)

        s1_cfg = {
            "seed": 42,
            "loss": {"huber_delta": 5.0, "lambda_si": 1.0, "lambda_rank": 0.1, "rank_margin": 1.0},
            "stage1": {
                "epochs": 4,
                "grad_accum_steps": 2,
                "lr": 1.0e-3,
                "min_lr": 1.0e-5,
                "weight_decay": 1.0e-4,
                "warmup_epochs": 1,
                "max_grad_norm": 1.0,
                "patience": 10,
                "amp": False,
                "compile_model": False,
            },
            "evaluation": {"top_ns": [5, 10]},
        }
        s1_dir = tmp / "ckpt_stage1"

        model_s1_a = HGEFormer(hidden_dim=48, num_layers=2, num_heads=4, pool_mode="single")
        trainer_s1_a = Stage1Trainer(model_s1_a, ckpt_dir=s1_dir, cfg=s1_cfg, device="cpu", logger_name="test.s1a")
        # 仅跑前 2 轮模拟 Colab 断连中断
        trainer_s1_a.fit(train_loader, val_loader, resume=False, max_epochs=2)

        assert (s1_dir / "last_resume.ckpt").exists()
        assert (s1_dir / "best_mae.ckpt").exists()
        assert (s1_dir / "metrics_history.jsonl").exists()

        # 记录中断瞬间的验证输出与权重快照
        val_before = evaluate_single_conformer(
            trainer_s1_a.model, val_loader, trainer_s1_a.criterion, torch.device("cpu"),
            top_ns=(5, 10), return_predictions=True,
        )
        state_before = {k: v.detach().clone() for k, v in trainer_s1_a.model.state_dict().items()}
        lr_before = [pg["lr"] for pg in trainer_s1_a.optimizer.param_groups]
        step_before = trainer_s1_a.global_step
        best_before = trainer_s1_a.best_val_mae_osda
        _close_logger_handlers(trainer_s1_a.logger)

        # 用全新随机初始化的模型与训练器恢复断点
        model_s1_b = HGEFormer(hidden_dim=48, num_layers=2, num_heads=4, pool_mode="single")
        trainer_s1_b = Stage1Trainer(model_s1_b, ckpt_dir=s1_dir, cfg=s1_cfg, device="cpu", logger_name="test.s1b")
        loaded_ok = trainer_s1_b.load_resume_checkpoint()
        assert loaded_ok and trainer_s1_b.start_epoch == 3
        assert trainer_s1_b.global_step == step_before
        assert math.isclose(trainer_s1_b.best_val_mae_osda, best_before, rel_tol=0.0, abs_tol=1e-12)
        assert [pg["lr"] for pg in trainer_s1_b.optimizer.param_groups] == lr_before

        for k, v in state_before.items():
            assert torch.equal(v, trainer_s1_b.model.state_dict()[k]), f"Stage 1 断点恢复参数 {k} 不一致！"

        val_after = evaluate_single_conformer(
            trainer_s1_b.model, val_loader, trainer_s1_b.criterion, torch.device("cpu"),
            top_ns=(5, 10), return_predictions=True,
        )
        pred_diff_s1 = float(
            np.max(np.abs(val_before["predictions"]["y_pred_osda"] - val_after["predictions"]["y_pred_osda"]))
        )
        assert pred_diff_s1 == 0.0, f"Stage 1 断点恢复前后预测存在误差: {pred_diff_s1}"

        # 继续无缝跑完第 3~4 轮
        res_s1 = trainer_s1_b.fit(train_loader, val_loader, resume=True, max_epochs=4)
        hist_s1 = trainer_s1_b.history_logger.load_history()
        assert [int(r["epoch"]) for r in hist_s1] == [1, 2, 3, 4], f"Stage 1 续跑 Epoch 序列异常: {hist_s1}"
        _close_logger_handlers(trainer_s1_b.logger)
        ds_train.close()
        ds_val.close()
        print(
            f"[PASS] Stage 1 断点保存/恢复逐位一致 (pred_diff={pred_diff_s1:.1e}) | "
            f"中断续跑 4 轮完成, best_val_MAE={res_s1['best_val_mae_osda']:.3f} kJ/mol OSDA"
        )

        # ------------------------------------------------------------------
        # 3. Stage 1 -> Stage 2 多构象系综微调 + 动态子采样 + beta 追踪 + 断点恢复一致
        # ------------------------------------------------------------------
        perturber = RigidBodyPosePerturber(max_trans_angstrom=0.35, max_rot_deg=12.0, clash_prob=0.25)
        ds_set_train = MultiConformerSetLMDBDataset(
            lmdb_path,
            indices=list(range(48)),
            k_poses=5,
            perturber=perturber,
            deterministic_seed=100,
            prefer_pyg=False,
        )
        ds_set_val = MultiConformerSetLMDBDataset(
            lmdb_path,
            indices=list(range(48, 64)),
            k_poses=5,
            perturber=perturber,
            deterministic_seed=200,
            prefer_pyg=False,
        )
        set_train_loader = DataLoader(
            ds_set_train, batch_size=8, shuffle=True, collate_fn=collate_multi_conformer_sets
        )
        set_val_loader = DataLoader(
            ds_set_val, batch_size=8, shuffle=False, collate_fn=collate_multi_conformer_sets
        )

        s2_cfg = {
            "seed": 42,
            "loss": {"huber_delta": 5.0, "lambda_si": 1.0, "lambda_rank": 0.1, "rank_margin": 1.0},
            "stage2": {
                "epochs": 3,
                "backbone_lr": 5.0e-5,
                "head_lr": 5.0e-4,
                "min_lr": 1.0e-6,
                "weight_decay": 1.0e-4,
                "warmup_epochs": 1,
                "max_grad_norm": 1.0,
                "patience": 6,
                "k_min_subsample": 3,
                "k_max_subsample": 5,
                "enable_batch_subsample": True,
                "amp": False,
            },
            "evaluation": {"top_ns": [5, 10]},
        }
        s2_dir = tmp / "ckpt_stage2"

        model_s2_a = HGEFormer(
            hidden_dim=48, num_layers=2, num_heads=4, pool_mode="boltzmann_gate", use_clash_gate=True
        )
        trainer_s2_a = Stage2EnsembleTrainer(
            model_s2_a, ckpt_dir=s2_dir, cfg=s2_cfg, device="cpu", logger_name="test.s2a"
        )
        # 校验 0.1x / 1.0x 差分学习率设置精确无误
        lrs_init = sorted({pg["lr"] for pg in trainer_s2_a.optimizer.param_groups})
        assert len(lrs_init) == 2 and math.isclose(lrs_init[0] / lrs_init[1], 0.1, rel_tol=1e-6), (
            f"Stage 2 差分学习率比例异常: {lrs_init}"
        )

        # 加载 Stage 1 最优权重并跑前 2 轮
        trainer_s2_a.fit(
            set_train_loader,
            set_val_loader,
            stage1_ckpt_path=s1_dir / "best_mae.ckpt",
            resume=False,
            max_epochs=2,
        )
        val_s2_before = evaluate_multi_conformer(
            trainer_s2_a.model, set_val_loader, trainer_s2_a.criterion, torch.device("cpu"),
            top_ns=(5, 10), return_predictions=True,
        )
        beta_before = float(trainer_s2_a.model.boltzmann_pool.beta.item())  # type: ignore[union-attr]
        _close_logger_handlers(trainer_s2_a.logger)

        # 独立新实例恢复 Stage 2 断点并核验逐位一致
        model_s2_b = HGEFormer(
            hidden_dim=48, num_layers=2, num_heads=4, pool_mode="boltzmann_gate", use_clash_gate=True
        )
        trainer_s2_b = Stage2EnsembleTrainer(
            model_s2_b, ckpt_dir=s2_dir, cfg=s2_cfg, device="cpu", logger_name="test.s2b"
        )
        assert trainer_s2_b.load_resume_checkpoint() and trainer_s2_b.start_epoch == 3
        beta_after = float(trainer_s2_b.model.boltzmann_pool.beta.item())  # type: ignore[union-attr]
        assert math.isclose(beta_before, beta_after, rel_tol=0.0, abs_tol=1e-12)

        val_s2_after = evaluate_multi_conformer(
            trainer_s2_b.model, set_val_loader, trainer_s2_b.criterion, torch.device("cpu"),
            top_ns=(5, 10), return_predictions=True,
        )
        pred_diff_s2 = float(
            np.max(np.abs(val_s2_before["predictions"]["y_pred_osda"] - val_s2_after["predictions"]["y_pred_osda"]))
        )
        assert pred_diff_s2 == 0.0, f"Stage 2 断点恢复前后预测存在误差: {pred_diff_s2}"

        # 续跑完成第 3 轮
        res_s2 = trainer_s2_b.fit(set_train_loader, set_val_loader, resume=True, max_epochs=3)
        hist_s2 = trainer_s2_b.history_logger.load_history()
        assert [int(r["epoch"]) for r in hist_s2] == [1, 2, 3]
        assert len(res_s2["beta_trajectory"]) == 3
        assert 0.03 <= res_s2["final_beta"] <= 0.80
        _close_logger_handlers(trainer_s2_b.logger)
        ds_set_train.close()
        ds_set_val.close()

        print(
            f"[PASS] Stage 1 -> Stage 2 全链路与断点恢复逐位一致 (pred_diff={pred_diff_s2:.1e}) | "
            f"差分 LR={lrs_init} | beta 轨迹={[round(x['beta'], 4) for x in res_s2['beta_trajectory']]} | "
            f"best_val_MAE={res_s2['best_val_mae_osda']:.3f} kJ/mol OSDA"
        )


if __name__ == "__main__":
    test_py_compile_all()
    test_dual_unit_ranking_loss()
    test_overfit_and_stage1_to_stage2_resume_pipeline()
    print("\n=== ALL PHASE 4 ENGINE & RESUME CHECKS PASSED ===")
