#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
比较并计算原始模型与混合推理的 IoU

对同一视频和初始点位，分别使用原始 PyTorch 模型和混合推理（RKNN/ONNX）进行推理，
然后计算两者输出 mask 之间的 IoU（Intersection over Union）。

使用方法:
    python compare_and_compute.py --config test_cases.yaml
    
    或直接在代码中配置测试用例:
    python compare_and_compute.py
"""

import os
import sys
import argparse
import subprocess
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import json
from tqdm import tqdm


@dataclass
class TestCase:
    """测试用例配置"""
    video_path: str
    point: Tuple[int, int]  # (x, y)
    name: Optional[str] = None  # 可选的测试用例名称
    
    def __post_init__(self):
        if self.name is None:
            video_name = Path(self.video_path).stem
            self.name = f"{video_name}_{self.point[0]}_{self.point[1]}"


@dataclass
class BackendConfig:
    """混合推理后端配置"""
    encoder: str = 'rknn'  # 'rknn' or 'onnx'
    decoder: str = 'onnx'  # 'rknn' or 'onnx'
    memory_encoder: str = 'onnx'  # 'rknn' or 'onnx'
    
    def __str__(self):
        return f"enc_{self.encoder}_dec_{self.decoder}_mem_{self.memory_encoder}"


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """
    计算两个二值 mask 的 IoU
    
    Args:
        mask1: 第一个 mask (H, W), 值为 0 或 1
        mask2: 第二个 mask (H, W), 值为 0 或 1
    
    Returns:
        IoU 值 (0.0 - 1.0)
    """
    if mask1.shape != mask2.shape:
        raise ValueError(f"Mask shape mismatch: {mask1.shape} vs {mask2.shape}")
    
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    return float(intersection) / float(union)


def load_mask(mask_path: str) -> np.ndarray:
    """加载 mask 图像并转换为二值数组"""
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")
    
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to load mask: {mask_path}")
    
    # 转换为二值 mask (阈值 127)
    binary_mask = (mask > 127).astype(np.uint8)
    return binary_mask


def run_original_inference(
    video_path: str,
    point: Tuple[int, int],
    output_dir: str,
    checkpoint: str = '../checkpoints/edgetam.pt',
    model_cfg: str = 'configs/edgetam.yaml',
    max_frames: Optional[int] = None,
    device: str = 'cuda'
) -> str:
    """
    运行原始 PyTorch 模型推理
    
    Returns:
        输出目录路径
    """
    cmd = [
        'python', 'test_video_original.py',
        '--video_dir', video_path,
        '--point', f'{point[0]},{point[1]}',
        '--checkpoint', checkpoint,
        '--model_cfg', model_cfg,
        '--output', output_dir,
        '--device', device,
    ]
    
    if max_frames is not None:
        cmd.extend(['--max_frames', str(max_frames)])
    
    print(f"\n{'='*60}")
    print(f"运行原始模型推理...")
    print(f"命令: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    
    result = subprocess.run(cmd, check=True)
    return output_dir


def run_hybrid_inference(
    video_path: str,
    point: Tuple[int, int],
    output_dir: str,
    backend_config: BackendConfig,
    onnx_dir: str = 'onnx_models',
    rknn_dir: Optional[str] = None,
    max_frames: Optional[int] = None,
    device: str = 'cpu'
) -> str:
    """
    运行混合推理 (RKNN/ONNX)
    
    Returns:
        输出目录路径
    """
    cmd = [
        'python', 'test_video_hybrid.py',
        '--video_dir', video_path,
        '--point', f'{point[0]},{point[1]}',
        '--output', output_dir,
        '--onnx_dir', onnx_dir,
        '--encoder', backend_config.encoder,
        '--decoder', backend_config.decoder,
        '--memory_encoder', backend_config.memory_encoder,
        '--device', device,
    ]
    
    if rknn_dir is not None:
        cmd.extend(['--rknn_dir', rknn_dir])
    
    if max_frames is not None:
        cmd.extend(['--max_frames', str(max_frames)])
    
    print(f"\n{'='*60}")
    print(f"运行混合推理 ({backend_config})...")
    print(f"命令: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    
    result = subprocess.run(cmd, check=True)
    return output_dir


def compare_masks(
    original_mask_dir: str,
    hybrid_mask_dir: str,
    max_frames: Optional[int] = None
) -> Dict[str, any]:
    """
    比较两个目录中的 mask 文件，计算每帧的 IoU
    
    Returns:
        包含统计信息的字典
    """
    original_masks = sorted(Path(original_mask_dir).glob('*.png'))
    hybrid_masks = sorted(Path(hybrid_mask_dir).glob('*.png'))
    
    if len(original_masks) != len(hybrid_masks):
        print(f"警告: Mask 数量不一致 - Original: {len(original_masks)}, Hybrid: {len(hybrid_masks)}")
        # 取较小的数量
        num_masks = min(len(original_masks), len(hybrid_masks))
        original_masks = original_masks[:num_masks]
        hybrid_masks = hybrid_masks[:num_masks]
    
    if max_frames is not None:
        original_masks = original_masks[:max_frames]
        hybrid_masks = hybrid_masks[:max_frames]
    
    ious = []
    frame_details = []
    
    print(f"\n正在计算 IoU (共 {len(original_masks)} 帧)...")
    for orig_path, hybrid_path in tqdm(zip(original_masks, hybrid_masks), total=len(original_masks)):
        # 确保帧号匹配
        orig_frame = orig_path.stem
        hybrid_frame = hybrid_path.stem
        
        if orig_frame != hybrid_frame:
            print(f"警告: 帧号不匹配 - {orig_frame} vs {hybrid_frame}")
        
        try:
            orig_mask = load_mask(str(orig_path))
            hybrid_mask = load_mask(str(hybrid_path))
            
            iou = compute_iou(orig_mask, hybrid_mask)
            ious.append(iou)
            
            frame_details.append({
                'frame': orig_frame,
                'iou': float(iou),
                'original_area': int(orig_mask.sum()),
                'hybrid_area': int(hybrid_mask.sum())
            })
        except Exception as e:
            print(f"错误: 处理帧 {orig_frame} 时出错: {e}")
            continue
    
    if not ious:
        raise ValueError("没有成功计算任何 IoU")
    
    return {
        'num_frames': len(ious),
        'mean_iou': float(np.mean(ious)),
        'median_iou': float(np.median(ious)),
        'min_iou': float(np.min(ious)),
        'max_iou': float(np.max(ious)),
        'std_iou': float(np.std(ious)),
        'ious': ious,
        'frame_details': frame_details
    }


def run_test_case(
    test_case: TestCase,
    backend_config: BackendConfig,
    base_output_dir: str = 'output/comparison',
    checkpoint: str = '../checkpoints/edgetam.pt',
    model_cfg: str = 'configs/edgetam.yaml',
    onnx_dir: str = 'onnx_models',
    rknn_dir: Optional[str] = None,
    max_frames: Optional[int] = None,
    device_original: str = 'cuda',
    device_hybrid: str = 'cpu',
    skip_inference: bool = False,
    generate_baseline_only: bool = False,
    use_existing_baseline: bool = False,
    baseline_dir: Optional[str] = None
) -> Dict[str, any]:
    """
    运行单个测试用例
    
    Args:
        generate_baseline_only: 仅生成 baseline（服务器端）
        use_existing_baseline: 使用已有 baseline（开发板端）
        baseline_dir: 已有 baseline 的根目录
    
    Returns:
        包含 IoU 统计的结果字典
    """
    print(f"\n{'#'*80}")
    print(f"# 测试用例: {test_case.name}")
    print(f"# 视频: {test_case.video_path}")
    print(f"# 点位: {test_case.point}")
    if not generate_baseline_only:
        print(f"# 后端配置: {backend_config}")
    print(f"{'#'*80}")
    
    # 创建输出目录
    case_dir = Path(base_output_dir) / test_case.name
    case_dir.mkdir(parents=True, exist_ok=True)
    
    # baseline mask 目录（标准化命名）
    baseline_mask_dir = str(case_dir / 'baseline_mask')
    hybrid_output = str(case_dir / f'hybrid_{backend_config}')
    
    # ==================== 模式 1: 仅生成 baseline ====================
    if generate_baseline_only:
        print("\n[模式: 仅生成 baseline]")
        run_original_inference(
            video_path=test_case.video_path,
            point=test_case.point,
            output_dir=str(case_dir / 'baseline'),
            checkpoint=checkpoint,
            model_cfg=model_cfg,
            max_frames=max_frames,
            device=device_original
        )
        
        # 将 mask 复制到标准化的 baseline_mask 目录
        original_mask_dir = os.path.join(case_dir, 'baseline', 'mask')
        if os.path.exists(original_mask_dir):
            import shutil
            os.makedirs(baseline_mask_dir, exist_ok=True)
            for mask_file in Path(original_mask_dir).glob('*.png'):
                shutil.copy2(mask_file, baseline_mask_dir)
            print(f"\n✓ Baseline mask 已保存到: {baseline_mask_dir}")
            print(f"  请将此目录传输到开发板")
        
        return {
            'test_case': test_case.name,
            'mode': 'baseline_only',
            'baseline_mask_dir': baseline_mask_dir,
            'message': 'Baseline 生成完成'
        }
    
    # ==================== 模式 2: 使用已有 baseline ====================
    if use_existing_baseline:
        print("\n[模式: 使用已有 baseline]")
        
        # 查找 baseline mask
        if baseline_dir:
            # 用户指定的 baseline 目录
            potential_baseline = Path(baseline_dir) / test_case.name / 'baseline_mask'
            if not potential_baseline.exists():
                # 尝试直接使用指定目录
                potential_baseline = Path(baseline_dir)
        else:
            # 默认位置
            potential_baseline = Path(baseline_mask_dir)
        
        if not potential_baseline.exists():
            raise FileNotFoundError(
                f"找不到 baseline mask: {potential_baseline}\n"
                f"请确保已从服务器传输 baseline_mask 目录"
            )
        
        baseline_mask_dir = str(potential_baseline)
        print(f"✓ 找到 baseline mask: {baseline_mask_dir}")
        
        # 运行混合推理
        run_hybrid_inference(
            video_path=test_case.video_path,
            point=test_case.point,
            output_dir=hybrid_output,
            backend_config=backend_config,
            onnx_dir=onnx_dir,
            rknn_dir=rknn_dir,
            max_frames=max_frames,
            device=device_hybrid
        )
        
        # 计算 IoU
        hybrid_mask_dir = os.path.join(hybrid_output, 'mask')
        comparison_result = compare_masks(
            original_mask_dir=baseline_mask_dir,
            hybrid_mask_dir=hybrid_mask_dir,
            max_frames=max_frames
        )
        
        result = {
            'test_case': test_case.name,
            'video_path': test_case.video_path,
            'point': test_case.point,
            'backend_config': str(backend_config),
            'mode': 'use_existing_baseline',
            'baseline_mask_dir': baseline_mask_dir,
            'comparison': comparison_result
        }
        
        # 保存结果
        result_file = case_dir / f'iou_results_{backend_config}.json'
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"\n{'='*60}")
        print(f"结果摘要 - {test_case.name}")
        print(f"{'='*60}")
        print(f"帧数: {comparison_result['num_frames']}")
        print(f"平均 IoU: {comparison_result['mean_iou']:.4f}")
        print(f"中位 IoU: {comparison_result['median_iou']:.4f}")
        print(f"最小 IoU: {comparison_result['min_iou']:.4f}")
        print(f"最大 IoU: {comparison_result['max_iou']:.4f}")
        print(f"标准差: {comparison_result['std_iou']:.4f}")
        print(f"\n详细结果已保存到: {result_file}")
        print(f"{'='*60}\n")
        
        return result
    
    # ==================== 模式 3: 完整模式（原有逻辑）====================
    original_output = str(case_dir / 'original')
    
    # 运行推理（如果不跳过）
    if not skip_inference:
        # 1. 运行原始模型
        run_original_inference(
            video_path=test_case.video_path,
            point=test_case.point,
            output_dir=original_output,
            checkpoint=checkpoint,
            model_cfg=model_cfg,
            max_frames=max_frames,
            device=device_original
        )
        
        # 2. 运行混合推理
        run_hybrid_inference(
            video_path=test_case.video_path,
            point=test_case.point,
            output_dir=hybrid_output,
            backend_config=backend_config,
            onnx_dir=onnx_dir,
            rknn_dir=rknn_dir,
            max_frames=max_frames,
            device=device_hybrid
        )
    else:
        print("\n跳过推理，使用已有结果...")
    
    # 3. 比较 mask 并计算 IoU
    original_mask_dir = os.path.join(original_output, 'mask')
    hybrid_mask_dir = os.path.join(hybrid_output, 'mask')
    
    if not os.path.exists(original_mask_dir):
        raise FileNotFoundError(f"Original mask directory not found: {original_mask_dir}")
    if not os.path.exists(hybrid_mask_dir):
        raise FileNotFoundError(f"Hybrid mask directory not found: {hybrid_mask_dir}")
    
    comparison_result = compare_masks(
        original_mask_dir=original_mask_dir,
        hybrid_mask_dir=hybrid_mask_dir,
        max_frames=max_frames
    )
    
    # 保存详细结果
    result = {
        'test_case': test_case.name,
        'video_path': test_case.video_path,
        'point': test_case.point,
        'backend_config': str(backend_config),
        'comparison': comparison_result
    }
    
    result_file = case_dir / 'iou_results.json'
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"结果摘要 - {test_case.name}")
    print(f"{'='*60}")
    print(f"帧数: {comparison_result['num_frames']}")
    print(f"平均 IoU: {comparison_result['mean_iou']:.4f}")
    print(f"中位 IoU: {comparison_result['median_iou']:.4f}")
    print(f"最小 IoU: {comparison_result['min_iou']:.4f}")
    print(f"最大 IoU: {comparison_result['max_iou']:.4f}")
    print(f"标准差: {comparison_result['std_iou']:.4f}")
    print(f"\n详细结果已保存到: {result_file}")
    print(f"{'='*60}\n")
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description='比较原始模型与混合推理的 IoU',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
工作模式:
  1. 完整模式 (默认): 依次运行原始推理和混合推理，然后计算IoU
  2. 仅生成baseline (--generate_baseline_only): 仅在服务器上运行原始推理生成baseline mask
  3. 使用已有baseline (--use_existing_baseline): 在开发板上运行混合推理并与已有baseline比较
  4. 仅计算IoU (--skip_inference): 跳过所有推理，直接计算已有结果的IoU

示例:
  # 服务器端: 生成 baseline
  python compare_and_compute.py --generate_baseline_only
  
  # 将 output/comparison/*/baseline_mask/ 传输到开发板
  
  # 开发板端: 使用 baseline 进行测试
  python compare_and_compute.py --use_existing_baseline --baseline_dir /path/to/baseline
        """
    )
    parser.add_argument('--base_output', type=str, default='output/comparison',
                        help='比较结果输出根目录')
    
    # 工作模式选择
    parser.add_argument('--generate_baseline_only', action='store_true',
                        help='仅生成 baseline mask（服务器端）')
    parser.add_argument('--use_existing_baseline', action='store_true',
                        help='使用已有 baseline mask（开发板端）')
    parser.add_argument('--baseline_dir', type=str, default=None,
                        help='已有 baseline mask 的根目录（与 --use_existing_baseline 配合使用）')
    parser.add_argument('--skip_inference', action='store_true',
                        help='跳过推理，仅计算已有结果的 IoU')
    
    # 原始模型配置
    parser.add_argument('--checkpoint', type=str, default='../checkpoints/edgetam.pt',
                        help='原始模型检查点路径')
    parser.add_argument('--model_cfg', type=str, default='configs/edgetam.yaml',
                        help='原始模型配置文件')
    
    # 混合推理配置
    parser.add_argument('--onnx_dir', type=str, default='onnx_models',
                        help='ONNX 模型目录')
    parser.add_argument('--rknn_dir', type=str, default=None,
                        help='RKNN 模型目录 (默认: rknn_models/no_opt)')
    
    parser.add_argument('--max_frames', type=int, default=None,
                        help='每个视频最多处理的帧数')
    parser.add_argument('--device_original', type=str, default='cuda',
                        help='原始模型运行设备')
    parser.add_argument('--device_hybrid', type=str, default='cpu',
                        help='混合推理运行设备')
    
    # 后端配置
    parser.add_argument('--encoder', type=str, default='rknn', choices=['rknn', 'onnx'],
                        help='Encoder 后端')
    parser.add_argument('--decoder', type=str, default='onnx', choices=['rknn', 'onnx'],
                        help='Decoder 后端')
    parser.add_argument('--memory_encoder', type=str, default='onnx', choices=['rknn', 'onnx'],
                        help='Memory Encoder 后端')
    
    args = parser.parse_args()
    
    # 验证参数组合
    if args.use_existing_baseline and args.baseline_dir is None:
        parser.error("--use_existing_baseline 需要指定 --baseline_dir")
    
    if args.generate_baseline_only and args.use_existing_baseline:
        parser.error("--generate_baseline_only 和 --use_existing_baseline 不能同时使用")
    
    # ==================== 配置测试用例 ====================
    # 在这里添加你的测试用例
    test_cases = [
        TestCase(
            video_path='../examples/01_breakdancer.mp4',
            point=(565, 124),
            name='breakdancer_565_124'
        ),
        TestCase(
            video_path='../examples/01_dog_2.mp4',
            point=(583, 420),
            name='dog_583_420'
        ),
        TestCase(
            video_path='../examples/03_blocks.mp4',
            point=(966, 271),
            name='blocks_966_271'
        ),
        TestCase(
            video_path='../examples/04_coffee.mp4',
            point=(534, 360),
            name='coffee_534_360'
        ),
        TestCase(
            video_path='../examples/06_pingpong.mp4',
            point=(814, 487),
            name='pingpong_814_487'
        ),
        TestCase(
            video_path='../examples/10_cloth_magic.mp4',
            point=(708, 540),
            name='cloth_magic_708_540'
        ),
        TestCase(
            video_path='../examples/21_biker.mp4',
            point=(639, 232),
            name='biker_639_232'
        ),
        TestCase(
            video_path='../examples/99_module_swap.mp4',
            point=(580, 140),
            name='module_swap_580_140'
        ),
        # 添加更多测试用例...
        # TestCase(
        #     video_path='path/to/video2.mp4',
        #     point=(100, 200),
        #     name='custom_test_2'
        # ),
    ]
    
    # 后端配置
    backend_config = BackendConfig(
        encoder=args.encoder,
        decoder=args.decoder,
        memory_encoder=args.memory_encoder
    )
    
    # ==================== 运行所有测试用例 ====================
    all_results = []
    
    # 打印模式信息
    if args.generate_baseline_only:
        print("\n" + "="*80)
        print("工作模式: 仅生成 baseline mask（服务器端）")
        print("="*80)
    elif args.use_existing_baseline:
        print("\n" + "="*80)
        print("工作模式: 使用已有 baseline（开发板端）")
        print(f"Baseline 目录: {args.baseline_dir or '默认位置'}")
        print("="*80)
    elif args.skip_inference:
        print("\n" + "="*80)
        print("工作模式: 仅计算 IoU（跳过推理）")
        print("="*80)
    else:
        print("\n" + "="*80)
        print("工作模式: 完整测试（原始推理 + 混合推理 + IoU 计算）")
        print("="*80)
    
    for test_case in test_cases:
        try:
            result = run_test_case(
                test_case=test_case,
                backend_config=backend_config,
                base_output_dir=args.base_output,
                checkpoint=args.checkpoint,
                model_cfg=args.model_cfg,
                onnx_dir=args.onnx_dir,
                rknn_dir=args.rknn_dir,
                max_frames=args.max_frames,
                device_original=args.device_original,
                device_hybrid=args.device_hybrid,
                skip_inference=args.skip_inference,
                generate_baseline_only=args.generate_baseline_only,
                use_existing_baseline=args.use_existing_baseline,
                baseline_dir=args.baseline_dir
            )
            all_results.append(result)
        except Exception as e:
            print(f"\n错误: 测试用例 {test_case.name} 失败: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # ==================== 汇总所有结果 ====================
    # 仅在生成 baseline 模式下跳过汇总
    if args.generate_baseline_only:
        print("\n" + "="*80)
        print("Baseline 生成完成！")
        print("="*80)
        print("\n下一步:")
        print(f"1. 将以下目录传输到开发板:")
        for result in all_results:
            if 'baseline_mask_dir' in result:
                print(f"   - {result['baseline_mask_dir']}")
        print(f"\n2. 在开发板上运行:")
        print(f"   python compare_and_compute.py --use_existing_baseline --baseline_dir <传输后的路径>")
        return
    
    if all_results:
        # 过滤出包含比较结果的测试用例
        comparison_results = [r for r in all_results if 'comparison' in r]
        
        if not comparison_results:
            print("\n没有可汇总的比较结果")
            return
        
        print(f"\n{'#'*80}")
        print(f"# 所有测试用例汇总")
        if not args.skip_inference:
            print(f"# 后端配置: {backend_config}")
        print(f"{'#'*80}\n")
        
        summary_data = []
        for result in comparison_results:
            comp = result['comparison']
            summary_data.append({
                'test_case': result['test_case'],
                'num_frames': comp['num_frames'],
                'mean_iou': comp['mean_iou'],
                'median_iou': comp['median_iou'],
                'min_iou': comp['min_iou'],
                'max_iou': comp['max_iou'],
                'std_iou': comp['std_iou']
            })
        
        # 打印汇总表格
        print(f"{'测试用例':<30} {'帧数':<8} {'平均IoU':<10} {'中位IoU':<10} {'最小IoU':<10} {'最大IoU':<10}")
        print('-' * 88)
        for data in summary_data:
            print(f"{data['test_case']:<30} {data['num_frames']:<8} "
                  f"{data['mean_iou']:<10.4f} {data['median_iou']:<10.4f} "
                  f"{data['min_iou']:<10.4f} {data['max_iou']:<10.4f}")
        
        # 保存汇总结果
        summary_file = Path(args.base_output) / f'summary_{backend_config}.json'
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n汇总结果已保存到: {summary_file}")
        
        # 计算总体平均
        overall_mean = np.mean([d['mean_iou'] for d in summary_data])
        print(f"\n所有测试用例的平均 IoU: {overall_mean:.4f}")
    else:
        print("\n没有成功完成任何测试用例！")


if __name__ == '__main__':
    main()
