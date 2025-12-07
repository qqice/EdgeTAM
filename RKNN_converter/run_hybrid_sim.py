# -*- coding: utf-8 -*-
"""
实时/模拟摄像头推理测试脚本。

场景：
- 加载 examples/03_blocks.mp4 作为视频流（可切换为摄像头序号）
- 在第 10 帧设置 include point (966, 271)
- 在第 240 帧重置模型状态

输出：
- 将可视化帧写入 output/run_hybrid_camera_sim/<video_name>/vis
- 在控制台打印关键事件

依赖：需先安装本项目依赖，并确保 test_video_hybrid.py 中的封装函数可用。
"""

import os
import argparse
import cv2
from pathlib import Path
from typing import List, Tuple

from test_video_hybrid import (
    set_include_point,
    reset_inference,
    inference_single_frame,
    release_global_engine,
)


def process_stream(
    source: str,
    output_dir: str,
    *,
    onnx_dir: str = 'onnx_models',
    rknn_dir: str = None,
    encoder: str = 'rknn',
    decoder: str = 'onnx',
    memory_encoder: str = 'onnx',
    device: str = 'cpu',
    set_point_frames: List[int] = None,
    include_points: List[Tuple[int, int]] = None,
    reset_frames: List[int] = None,
    save_visualization: bool = True,
    show_window: bool = True,
    window_name: str = "EdgeTAM Hybrid",
):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {source}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    vis_dir = Path(output_dir) / 'vis'
    if save_visualization:
        vis_dir.mkdir(parents=True, exist_ok=True)

    # 默认参数处理
    set_point_frames = set_point_frames or [10]
    include_points = include_points or [(966, 271)]
    reset_frames = reset_frames or [240]

    if len(set_point_frames) != len(include_points):
        raise ValueError("set_point_frames 与 include_points 数量必须一致")

    reset_inference()

    frame_idx = 0
    try:
        last_log = 0
        set_idx = 0
        reset_idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            # 事件：设置 include point（支持多次）
            if set_idx < len(set_point_frames) and frame_idx == set_point_frames[set_idx]:
                current_pt = include_points[set_idx]
                set_include_point(current_pt)
                print(f"[Frame {frame_idx}] 设置 include point 为 {current_pt}, 开启推理")
                set_idx += 1

            # 事件：重置（支持多次）
            if reset_idx < len(reset_frames) and frame_idx == reset_frames[reset_idx]:
                reset_inference()
                print(f"[Frame {frame_idx}] 重置模型状态，关闭推理")
                reset_idx += 1

            mask, vis = inference_single_frame(
                frame_bgr,
                onnx_dir=onnx_dir,
                rknn_dir=rknn_dir,
                encoder=encoder,
                decoder=decoder,
                memory_encoder=memory_encoder,
                device=device,
            )

            # 仅保存可视化帧（mask 保留在内存即可）
            if save_visualization:
                out_name = f"{frame_idx:05d}.jpg"
                cv2.imwrite(str(vis_dir / out_name), vis)

            # 实时展示窗口
            if show_window:
                cv2.imshow(window_name, vis)
                # 1ms 等待，支持键盘退出（q/ESC）
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    print("检测到退出按键，提前结束。")
                    break

            # 命令行提示：实时速度和帧计数
            if frame_idx - last_log >= 10:
                last_log = frame_idx
                print(f"[Frame {frame_idx}] 速度提示：已处理 {frame_idx+1} 帧")

            frame_idx += 1

    finally:
        cap.release()
        release_global_engine()
        if show_window:
            cv2.destroyAllWindows()

    print(f"处理完成，共 {frame_idx} 帧，输出目录: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="混合推理摄像头模拟测试")
    parser.add_argument('--source', type=str, default='examples/03_blocks.mp4',
                        help='视频文件路径或摄像头序号（如 0）')
    parser.add_argument('--output', type=str, default='output/run_hybrid_camera_sim',
                        help='输出目录根路径')
    parser.add_argument('--onnx_dir', type=str, default='onnx_models')
    parser.add_argument('--rknn_dir', type=str, default=None)
    parser.add_argument('--encoder', type=str, default='rknn', choices=['rknn', 'onnx'])
    parser.add_argument('--decoder', type=str, default='onnx', choices=['rknn', 'onnx'])
    parser.add_argument('--memory_encoder', type=str, default='onnx', choices=['rknn', 'onnx'])
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--set_point_frames', type=str, default='10',
                        help='用逗号分隔的帧号列表，例如: 10,50')
    parser.add_argument('--include_points', type=str, default='966,271',
                        help='用分号分隔多个坐标，单个为x,y，例如: 966,271;500,300')
    parser.add_argument('--reset_frames', type=str, default='240',
                        help='用逗号分隔的重置帧号列表，例如: 240,480')
    parser.add_argument('--no_save_vis', action='store_true', help='不保存可视化帧')
    parser.add_argument('--no_show', action='store_true', help='不弹出窗口显示实时可视化')

    args = parser.parse_args()

    def parse_int_list(s: str) -> List[int]:
        return [int(x) for x in s.split(',') if x.strip() != '']

    def parse_point_list(s: str) -> List[Tuple[int, int]]:
        pts = []
        for chunk in s.split(';'):
            if chunk.strip() == '':
                continue
            x_str, y_str = chunk.split(',')
            pts.append((int(x_str), int(y_str)))
        return pts

    set_point_frames = parse_int_list(args.set_point_frames)
    include_points = parse_point_list(args.include_points)
    reset_frames = parse_int_list(args.reset_frames)

    video_name = os.path.splitext(os.path.basename(str(args.source)))[0]
    output_dir = os.path.join(args.output, video_name)

    process_stream(
        source=args.source,
        output_dir=output_dir,
        onnx_dir=args.onnx_dir,
        rknn_dir=args.rknn_dir,
        encoder=args.encoder,
        decoder=args.decoder,
        memory_encoder=args.memory_encoder,
        device=args.device,
        set_point_frames=set_point_frames,
        include_points=include_points,
        reset_frames=reset_frames,
        save_visualization=not args.no_save_vis,
        show_window=not args.no_show,
    )


if __name__ == '__main__':
    main()
