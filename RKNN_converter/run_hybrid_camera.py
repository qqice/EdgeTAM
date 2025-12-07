# -*- coding: utf-8 -*-
"""
实时/模拟摄像头推理测试脚本 (支持 RTSP 推流)

功能：
1. 从视频文件或摄像头读取视频流
2. 运行 EdgeTAM 混合推理 (RKNN + ONNX)
3. 在指定帧设置 include point 和重置模型状态
4. 支持异步推理模式,避免帧堆积
5. **新增: RTSP 推流支持** - 将分割结果实时推送到 RTSP 服务器

RTSP 推流说明:
- 使用 GStreamer pipeline 进行硬件编码推流
- 视频编码: mpph265enc (瑞芯微 NPU 硬件加速)
- 需要预先启动 RTSP 服务器 (如 mediamtx/rtsp-simple-server)

使用示例:
    # 基础用法: 本地窗口显示
    python run_hybrid_camera.py --source examples/03_blocks.mp4

    # 启用 RTSP 推流 (需要先启动 RTSP 服务器)
    python run_hybrid_camera.py \
        --source 0 \
        --rtsp_push \
        --rtsp_url rtsp://127.0.0.1:8554/mainstream

    # 异步模式 + RTSP 推流 (适合慢速推理)
    python run_hybrid_camera.py \
        --source 0 \
        --async_overlay \
        --rtsp_push \
        --no_show

依赖：
- OpenCV (无需 GStreamer 支持)
- GStreamer 命令行工具 (gst-launch-1.0)
- GStreamer plugins: videoparse, mpph265enc, h265parse, rtspclientsink
- RTSP 服务器 (推荐 mediamtx: https://github.com/bluenviron/mediamtx)

注意：
- 使用 subprocess 调用 gst-launch-1.0 进行推流,不依赖 OpenCV 的 GStreamer 支持
- 通过 stdin 管道传输原始帧数据,适配标准 PyPI 安装的 opencv-python
"""

import os
import argparse
import cv2
import time
import threading
import subprocess
import signal
import json
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np

from test_video_hybrid import (
    get_inference_allowed,
    set_include_point,
    reset_inference,
    inference_single_frame,
    release_global_engine,
)

# 尝试导入 Redis
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    print("警告: redis 模块未安装，Web 控制功能将不可用")
    print("安装方法: pip install redis")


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
    save_visualization: bool = True,
    show_window: bool = True,
    window_name: str = "EdgeTAM Hybrid",
    max_flush_per_iter: int = 5,
    async_overlay: bool = False,
    rtsp_push: bool = False,
    rtsp_url: str = "rtsp://127.0.0.1:8554/mainstream",
    use_redis: bool = False,
    redis_host: str = 'localhost',
    redis_port: int = 6379,
):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {source}")

    # 获取视频流参数
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    
    # 初始化 RTSP 推流器 (使用 subprocess + GStreamer)
    rtsp_process = None
    if rtsp_push:
        try:
            # 构建 GStreamer 命令行
            # fdsrc: 从标准输入读取数据
            # videoparse: 解析原始视频数据
            # mpph264enc: 瑞芯微硬件 H264 编码器
            # h264parse: H264 解析
            # rtspclientsink: RTSP 推流
            gst_cmd = [
                'gst-launch-1.0', '-v',
                'fdsrc', '!',
                f'videoparse', f'width={width}', f'height={height}', 
                'format=bgr', f'framerate={fps}/1', '!',
                'videoconvert', '!',
                'mpph264enc', '!',
                'h264parse', '!',
                'rtspclientsink', f'location={rtsp_url}'
            ]
            
            # 启动 GStreamer 进程，通过 stdin 传输帧数据
            rtsp_process = subprocess.Popen(
                gst_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=10**8
            )
            
            print(f"✓ RTSP 推流已启用 (subprocess模式): {rtsp_url}")
            print(f"  分辨率: {width}x{height} @ {fps} FPS")
            print(f"  GStreamer 命令: {' '.join(gst_cmd)}")
        except Exception as e:
            print(f"⚠ RTSP 推流初始化异常: {e}")
            rtsp_process = None

    # 尝试限制底层缓冲，避免堆积（并非所有后端都支持）
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    vis_dir = Path(output_dir) / 'vis'
    if save_visualization:
        vis_dir.mkdir(parents=True, exist_ok=True)

    # Redis 客户端初始化
    redis_client = None
    if use_redis:
        if not REDIS_AVAILABLE:
            print("警告: Redis 支持未启用,因为 redis 模块未安装")
            print("将跳过 Web 控制功能")
        else:
            try:
                redis_client = redis.Redis(
                    host=redis_host,
                    port=redis_port,
                    decode_responses=True,
                    socket_connect_timeout=2
                )
                redis_client.ping()
                print(f"✓ Redis 连接成功: {redis_host}:{redis_port}")
                # 清除旧的命令
                redis_client.delete('edgetam:point', 'edgetam:reset')
            except Exception as e:
                print(f"警告: 无法连接到 Redis ({redis_host}:{redis_port}): {e}")
                print("Web 控制功能将不可用")
                redis_client = None

    reset_inference()

    frame_idx = 0
    processed_frames = 0

    print("\n======== 运行模式 ========")
    if use_redis and redis_client:
        print("✓ Redis 控制模式已启用")
        print("  等待来自 Web 前端的命令...")
    else:
        print("⚠ Redis 控制未启用，需要手动设置点位")
    print("=========================\n")

    # 异步推理共享状态
    inf_lock = threading.Lock()
    inference_running = False
    last_result = None  # {'mask': np.ndarray, 'iou': float, 'obj_score': float, 'timings': dict, 'point': tuple, 'frame_idx': int}

    def draw_mask_overlay(frame_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.5, color=(0, 153, 255)) -> np.ndarray:
        if mask is None:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        if mask.shape[0] != h or mask.shape[1] != w:
            mask_resized = cv2.resize(mask.astype(np.float32), (w, h))
        else:
            mask_resized = mask.astype(np.float32)
        mask_bin = (mask_resized > 0.5).astype(np.float32)
        overlay = np.zeros_like(frame_bgr, dtype=np.float32)
        overlay[:, :, 0] = color[0]
        overlay[:, :, 1] = color[1]
        overlay[:, :, 2] = color[2]
        out = frame_bgr.astype(np.float32)
        out = out * (1 - mask_bin[..., None] * alpha) + overlay * mask_bin[..., None] * alpha
        return out.astype(np.uint8)

    def infer_async(frame_bgr_copy: np.ndarray, cur_idx: int):
        nonlocal inference_running, last_result, processed_frames
        try:
            infer_start = time.perf_counter()
            mask, vis = inference_single_frame(
                frame_bgr_copy,
                onnx_dir=onnx_dir,
                rknn_dir=rknn_dir,
                encoder=encoder,
                decoder=decoder,
                memory_encoder=memory_encoder,
                device=device,
            )
            infer_time = (time.perf_counter() - infer_start) * 1000  # 转换为毫秒
            print(f"[推理耗时] Frame {cur_idx}: {infer_time:.1f} ms ({1000/infer_time:.1f} FPS)")
            with inf_lock:
                last_result = {
                    'mask': mask,
                    'frame_idx': cur_idx,
                }
                inference_running = False
                processed_frames += 1
        except Exception as e:
            print(f"异步推理错误 (Frame {cur_idx}): {e}")
            import traceback
            traceback.print_exc()
            with inf_lock:
                inference_running = False
    try:
        last_log = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            loop_start = time.perf_counter()

            # Redis 轮询: 检查 Web 前端的控制命令
            if redis_client is not None:
                try:
                    # 检查设置点命令
                    point_data = redis_client.get('edgetam:point')
                    if point_data:
                        point_info = json.loads(point_data)
                        x, y = int(point_info['x']), int(point_info['y'])
                        set_include_point((x, y))
                        print(f"\n[✓ Web控制] Frame {frame_idx}: 设置点位 ({x}, {y}) → 开启推理")
                        print(f"  当前 allow_inference 状态: {get_inference_allowed()}\n")
                        redis_client.delete('edgetam:point')
                    
                    # 检查重置命令
                    if redis_client.get('edgetam:reset'):
                        reset_inference()
                        # 清除最后的推理结果，避免继续显示旧的 mask
                        with inf_lock:
                            last_result = None
                        print(f"\n[✓ Web控制] Frame {frame_idx}: 重置推理状态 + 清除画面")
                        print(f"  当前 allow_inference 状态: {get_inference_allowed()}\n")
                        redis_client.delete('edgetam:reset')
                except Exception as e:
                    print(f"警告: Redis 轮询错误: {e}")
                    import traceback
                    traceback.print_exc()

            if async_overlay:
                # 异步模式：不阻塞采集。若当前无推理在跑且允许推理，则启动一次；否则跳过，保持最新帧显示。
                with inf_lock:
                    running = inference_running
                # 关键修复：只有在 allow_inference=True 时才启动推理
                if not running and get_inference_allowed():
                    with inf_lock:
                        inference_running = True
                    threading.Thread(
                        target=infer_async,
                        args=(frame_bgr.copy(), frame_idx),
                        daemon=True,
                    ).start()

                # 显示时，将最新完成的 mask 覆盖到当前帧上
                with inf_lock:
                    lr = last_result
                vis = frame_bgr
                if lr is not None:
                    vis = draw_mask_overlay(frame_bgr, lr['mask'])

                # 仅保存可视化帧
                if save_visualization:
                    out_name = f"{frame_idx:05d}.jpg"
                    cv2.imwrite(str(vis_dir / out_name), vis)

                # RTSP 推流 (通过 subprocess 写入原始帧数据)
                if rtsp_process is not None and rtsp_process.poll() is None:
                    try:
                        rtsp_process.stdin.write(vis.tobytes())
                        rtsp_process.stdin.flush()
                    except BrokenPipeError:
                        print("⚠ RTSP 推流管道断开")
                        rtsp_process = None

                if show_window:
                    cv2.imshow(window_name, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord('q')):
                        print("检测到退出按键，提前结束。")
                        break

                # 实时日志：以处理过的帧数为准
                if frame_idx - last_log >= 10:
                    last_log = frame_idx
                    elapsed_ms = (time.perf_counter() - loop_start) * 1000
                    rt_fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0
                    print(f"[Frame {frame_idx}] 异步模式：已完成 {processed_frames} 帧推理 | 采集间隔耗时 {elapsed_ms:.1f} ms (~{rt_fps:.1f} FPS)")

                # 异步模式不主动 flush，保持平滑显示

            else:
                # 同步/丢帧模式：立即推理并可选丢弃缓冲
                mask, vis = inference_single_frame(
                    frame_bgr,
                    onnx_dir=onnx_dir,
                    rknn_dir=rknn_dir,
                    encoder=encoder,
                    decoder=decoder,
                    memory_encoder=memory_encoder,
                    device=device,
                )

                processed_frames += 1

                if save_visualization:
                    out_name = f"{frame_idx:05d}.jpg"
                    cv2.imwrite(str(vis_dir / out_name), vis)

                # RTSP 推流 (通过 subprocess 写入原始帧数据)
                if rtsp_process is not None and rtsp_process.poll() is None:
                    try:
                        rtsp_process.stdin.write(vis.tobytes())
                        rtsp_process.stdin.flush()
                    except BrokenPipeError:
                        print("⚠ RTSP 推流管道断开")
                        rtsp_process = None

                if show_window:
                    cv2.imshow(window_name, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord('q')):
                        print("检测到退出按键，提前结束。")
                        break

                if frame_idx - last_log >= 10:
                    last_log = frame_idx
                    elapsed_ms = (time.perf_counter() - loop_start) * 1000
                    rt_fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0
                    print(f"[Frame {frame_idx}] 已处理 {processed_frames} 帧 | 当前推理耗时 {elapsed_ms:.1f} ms (~{rt_fps:.1f} FPS)")

                # 若模型较慢，主动丢弃缓冲中的旧帧，始终处理最新帧，避免堆积
                flushed = 0
                while flushed < max_flush_per_iter:
                    ok_flush = cap.grab()
                    if not ok_flush:
                        break
                    flushed += 1
                if flushed > 0:
                    pass

            frame_idx += 1

    finally:
        cap.release()
        if rtsp_process is not None:
            try:
                rtsp_process.stdin.close()
                rtsp_process.terminate()
                rtsp_process.wait(timeout=3)
                print("RTSP 推流已关闭")
            except Exception as e:
                print(f"关闭 RTSP 进程时出错: {e}")
                rtsp_process.kill()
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
    parser.add_argument('--no_save_vis', action='store_true', help='不保存可视化帧')
    parser.add_argument('--no_show', action='store_true', help='不弹出窗口显示实时可视化')
    parser.add_argument('--max_flush_per_iter', type=int, default=5,
                        help='每次推理后最多丢弃的旧帧数量，用于防止摄像头缓冲堆积')
    parser.add_argument('--async_overlay', action='store_true',
                        help='启用异步推理+叠加：采集不阻塞，推理完成后将上一帧mask叠加到当前帧')
    parser.add_argument('--rtsp_push', action='store_true',
                        help='启用 RTSP 推流 (需要 GStreamer 和 mpph265enc 支持)')
    parser.add_argument('--rtsp_url', type=str, default='rtsp://127.0.0.1:8554/mainstream',
                        help='RTSP 服务器地址')
    parser.add_argument('--enable_web_control', action='store_true',
                        help='启用 Web 控制 (通过 Redis 接收前端命令)')
    parser.add_argument('--redis_host', type=str, default='localhost',
                        help='Redis 服务器地址')
    parser.add_argument('--redis_port', type=int, default=6379,
                        help='Redis 服务器端口')

    args = parser.parse_args()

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
        save_visualization=not args.no_save_vis,
        show_window=not args.no_show,
        max_flush_per_iter=args.max_flush_per_iter,
        async_overlay=args.async_overlay,
        rtsp_push=args.rtsp_push,
        rtsp_url=args.rtsp_url,
        use_redis=args.enable_web_control,
        redis_host=args.redis_host,
        redis_port=args.redis_port,
    )


if __name__ == '__main__':
    main()
