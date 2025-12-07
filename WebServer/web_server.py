#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EdgeTAM Web Server
提供 Web 界面用于实时视频分割控制

功能:
1. 提供 Web 界面，显示 RTSP 推流的视频
2. 接收鼠标点击坐标，通过 Redis 传递给 run_hybrid_camera
3. 提供 Reset 按钮，通过 Redis 发送重置信号

依赖:
    pip install flask redis flask-cors

使用:
    # 启动 Redis (如果未启动)
    redis-server
    
    # 启动 Web 服务器
    python web_server.py --port 5000
    
    # 在另一个终端启动推理程序
    python run_hybrid_camera.py --source 0 --rtsp_push
    
    # 浏览器访问
    http://localhost:5000
"""

import argparse
import json
import logging
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import redis

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, 
            static_folder='web_static',
            template_folder='web_templates')
CORS(app)  # 允许跨域请求

# Redis 连接
redis_client = None

# Redis 键名
REDIS_KEY_POINT = 'edgetam:point'
REDIS_KEY_RESET = 'edgetam:reset'
REDIS_KEY_STATUS = 'edgetam:status'


def init_redis(host='localhost', port=6379, db=0):
    """初始化 Redis 连接"""
    global redis_client
    try:
        redis_client = redis.Redis(
            host=host, 
            port=port, 
            db=db,
            decode_responses=True,
            socket_connect_timeout=3
        )
        # 测试连接
        redis_client.ping()
        logger.info(f"✓ Redis 连接成功: {host}:{port}")
        return True
    except redis.ConnectionError as e:
        logger.error(f"✗ Redis 连接失败: {e}")
        logger.error("请确保 Redis 服务已启动: redis-server")
        redis_client = None
        return False
    except Exception as e:
        logger.error(f"✗ Redis 初始化异常: {e}")
        redis_client = None
        return False


@app.route('/')
def index():
    """主页面"""
    return render_template('index.html')


@app.route('/api/status')
def get_status():
    """获取系统状态"""
    if redis_client is None:
        return jsonify({
            'redis_connected': False,
            'error': 'Redis 未连接'
        }), 503
    
    try:
        # 检查是否有当前点位
        point_data = redis_client.get(REDIS_KEY_POINT)
        current_point = json.loads(point_data) if point_data else None
        
        # 获取状态信息
        status_data = redis_client.get(REDIS_KEY_STATUS)
        
        return jsonify({
            'redis_connected': True,
            'current_point': current_point,
            'status': status_data,
        })
    except Exception as e:
        logger.error(f"获取状态失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/set_point', methods=['POST'])
def set_point():
    """设置分割点位"""
    if redis_client is None:
        return jsonify({'error': 'Redis 未连接'}), 503
    
    try:
        data = request.json
        x = data.get('x')
        y = data.get('y')
        
        if x is None or y is None:
            return jsonify({'error': '缺少坐标参数'}), 400
        
        # 验证坐标为整数
        try:
            x = int(x)
            y = int(y)
        except (TypeError, ValueError):
            return jsonify({'error': '坐标必须为整数'}), 400
        
        # 存储到 Redis
        point_data = {'x': x, 'y': y}
        redis_client.set(REDIS_KEY_POINT, json.dumps(point_data))
        
        logger.info(f"设置分割点位: ({x}, {y})")
        
        return jsonify({
            'status': 'ok',
            'point': point_data,
            'message': f'点位已设置: ({x}, {y})'
        })
    
    except Exception as e:
        logger.error(f"设置点位失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/reset', methods=['POST'])
def reset():
    """重置分割状态"""
    if redis_client is None:
        return jsonify({'error': 'Redis 未连接'}), 503
    
    try:
        # 设置重置信号
        redis_client.set(REDIS_KEY_RESET, '1')
        
        # 清除当前点位
        redis_client.delete(REDIS_KEY_POINT)
        
        logger.info("发送重置信号")
        
        return jsonify({
            'status': 'ok',
            'message': '已发送重置信号'
        })
    
    except Exception as e:
        logger.error(f"重置失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/clear_point', methods=['POST'])
def clear_point():
    """清除当前点位（不重置推理状态）"""
    if redis_client is None:
        return jsonify({'error': 'Redis 未连接'}), 503
    
    try:
        redis_client.delete(REDIS_KEY_POINT)
        logger.info("清除点位")
        
        return jsonify({
            'status': 'ok',
            'message': '点位已清除'
        })
    
    except Exception as e:
        logger.error(f"清除点位失败: {e}")
        return jsonify({'error': str(e)}), 500


def main():
    parser = argparse.ArgumentParser(description='EdgeTAM Web 服务器')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                        help='服务器监听地址 (默认: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000,
                        help='服务器端口 (默认: 5000)')
    parser.add_argument('--redis-host', type=str, default='localhost',
                        help='Redis 服务器地址 (默认: localhost)')
    parser.add_argument('--redis-port', type=int, default=6379,
                        help='Redis 服务器端口 (默认: 6379)')
    parser.add_argument('--debug', action='store_true',
                        help='启用调试模式')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("EdgeTAM Web 服务器")
    print("=" * 60)
    
    # 初始化 Redis
    if not init_redis(args.redis_host, args.redis_port):
        print("\n⚠ 警告: Redis 连接失败，服务器将以降级模式运行")
        print("请确保 Redis 已启动: redis-server\n")
    
    print(f"\n启动 Web 服务器...")
    print(f"  地址: http://{args.host}:{args.port}")
    print(f"  Redis: {args.redis_host}:{args.redis_port}")
    print("\n请在浏览器中访问上述地址")
    print("按 Ctrl+C 停止服务器\n")
    
    # 启动 Flask 服务器
    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug,
        threaded=True
    )


if __name__ == '__main__':
    main()
