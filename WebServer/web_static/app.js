// EdgeTAM Web 前端逻辑

// 配置
const CONFIG = {
    // WebRTC 流地址 (从 mediamtx 拉流) 此处的地址需要根据实际情况修改！！！
    webrtcUrl: 'http://localhost:8889/mainstream',
    // API 基础地址
    apiBase: '',
    // 状态检查间隔 (ms)
    statusInterval: 2000,
};

// 全局变量
let pc = null; // RTCPeerConnection
let videoElement = null;
let canvasElement = null;
let messageContainer = null;

// 初始化
document.addEventListener('DOMContentLoaded', () => {
    videoElement = document.getElementById('stream-player');
    canvasElement = document.getElementById('click-canvas');
    messageContainer = document.getElementById('message-container');
    
    // 初始化视频流
    initWebRTC();
    
    // 绑定画布点击事件
    canvasElement.addEventListener('click', handleCanvasClick);
    
    // 绑定 Reset 按钮
    document.getElementById('reset-btn').addEventListener('click', handleReset);
    
    // 视频加载完成后同步画布大小
    videoElement.addEventListener('loadedmetadata', syncCanvasSize);
    videoElement.addEventListener('resize', syncCanvasSize);
    window.addEventListener('resize', syncCanvasSize);
    
    // 定期检查状态
    setInterval(checkStatus, CONFIG.statusInterval);
    checkStatus(); // 立即检查一次
    
    // 显示流地址
    document.getElementById('stream-url').textContent = CONFIG.webrtcUrl;
});

/**
 * 初始化 WebRTC 连接
 */
async function initWebRTC() {
    try {
        updateStreamStatus('连接中...', false);
        
        pc = new RTCPeerConnection({
            iceServers: [{urls: 'stun:stun.l.google.com:19302'}]
        });
        
        // 监听接收到的轨道
        pc.ontrack = (event) => {
            console.log('接收到媒体轨道:', event.track.kind);
            videoElement.srcObject = event.streams[0];
            updateStreamStatus('已连接', true);
        };
        
        // 监听连接状态
        pc.onconnectionstatechange = () => {
            console.log('连接状态:', pc.connectionState);
            if (pc.connectionState === 'connected') {
                updateStreamStatus('已连接', true);
            } else if (pc.connectionState === 'disconnected' || pc.connectionState === 'failed') {
                updateStreamStatus('连接断开', false);
            }
        };
        
        // 添加接收器
        pc.addTransceiver('video', {direction: 'recvonly'});
        pc.addTransceiver('audio', {direction: 'recvonly'});
        
        // 创建 Offer
        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);
        
        // 发送 Offer 到 mediamtx (WHEP 协议)
        const whepUrl = CONFIG.webrtcUrl + '/whep';
        const response = await fetch(whepUrl, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/sdp',
            },
            body: offer.sdp,
        });
        
        if (!response.ok) {
            throw new Error(`WHEP 请求失败: ${response.status} ${response.statusText}`);
        }
        
        // 设置远程 SDP
        const answerSdp = await response.text();
        await pc.setRemoteDescription({
            type: 'answer',
            sdp: answerSdp,
        });
        
        console.log('WebRTC 连接建立成功');
        
    } catch (error) {
        console.error('WebRTC 初始化失败:', error);
        updateStreamStatus('连接失败: ' + error.message, false);
        showMessage('视频流连接失败，请检查 RTSP 推流是否正常', 'error');
    }
}

/**
 * 同步画布大小到视频元素
 */
function syncCanvasSize() {
    const rect = videoElement.getBoundingClientRect();
    canvasElement.width = rect.width;
    canvasElement.height = rect.height;
    
    // 更新分辨率显示
    if (videoElement.videoWidth > 0) {
        document.getElementById('resolution').textContent = 
            `${videoElement.videoWidth} × ${videoElement.videoHeight}`;
    }
}

/**
 * 处理画布点击事件
 */
function handleCanvasClick(event) {
    if (!videoElement.videoWidth || !videoElement.videoHeight) {
        showMessage('视频尚未加载，请稍候', 'error');
        return;
    }
    
    const rect = canvasElement.getBoundingClientRect();
    
    // 计算缩放比例
    const scaleX = videoElement.videoWidth / rect.width;
    const scaleY = videoElement.videoHeight / rect.height;
    
    // 获取点击位置（相对于画布）
    const clickX = event.clientX - rect.left;
    const clickY = event.clientY - rect.top;
    
    // 转换为真实视频坐标
    const realX = Math.round(clickX * scaleX);
    const realY = Math.round(clickY * scaleY);
    
    // 边界检查
    if (realX < 0 || realX >= videoElement.videoWidth || 
        realY < 0 || realY >= videoElement.videoHeight) {
        console.warn('点击位置超出视频范围');
        return;
    }
    
    console.log(`点击坐标: Canvas(${clickX.toFixed(0)}, ${clickY.toFixed(0)}) -> Video(${realX}, ${realY})`);
    
    // 更新显示
    updateCoordinateDisplay(realX, realY);
    
    // 在画布上绘制标记
    drawClickMarker(clickX, clickY);
    
    // 发送到后端
    sendPoint(realX, realY);
}

/**
 * 在画布上绘制点击标记
 */
function drawClickMarker(x, y) {
    const ctx = canvasElement.getContext('2d');
    
    // 清除之前的标记
    ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);
    
    // 绘制十字标记
    ctx.strokeStyle = '#00ff00';
    ctx.lineWidth = 3;
    ctx.shadowColor = '#000000';
    ctx.shadowBlur = 5;
    
    const size = 20;
    
    // 横线
    ctx.beginPath();
    ctx.moveTo(x - size, y);
    ctx.lineTo(x + size, y);
    ctx.stroke();
    
    // 竖线
    ctx.beginPath();
    ctx.moveTo(x, y - size);
    ctx.lineTo(x, y + size);
    ctx.stroke();
    
    // 绘制圆圈
    ctx.beginPath();
    ctx.arc(x, y, size / 2, 0, 2 * Math.PI);
    ctx.stroke();
    
    ctx.shadowBlur = 0;
}

/**
 * 更新坐标显示
 */
function updateCoordinateDisplay(x, y) {
    document.getElementById('x-coord').textContent = x;
    document.getElementById('y-coord').textContent = y;
}

/**
 * 发送点位到后端
 */
async function sendPoint(x, y) {
    try {
        const response = await fetch('/api/set_point', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({x, y}),
        });
        
        const data = await response.json();
        
        if (response.ok) {
            showMessage(`✓ 点位已设置: (${x}, ${y})`, 'success');
        } else {
            showMessage(`✗ 设置失败: ${data.error || '未知错误'}`, 'error');
        }
    } catch (error) {
        console.error('发送点位失败:', error);
        showMessage('✗ 网络错误，无法发送点位', 'error');
    }
}

/**
 * 处理 Reset 按钮点击
 */
async function handleReset() {
    if (!confirm('确定要重置跟踪吗？')) {
        return;
    }
    
    try {
        const response = await fetch('/api/reset', {
            method: 'POST',
        });
        
        const data = await response.json();
        
        if (response.ok) {
            // 清除画布标记
            const ctx = canvasElement.getContext('2d');
            ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);
            
            // 清除坐标显示
            document.getElementById('x-coord').textContent = '-';
            document.getElementById('y-coord').textContent = '-';
            
            showMessage('✓ 已发送重置信号', 'success');
        } else {
            showMessage(`✗ 重置失败: ${data.error || '未知错误'}`, 'error');
        }
    } catch (error) {
        console.error('重置失败:', error);
        showMessage('✗ 网络错误，无法发送重置信号', 'error');
    }
}

/**
 * 检查系统状态
 */
async function checkStatus() {
    try {
        const response = await fetch('/api/status');
        const data = await response.json();
        
        if (response.ok) {
            // 更新 Redis 状态
            updateRedisStatus(data.redis_connected);
            
            // 更新当前点位显示
            if (data.current_point) {
                updateCoordinateDisplay(data.current_point.x, data.current_point.y);
            }
        } else {
            updateRedisStatus(false);
        }
    } catch (error) {
        console.error('状态检查失败:', error);
        updateRedisStatus(false);
    }
}

/**
 * 更新 Redis 状态显示
 */
function updateRedisStatus(connected) {
    const indicator = document.getElementById('redis-indicator');
    const status = document.getElementById('redis-status');
    
    if (connected) {
        indicator.className = 'status-indicator connected';
        status.textContent = '已连接';
    } else {
        indicator.className = 'status-indicator disconnected';
        status.textContent = '未连接';
    }
}

/**
 * 更新视频流状态显示
 */
function updateStreamStatus(text, connected) {
    const indicator = document.getElementById('stream-indicator');
    const status = document.getElementById('stream-status');
    
    indicator.className = connected ? 'status-indicator connected' : 'status-indicator disconnected';
    status.textContent = text;
}

/**
 * 显示消息提示
 */
function showMessage(text, type = 'success') {
    const alert = document.createElement('div');
    alert.className = `alert alert-${type}`;
    alert.textContent = text;
    
    messageContainer.innerHTML = '';
    messageContainer.appendChild(alert);
    
    // 3秒后自动消失
    setTimeout(() => {
        alert.style.opacity = '0';
        setTimeout(() => alert.remove(), 300);
    }, 3000);
}
