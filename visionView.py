import cv2
import base64
import requests
import json

def extract_frames(video_path, num_frames=6):
    """동영상에서 균일한 간격으로 프레임을 추출하여 Base64로 변환"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("동영상 파일을 열 수 없습니다.")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total_frames // num_frames, 1)
    
    frames_base64 = []
    for i in range(num_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ret, frame = cap.read()
        if ret:
            # 해상도가 너무 높으면 VRAM을 과도하게 차지하므로 리사이징 (선택 사항)
            # frame = cv2.resize(frame, (640, 360)) 
            
            # 이미지를 JPG로 인코딩 후 Base64 문자열로 변환
            _, buffer = cv2.imencode('.jpg', frame)
            b64_str = base64.b64encode(buffer).decode('utf-8')
            frames_base64.append(b64_str)
            
    cap.release()
    return frames_base64

def analyze_video_with_ollama(video_path):
    print("프레임 추출 중...")
    frames = extract_frames(video_path, num_frames=6)
    
    if not frames:
        return

    # NSFW 제한이 없으므로 직접적이고 구체적인 프롬프트 사용 가능
    prompt = "이 이미지들은 하나의 동영상에서 시간 순서대로 추출한 프레임들입니다. 영상에서 어떤 인물들이 등장하며, 어떤 상황과 행동이 벌어지고 있는지 구체적이고 상세하게 묘사해 주세요."
    
    data = {
        "model": "qwen3-vl-abliterated:8b",
        "prompt": prompt,
        "images": frames,
        "stream": False # True로 설정 시 청크 단위로 출력 처리 필요
    }
    
    print("Ollama 모델에 분석 요청 중... (프레임 수에 따라 시간이 걸릴 수 있습니다)")
    response = requests.post("http://localhost:11434/api/generate", json=data)
    
    if response.status_code == 200:
        result = response.json()
        print("\n[분석 결과]")
        print(result.get("response", ""))
    else:
        print(f"오류 발생: HTTP {response.status_code}")
        print(response.text)

# Windows 환경 경로 예시 (역슬래시 주의를 위해 raw string 'r' 사용)
video_file = r"C:\Videos\sample_video.mp4" 
analyze_video_with_ollama(video_file)