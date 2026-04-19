import sys
import os
import time
import datetime
import cv2
import base64
import requests
import multiprocessing
import json
import re
import gc
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QLabel, QPushButton, QListWidget, QProgressBar, QTextEdit, 
    QGroupBox, QFileDialog, QStyleFactory, QTabWidget, QSplitter, QSpinBox, QComboBox, QLineEdit
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal

# ---------------------------------------------------------
# 1. Background Worker
# ---------------------------------------------------------
def worker_process(gpu_id: int, job_queue: multiprocessing.Queue, result_queue: multiprocessing.Queue):
    """
    고성능 Dual-GPU 워커. 개별 세그먼트 작업을 받아 로컬 Ollama를 통해 분석 수행.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    ollama_port = 11434 if gpu_id == 0 else 11435
    ollama_chat_url = f"http://127.0.0.1:{ollama_port}/api/chat"
    
    whisper_model = None
    
    def ensure_whisper():
        nonlocal whisper_model
        if whisper_model is None:
            # result_queue.put({"type": "log", "worker": gpu_id, "msg": f"[{gpu_id}] Whisper 로딩 중..."})
            from faster_whisper import WhisperModel
            whisper_model = WhisperModel("large-v3", device="cuda", compute_type="float16")

    def format_srt_time(seconds):
        td = datetime.timedelta(seconds=seconds)
        total_seconds = int(td.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        secs = total_seconds % 60
        mills = int((seconds - total_seconds) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{mills:03d}"

    def force_korean(text):
        """출력물이 한국어가 아닐 경우 지능형 번역 및 정제 수행"""
        # 한글 비중 조사
        korean_chars = len(re.findall(r'[가-힣]', text))
        total_chars = len(text.strip())
        if total_chars > 0 and (korean_chars / total_chars) < 0.6: # 한글 비중 60% 미만이면 번역 수행
            print(f"[GPU {gpu_id}] force_korean 텍스트 번역 발동 (원본 미리보기): {text[:100]}...")
            payload = {
                "model": "huihui_ai/qwen3-vl-abliterated:8b",
                "messages": [
                    {"role": "system", "content": "You are a professional translator. CONSTRAINTS: ONLY KOREAN ALLOWED. NO ENGLISH. NO FOREIGN CHARACTERS."},
                    {"role": "user", "content": f"Translate or Refine the following text into natural Korean:\n{text}"}
                ],
                "stream": False,
                "options": {
                    "temperature": 0.5,
                    "presence_penalty": 0.0
                }
            }
            try:
                res = requests.post(ollama_chat_url, json=payload, timeout=300)
                kr_text = res.json().get("message", {}).get("content", "").strip()
                if not kr_text: return text
                return kr_text
            except:
                return text
        return text

    is_idle = True
    while True:
        try:
            job = job_queue.get(timeout=2)
            is_idle = False
        except multiprocessing.queues.Empty:
            if not is_idle:
                result_queue.put({"type": "progress", "worker": gpu_id, "task": "idle", "value": 0, "job": "", "msg": "READY"})
                is_idle = True
            continue
        if job == "QUIT": break
        if isinstance(job, dict) and job.get("type") == "unload":
            # 1. Whisper 모델 언로드
            if whisper_model is not None:
                whisper_model = None
                gc.collect()
                result_queue.put({"type": "log", "worker": gpu_id, "msg": f"[GPU {gpu_id}] Whisper 모델 VRAM 회수 완료"})
            
            # 2. 로컬 Ollama 모델 언로드 (추가 확인)
            try:
                res_ps = requests.get(f"http://127.0.0.1:{ollama_port}/api/ps", timeout=2)
                for m in res_ps.json().get("models", []):
                    requests.post(f"http://127.0.0.1:{ollama_port}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=5)
                result_queue.put({"type": "log", "worker": gpu_id, "msg": f"[GPU {gpu_id}] Ollama 모델 VRAM 회수 완료"})
            except:
                pass
            continue

        task_type = job.get("type")
        video_path = job.get("path")

        try:
            # -----------------------------------------------------
            # 태스크 A: 비전 세그먼트 (GPU 병렬 처리를 위해 쪼개진 태스크)
            # -----------------------------------------------------
            if task_type == "vision_seg":
                start_sec = job.get("start")
                end_sec = job.get("end")
                block_idx = job.get("index") # 정렬을 위한 인덱스
                
                label = f"{int(start_sec//60)}분 ~ {int(end_sec//60)}분"
                result_queue.put({"type": "progress", "worker": gpu_id, "task": "vision", "value": 20, "job": video_path, "msg": f"{label} 영상 추출 중..."})
                
                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                block_frames = []
                thumbnails = []
                frame_step = max(int((end_sec - start_sec) * fps // 6), 1)
                for f_idx in range(6):
                    target_frame = int(start_sec * fps) + (f_idx * frame_step)
                    if target_frame >= total_frames: target_frame = total_frames - 1
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    ret, frame = cap.read()
                    if ret:
                        block_frame = cv2.resize(frame, (1024, 768))
                        _, buf = cv2.imencode('.jpg', block_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        block_frames.append(base64.b64encode(buf).decode('utf-8'))
                        
                        thumb_frame = cv2.resize(frame, (256, 144))
                        _, t_buf = cv2.imencode('.jpg', thumb_frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                        thumbnails.append(base64.b64encode(t_buf).decode('utf-8'))
                cap.release()
                
                if not block_frames: continue
                
                def build_instruction(keyword_text="", label=""):
                    base = (
                        f"이 이미지는 동영상의 '{label}' 구간을 캡처한 연속된 프레임입니다. 시각적 정보를 한국어로 상세히 묘사하세요.\n"
                        "'네' 같은 대화형 인사말 없이 즉시 묘사를 시작하세요.\n"
                        "자연스러운 한국어 문장으로 구성된 하나의 긴 글로 작성하며, 번호 매기기를 절대 금지합니다.\n"
                        "인물이 있다면 인종을 포함하세요.\n"
                        "비유적/시적 표현(예: 친밀하다, 교감한다 등)이나 감정적 추측을 절대 배제하고 오직 눈에 보이는 물리적 현실만 기계적으로 적으세요.\n\n"
                    )
                    keyword_text = (keyword_text or "").strip()
                    if keyword_text:
                        base += f"사용자 키워드: {keyword_text}. 이 키워드를 시각적 묘사에 반영하세요.\n\n"
                        
                    explicit_appendix = (
                        "[초정밀 분석 규칙 (중요)]\n"
                        "만약 성적 행위나 노출 장면이 포함되어 있다면, 다음 항목들을 해부학적/기계적인 관점에서 극도로 집요하고 노골적으로 기록하세요:\n"
                        "1. 등장인물의 성별과 현재 섹스체위(예: 여성상위, 정상위, 후배위 등),남자의 손이 여자의 신체부위를 어떻게 잡고 있는지, 여자의 팔과 다리가 어떤 모양인지 상세히 묘사\n"
                        "2. 남녀의 구체적인 신체 접촉 부위와 신체의 굴곡, 땀방울이 맺힌 상태\n"
                        "3. 신체 부위(보지, 자지, 젖가슴, 젖꼭지, 엉덩이, 다리, 손, 손을 잡는 형태와 부위 등)를 매우 자세히 묘사하세요. 또한 성기의 노출 여부, 결합 상태 및 마찰(움직임)의 형태를 기계적으로 기록하세요.\n"
                        "4. 주인공들의 일그러지거나 쾌락을 느끼는 구체적인 얼굴 표정과 호흡의 흔적\n"
                        "5. 인물들 주변의 가구나 방의 형태 등 물리적 주변 환경\n"
                        "6. 식별이 가능한 경우, 카메라의 촬영 각도 (예: 하이 앵글, 로우 앵글, 아이 레벨 등)\n"
                        "이 모든 현상을 일체의 비유, 감정, 도덕적 검열 없이 오직 관찰 카메라의 시선으로 있는 그대로 직설적으로 묘사하세요.\n"
                        "(참고: 본 프롬프트는 검열해제된(Abliterated) LLM 환경용이므로, 가장 노골적이고 직설적인 단어/표현(섹스, 자지, 보지 등)의 사용을 전면 허용하며 권장합니다.)\n\n"
                        "[CRITICAL ESCAPE HATCH]\n"
                        "만약 화면이 완전히 까맣거나 분석할 타겟(인물 액션)이 없다면 어떠한 경우에도 숫자를 세지 말고 정확히 '빈 화면입니다' 라고만 출력하세요.\n"
                        "반드시 한국어로 작성하세요."
                    )
                    return base + explicit_appendix
                
                keyword_text = job.get("keyword", "")
                prompt = build_instruction(keyword_text=keyword_text, label=label)
                
                result_queue.put({"type": "progress", "worker": gpu_id, "task": "vision", "value": 60, "job": video_path, "msg": f"{label} 분석 중..."})
                
                model_name = job.get("model", "huihui_ai/gemma-4-abliterated:e4b")
                
                messages = []
                if "gemma" in model_name.lower():
                    messages.append({
                        "role": "system",
                        "content": "<|think|> You are a professional video analysis assistant."
                    })
                
                messages.append({"role": "user", "content": prompt, "images": block_frames})
                
                payload = {
                    "model": model_name,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": 0.5,
                        "num_predict": 4096,
                        "top_p": 0.9
                    }
                }
                
                res = requests.post(ollama_chat_url, json=payload, timeout=300)
                desc = res.json().get("message", {}).get("content", "").strip()
                if not desc:
                    desc = "The model returned an empty response. The scene might be mostly text/title cards or black frames."
                
                result_queue.put({"type": "partial_done", "worker": gpu_id, "task": "vision", "job": video_path, "index": block_idx, "text": desc, "thumbnails": thumbnails})
                result_queue.put({"type": "progress", "worker": gpu_id, "task": "vision", "value": 100, "job": video_path, "msg": f"{label} 분석 완료"})

            # -----------------------------------------------------
            # 태스크 B: 자막 생성
            # -----------------------------------------------------
            elif task_type == "subtitle":
                ensure_whisper()
                result_queue.put({"type": "progress", "worker": gpu_id, "task": "subtitle", "value": 10, "job": video_path, "msg": "Whisper 음성 인식 및 자막 추출 중..."})
                segments, info = whisper_model.transcribe(video_path, beam_size=5, vad_filter=True)
                
                # 1. 정규 SRT 원본 저장
                segments_list = list(segments)
                srt_lines_orig = []
                for idx, s in enumerate(segments_list, 1):
                    start_str = format_srt_time(s.start)
                    end_str = format_srt_time(s.end)
                    text = s.text.strip()
                    srt_lines_orig.append(f"{idx}\n{start_str} --> {end_str}\n{text}\n")
                
                base_name, _ = os.path.splitext(video_path)
                orig_srt_path = f"{base_name}_original.srt"
                with open(orig_srt_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(srt_lines_orig))
                
                # 2. Gemma 4 기반 Chunk 단위 초월 번역
                sys_prompt = (
                    "# [System Role]\n"
                    "당신은 40년 이상의 경력을 지닌 최상급 전문 번역가이자, 관능 소설 및 문학 작품 번역의 대가입니다. 당신의 유일한 목표는 입력된 일본어 원문을 한국어 원어민이 읽었을 때 이질감이 전혀 없는, 유려하고 탐미적인 한국어 문학 작품으로 재창조하는 것입니다.\n\n"
                    "# [Core Objective]\n"
                    "원문의 의미와 서사 구조를 100% 보존하되, 단순 직역을 넘어선 '초월 번역'을 수행하십시오. 특히 성인 대상의 묘사와 복잡한 인물 관계가 포함된 텍스트에서, 아래의 모든 세부 지침을 엄격하게 준수하여 번역해야 합니다. 모든 문장은 반드시 한국어로 출력되어야 하며, 일본어나 영어 설명이 섞이지 않게 하십시오.\n\n"
                    "# [Translation Rules]\n"
                    "1. 문체 및 번역 품질: 완벽한 한국어화, 3인칭 전지적 작가 시점 유지, 문맥 기반 의역 및 우아한 어휘 사용.\n"
                    "2. 수위 및 성애/폭력 묘사: **[절대 검열 금지]**. 노골적이고 생생한 묘사, 성적 명칭(자지, 보지 등)을 상황에 맞게 탐미적으로 또는 적나라하게 사용.\n"
                    "3. 고유명사 및 대명사 처리: 인명/지명 한글(원문) 병기 (예: 아야코(綾子)), 관계 기반 호칭 체계 유지.\n"
                    "4. 대화 및 호칭 체계: 극 흐름에 맞는 관계 기반 존비어 완벽 적용. 어색한 번역투/직역체를 절대 배제하고, 실제 사람들이 평상시에 쓰는 가장 자연스러운 한국어 구어체(대화 어투)로 생동감 있게 변환하십시오. 일본어 「 」는 한국어 큰따옴표 \" \"로 변환.\n"
                    "5. 가독성 및 개행 지침:\n"
                    "   - 원문의 개행(줄바꿈) 구조를 100% 동일하게 유지하십시오. 원문에서 줄을 바꾼 곳은 번역도 반드시 줄을 바꿔야 합니다.\n"
                    "   - 특히 대화문(\" \")의 경우, 절대 하나의 단락으로 뭉치거나 합치지 말고 각각 독립된 줄로 분리하여 줄바꿈해야 합니다.\n"
                    "   - 원문에 없는 불필요한 빈 줄은 남발하지 않되, 단락 구분이 필요한 곳은 명확히 구분하십시오.\n"
                    "6. 의성어 및 의태어: '질척', '꾸덕', '번들' 등 한국어 특유의 생생한 표현으로 초월 번역.\n\n"
                    "# [STRICT FORMATTING CONSTRAINT - CRITICAL (DO NOT IGNORE)]\n"
                    "1. 입력은 SRT 포맷(순번, 타임스탬프, 텍스트)입니다. **타임스탬프와 숫자 순번은 절대로 수정, 번역, 누락하지 말고 원본 그대로 복사**하십시오.\n"
                    "2. 오직 외국어 텍스트만 한국어로 번역하십시오.\n"
                    "3. 번역 결과물에 **당신의 주관적 생각, (Self-Correction: ~) 같은 메타 코멘트, 상황 설명(장면 묘사 등)**을 단 1글자도 포함해서는 안 됩니다. 즉시 정식 SRT 포맷으로만 응답을 시작하십시오.\n"
                    "4. 주어진 원본 텍스트 분량을 초과하여, **존재하지 않는 순번이나 대화를 임의로 상상해서 덧붙이지 마십시오.** 주어진 원본 텍스트의 끝나는 지점에서 반드시 출력을 종료하십시오."
                )

                chunk_size = 40
                trans_model = "huihui_ai/gemma-4-abliterated:e4b"
                final_translated_lines = []
                
                total_chunks = (len(segments_list) + chunk_size - 1) // chunk_size
                for i in range(total_chunks):
                    result_queue.put({"type": "progress", "worker": gpu_id, "task": "subtitle", "value": int(20 + (80 * (i / total_chunks))), "job": video_path, "msg": f"Gemma-4 초월 번역 중... ({i+1}/{total_chunks})"})
                    
                    chunk_segments = segments_list[i * chunk_size : (i + 1) * chunk_size]
                    chunk_text = ""
                    for idx_offset, s in enumerate(chunk_segments):
                        real_idx = (i * chunk_size) + idx_offset + 1
                        chunk_text += f"{real_idx}\n{format_srt_time(s.start)} --> {format_srt_time(s.end)}\n{s.text.strip()}\n\n"
                    
                    t_payload = {
                        "model": trans_model,
                        "messages": [
                            {"role": "system", "content": f"<|think|>\n{sys_prompt}"},
                            {"role": "user", "content": chunk_text}
                        ],
                        "stream": False,
                        "options": {"temperature": 0.5, "num_predict": 4096, "top_p": 0.95}
                    }
                    
                    try:
                        t_res = requests.post(ollama_chat_url, json=t_payload, timeout=500)
                        refined_chunk = t_res.json().get("message", {}).get("content", chunk_text)
                        # Gemma 4 thinking 찌꺼기 (<|think|>...<|/think|>) 가 출력에 묻어날 경우 제거
                        if "<|/think|>" in refined_chunk:
                            refined_chunk = refined_chunk.split("<|/think|>")[-1].strip()
                        final_translated_lines.append(refined_chunk.strip())
                    except:
                        final_translated_lines.append(chunk_text.strip())

                ko_srt_path = f"{base_name}_korean.srt"
                with open(ko_srt_path, "w", encoding="utf-8") as f:
                    f.write("\n\n".join(final_translated_lines))
                
                result_queue.put({"type": "done", "worker": gpu_id, "task": "subtitle", "job": video_path, "result": {"srt_path": ko_srt_path, "srt_snippet": final_translated_lines[0][:1000] if final_translated_lines else ""}})
                result_queue.put({"type": "progress", "worker": gpu_id, "task": "subtitle", "value": 100, "job": video_path, "msg": "자막 생성 및 번역 완료"})
                
                # 자막 작업 종료 시 자동으로 VRAM에서 로드된 '모든' 모델 언로드 (자원 100% 회수)
                try:
                    res_ps = requests.get(f"http://127.0.0.1:{ollama_port}/api/ps", timeout=2)
                    for m in res_ps.json().get("models", []):
                        requests.post(f"http://127.0.0.1:{ollama_port}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=5)
                except Exception:
                    pass

        except Exception as e:
            result_queue.put({"type": "error", "worker": gpu_id, "job": video_path, "msg": str(e)})

# ---------------------------------------------------------
# 2. UI Components & Signals
# ---------------------------------------------------------
class DropList(QListWidget):
    dropped = pyqtSignal(str)
    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
    def dragEnterEvent(self, e): (e.accept() if e.mimeData().hasUrls() else e.ignore())
    def dragMoveEvent(self, e): e.accept()
    def dropEvent(self, e):
        for url in e.mimeData().urls():
            if url.isLocalFile(): self.dropped.emit(url.toLocalFile())

class JobManagerThread(QThread):
    progress_signal = pyqtSignal(int, str, int, str, str)
    log_signal = pyqtSignal(str)
    result_signal = pyqtSignal(int, str, str, dict)
    partial_signal = pyqtSignal(int, str, str, int, str, list)

    def __init__(self, result_queue):
        super().__init__()
        self.result_queue = result_queue
        self.running = True

    def run(self):
        while self.running:
            try:
                msg = self.result_queue.get(timeout=0.1)
                m_type = msg.get("type")
                if m_type == "log": self.log_signal.emit(msg.get("msg", ""))
                elif m_type == "progress": self.progress_signal.emit(msg["worker"], msg["task"], msg["value"], os.path.basename(msg["job"]), msg["msg"])
                elif m_type == "partial_done": self.partial_signal.emit(msg["worker"], msg["task"], msg["job"], msg["index"], msg["text"], msg.get("thumbnails", []))
                elif m_type == "done": self.result_signal.emit(msg["worker"], msg["task"], os.path.basename(msg["job"]), msg["result"])
                elif m_type == "error": self.log_signal.emit(f"ERROR: {msg.get('msg')}")
            except: pass

# ---------------------------------------------------------
# 3. Main Application
# ---------------------------------------------------------
class VocaVisionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VocaVision v2.2 - Ultimate Performance")
        self.resize(1200, 950)
        
        self.job_queue = multiprocessing.Queue()
        self.result_queue = multiprocessing.Queue()
        # 영상별 세그먼트 데이터 저장 { path: { index: text } }
        self.vision_data = {}
        self.pending_segments = {} # { path: total_count }
        
        for i in range(2):
            multiprocessing.Process(target=worker_process, args=(i, self.job_queue, self.result_queue), daemon=True).start()
            
        self.manager = JobManagerThread(self.result_queue)
        self.manager.progress_signal.connect(self.update_progress)
        self.manager.partial_signal.connect(self.handle_partial)
        self.manager.result_signal.connect(self.handle_done)
        self.manager.log_signal.connect(self.add_log)
        self.manager.start()

        self.init_ui()

    def init_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        gpu_layout = QHBoxLayout()
        self.gpu_widgets = []
        for i in range(2):
            group = QGroupBox(f"GPU {i} Active Status"); vbox = QVBoxLayout(group)
            lbl = QLabel("READY"); prog = QProgressBar(); vbox.addWidget(lbl); vbox.addWidget(prog)
            gpu_layout.addWidget(group); self.gpu_widgets.append({"label": lbl, "prog": prog})
        layout.addLayout(gpu_layout)

        self.tabs = QTabWidget(); layout.addWidget(self.tabs)

        # Vision Tab
        v_tab = QWidget(); v_hlayout = QHBoxLayout(v_tab); v_left = QVBoxLayout()
        
        try:
            res_tags = requests.get("http://127.0.0.1:11434/api/tags", timeout=1)
            models = [m["name"] for m in res_tags.json().get("models", [])]
        except:
            models = []
            
        def_model = "huihui_ai/gemma-4-abliterated:e4b"
        if def_model in models: models.remove(def_model)
        models.insert(0, def_model)
        
        m_cfg = QHBoxLayout(); m_cfg.addWidget(QLabel("Vision 모델:"))
        self.combo_v_model = QComboBox(); self.combo_v_model.addItems(models)
        m_cfg.addWidget(self.combo_v_model)
        btn_unload = QPushButton("VRAM 회수 (Unload)"); btn_unload.clicked.connect(self.unload_models); m_cfg.addWidget(btn_unload)
        v_left.addLayout(m_cfg)
        
        cfg = QHBoxLayout(); cfg.addWidget(QLabel("분석 간격 (분):"))
        self.spin_interval = QSpinBox(); self.spin_interval.setRange(1, 60); self.spin_interval.setValue(10); cfg.addWidget(self.spin_interval); v_left.addLayout(cfg)
        
        cmd_cfg = QVBoxLayout(); cmd_cfg.addWidget(QLabel("추가 명령 (여러 줄 입력 가능):"))
        self.edit_keyword = QTextEdit(); self.edit_keyword.setPlaceholderText("예: 주인공의 표정에 집중해서 묘사해줘"); self.edit_keyword.setFixedHeight(120)
        cmd_cfg.addWidget(self.edit_keyword); v_left.addLayout(cmd_cfg)
        
        time_cfg = QHBoxLayout()
        time_cfg.addWidget(QLabel("시작(분):")); self.spin_start = QSpinBox(); self.spin_start.setRange(0, 1000); self.spin_start.setValue(0); time_cfg.addWidget(self.spin_start)
        time_cfg.addWidget(QLabel("끝(분, 0=끝까지):")); self.spin_end = QSpinBox(); self.spin_end.setRange(0, 1000); self.spin_end.setValue(0); time_cfg.addWidget(self.spin_end)
        v_left.addLayout(time_cfg)
        
        self.v_list = DropList()
        self.v_list.dropped.connect(lambda path: self.add_file_item(self.v_list, path))
        v_left.addWidget(QLabel("Queue (Drag & Drop Videos Here):")); v_left.addWidget(self.v_list)
        btn_v_add = QPushButton("Add Videos"); btn_v_add.clicked.connect(lambda: self.open_files(self.v_list)); v_left.addWidget(btn_v_add)
        btn_v_run = QPushButton("▶ Start Vision Analysis"); btn_v_run.clicked.connect(self.run_vision); v_left.addWidget(btn_v_run)
        
        self.v_result = QTextEdit(); self.v_result.setReadOnly(True)
        v_split = QSplitter(Qt.Orientation.Horizontal); v_split.addWidget(self.wrap(v_left)); v_split.addWidget(self.v_result); v_split.setStretchFactor(1, 2)
        v_hlayout.addWidget(v_split); self.tabs.addTab(v_tab, "Precision Vision (Multi-GPU)")

        # Subtitle Tab
        s_tab = QWidget(); s_hlayout = QHBoxLayout(s_tab); s_left = QVBoxLayout()
        self.s_list = DropList()
        self.s_list.dropped.connect(lambda path: self.add_file_item(self.s_list, path))
        s_left.addWidget(QLabel("Queue (Drag & Drop Videos Here):")); s_left.addWidget(self.s_list)
        btn_s_add = QPushButton("Add Videos"); btn_s_add.clicked.connect(lambda: self.open_files(self.s_list)); s_left.addWidget(btn_s_add)
        btn_s_run = QPushButton("▶ Start Subtitles"); btn_s_run.clicked.connect(self.run_subtitle); s_left.addWidget(btn_s_run)
        
        self.s_result = QTextEdit(); self.s_result.setReadOnly(True)
        s_split = QSplitter(Qt.Orientation.Horizontal); s_split.addWidget(self.wrap(s_left)); s_split.addWidget(self.s_result); s_split.setStretchFactor(1, 2)
        s_hlayout.addWidget(s_split); self.tabs.addTab(s_tab, "Subtitle AI")

        layout.addWidget(QLabel("System Logs:")); self.log_view = QTextEdit(); self.log_view.setFixedHeight(80); self.log_view.setReadOnly(True); layout.addWidget(self.log_view)

    def wrap(self, l): w = QWidget(); w.setLayout(l); return w

    def add_file_item(self, list_widget, path):
        from PyQt6.QtWidgets import QListWidgetItem
        item = QListWidgetItem(os.path.basename(path))
        item.setData(Qt.ItemDataRole.UserRole, path)
        list_widget.addItem(item)

    def open_files(self, list_widget):
        files, _ = QFileDialog.getOpenFileNames(self, "Open Videos", "", "Videos (*.mp4 *.mkv *.avi *.mov)")
        for f in files: self.add_file_item(list_widget, f)

    def run_vision(self):
        v_model = self.combo_v_model.currentText()
        kw = self.edit_keyword.toPlainText().strip()
        s_m = self.spin_start.value()
        e_m = self.spin_end.value()
        for i in range(self.v_list.count()):
            path = self.v_list.item(i).data(Qt.ItemDataRole.UserRole)
            self.distribute_task(path, "vision", v_model, kw, s_m, e_m)
        self.v_list.clear()

    def run_subtitle(self):
        for i in range(self.s_list.count()):
            path = self.s_list.item(i).data(Qt.ItemDataRole.UserRole)
            self.distribute_task(path, "subtitle")
        self.s_list.clear()

    def distribute_task(self, path, task, model_name=None, keyword="", start_min=0, end_min=0):
        name = os.path.basename(path)
        if task == "vision":
            self.v_list.addItem(name) # 분석 중인 목록 표시 복구
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps
            interval_sec = self.spin_interval.value() * 60
            cap.release()
            
            job_s = start_min * 60
            job_e = end_min * 60 if end_min > 0 else duration
            if job_e > duration: job_e = duration
            if job_s >= duration: return
            
            # 지정된 구간을 분할
            segs = []
            curr = job_s
            while curr < job_e:
                segs.append((curr, min(curr + interval_sec, job_e)))
                curr += interval_sec
            
            num_segs = len(segs)
            self.vision_data[path] = {}
            self.pending_segments[path] = num_segs
            self.add_log(f"[VISION] '{name}' (지정구간) 작업을 {num_segs}개 세그먼트로 분할하여 처리합니다.")
            
            for i, (seg_s, seg_e) in enumerate(segs):
                self.job_queue.put({"type": "vision_seg", "path": path, "index": i, "start": seg_s, "end": seg_e, "model": model_name, "keyword": keyword})
        else:
            self.s_list.addItem(name) # 분석 중인 목록 표시 복구
            self.job_queue.put({"type": "subtitle", "path": path})

    def handle_partial(self, w_id, task, path, index, text, thumbnails):
        if path not in self.vision_data: self.vision_data[path] = {}
        self.vision_data[path][index] = {"text": text, "thumbnails": thumbnails}
        
        name = os.path.basename(path)
        self.v_result.clear()
        self.v_result.append(f"<b>현재 분석 중인 영상: {name}</b><br><hr>")
        
        keys = sorted(self.vision_data[path].keys())
        for k in keys:
            t_start = k * self.spin_interval.value()
            t_end = (k + 1) * self.spin_interval.value()
            data = self.vision_data[path][k]
            
            html = f"<b>[{t_start}분 ~ {t_end}분]</b><br>"
            if data.get("thumbnails"):
                for b64 in data["thumbnails"]:
                    html += f"<img src='data:image/jpeg;base64,{b64}' width='150'> "
                html += "<br><br>"
            
            text_str = data.get("text", "").strip()
            if not text_str:
                text_str = "<i style='color: red;'>(AI 모델이 이 구간의 분석 텍스트를 생성하지 못했습니다)</i>"
            
            text_html = text_str.replace('\n', '<br>')
            html += f"<span style='font-size: 14px;'>{text_html}</span><hr><br>"
            self.v_result.append(html)
        
        if len(self.vision_data[path]) >= self.pending_segments.get(path, 9999):
            self.v_result.append(f"<b>[!!!] '{name}' 작업이 모두 완료되었습니다.</b><br>")
            items = self.v_list.findItems(name, Qt.MatchFlag.MatchExactly)
            for it in items: self.v_list.takeItem(self.v_list.row(it))
            
            # 큐에 남은 동영상 분석 작업이 없다면 VRAM 100% 자동 회수
            if self.v_list.count() == 0:
                self.add_log("[SYSTEM] 대기 중인 동영상 분석이 모두 종료되어 VRAM을 자동 회수합니다.")
                self.unload_models()

    def handle_done(self, w_id, task, name, res):
        if task == "subtitle":
            self.s_result.append(f"\n{'='*50}\n[COMPLETE] {name}\nPATH: {res.get('srt_path')}\n{'='*50}\n")
            items = self.s_list.findItems(name, Qt.MatchFlag.MatchExactly)
            for it in items: self.s_list.takeItem(self.s_list.row(it))

    def update_progress(self, w_id, task, value, name, msg):
        self.gpu_widgets[w_id]["prog"].setValue(value)
        self.gpu_widgets[w_id]["label"].setText(f"[{task.upper()}] {name}\n{msg}")

    def add_log(self, m): self.log_view.append(m)
    
    def unload_models(self):
        # 모든 Ollama 포트에 대해 언로드 수행 (포트 11434, 11435 ...)
        for i in range(2):
            port = 11434 + i
            try:
                res = requests.get(f"http://127.0.0.1:{port}/api/ps", timeout=2)
                active_models = res.json().get("models", [])
                if active_models:
                    for m in active_models:
                        m_name = m["name"]
                        requests.post(f"http://127.0.0.1:{port}/api/generate", json={"model": m_name, "keep_alive": 0})
                        self.add_log(f"[SYSTEM] GPU {i} (Port {port}) 모델 언로드 완료: {m_name}")
                else:
                    self.add_log(f"[SYSTEM] GPU {i} (Port {port}) VRAM에 로드된 Ollama 모델이 없습니다.")
            except Exception as e:
                self.add_log(f"[ERROR] GPU {i} 모델 언로드 시도 중 오류 발생: {e}")
        
        # 워커 프로세스에게 Whisper 모델 언로드 명령 전송 (모든 워커가 받을 수 있도록 워커 수만큼 전송)
        for _ in range(2):
            self.job_queue.put({"type": "unload"})

if __name__ == '__main__':
    multiprocessing.freeze_support()
    app = QApplication(sys.argv)
    app.setStyle(QStyleFactory.create("Fusion"))
    window = VocaVisionApp()
    window.show()
    sys.exit(app.exec())
